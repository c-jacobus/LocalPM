"""HEFT_FORWARD_MODEL.md sec 5.1: the 5 Lagrangian bias operators, built from the linear density
field d_L (sharp-k filtered at Lambda), plus the shared advection (TSC deposit) helper used by
every downstream phase (H1.3, H3, H4).

Tidal tensor construction follows the SAME formula already validated independently in
`~/KALEIDO/Make_Training_Data.ipynb`'s `compute_psi2_raw_numpy` (D_ij(k) = (k_i k_j/k^2)*delta(k),
S2 = sum_{i<j}[D_ii D_jj - D_ij^2]) -- reusing a known-correct pattern rather than re-deriving one
from scratch. `s^2 = (2/3) I1^2 - 2 I2` with `I1 = tr D = delta_L` (exactly, since sum_i k_i^2/k^2
= 1) and `I2` = that same S2 (the principal-2x2-minors sum), per the design brief's own invariant
formulas -- NOT eigenvalues (non-differentiable at degeneracies, dense along filaments).
"""
import numpy as onp


def _fourier_grid(res, boxsize):
    d = boxsize / res
    kx = (2 * onp.pi * onp.fft.fftfreq(res, d=d))[:, None, None]
    ky = (2 * onp.pi * onp.fft.fftfreq(res, d=d))[None, :, None]
    kz = (2 * onp.pi * onp.fft.rfftfreq(res, d=d))[None, None, :]
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    return kx, ky, kz, k2


def build_operators(delta_L, boxsize, lam):
    """delta_L: (res,res,res) real-space linear density field (bare, D=1-normalized convention).
    lam: sharp-k filter radius [h/Mpc]. Returns dict of 5 (res,res,res) real-space operator
    fields (O_1, O_delta, O_delta2, O_s2, O_lap), each already mean-subtracted where specified
    by sec 5.1, plus the filtered field itself and its k-space mask fraction (diagnostic)."""
    res = delta_L.shape[0]
    delta_L = delta_L.astype(onp.float64)
    kx, ky, kz, k2 = _fourier_grid(res, boxsize)
    kmag = onp.sqrt(k2)
    k2_safe = k2.copy()
    k2_safe[0, 0, 0] = 1.0

    dL_k = onp.fft.rfftn(delta_L)
    mask = (kmag <= lam)
    dLf_k = dL_k * mask
    delta_Lf = onp.fft.irfftn(dLf_k, s=(res, res, res))

    kvec = [kx, ky, kz]
    D = {}
    for i in range(3):
        for j in range(i, 3):
            D[(i, j)] = onp.fft.irfftn((kvec[i] * kvec[j] / k2_safe) * dLf_k, s=(res, res, res))

    I1 = delta_Lf  # tr(D) = delta_Lf exactly, since sum_i k_i^2/k^2 = 1 (verified belowin gates)
    I2 = (D[(0, 0)] * D[(1, 1)] - D[(0, 1)] ** 2
        + D[(0, 0)] * D[(2, 2)] - D[(0, 2)] ** 2
        + D[(1, 1)] * D[(2, 2)] - D[(1, 2)] ** 2)
    s2 = (2.0 / 3.0) * I1 ** 2 - 2.0 * I2

    O_lap = onp.fft.irfftn(-k2 * dLf_k, s=(res, res, res))

    O_1 = onp.ones_like(delta_Lf)
    O_delta = delta_Lf
    O_delta2 = delta_Lf ** 2 - onp.mean(delta_Lf ** 2)
    O_s2 = s2 - onp.mean(s2)

    return dict(O_1=O_1, O_delta=O_delta, O_delta2=O_delta2, O_s2=O_s2, O_lap=O_lap,
               delta_Lf=delta_Lf, mask_frac=float(onp.mean(mask)))


OPERATOR_NAMES = ("O_1", "O_delta", "O_delta2", "O_s2", "O_lap")


def _periodic_com_by_group(pos_flat, group_id, n_groups, counts, boxsize):
    """Circular-mean periodic center-of-mass per group (KALEIDO's own HMF_FoF_LNCA.py
    convention, already reused unmodified by `heft_h3_fit.build_halo_com`)."""
    theta = 2 * onp.pi * pos_flat / boxsize
    sum_cos = onp.zeros((n_groups, 3))
    sum_sin = onp.zeros((n_groups, 3))
    onp.add.at(sum_cos, group_id, onp.cos(theta))
    onp.add.at(sum_sin, group_id, onp.sin(theta))
    safe_counts = onp.maximum(counts[:, None], 1)
    theta_com = onp.arctan2(sum_sin / safe_counts, sum_cos / safe_counts)
    return (theta_com % (2 * onp.pi)) * boxsize / (2 * onp.pi)


def collapse_psi_to_halo_com(psi, q, group_id, boxsize, n_min=50):
    """CHEFT-style halo collapse (per explicit user critique/instruction): every particle
    belonging to a real FoF halo (>=n_min members) is replaced, for the purposes of ADVECTING
    the bias-operator fields, by its own halo's periodic center-of-mass position -- not its own
    individual position. Field particles (no halo, or below n_min) are left untouched.

    This exists to fix a real construction inconsistency, not a Hyppm accuracy question: the
    halo TARGET field (`heft_h3_fit.build_halo_target`) was ALREADY built this way (one point per
    halo, at its own COM) from the start, but the OPERATOR fields were being advected at the
    PARTICLE level, carrying the full intra-halo virial+orbital dispersion (~300-400 km/s,
    ~3-4 Mpc/h of line-of-sight RSD smearing) that a halo-centered target structurally lacks by
    construction. That asymmetry (not genuine velocity/position error) is what the first H4 2x2
    attempt's `alpha<1`-for-low-dispersion-sources pattern traced back to.

    `group_id` must be the SAME real physical membership (`collapse_roc.build_fof_catalog`,
    defined once from Quijote's own true z=0 positions) for every Psi source compared -- which
    particles end up in the same halo is a physical fact, not something that varies with which
    forward model's displacement is being scored; only the COM VALUE differs per source.
    """
    res = psi.shape[0]
    q_flat = q.reshape(-1, 3)
    pos_flat = (q_flat + psi.reshape(-1, 3))
    n_groups = int(group_id.max()) + 1
    counts = onp.bincount(group_id, minlength=n_groups)
    valid = counts >= n_min
    com_pos = _periodic_com_by_group(pos_flat, group_id, n_groups, counts, boxsize)
    is_member = valid[group_id]
    pos_collapsed = onp.where(is_member[:, None], com_pos[group_id], pos_flat)
    from hyppm.inference.heft_common import wrap_pm
    psi_collapsed = wrap_pm(pos_collapsed - q_flat, boxsize)
    return psi_collapsed.reshape(res, res, res, 3)


def collapse_velocity_to_halo_mean(v, group_id, n_min=50):
    """Velocity analog of `collapse_psi_to_halo_com`, for the H4 redshift-space LOS term: halo
    members get their own halo's (plain, non-periodic) mean velocity instead of their individual
    velocity -- removes the same intra-halo dispersion asymmetry from the RSD displacement."""
    res = v.shape[0]
    v_flat = v.reshape(-1, 3)
    n_groups = int(group_id.max()) + 1
    counts = onp.bincount(group_id, minlength=n_groups)
    valid = counts >= n_min
    sum_v = onp.zeros((n_groups, 3))
    onp.add.at(sum_v, group_id, v_flat)
    mean_v = sum_v / onp.maximum(counts[:, None], 1)
    is_member = valid[group_id]
    v_collapsed = onp.where(is_member[:, None], mean_v[group_id], v_flat)
    return v_collapsed.reshape(res, res, res, 3)


def advect_operators(ops, psi, q, boxsize, res_analysis, worder=3, batch_size=None):
    """Advect each operator field (deposit O_i(q) as a TSC-weighted scatter at x=q+psi) onto a
    (res_analysis,)*3 Eulerian mesh. Same kernel/mesh for every operator (sec 5.3) -- comparability
    depends on this. `ops`: dict of (res_op,res_op,res_op) fields on the SAME Lagrangian grid as
    `q`/`psi` (res_op may differ from res_analysis; q/psi's own res sets n_part).

    Returns dict of (res_analysis,)*3 deposited (mass-weighted, NOT density-contrast-normalized --
    caller divides by n_part_tot/res_analysis^3 for the O_1 channel only, matching sec 0.3's
    matter-field convention) fields, same keys as `ops`.
    """
    import jax.numpy as jnp
    from discodj.core.scatter_and_gather import scatter
    res_op = q.shape[0]
    n_part = res_op ** 3
    pos = (q + psi).reshape(-1, 3)
    if batch_size is None:
        batch_size = n_part
    pos_j = jnp.asarray(pos, dtype=jnp.float64)
    out = {}
    for name in OPERATOR_NAMES:
        w_flat = jnp.asarray(ops[name].reshape(-1, 1), dtype=jnp.float64)
        mesh = jnp.zeros((res_analysis,) * 3, dtype=jnp.float64)
        for lo in range(0, n_part, batch_size):
            hi = min(lo + batch_size, n_part)
            mesh = scatter(mesh, pos_j[lo:hi], hi - lo, res_analysis, boxsize, dtype_num=64,
                          worder=worder, weight=w_flat[lo:hi])
        out[name] = onp.asarray(mesh)
    return out
