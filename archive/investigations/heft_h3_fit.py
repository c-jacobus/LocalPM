"""HEFT_FORWARD_MODEL.md Phase H2/H3 -- operators, advection, and the field-level fit (sec 5).
Primary deliverable of the whole program. Run after `heft_forward_run.py`/H0/H1.

**Corrected per an explicit domain-expert critique of the first version of this script (kept in
git history, not silently overwritten -- see HEFT_RESULTS.md's own "Session 2" section for the
full account). Four real methodological bugs fixed here, not just re-described:**

1. **b_1 pinned at 1, not fit freely.** In the standard second-order Lagrangian bias expansion
   (`1+delta_g = advect(1) + b1*advect(delta_L) + ...`), the "1" term IS the unbiased nonlinear
   matter field with UNIT weight, by number conservation -- not a free amplitude. Letting it float
   (the original version's bug) creates an `O_1`/`O_delta` collinearity (both large, same-sign,
   moving together) that the first write-up mis-described as "a real feature of this basis" --
   it is a consequence of not imposing a constraint that HEFT's own construction already fixes.
2. **P_err (hence non-whiteness, hence alpha) now comes from the PER-K-BIN beta_i(k) fit
   (`fit_beta_per_bin`), not the constant-b_i fit.** With constant b_i and near-uniform per-mode
   weighting, ~99% of modes sit near k_fit, so the fit over-optimizes there and leaves a
   LOW-k mis-fit that scales like P_target(k) (itself decreasing with k) -- explaining the first
   version's uniformly NEGATIVE non-whiteness at every single configuration, an artifact of the
   wrong fit variant defining P_err, not a real physical sign reversal. The published HEFT claim
   that the residual comes out nearly white is made after fitting per-k transfer functions,
   never after a single constant-b fit.
3. **CHEFT-style halo collapse in the operator advection (`heft_operators.
   collapse_psi_to_halo_com`).** The halo TARGET (`build_halo_target`) was already one point per
   halo at its own center of mass; the OPERATOR fields were being advected at the PARTICLE level,
   carrying the full intra-halo virial+orbital dispersion the target structurally lacks. That
   asymmetry, not a genuine position/velocity accuracy difference, was the actual driver of the
   first H4 2x2 attempt's velocity-dispersion-dependent `alpha` pattern -- fixed by collapsing
   halo-member particles to their own halo's COM position before every deposit, exactly matching
   what the target already does.
4. **Shot-noise floor reported explicitly** (`alpha` next to `1/n_bar`; `1-r` next to its own
   Poisson-shot-noise-only floor `1-r_shot(k)=1-1/sqrt(1+ (1/n_bar)/P_target(k))`) -- both were
   silently absent from the first version, which is why nobody caught that `alpha_floor` sits
   `~1750-2150x` above `1/n_bar` (deterministic mis-fit dominates completely; the gates are being
   evaluated far outside the shot-noise-limited regime they were designed to certify) or that the
   first version's own headline `max(1-r)=0.241` was close to the shot-noise floor itself, not a
   model-quality number.

Targets, per sec 5.4 (NOT a matter-field target -- see `run_target`'s own comment for why a
matter-field target here would be degenerate, a real dead end found and removed in the first
version): a real FoF halo catalog (`collapse_roc.build_fof_catalog`), N_part>=50, number-weighted
(primary, `halo_number`) and mass-weighted (secondary, `halo_mass`), TSC-deposited at each halo's
own periodic center-of-mass position (SAME kernel/mesh as every operator field -- sec 0.3's
symmetry rule, inherited from DIFFERENTIABLE_HALO_COLLAPSE.md).
"""
import json
import time

import numpy as onp

from hyppm.inference import heft_common as hc
import heft_operators as ops
from collapse_roc import build_fof_catalog, M_P

RESULTS = {}
N_MIN = 50


def build_delta_L():
    """delta_L = -div(Psi_lin) (standard LPT convention: x=q+D*Psi, Psi=-grad(phi),
    lap(phi)=delta_L, so div(Psi)=-delta_L). SESSION 8 FIX: this function previously returned
    +div(gp_grid) (missing the minus sign) -- confirmed as an exact sign inversion against the
    independently-validated `heft_s6_sigma8_precheck.delta_L_from_psi1` (itself confirmed correct
    via the sigma_8 ratio pre-check's own 6-significant-figure pass). Verified this bug did NOT
    affect any composite T(k)/P_n(k)/r(k) result in Sessions 4-7 (self-consistency: the SAME sign
    convention was used to both FIT b_i and BUILD the composite, so b_i*d_i is invariant --
    confirmed empirically, T(0.6) matches to 6 decimal places with the sign fixed). It DID make
    individual coefficients (b_delta, b_lap -- the operators LINEAR in delta_L) exactly the
    negative of their physical values; O_1 (constant) and O_delta2/O_s2 (quadratic in delta_L)
    were never affected. Fixed here so `1+b_delta` now means the actual Eulerian halo bias."""
    gp_grid = hc.load_gp_grid().astype(onp.float64)
    res = hc.RES_PARTICLE
    kx, ky, kz, k2 = ops._fourier_grid(res, hc.BOXSIZE)
    fk = [onp.fft.rfftn(gp_grid[..., a]) for a in range(3)]
    div_k = 1j * kx * fk[0] + 1j * ky * fk[1] + 1j * kz * fk[2]
    return -onp.fft.irfftn(div_k, s=(res, res, res))


def deposit_tsc(pos, boxsize, res, weight=None, batch_size=None):
    import jax.numpy as jnp
    from discodj.core.scatter_and_gather import scatter
    n = pos.shape[0]
    if batch_size is None:
        batch_size = n
    mesh = jnp.zeros((res, res, res), dtype=jnp.float64)
    for lo in range(0, n, batch_size):
        hi = min(lo + batch_size, n)
        w = None if weight is None else jnp.asarray(weight[lo:hi].reshape(-1, 1), dtype=jnp.float64)
        mesh = scatter(mesh, jnp.asarray(pos[lo:hi], dtype=jnp.float64), hi - lo, res, boxsize,
                       dtype_num=64, worder=hc.WORDER, weight=w)
    return onp.asarray(mesh)


def build_halo_com(group_id, pos_eulerian, boxsize, n_min=N_MIN):
    """Periodic-aware per-halo center of mass (circular mean, per KALEIDO's HMF_FoF_LNCA.py
    convention) + halo mass, for every FoF group with >= n_min members."""
    n_groups = int(group_id.max()) + 1
    counts = onp.bincount(group_id, minlength=n_groups)
    valid = counts >= n_min
    theta = 2 * onp.pi * pos_eulerian / boxsize
    sum_cos = onp.zeros((n_groups, 3))
    sum_sin = onp.zeros((n_groups, 3))
    onp.add.at(sum_cos, group_id, onp.cos(theta))
    onp.add.at(sum_sin, group_id, onp.sin(theta))
    mean_cos = sum_cos[valid] / counts[valid, None]
    mean_sin = sum_sin[valid] / counts[valid, None]
    theta_m = onp.arctan2(mean_sin, mean_cos)
    com = (theta_m % (2 * onp.pi)) * boxsize / (2 * onp.pi)
    mass = counts[valid].astype(onp.float64) * M_P
    return com, mass, counts[valid]


def build_halo_target(group_id, q_grid, psi, n_min=N_MIN, mass_weighted=False):
    """`group_id` (Quijote's REAL z=0 FoF catalog) defines WHICH Lagrangian particles belong to
    each halo -- a fixed physical fact, independent of which Psi source is being scored. What
    differs between the floor and model sets is WHERE each halo's own member particles end up:
    `psi` selects that, so the returned halo COM positions -- and hence the deposited target
    field -- differ between the two calls exactly as intended by sec 5.3."""
    pos_eulerian = (q_grid + psi).reshape(-1, 3)
    com, mass, sizes = build_halo_com(group_id, pos_eulerian, hc.BOXSIZE, n_min=n_min)
    weight = mass if mass_weighted else onp.ones(com.shape[0])
    raw = deposit_tsc(com, hc.BOXSIZE, hc.RES_PARTICLE, weight=weight)
    n_bar = com.shape[0] / hc.BOXSIZE ** 3
    rho_bar = com.shape[0] / hc.RES_PARTICLE ** 3 if not mass_weighted else weight.sum() / hc.RES_PARTICLE ** 3
    return raw / rho_bar - 1.0, n_bar


def fit_bi_pinned(d_i_k, d_t_k, kmag, k_fit):
    """Constant b_i, b_1 PINNED AT 1 (headline "physical model" numbers, sec 5.4 variant a,
    corrected). Regress the RESIDUAL (target - O_1) against the remaining 4 operators."""
    sel = (kmag > 0) & (kmag < k_fit)
    other = [n for n in d_i_k if n != "O_1"]
    y = d_t_k[sel] - d_i_k["O_1"][sel]
    X = onp.stack([d_i_k[n][sel] for n in other], axis=1)
    A = onp.real(X.conj().T @ X)
    v = onp.real(X.conj().T @ y)
    b_other = onp.linalg.solve(A, v)
    b = {"O_1": 1.0}
    b.update(dict(zip(other, b_other)))
    return b


def fit_beta_per_bin(d_i_k, d_t_k, kmag, res, boxsize, beta1_pinned=True):
    """Per-k-bin transfer functions beta_i(k) (sec 5.4 variant b) -- THIS, not the constant-b_i
    fit, is what now defines P_err/non-whiteness/alpha (see module docstring, correction 2).
    beta_1(k) pinned at 1 for the same number-conservation reason as the constant fit (set
    `beta1_pinned=False` for the D_i(k) diagnostic, sec "Session 3" below, which needs the
    UNPINNED per-operator transfer function, not the pinned residual).

    **Session 3 fix (per a second external critique): P_err/P_target/P_model were missing this
    project's own established power-spectrum normalization, `boxsize**3/res**6`
    (`abacus_realphase_wholebox_vs_abacus_res768.power_and_cross`'s own convention) -- `onp.mean
    (onp.abs(x)**2)` alone is NOT a properly normalized P(k), it is off by this factor (5.55e-8
    at this config), which the ratio-only diagnostics (r, P_ratio, alpha_model/alpha_floor) never
    exposed because it cancels in every ratio, but which made the ABSOLUTE P_err/P_target/alpha
    values reported in Session 2 wrong by ~7-8 orders of magnitude (P_target was reported as
    ~1e11-1e12 (Mpc/h)^3 for halos with n_bar=1.5e-4, vs an expected ~1e5) and directly enabled
    the `alpha >> 1/n_bar` "far outside the shot-noise regime" claim, which does not survive
    once this is fixed -- see HEFT_RESULTS.md's newest section for the corrected table.**
    """
    norm = boxsize ** 3 / res ** 6
    nbins = res // 4
    edges = onp.linspace(0, kmag.max(), nbins + 1)
    idx = onp.digitize(kmag.ravel(), edges) - 1
    d_t_flat = d_t_k.ravel()
    d_o1_flat = d_i_k["O_1"].ravel()
    # `beta1_pinned=True`: O_1 is EXCLUDED from the free design matrix and added back with a
    # fixed coefficient of exactly 1 (the number-conservation constraint, correction 1).
    # `beta1_pinned=False` (the D_i(k) diagnostic): O_1 must be INCLUDED as a free parameter like
    # every other operator -- a real bug in the first version of this function silently DROPPED
    # O_1 from the fit entirely when unpinned (`model = 0.0 + X@beta` with `other` excluding
    # O_1), rather than freeing it; fixed by choosing the free-parameter set based on the flag.
    names = [n for n in d_i_k if n != "O_1"] if beta1_pinned else list(d_i_k.keys())
    d_names_flat = {n: d_i_k[n].ravel() for n in names}
    rows = []
    for b in range(nbins):
        sel = idx == b
        n = int(sel.sum())
        if n < 2 * len(names):
            continue
        k_mid = 0.5 * (edges[b] + edges[b + 1])
        y = d_t_flat[sel] - d_o1_flat[sel] if beta1_pinned else d_t_flat[sel]
        X = onp.stack([d_names_flat[nm][sel] for nm in names], axis=1)
        y_stacked = onp.concatenate([y.real, y.imag])
        X_stacked = onp.concatenate([X.real, X.imag], axis=0)
        beta, *_ = onp.linalg.lstsq(X_stacked, y_stacked, rcond=None)
        model = (d_o1_flat[sel] if beta1_pinned else 0.0) + X @ beta
        resid = d_t_flat[sel] - model
        P_err = float(onp.mean(onp.abs(resid) ** 2)) * norm
        P_t = float(onp.mean(onp.abs(d_t_flat[sel]) ** 2)) * norm
        P_m = float(onp.mean(onp.abs(model) ** 2)) * norm
        cross = float(onp.mean((model * onp.conj(d_t_flat[sel])).real)) * norm
        r = cross / onp.sqrt(P_t * P_m) if P_t > 0 and P_m > 0 else onp.nan
        P_ratio = P_m / P_t if P_t > 0 else onp.nan
        row = dict(k=k_mid, n_modes=n, P_err=P_err, P_target=P_t, P_model=P_m, r=r,
                  P_ratio=P_ratio)
        for i_, nm in enumerate(names):
            # per-operator beta_i(k) itself is normalization-invariant (the lstsq solves a REAL
            # system via the real/imag-stacked construction above, so beta is already real) --
            # not touched by the `norm` fix, correctly, still valid as computed in Session 2.
            row[f"beta_{nm}"] = float(beta[i_])
        rows.append(row)
    return rows


def metrics_for_kfit(d_i_k, d_t_k, kmag, boxsize, res, k_fit, n_bar):
    b_pinned = fit_bi_pinned(d_i_k, d_t_k, kmag, k_fit)
    beta_rows = fit_beta_per_bin(d_i_k, d_t_k, kmag, res, boxsize)

    band = [r for r in beta_rows if r["k"] <= k_fit]
    ks = onp.array([r["k"] for r in band])
    Perrs = onp.array([r["P_err"] for r in band])
    Xw = onp.stack([onp.ones_like(ks), ks ** 2], axis=1)
    coeffs, *_ = onp.linalg.lstsq(Xw, Perrs, rcond=None)
    a0, a2 = coeffs
    non_whiteness = a2 * k_fit ** 2 / a0 if a0 != 0 else onp.nan
    alpha = a0 * n_bar
    shot_noise_1_over_nbar = 1.0 / n_bar

    devs = onp.array([abs(r["P_ratio"] - 1) for r in band if not onp.isnan(r["P_ratio"])])
    ks_band = onp.array([r["k"] for r in band if not onp.isnan(r["P_ratio"])])
    i_worst = int(onp.argmax(devs)) if len(devs) else None
    max_1mr = onp.nanmax([1 - r["r"] for r in band]) if band else onp.nan

    # Shot-noise-only 1-r floor at the LOWEST fit-band k bin (sec 5, corrected per critique item
    # 5): r_shot = 1/sqrt(1 + (1/n_bar)/P_target(k)) -- the correlation a PERFECT deterministic
    # model would still show against a target with this number density's own Poisson noise added.
    lowest = band[0] if band else None
    if lowest is not None and lowest["P_target"] > 0:
        r_shot = 1.0 / onp.sqrt(1.0 + shot_noise_1_over_nbar / lowest["P_target"])
        shot_floor_1mr_at_lowest_k = float(1.0 - r_shot)
        measured_1mr_at_lowest_k = float(1.0 - lowest["r"])
    else:
        shot_floor_1mr_at_lowest_k = None
        measured_1mr_at_lowest_k = None

    return dict(b_pinned=b_pinned, a0=float(a0), a2=float(a2),
               non_whiteness=float(non_whiteness), alpha=float(alpha), n_bar=float(n_bar),
               shot_noise_1_over_nbar=float(shot_noise_1_over_nbar),
               alpha_over_shot_noise=float(alpha / shot_noise_1_over_nbar),
               max_P_ratio_dev=float(devs[i_worst]) if i_worst is not None else None,
               k_at_max_P_ratio_dev=float(ks_band[i_worst]) if i_worst is not None else None,
               max_1_minus_r=float(max_1mr),
               shot_floor_1mr_at_lowest_k=shot_floor_1mr_at_lowest_k,
               measured_1mr_at_lowest_k=measured_1mr_at_lowest_k,
               beta_rows=beta_rows)


def advect_for_lambda(q_grid, psi_floor_collapsed, psi_model_collapsed, lam, batch_size):
    """Operator advection depends only on Lambda (via the operator fields) and the two
    (already halo-collapsed, see main()) Psi sources -- NOT on which target (halo_number/
    halo_mass) is being fit against. Cached per lam_frac by the caller so this expensive step
    runs once per Lambda, not once per (target, Lambda) pair."""
    delta_L = build_delta_L()
    op_fields = ops.build_operators(delta_L, hc.BOXSIZE, lam)

    t0 = time.time()
    op_floor = ops.advect_operators(op_fields, psi_floor_collapsed, q_grid, hc.BOXSIZE,
                                    hc.RES_PARTICLE, worder=hc.WORDER, batch_size=batch_size)
    op_model = ops.advect_operators(op_fields, psi_model_collapsed, q_grid, hc.BOXSIZE,
                                    hc.RES_PARTICLE, worder=hc.WORDER, batch_size=batch_size)
    print(f"... advected floor+model operator sets (Lambda/k_Nyq={lam/hc.K_NYQ_PART:.2f}) in "
         f"{time.time()-t0:.1f}s", flush=True)

    n_part = hc.RES_PARTICLE ** 3
    rho_bar_val = n_part / hc.RES_PARTICLE ** 3

    def to_contrast_and_meansub(mesh):
        field = mesh / rho_bar_val
        return field - field.mean()

    d_floor_k = {n: onp.fft.rfftn(to_contrast_and_meansub(op_floor[n])) for n in ops.OPERATOR_NAMES}
    d_model_k = {n: onp.fft.rfftn(to_contrast_and_meansub(op_model[n])) for n in ops.OPERATOR_NAMES}
    return d_floor_k, d_model_k


def run_target(target_name, lam, k_fit_list, d_floor_k, d_model_k, d_t_floor_k, d_t_model_k, n_bar):
    print(f"\n--- target={target_name}, Lambda/k_Nyq={lam/hc.K_NYQ_PART:.2f} ---", flush=True)
    kx, ky, kz, k2 = ops._fourier_grid(hc.RES_PARTICLE, hc.BOXSIZE)
    kmag = onp.sqrt(k2)

    out = {"lambda_frac": lam / hc.K_NYQ_PART, "n_bar": n_bar, "by_kfit": {}}
    for k_fit in k_fit_list:
        m_floor = metrics_for_kfit(d_floor_k, d_t_floor_k, kmag, hc.BOXSIZE, hc.RES_PARTICLE,
                                   k_fit, n_bar)
        m_model = metrics_for_kfit(d_model_k, d_t_model_k, kmag, hc.BOXSIZE, hc.RES_PARTICLE,
                                   k_fit, n_bar)
        alpha_ratio = m_model["alpha"] / m_floor["alpha"] if m_floor["alpha"] != 0 else onp.nan
        print(f"k_fit={k_fit:.2f}  1/n_bar={m_floor['shot_noise_1_over_nbar']:.4f}  "
             f"FLOOR: non_white={m_floor['non_whiteness']:.4f} alpha={m_floor['alpha']:.4f} "
             f"(alpha/shot={m_floor['alpha_over_shot_noise']:.1f}x)  "
             f"MODEL: non_white={m_model['non_whiteness']:.4f} alpha={m_model['alpha']:.4f} "
             f"(alpha/shot={m_model['alpha_over_shot_noise']:.1f}x)  "
             f"alpha_model/alpha_floor={alpha_ratio:.4f}  "
             f"b_pinned_model={ {k: round(v,4) for k,v in m_model['b_pinned'].items()} }",
             flush=True)
        out["by_kfit"][k_fit] = dict(floor=m_floor, model=m_model, alpha_ratio=float(alpha_ratio))
    return out


def main():
    res = hc.RES_PARTICLE
    q_grid = hc.load_q_grid().astype(onp.float64)
    pos_final = onp.load(hc.CACHE_DIR / f"pos_final_respm{hc.RES_PM}.npy").astype(onp.float64)
    psi_model = hc.wrap_pm(pos_final.reshape(res, res, res, 3) - q_grid)
    psi_floor = onp.load(hc.QUIJOTE_DIR / "disp_z0.0.npy").astype(onp.float64)

    group_id = build_fof_catalog()
    print(f"CHEFT collapse: N_MIN={N_MIN}, {int((onp.bincount(group_id) >= N_MIN).sum())} halos",
         flush=True)
    t0 = time.time()
    psi_floor_collapsed = ops.collapse_psi_to_halo_com(psi_floor, q_grid, group_id, hc.BOXSIZE,
                                                       n_min=N_MIN)
    psi_model_collapsed = ops.collapse_psi_to_halo_com(psi_model, q_grid, group_id, hc.BOXSIZE,
                                                       n_min=N_MIN)
    print(f"... collapsed both Psi sources to halo COM in {time.time()-t0:.1f}s", flush=True)

    batch_size = res ** 3 // 4
    k_fit_list = [0.3, 0.6, 1.0]
    lam_fracs = [0.5, 0.75, 1.0]

    # Operator advection depends only on Lambda + the two (collapsed) Psi sources, not on the
    # target -- run it once per Lambda and reuse across both targets.
    advected_by_lambda = {}
    for lam_frac in lam_fracs:
        lam = lam_frac * hc.K_NYQ_PART
        advected_by_lambda[lam_frac] = advect_for_lambda(q_grid, psi_floor_collapsed,
                                                         psi_model_collapsed, lam, batch_size)

    for target_name in ("halo_number", "halo_mass"):
        RESULTS.setdefault(target_name, {})
        mass_weighted = (target_name == "halo_mass")
        # Target uses the UNCOLLAPSED psi (build_halo_target computes its own per-halo COM
        # internally, from each particle's own true individual position -- identical result to
        # feeding it the collapsed psi, since averaging a constant is a no-op, but kept as the
        # original per-particle psi here for clarity that the target's own COM construction is
        # independent of and unaffected by the operator-side collapse fix).
        delta_t_floor, n_bar = build_halo_target(group_id, q_grid, psi_floor, n_min=N_MIN,
                                                 mass_weighted=mass_weighted)
        delta_t_model, n_bar = build_halo_target(group_id, q_grid, psi_model, n_min=N_MIN,
                                                 mass_weighted=mass_weighted)
        d_t_floor_k = onp.fft.rfftn(delta_t_floor - delta_t_floor.mean())
        d_t_model_k = onp.fft.rfftn(delta_t_model - delta_t_model.mean())

        for lam_frac in lam_fracs:
            lam = lam_frac * hc.K_NYQ_PART
            d_floor_k, d_model_k = advected_by_lambda[lam_frac]
            out = run_target(target_name, lam, k_fit_list, d_floor_k, d_model_k,
                             d_t_floor_k, d_t_model_k, n_bar)
            RESULTS[target_name][lam_frac] = out

    with open(hc.RESULTS_DIR / "h3_fit_v2.json", "w") as f:
        json.dump(RESULTS, f, indent=2, default=str)
    print(f"\nSaved {hc.RESULTS_DIR / 'h3_fit_v2.json'}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
