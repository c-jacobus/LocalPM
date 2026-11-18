"""Chunk-local long range with LPT boundary conditions (2026-10-15; GRAVITY_SPLIT_RESULTS "Benchmark completed").

The split gravity's long range is the L0 Poisson solve of the Gaussian-smoothed 2LPT density (`long_range.py`), done
once per forward on the GLOBAL periodic coarse grid -- the one global elliptic solve left in the forward model. Here each
chunk solves the same problem only on its own coarse window, with Dirichlet values on the window boundary from the LPT
potential

    phi_LPT = D phi_1 + (E - D^2) phi_2,      psi_1 = -grad phi_1,  psi_2 = -grad phi_2,

(the potential whose gradient is the 2LPT acceleration; c2 = E - D^2 from the 2LPT growth equation, its sign checked
against the global solve), Gaussian-smoothed like the source and moved to Eulerian positions to first order,
phi_E(x) ~ phi_L(x) - Psi(x) . grad phi_L(x), Psi = D psi_1 + E psi_2. Boundary errors of a harmonic problem decay into the
window, so the core matches the global solve (measured: z = 0 power identical to every printed digit down to a 31 Mpc/h
margin, `lpt_bc_dynamics_test.py`). The boundary needs only COARSE Lagrangian fields: the FFT-free IC's coarse phi_1 and
phi_2 coefficient grids (`fftfree_ic_chunked` cache "cp" and "c2"; psi_1 coarse = +grad P(cp), psi_2 coarse = -grad P(c2),
so phi_1 = -P(cp), phi_2 = +P(c2)), mapped to point values on the L0 nodes by the measured separable stencil of the coif3
dual prolongation (`coef_to_point_taps`).

The interior operator is the PRODUCTION one (the 4th-order L0 Laplacian by defect correction over 2nd-order V-cycles,
`mg.defect_correct`), in `hyppm.mg`'s Dirichlet mode: n = q 2^j - 1 interior nodes and a 2-thick boundary shell (J = 2
for the 4th-order stencil) holding the LPT values, moved into the right-hand side by `mg.dirichlet_rhs`. The fixed-count
map f -> u is symmetric, so its VJP is the same solve (custom_vjp, as `solve_periodic`); the boundary construction is
differentiated by JAX, so the gradient reaches the IC's coarse fields (and through them the noise).
"""
from functools import partial

import numpy as onp
import jax
import jax.numpy as jnp

from hyppm import mg

J = 2                                              # boundary-shell thickness of the 4th-order stencil


def window_size(n_min):
    """smallest n >= n_min of the form q 2^j - 1 (q in 1, 3, 5, 7; j >= 2): the sizes the Dirichlet V-cycle coarsens."""
    best = None
    for q in (1, 3, 5, 7):
        j = 2
        while q * 2 ** j - 1 < n_min:
            j += 1
        n = q * 2 ** j - 1
        best = n if best is None or n < best else best
    return best


def coef_to_point_taps(FC=4, wavelet="coif3", order=2, R=4):
    """1D taps mapping coarse dual-wavelet coefficients to point values at the coarse nodes (fine node FC j): the coif3
    dual prolongation is separable (checked to 4e-7), so the 3D map is the outer product of these (2R + 1) taps."""
    from hyppm.ic import restriction as rs
    n = 32
    c = onp.zeros((n, n, n), onp.float32)
    c[n // 2, n // 2, n // 2] = 1.0
    f = onp.asarray(rs.prolong_dual(jnp.asarray(c), wavelet, order, (FC * n,) * 3), onp.float64)
    m = FC * n // 2
    s0 = f[m, m, m] ** (1.0 / 3.0)
    prof = f[:, m, m] / s0 ** 2
    return [float(v) for v in prof[::FC][n // 2 - R:n // 2 + R + 1]]


def gauss_taps(sigma_cells, R=None):
    """normalised sampled Gaussian, the coarse-grid version of the source's fine-grid smoothing."""
    R = int(onp.ceil(4 * sigma_cells)) if R is None else R
    x = onp.arange(-R, R + 1)
    w = onp.exp(-0.5 * (x / sigma_cells) ** 2)
    return [float(v) for v in w / w.sum()]


def _conv_valid(x, taps, axis):
    R = (len(taps) - 1) // 2
    n = x.shape[axis] - 2 * R
    sl = lambda t: jax.lax.slice_in_dim(x, t, t + n, axis=axis)
    return sum(w * sl(t) for t, w in enumerate(taps))


def sep_conv_valid(x, taps):
    """separable 'valid' convolution over the last three axes (shrinks each by len(taps) - 1)."""
    for a in (-3, -2, -1):
        x = _conv_valid(x, taps, x.ndim + a)
    return x


def grad4_valid(x, h):
    """4th-order central gradient over the last three axes, 'valid' (shrinks each by 4); returns (3, ...)."""
    out = []
    for a in (-3, -2, -1):
        ax = x.ndim + a
        n = x.shape[ax] - 4
        sl = lambda t: jax.lax.slice_in_dim(x, t, t + n, axis=ax)
        d = (sl(0) - 8 * sl(1) + 8 * sl(3) - sl(4)) / (12 * h)
        out.append(d)
    # crop the other two axes to the common shape
    cut = lambda v, a_: jax.lax.slice_in_dim(v, 2, v.shape[v.ndim + a_] - 2, axis=v.ndim + a_)
    out[0] = cut(cut(out[0], -2), -1)
    out[1] = cut(cut(out[1], -3), -1)
    out[2] = cut(cut(out[2], -3), -2)
    return jnp.stack(out)


def halo(pt_taps, g_taps):
    """coarse cells the boundary construction consumes on each side: point map + smoothing + 4th-order gradient."""
    return (len(pt_taps) - 1) // 2 + (len(g_taps) - 1) // 2 + 2


def bc_potential(cp, c2, D, E, h, pt_taps, g_taps):
    """Eulerian LPT potential (smoothed) on a window: cp, c2 the IC coarse coefficient windows with halo(...) cells of
    margin on each side; returns the potential on the window shrunk by that halo."""
    phi1 = -sep_conv_valid(cp, pt_taps)
    phi2 = sep_conv_valid(c2, pt_taps)
    phi1 = sep_conv_valid(phi1, g_taps)
    phi2 = sep_conv_valid(phi2, g_taps)
    phiL = D * phi1 + (E - D * D) * phi2
    Psi = -D * grad4_valid(phi1, h) - E * grad4_valid(phi2, h)
    core = lambda v: v[2:-2, 2:-2, 2:-2]
    return core(phiL) - jnp.sum(Psi * grad4_valid(phiL, h), axis=0)


def _dirichlet_solve(f, h, n_v, n_dc):
    return mg.defect_correct(f, 0.0, h, mg.TAPS_2ND, mg.TAPS_4TH, n_v, n_dc, "dirichlet", smoother="rbgs")


# cycle counts: the PERIODIC production solve is converged at 2 V + 2 DC (to 1e-4 in power at every band); the
# Dirichlet window is not -- the boundary data enter as a boundary-layer source and a cold start reduces it slowly
# (manufactured-potential max error 8.7e-3 at 2 + 2, 5.8e-4 at 4 + 4, 3.2e-6 at 8 + 8; gate_lpt_bc_unit.py). On the
# production mosaic (smooth LPT boundary data, 2 x 2 x 2 C = 256) 4 + 4 reproduces 8 + 8's outputs to every printed
# digit at +6.5% / +4% forward / gradient instead of +18% / +11% (results/gate_lc_speed_equivalence_lptbc256nv4.json).
# Any fixed count is a symmetric linear map, so the gradient stays exact whatever the count.
# 2026-10-22: 2 + 2 is the default. Against the SEAMLESS truth (open tile, B = 24, 12-cell margin, 2 x 2 x 2 of C = 256) 2 + 2
# gives 7.7e-5 / 1.0e-5 (galaxy P / 1 - r) where 4 + 4 gives 8.7e-5 / 1.0e-5 (gradient 4.4e-4 vs 3.5e-4, within the scatter), for
# 0.7 s less per pass per Gpc^3 (14.2 vs 14.9 s forward, 26.3 vs 27.0 gradient); the 2026-10-15 nv2 / nv4 / nv8 gates against the
# global solve said the same (GRAVITY_SPLIT_RESULTS "Searching the local mode"). LH_LR_NV / LH_LR_NDC override.
NV, NDC = 2, 2


@partial(jax.custom_vjp, nondiff_argnums=(1, 2, 3))
def dirichlet_solve(f, h, n_v=NV, n_dc=NDC):
    """(0 - L4) u = f, homogeneous Dirichlet (u = 0 in the J-shell), fixed-count symmetric map: its VJP is itself."""
    return _dirichlet_solve(f, h, n_v, n_dc)


dirichlet_solve.defvjp(lambda f, h, n_v, n_dc: (_dirichlet_solve(f, h, n_v, n_dc), None),
                       lambda h, n_v, n_dc, _r, g: (_dirichlet_solve(g, h, n_v, n_dc),))


def local_potential(r, bc, h, n_v=NV, n_dc=NDC):
    """grad^2 phi = r on the n^3 interior of a window, phi = bc on its J-thick shell (bc: (n + 2J)^3; its interior is
    ignored). Returns phi on the whole (n + 2J)^3 window. Matches long_range.solve_periodic's sign convention."""
    f = mg.dirichlet_rhs(-r, bc, h, mg.TAPS_4TH)
    u = dirichlet_solve(f, h, n_v, n_dc)
    return bc.at[J:-J, J:-J, J:-J].set(u)


def make_local(h, n, nwin, off, pt_taps, g_taps, n_v=NV, n_dc=NDC):
    """The per-chunk map (r (NP, n, n, n) interior source, cp / c2 coefficient windows (n + 2J + 2 halo)^3,
    DE (NP, 2)) -> the chunk's coarse potential window (NP, nwin, nwin, nwin), `off` cells into the (n + 2J)^3 window."""
    def one(r_k, cp, c2, de):
        bc = bc_potential(cp, c2, de[0], de[1], h, pt_taps, g_taps)
        phi = local_potential(r_k, bc, h, n_v, n_dc)
        return phi[off:off + nwin, off:off + nwin, off:off + nwin]

    def fn(r, cp, c2, DE):
        return jax.lax.map(lambda a: one(a[0], cp, c2, a[1]), (r, DE))
    return fn
