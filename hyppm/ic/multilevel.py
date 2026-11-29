"""The coarse operator actually used (FFT_FREE_IC_LPT.md sec 2.6 fallback, decided by gate G5).

G5 measured that the plan's route -- a rational function of the coarse Laplacian with complex
pole pairs for BAO -- fails: BAO needs >= 4 pairs for 1e-3 and every pair lands at Re(beta) < 0
(indefinite Helmholtz), on which multigrid diverges. The plan's fallback is a tabulated radial kernel.
This module combines the two parts of the plan that DO work:

    C(k) = sum_j a_j / (b_j + lambda(k))   +   K_B(k)
           long-range, real b_j > 0             compact tabulated radial kernel,
           (screening length > r_max/2)         support |x| <= r_max, carries BAO and every
           -> fixed-cycle multigrid solves      short-range feature; applied as a real-space 3D
              (definite, contraction ~0.25)     convolution on the coarse grid

fitted JOINTLY by one linear least-squares problem against the EXACT DISCRETE symbols of what is
applied on the coarse lattice (the sampled kernel's lattice sum and the discrete Laplacian's
symbol), evaluated over a Fibonacci sphere of directions, weighted by 1/T. Compactness of K_B is by
construction (its basis is cubic B-splines in r that vanish with their derivative at r_max), not
by windowing a non-compact kernel.

lambda(k) is the symbol of an ISOTROPIC wide Laplacian: the sum over axes of a band-optimised 1D
second-difference stencil (minimax-fitted to -theta^2 on |theta| <= theta_band), the same device
G2 used for the Gaussians. The 7-point Laplacian would put an up-to-5% anisotropy into C at
k h_lo ~ 0.8, where C/T ~ 1.

Linear in eps throughout (fixed cycle counts, cold start -- hazards H6, H7), so the adjoint is
`jax.linear_transpose`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as onp
import jax
import jax.numpy as jnp
from scipy.interpolate import BSpline
from scipy.optimize import linprog

from . import gauss_fit as gf
from .. import mg as _mg
from ..settings import ENV


# ----------------------------------------------------------------------------- wide Laplacian
def lap1d_bandopt(theta_band=0.8 * onp.pi, J=6, n=600):
    """Symmetric taps a_{-J..J} (unit spacing) whose symbol sum_j a_j cos(j theta) equals -theta^2
    to minimax relative accuracy on 0 < theta <= theta_band. Returns (taps, max rel err)."""
    th = onp.linspace(1e-3, theta_band, n)
    jj = onp.arange(1, J + 1)
    A = onp.c_[onp.ones(n), 2 * onp.cos(onp.outer(th, jj))]
    ref = -th ** 2
    Aw = A / onp.abs(ref)[:, None]
    yw = ref / onp.abs(ref)
    M = A.shape[1]
    # zero DC: a0 + 2 sum a_j = 0
    A_eq = onp.r_[1.0, 2 * onp.ones(J), 0.0][None]
    A_ub = onp.block([[Aw, -onp.ones((n, 1))], [-Aw, -onp.ones((n, 1))]])
    b_ub = onp.r_[yw, -yw]
    r = linprog(onp.r_[onp.zeros(M), 1.0], A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[0.0],
                bounds=[(None, None)] * M + [(0, None)], method="highs")
    a = r.x[:M]
    return onp.r_[a[:0:-1], a[0], a[1:]], float(r.x[-1])


def lap_symbol(kvec, h, taps):
    """lambda(k) = -(symbol of the wide Laplacian) >= 0, for wavevectors (..., 3)."""
    J = (len(taps) - 1) // 2
    j = onp.arange(-J, J + 1)
    out = 0.0
    for i in range(3):
        out = out + onp.cos(onp.multiply.outer(kvec[..., i] * h, j)) @ taps
    return -out / h ** 2


# ----------------------------------------------------------------------------- radial kernel basis
def _bspline_basis(rmax, dr):
    """Cubic B-splines on [0, rmax], clamped; the last two dropped so K and K' vanish at rmax."""
    nb = max(4, int(round(rmax / dr)))
    t = onp.r_[[0.0] * 3, onp.linspace(0, rmax, nb - 2), [rmax] * 3]
    fns = []
    for i in range(nb - 2):
        c = onp.zeros(nb)
        c[i] = 1.0
        fns.append(BSpline(t, c, 3, extrapolate=False))
    return fns


def lattice_ball(rmax, h):
    R = int(onp.floor(rmax / h))
    ax = onp.arange(-R, R + 1)
    X, Y, Z = onp.meshgrid(ax, ax, ax, indexing="ij")
    rr = h * onp.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    m = rr <= rmax
    return onp.stack([X[m], Y[m], Z[m]], -1) * h, rr[m], R


@dataclass
class CoarseSpec:
    kind: str
    h_lo: float
    F: int
    poles: onp.ndarray          # b_j
    residues: onp.ndarray       # a_j
    kernel: onp.ndarray         # (2R+1)^3 tabulated K_B on the coarse lattice
    lap_taps: onp.ndarray
    fit_err: float
    fit_err_all_dirs: float
    rmax: float
    # Value of C at exactly k = 0, applied to mean(eps_lo). The solves project the mean out (the
    # smallest poles are ill-conditioned there), so without this C(0) = 0 and the synthesis keeps
    # the fine operator's own DC gain R(0) (30.5 for the G1_profile delta fit): a spurious
    # R(0) * mean(eps) in the box mean, which the FFT path zeroes (FFT_FREE_IC_RESULTS.md, IR0).
    # For delta, dc = -R(0) F^{-3/2} makes the total k = 0 response exactly T(0) = 0.
    dc: float = 0.0


def fit_coarse(kind, fit_d, fit_p, pk, F=4, rmax=200.0, dr=6.0, poles_per_decade=4,
               s_min=None, k_max=0.42, n_k=260, n_dir=40, theta_band=0.8 * onp.pi, lap_J=6,
               screen_min=None, n_corner=4000, corner_weight=1.0, target_fn=None, fit=None,
               nonneg_poles=False, ridge=1e-10, norm_fn=None, k_min=None, return_profile=False, rmax_cells=51.2):
    """Joint lattice-discrete fit of C = F^{-3/2} (T - R) (see module docstring). Poles are
    log-spaced in b from s_min to 1/screen_min^2 (default screen_min = r_max/2: the kernel carries
    every scale shorter than that; smaller screen_min moves short-range structure into the
    isotropic pole part and leaves the kernel only the BAO wiggles). target_fn(|k|) and `fit`
    override the target and the fine operator it complements (e.g. 1/k^2 and the 2LPT Poisson
    fine fit); `kind` then only labels the result. norm_fn(|k|): what the relative error (and the
    least-squares weight) is measured against; default the target itself. A band target that
    vanishes somewhere (irlevel: T (1 - S) -> 0 at k -> 0) must pass the FULL target here, or the
    weight 1/target diverges where the band is empty and the fit is spent there (IR3 first run:
    3.4e-2 fit error instead of ~1e-4)."""
    h = fit_d.h
    h_lo = F * h
    # the kernel radius is capped at 51.2 coarse cells (2026-11-21): rmax = 200 Mpc/h is 25.6 / 51.2 cells at the 512 / 1024 tiers (unchanged);
    # finer (dx = 0.195 Mpc/h: 256 cells, a 7e7-point ball) the fit's design matrix OOM-killed the host. Beyond it the poles carry the tail.
    rmax = min(float(rmax), float(rmax_cells) * h_lo)
    taps, lap_err = lap1d_bandopt(theta_band, lap_J)
    if s_min is None:
        s_min = (2 * onp.pi / 6000.0) ** 2 / 100
    s_hi = (1.0 / (screen_min if screen_min else rmax / 2)) ** 2
    nb = max(1, int(round(onp.log10(s_hi / s_min) * poles_per_decade)))
    poles = onp.geomspace(s_min, s_hi, nb)
    # sample points: spherical shells up to k_max (<= coarse Nyquist), plus `n_corner` points
    # filling the rest of the coarse Brillouin zone (|k_i| <= k_Nyq,c, |k| > k_max), so the
    # applied symbol is constrained everywhere the coarse lattice can carry power (a fit stopped at
    # k_max leaves the zone corners free, and they leak through prolongation -- G6 first attempt).
    kNc = onp.pi / h_lo
    # k_min (2026-11-21): the lowest fitted |k|; default 2 pi / 6000 Mpc/h. A box of side L has no modes below 2 pi / L, so a small box's
    # fit need not (and, with a kernel radius capped in cells, cannot) be accurate there.
    kmag = onp.geomspace(2 * onp.pi / 6000.0 if k_min is None else float(k_min), min(k_max, kNc), n_k)
    dirs = onp.abs(gf.fibonacci_dirs(n_dir))
    kv = (kmag[:, None, None] * dirs[None]).reshape(-1, 3)
    wrow = onp.ones(len(kv))
    if n_corner:
        rng = onp.random.default_rng(0)
        pts_c = rng.uniform(0, kNc, (4 * n_corner, 3))
        pts_c = pts_c[onp.linalg.norm(pts_c, axis=1) > kmag[-1]][:n_corner]
        kv = onp.r_[kv, pts_c]
        wrow = onp.r_[wrow, corner_weight * onp.ones(len(pts_c))]
    kmg = onp.linalg.norm(kv, axis=1)
    td, tp = gf.targets(kmg, h, pk)
    if fit is None:
        fit = fit_d if kind == "delta" else fit_p
    T = td if kind == "delta" else tp
    if target_fn is not None:
        T = target_fn(kmg)
    R = gf.eval_R(kv, fit)                                           # fine operator's own symbol
    target = (T - R) * F ** -1.5
    Tn = T if norm_fn is None else norm_fn(kmg)
    lam = lap_symbol(kv, h_lo, taps)
    cols = [1.0 / (b + lam) for b in poles]
    pts, rr, Rc = lattice_ball(rmax, h_lo)
    fns = _bspline_basis(rmax, dr)
    # cos(k . x) @ basis in k-BLOCKS (2026-11-21): the dense (npts_k, npts_x) phase matrix was 60 GiB at 51 coarse cells (the 1024 tier
    # and finer); a block of 512 k-rows is ~2 GiB. Row by row the same products.
    Bm = onp.stack([onp.nan_to_num(f(rr)) for f in fns], -1)            # (npts_x, n_basis)
    KB = onp.concatenate([onp.cos(kv[i:i + 512] @ pts.T) @ Bm for i in range(0, len(kv), 512)], 0)
    cols.extend(KB[:, j] for j in range(KB.shape[1]))
    A = onp.stack(cols, -1)
    W = wrow / (Tn * F ** -1.5)
    Aw = A * W[:, None]
    yw = target * W
    if nonneg_poles:
        # Pole residues >= 0 (kernel coefficients free). An unconstrained solve on dense
        # geometric poles returns alternating residues up to ~1e3 whose cancellation float32 cannot
        # hold (G9: 21% float32 error); the target's pole part is Stieltjes-like, so this costs
        # little accuracy.
        from scipy.optimize import lsq_linear
        lb = onp.r_[onp.zeros(nb), -onp.inf * onp.ones(Aw.shape[1] - nb)]
        sc_ = onp.linalg.norm(Aw, axis=0)
        sc_[sc_ == 0] = 1.0
        c = lsq_linear(Aw / sc_, yw, bounds=(lb, onp.inf), lsmr_tol="auto", max_iter=5000).x / sc_
    elif ridge > 0:
        # Tikhonov penalty on the POLE residues only (in units of each column's own norm): trades
        # a little fit error for a representation without large cancelling residues.
        sc_ = onp.linalg.norm(Aw, axis=0)
        sc_[sc_ == 0] = 1.0
        As = Aw / sc_
        pen = onp.zeros((nb, As.shape[1]))
        pen[:, :nb] = onp.sqrt(ridge) * onp.eye(nb)
        c, *_ = onp.linalg.lstsq(onp.r_[As, pen], onp.r_[yw, onp.zeros(nb)], rcond=None)
        c = c / sc_
    else:
        c, *_ = onp.linalg.lstsq(Aw, yw, rcond=None)
    rel = (A @ c - target) / (Tn * F ** -1.5)
    nsh = n_k * n_dir
    res_sh = rel[:nsh].reshape(n_k, n_dir)
    corner_err = float(onp.abs(rel[nsh:]).max()) if len(rel) > nsh else 0.0
    a = c[:nb]
    beta = c[nb:]
    kern = onp.zeros((2 * Rc + 1,) * 3)
    idx = onp.round(pts / h_lo).astype(int) + Rc
    kern[idx[:, 0], idx[:, 1], idx[:, 2]] = sum(bj * onp.nan_to_num(f(rr)) for bj, f in zip(beta, fns))
    dc = 0.0
    if kind == "delta":                                # potentials: the DC is inert (differentiated)
        T0 = 0.0 if target_fn is None else float(onp.asarray(target_fn(onp.array([1e-12])))[0])
        dc = float((T0 - gf.eval_R(onp.full((1, 3), 1e-12), fit)[0]) * F ** -1.5)
    spec = CoarseSpec(kind, h_lo, F, poles, a, kern, taps,
                      float(onp.abs(res_sh.mean(1)).max()),
                      float(max(onp.abs(res_sh).max(), corner_err)), rmax, dc)
    if return_profile:                                 # (|k| shells, direction-averaged relative error): diagnostics
        return spec, (kmag, res_sh.mean(1))
    return spec


def coarse_symbol(spec: CoarseSpec, kv):
    """The applied coarse operator's exact discrete symbol at wavevectors (..., 3)."""
    lam = lap_symbol(kv, spec.h_lo, spec.lap_taps)
    out = sum(a / (b + lam) for a, b in zip(spec.residues, spec.poles))
    Rc = (spec.kernel.shape[0] - 1) // 2
    ax = onp.arange(-Rc, Rc + 1) * spec.h_lo
    nz = onp.nonzero(spec.kernel)
    pts = onp.stack([ax[nz[0]], ax[nz[1]], ax[nz[2]]], -1)
    out = out + onp.cos(kv.reshape(-1, 3) @ pts.T).reshape(kv.shape[:-1] + (-1,)) @ spec.kernel[nz]
    return out


# ----------------------------------------------------------------------------- application
def _lapw(u, h, taps):
    J = (len(taps) - 1) // 2
    out = 0.0
    for a in range(3):
        for j in range(-J, J + 1):
            if taps[j + J] != 0.0:
                out = out + float(taps[j + J]) * jnp.roll(u, j, a)   # Python float: no f64 promotion
    return out / float(h) ** 2


def _restrict_fw(r):
    for a in range(3):
        r = 0.25 * jnp.roll(r, 1, a) + 0.5 * r + 0.25 * jnp.roll(r, -1, a)
        r = jax.lax.slice_in_dim(r, 0, r.shape[a], 2, axis=a)
    return r


def _prolong_tl(e):
    for a in range(3):
        n = e.shape[a]
        odd = 0.5 * (e + jnp.roll(e, -1, a))
        e = jnp.stack([e, odd], axis=a + 1).reshape(e.shape[:a] + (2 * n,) + e.shape[a + 1:])
    return e


def _vcycle(u, f, b, h, taps, nu=2, omega=0.7, n_coarsest=4):
    """V-cycle for (b - L_w) u = f, periodic: the shared `hyppm.mg.vcycle` (the gravity-split L0
    solver uses the same code with Dirichlet boundaries). Bit-identical to the original local
    implementation (tests/test_w_mg_shared.py)."""
    return _mg.vcycle(u, f, b, h, taps, "periodic", nu, omega, n_coarsest)


def _mg_raw(f, b, h, taps, n_cycles):
    return jax.lax.fori_loop(0, n_cycles, lambda i, u: _vcycle(u, f, b, h, taps),
                             jnp.zeros_like(f))


# HYPPM_MG_SYMT=1 (2026-11-21; DEFAULT since 2026-11-21, user: "Set these both on by default"; 0 = jax's transpose): the VJP of mg_apply is mg_apply itself. The map f -> u is SYMMETRIC: weighted Jacobi with the
# same pre- and post-smoother (diagonal, symmetric), full weighting R = P^T / 2 per axis against trilinear P, the same symmetric
# stencil on every level, and n cycles from zero = sum_j (I - M A)^j M with M, A symmetric. So the exact transpose is one more forward
# application -- instead of jax's transpose of the fori_loop (transposed rolls / strided slices / stacks, ~2x the forward, and most of
# the IC adjoint's trace). The pole b gets a ZERO cotangent: nothing differentiates the IC with respect to its poles.
MG_SYMT = ENV.get("HYPPM_MG_SYMT", "1") == "1"
_SYM = {}


def _mg_sym(h, taps, n_cycles):
    key = (float(h), tuple(float(t) for t in onp.asarray(taps).ravel()), int(n_cycles))
    if key not in _SYM:
        @jax.custom_vjp
        def f_(f, b):
            return _mg_raw(f, b, h, taps, n_cycles)

        def fwd(f, b):
            return _mg_raw(f, b, h, taps, n_cycles), b

        def bwd(b, ct):
            return _mg_raw(ct, b, h, taps, n_cycles), jnp.zeros_like(b)
        f_.defvjp(fwd, bwd)
        _SYM[key] = f_
    return _SYM[key]


def mg_apply(f, b, h, taps, n_cycles):
    """Fixed-count V-cycles from zero (cold start, never a tolerance): linear in f. `b` may be a
    traced scalar; the cycle loop is a fori_loop so the graph does not grow with n_cycles."""
    if MG_SYMT:
        return _mg_sym(h, taps, n_cycles)(f, jnp.asarray(b, f.dtype))
    return _mg_raw(f, b, h, taps, n_cycles)


def conv_kernel_periodic(x, kern):
    """Periodic 3D convolution of x with the tabulated (odd-sized, centred, symmetric) kernel."""
    R = (kern.shape[0] - 1) // 2
    xp = jnp.pad(x, R, mode="wrap")
    kern = onp.asarray(kern)
    y = jax.lax.conv_general_dilated(xp[None, None], jnp.asarray(kern, x.dtype)[None, None],
                                     (1, 1, 1), "VALID", precision=jax.lax.Precision.HIGHEST)
    return y[0, 0]


_TUCKER_CACHE = {}


def apply_coarse(eps_lo, spec: CoarseSpec, n_cycles=8, batched=True, kernel_rank=None):
    """C eps_lo on a periodic coarse grid (mean mode solved separately: C(0) := spec.dc, see
    CoarseSpec). batched=True solves all
    poles at once (vmap over the shift): the coarse grid is small and a single solve is
    launch-bound (G9); batched=False scans over poles (less memory). kernel_rank=R applies K_B in
    its Tucker (R,R,R) form by 1D passes (N2: R = 12 is 30x faster than the dense 3D convolution
    and within 5e-5 of it); None = the dense convolution the gates were validated with."""
    m0 = jnp.mean(eps_lo)
    x = eps_lo - m0
    dc_term = jnp.asarray(getattr(spec, "dc", 0.0), x.dtype) * m0
    if kernel_rank:
        key = (id(spec), kernel_rank)
        if key not in _TUCKER_CACHE:
            _TUCKER_CACHE[key] = tucker_factors(spec.kernel, kernel_rank)
        n0 = x.shape[0]
        if n0 >= 512 and n0 % 64 == 0:     # x-slabs: the loop form holds ~2R full fields (44.6 GiB at 768^3)
            out = conv_kernel_tucker_slabbed(x, _TUCKER_CACHE[key], 64)
        else:
            out = conv_kernel_tucker(x, _TUCKER_CACHE[key])
    else:
        out = conv_kernel_periodic(x, spec.kernel)
    a = jnp.asarray(spec.residues, x.dtype)
    b = jnp.asarray(spec.poles, x.dtype)
    if batched:
        sols = jax.vmap(lambda bj: mg_apply(x, bj, spec.h_lo, spec.lap_taps, n_cycles))(b)
        # HIGHEST: a float32 tensordot on A100 defaults to TF32 (~1e-3 relative)
        return out + jnp.tensordot(a, sols, axes=1, precision=jax.lax.Precision.HIGHEST) + dc_term

    def body(acc, ab_j):
        return acc + ab_j[0] * mg_apply(x, ab_j[1], spec.h_lo, spec.lap_taps, n_cycles), None
    out, _ = jax.lax.scan(body, out, jnp.stack([a, b], -1))
    return out + dc_term


def apply_coarse_shared(eps_lo, specs, n_cycles=8, kernel_rank=None):
    """apply_coarse(eps_lo, spec) for several specs that share their poles, Laplacian and h_lo (cd and cp of the
    FFT-free IC): the per-pole multigrid solves are done ONCE and combined with each spec's residues. Forward: what
    XLA's CSE already did; adjoint: the cotangents are combined before ONE set of transposed solves instead of one per
    spec (2026-10-20: 40 -> 20 transposed solves in the IC's coarse-1 adjoint). Batched only."""
    s0 = specs[0]
    for s_ in specs[1:]:
        assert (onp.array_equal(onp.asarray(s_.poles), onp.asarray(s0.poles)) and s_.h_lo == s0.h_lo
                and onp.array_equal(onp.asarray(s_.lap_taps), onp.asarray(s0.lap_taps))), "specs must share poles"
    m0 = jnp.mean(eps_lo)
    x = eps_lo - m0
    b = jnp.asarray(s0.poles, x.dtype)
    sols = jax.vmap(lambda bj: mg_apply(x, bj, s0.h_lo, s0.lap_taps, n_cycles))(b)
    outs = []
    for spec in specs:
        if kernel_rank:
            key = (id(spec), kernel_rank)
            if key not in _TUCKER_CACHE:
                _TUCKER_CACHE[key] = tucker_factors(spec.kernel, kernel_rank)
            n0 = x.shape[0]
            out = (conv_kernel_tucker_slabbed(x, _TUCKER_CACHE[key], 64) if (n0 >= 512 and n0 % 64 == 0)
                   else conv_kernel_tucker(x, _TUCKER_CACHE[key]))
        else:
            out = conv_kernel_periodic(x, spec.kernel)
        a = jnp.asarray(spec.residues, x.dtype)
        dc_term = jnp.asarray(getattr(spec, "dc", 0.0), x.dtype) * m0
        outs.append(out + jnp.tensordot(a, sols, axes=1, precision=jax.lax.Precision.HIGHEST) + dc_term)
    return tuple(outs)


def make_coarse_split(specs, n_cycles, kernel_rank, devices):
    """apply_coarse for specs sharing their poles (as apply_coarse_shared), with the per-pole multigrid solves SPLIT
    over `devices` (one pmap: each device solves len(poles) / len(devices) poles and combines them with every spec's
    residues; the kernel convolution and the mean term run on devices[0]). The coarse grid is small and the solves
    are linear in their number, so 4 GPUs take ~1/4 of the time. Only the summation order differs from apply_coarse.
    -> (fwd(x) -> tuple per spec, bwd(x, cts) -> d<cts, fwd(x)>/dx), both with x and the results on devices[0]."""
    s0 = specs[0]
    for s_ in specs[1:]:
        assert (onp.array_equal(onp.asarray(s_.poles), onp.asarray(s0.poles)) and s_.h_lo == s0.h_lo
                and onp.array_equal(onp.asarray(s_.lap_taps), onp.asarray(s0.lap_taps))), "specs must share poles"
    nd, P = len(devices), len(s0.poles)
    per = -(-P // nd)
    poles = onp.zeros(nd * per)
    res = onp.zeros((len(specs), nd * per))
    poles[:P] = onp.asarray(s0.poles)
    poles[P:] = poles[0]                                   # padding: a valid pole with residue 0 (adds exactly 0)
    for i, sp in enumerate(specs):
        res[i, :P] = onp.asarray(sp.residues)
    Bp = poles.reshape(nd, per)
    Ap = onp.moveaxis(res.reshape(len(specs), nd, per), 1, 0)          # (nd, nspec, per)
    d0 = devices[0]

    def part(x, b, a):
        xc = x - jnp.mean(x)
        sols = jax.vmap(lambda bj: mg_apply(xc, bj, s0.h_lo, s0.lap_taps, n_cycles))(b.astype(x.dtype))
        return jnp.stack([jnp.tensordot(a[i].astype(x.dtype), sols, axes=1, precision=jax.lax.Precision.HIGHEST)
                          for i in range(len(specs))])

    def local(x):
        m0 = jnp.mean(x)
        xc = x - m0
        outs = []
        for spec in specs:
            if kernel_rank:
                key = (id(spec), kernel_rank)
                if key not in _TUCKER_CACHE:
                    _TUCKER_CACHE[key] = tucker_factors(spec.kernel, kernel_rank)
                n0 = x.shape[0]
                out = (conv_kernel_tucker_slabbed(xc, _TUCKER_CACHE[key], 64) if (n0 >= 512 and n0 % 64 == 0)
                       else conv_kernel_tucker(xc, _TUCKER_CACHE[key]))
            else:
                out = conv_kernel_periodic(xc, spec.kernel)
            outs.append(out + jnp.asarray(getattr(spec, "dc", 0.0), x.dtype) * m0)
        return jnp.stack(outs)

    pm_f = jax.pmap(part, devices=devices, axis_name="cs")
    pm_b = jax.pmap(lambda x, b, a, ct: jax.vjp(lambda y: part(y, b, a), x)[1](ct)[0], devices=devices, axis_name="cs")
    rep_ = lambda a: jax.device_put_replicated(a, devices)          # an input committed to devices[0] cannot be broadcast
    loc_f = jax.jit(local)
    loc_b = jax.jit(lambda x, ct: jax.vjp(local, x)[1](ct)[0])
    sum0 = jax.jit(lambda base, *ps: base + sum(ps))
    Bj, Aj = (jax.device_put(v, jax.sharding.PmapSharding.default(v.shape, 0, devices)) for v in (jnp.asarray(Bp), jnp.asarray(Ap)))

    def gather0(a):                                        # per-shard copies to devices[0] (no host staging)
        sh_ = sorted(a.addressable_shards, key=lambda s_: s_.index[0] if isinstance(s_.index[0], int) else (s_.index[0].start or 0))
        return [jax.device_put(s_.data, d0).reshape(a.shape[1:]) for s_ in sh_]

    def fwd(x):
        x = jax.device_put(x, d0)
        tot = sum0(loc_f(x), *gather0(pm_f(rep_(x), Bj, Aj)))
        return tuple(tot[i] for i in range(len(specs)))

    def bwd(x, cts):
        x = jax.device_put(x, d0)
        ct = jax.device_put(jnp.stack([jax.device_put(c, d0) for c in cts]), d0)
        return sum0(loc_b(x, ct), *gather0(pm_b(rep_(x), Bj, Aj, rep_(ct))))
    return fwd, bwd


def coarse_symbol_grid(spec: CoarseSpec, n):
    """TEST-ONLY: the applied operator's exact symbol on the rfft lattice of a periodic n^3 coarse
    grid (kernel wrapped into the box and FFT'd; pole part from the wide Laplacian's symbol).
    Mean mode set to 0, as `apply_coarse` does."""
    h = spec.h_lo
    k1 = 2 * onp.pi * onp.fft.fftfreq(n, d=h)
    kz = 2 * onp.pi * onp.fft.rfftfreq(n, d=h)
    KV = onp.stack(onp.meshgrid(k1, k1, kz, indexing="ij"), -1)
    lam = lap_symbol(KV, h, spec.lap_taps)
    sym = sum(a / (b + lam) for a, b in zip(spec.residues, spec.poles))
    Rc = (spec.kernel.shape[0] - 1) // 2
    box = onp.zeros((n,) * 3)
    ax = onp.arange(-Rc, Rc + 1) % n
    onp.add.at(box, onp.ix_(ax, ax, ax), spec.kernel)
    sym = sym + onp.fft.rfftn(box).real
    sym[0, 0, 0] = 0.0
    return sym


# ----------------------------------------------------------------------------- low-rank K_B (N2)
def tucker_factors(kernel, R):
    """HOSVD of the tabulated kernel truncated to (R, R, R): (U_x, U_y, U_z, core). N2 measured
    rank 12 gives < 1e-3 of T on the coarse symbol (rank 16: ~1e-4); CP needs 48-64."""
    K = onp.asarray(kernel)
    U = []
    for m in range(3):
        u, _, _ = onp.linalg.svd(onp.moveaxis(K, m, 0).reshape(K.shape[m], -1), full_matrices=False)
        U.append(u[:, :R])
    core = onp.einsum("ijk,ia,jb,kc->abc", K, *U)
    return U[0], U[1], U[2], core


def _conv1d_arr(x, taps, axis):
    """Periodic 1D convolution with an ARRAY of taps (traceable), convention of
    `sepconv.conv1d_valid`: (w * f)(x) = sum_j w_j f(x - j h)."""
    J = (taps.shape[0] - 1) // 2
    pad = [(0, 0)] * x.ndim
    pad[axis] = (J, J)
    xp = jnp.pad(x, pad, mode="wrap")
    n = x.shape[axis]
    out = 0.0
    for jj in range(-J, J + 1):
        out = out + taps[jj + J] * jax.lax.slice_in_dim(xp, J - jj, J - jj + n, axis=axis)
    return out


def conv_kernel_tucker_slabbed(x, factors, slab=64):
    """`conv_kernel_tucker` applied in x-slabs of width `slab` with an R_c-cell periodic halo:
    live memory ~2R (slab + 2 R_c) n^2 instead of 2R n^3 (the loop form asked for 44.6 GiB at 768^3,
    6 Gpc/h at h_lo = 7.8125). Identical result: the x-pass is a valid convolution on the halo."""
    Ux, Uy, Uz, core = (jnp.asarray(a, x.dtype) for a in factors)
    Rc = (Ux.shape[0] - 1) // 2
    n = x.shape[0]
    assert n % slab == 0
    R = core.shape[0]

    xp = jnp.concatenate([x[n - Rc:], x, x[:Rc]], axis=0)       # periodic halo along x

    def one(i0):
        xs = jax.lax.dynamic_slice_in_dim(xp, i0, slab + 2 * Rc, axis=0)

        def body(c, acc):
            tz = _conv1d_arr(xs, Uz[:, c], 2)
            Ty = jax.vmap(lambda t: _conv1d_arr(tz, t, 1))(Uy.T)
            return acc + jnp.einsum("ab,bxyz->axyz", core[:, :, c], Ty,
                                    precision=jax.lax.Precision.HIGHEST)
        acc = jax.lax.fori_loop(0, R, body, jnp.zeros((R,) + xs.shape, x.dtype))
        # valid x-pass: output rows Rc .. Rc + slab - 1 of the halo'd slab
        out = 0.0
        for jj in range(-Rc, Rc + 1):
            out = out + jnp.einsum("a,axyz->xyz", Ux[jj + Rc],
                                   jax.lax.slice_in_dim(acc, Rc - jj, Rc - jj + slab, axis=1),
                                   precision=jax.lax.Precision.HIGHEST)
        return out
    # lax.map: slabs run SEQUENTIALLY (a Python loop let XLA keep every slab's accumulator live:
    # 42.6 GiB at 768^3)
    out = jax.lax.map(one, jnp.arange(0, n, slab))
    return out.reshape((n,) + x.shape[1:])


def conv_kernel_tucker(x, factors):
    """Periodic application of the Tucker-factored kernel by 1D passes only: a loop over the R
    z-factors; for each, R y-passes stacked and contracted with the core slice into R accumulators;
    finally R x-passes. Live memory ~2R fields (a Python-unrolled R^3 version asked XLA for 17.5 GiB
    at 128^3). Same (symmetric-kernel) convention as `conv_kernel_periodic`."""
    Ux, Uy, Uz, core = (jnp.asarray(a, x.dtype) for a in factors)
    R = core.shape[0]

    def body(c, acc):
        tz = _conv1d_arr(x, Uz[:, c], 2)
        Ty = jax.vmap(lambda t: _conv1d_arr(tz, t, 1))(Uy.T)               # (R, n, n, n)
        return acc + jnp.einsum("ab,bxyz->axyz", core[:, :, c], Ty,
                                precision=jax.lax.Precision.HIGHEST)
    acc = jax.lax.fori_loop(0, R, body, jnp.zeros((R,) + x.shape, x.dtype))
    return jnp.sum(jax.vmap(lambda a, t: _conv1d_arr(a, t, 0))(acc, Ux.T), axis=0)
