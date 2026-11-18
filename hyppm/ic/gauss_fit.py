"""G1 fit stage for the FFT-free IC synthesis (FFT_FREE_IC_LPT.md secs 2.4, 4/G1).

Fits the fine-level operator

    R(k) = sum_m c_m  B_m(k)

where each basis function B_m is the EXACT discrete symbol of the separable, truncated, sampled
stencil that will actually be applied (doc G1: "fit the discrete truncated kernels, not the continuum
Gaussians"), so sampling/truncation/renormalisation errors are absorbed into the fit residual.

Two targets on a SHARED sigma grid (doc sec 2.4):

    T_delta(k) = sqrt(P(k) / dx^3)          scalar:   delta = sum_m c^d_m  G_m (x) G_m (x) G_m  * eps
    T_phi(k)   = T_delta(k) / k^2           vector:   Psi_i = sum_m c^p_m  DoG_m along i, G_m others * eps

`eps` is unit-variance white noise per cell, so `E|delta_hat|^2 = P N^2 / V` (the project's rfft
convention, verified in `sampler_premise_posterior.py`) requires `|symbol|^2 = P / dx^3`.
Sign convention: grad^2 phi = delta, Psi = -grad phi, so with `phi_hat = -T_delta eps / k^2`,
`Psi_hat = i k T_phi eps` and `-div Psi = delta`: Psi_i is the POSITIVE sum of DoG convolutions.

3D basis at direction n (|n| = 1):
    scalar:  B^d_m(k, n) = prod_i g_m(k n_i)
    phi:     B^p_m(k, n) = sum_i n_i d_m(k n_i) prod_{j != i} g_m(k n_j) / k
where g_m(k) = sum_j g_j cos(k j h) and d_m(k) = -sum_j d_j sin(k j h) (= D_m(k)/i, real, ~ k).
B^p is the potential symbol a pure-longitudinal reading of the displacement implies
(`-div Psi / k^2`); the transverse part is reported separately by G2.
The fit uses the direction-AVERAGED basis; G2 reports the spread about it.

Pure numpy/scipy, CPU, seconds.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as onp
from scipy.optimize import linprog

_PK_PATH = os.path.join(os.path.dirname(__file__), "pk_quijote_eh_a1.npy")


# ----------------------------------------------------------------------------- target
def load_pk(path=_PK_PATH):
    """Linear P(k) at a = 1 (unit growth), Quijote cosmology, Eisenstein-Hu, tabulated from DISCO-DJ
    (`evaluate_linear_ps(1.0, k)`), returned as a log-log interpolating callable."""
    from hyppm import physics as _ph
    if path == _PK_PATH and _ph.diffpm_on():           # HYPPM_PHYSICS=diffpm: the CAMB table (diffpm-pk-1), see hyppm/physics.py
        _ph.import_diffpm()
        from diffpm.power import PowerSpectrum
        return PowerSpectrum.load(_ph.table_path())      # the packaged Quijote table, or HYPPM_PK_TABLE (the Config's cosmology)
    k, p = onp.load(path)
    lk, lp = onp.log(k), onp.log(p)

    def pk(kq):
        kq = onp.asarray(kq, dtype=float)
        return onp.exp(onp.interp(onp.log(onp.maximum(kq, k[0])), lk, lp))

    return pk


def targets(kmag, h, pk):
    """(T_delta, T_phi) at |k| = kmag for cell size h (see module docstring)."""
    td = onp.sqrt(pk(kmag) / h ** 3)
    return td, td / kmag ** 2


# ----------------------------------------------------------------------------- stencils
# Two stencil families. "sampled" is the doc's construction (sample the continuum Gaussian, truncate
# at trunc*sigma, renormalise). "bandopt" is the refinement G2 forced (FFT_FREE_IC_RESULTS.md, G2):
# for sigma < BANDOPT_SWITCH*h the sampled stencil's 1D symbol is aliased by exp(-pi^2 (sigma/h)^2)
# RELATIVE TO ITS VALUE at half Nyquist (2.7e-2 at 0.6h) -- the doc's exp(-2 pi^2 (sigma/h)^2) is the
# alias relative to the DC value -- and a separable product of aliased 1D factors is anisotropic.
# "bandopt" instead minimax-fits the (2J+1) taps so the discrete 1D symbol equals exp(-k^2 s^2/2)
# (resp. k exp(-k^2 s^2/2) for the DoG) over |k| <= kband, with unit DC gain (resp. unit slope
# implied by the fit); the 3D product is then isotropic to the 1D fit error on |k_i| <= kband.
BANDOPT_SWITCH = 1.2
BANDOPT_JMIN = 6
_STENCIL_CACHE = {}


def _bandopt_taps(sigma, h, kband, J, odd, n=400):
    key = (round(sigma, 12), round(h, 12), round(kband, 12), J, odd)
    if key in _STENCIL_CACHE:
        return _STENCIL_CACHE[key]
    k = onp.linspace(0.0, kband, n)
    jj = onp.arange(1, J + 1)
    if odd:
        k = k[1:]
        ref = k * onp.exp(-0.5 * (k * sigma) ** 2)
        A = 2 * onp.sin(onp.outer(k, jj * h))
    else:
        ref = onp.exp(-0.5 * (k * sigma) ** 2)
        A = onp.c_[onp.ones(len(k)), 2 * onp.cos(onp.outer(k, jj * h))]
    Aw = A / ref[:, None]
    nk, M = Aw.shape
    A_ub = onp.block([[Aw, -onp.ones((nk, 1))], [-Aw, -onp.ones((nk, 1))]])
    b_ub = onp.r_[onp.ones(nk), -onp.ones(nk)]
    A_eq, b_eq = (None, None) if odd else (onp.r_[1.0, 2 * onp.ones(J), 0.0][None], [1.0])
    r = linprog(onp.r_[onp.zeros(M), 1.0], A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                bounds=[(None, None)] * M + [(0, None)], method="highs")
    if r.status != 0:
        raise RuntimeError(r.message)
    a = r.x[:M]
    j = onp.arange(-J, J + 1)
    if odd:
        # symbol D/i = -sum_j d_j sin(k j h) = sum_{j>0} 2 a_j sin(k j h)  =>  d_{+j} = -a_j, d_{-j} = +a_j
        w = onp.r_[a[::-1], 0.0, -a]
    else:
        w = onp.r_[a[:0:-1], a[0], a[1:]]
    _STENCIL_CACHE[key] = (j, w)
    return j, w


def gauss_stencil(sigma, h, trunc=4.0, kband=None):
    """1D Gaussian stencil, returns (offsets j, weights). kband=None -> "sampled": the continuum
    Gaussian sampled on |x| <= trunc*sigma and renormalised to unit sum. Otherwise "bandopt" for
    sigma < BANDOPT_SWITCH*h (see the block comment above)."""
    jmax = int(onp.ceil(trunc * sigma / h))
    if kband is not None and sigma < BANDOPT_SWITCH * h:
        return _bandopt_taps(sigma, h, kband, max(jmax, BANDOPT_JMIN), odd=False)
    j = onp.arange(-jmax, jmax + 1)
    g = onp.exp(-0.5 * (j * h / sigma) ** 2)
    return j, g / g.sum()


def dog_stencil(sigma, h, trunc=4.0, kband=None):
    """1D derivative-of-Gaussian stencil on the same support, symbol i k + O(k^3). "sampled":
    d_j = -(j h) g_j / sum_j (j h)^2 g_j (convolution convention (d*f)(x) = sum_j d_j f(x - j h))."""
    jmax = int(onp.ceil(trunc * sigma / h))
    if kband is not None and sigma < BANDOPT_SWITCH * h:
        return _bandopt_taps(sigma, h, kband, max(jmax, BANDOPT_JMIN), odd=True)
    j, g = gauss_stencil(sigma, h, trunc)
    x = j * h
    return j, -x * g / onp.sum(x * x * g)


def sym_g(k, sigma, h, trunc=4.0, kband=None):
    j, g = gauss_stencil(sigma, h, trunc, kband)
    return onp.cos(onp.multiply.outer(k, j * h)) @ g


def sym_d(k, sigma, h, trunc=4.0, kband=None):
    """D(k)/i for the DoG stencil (real, odd, ~ k at small k)."""
    j, d = dog_stencil(sigma, h, trunc, kband)
    return -(onp.sin(onp.multiply.outer(k, j * h)) @ d)


# ----------------------------------------------------------------------------- directions
def fibonacci_dirs(n):
    i = onp.arange(n) + 0.5
    phi = onp.arccos(1 - 2 * i / n)
    th = onp.pi * (1 + 5 ** 0.5) * i
    return onp.stack([onp.cos(th) * onp.sin(phi), onp.sin(th) * onp.sin(phi), onp.cos(phi)], -1)


def basis_3d(kmag, sigmas, h, dirs, trunc=4.0, kband=None):
    """B^d, B^p of shape (n_k, n_dir, M)."""
    kmag = onp.asarray(kmag, float)
    kv = kmag[:, None, None] * onp.abs(dirs)[None, :, :]            # (nk, nd, 3); symbols even
    nk, nd = kv.shape[:2]
    M = len(sigmas)
    Bd = onp.empty((nk, nd, M))
    Bp = onp.empty((nk, nd, M))
    ad = onp.abs(dirs)
    for m, s in enumerate(sigmas):
        g = sym_g(kv.reshape(-1), s, h, trunc, kband).reshape(nk, nd, 3)
        d = sym_d(kv.reshape(-1), s, h, trunc, kband).reshape(nk, nd, 3)
        Bd[:, :, m] = g.prod(-1)
        acc = onp.zeros((nk, nd))
        for i in range(3):
            others = onp.prod(onp.delete(g, i, axis=-1), axis=-1)
            acc += ad[None, :, i] * d[:, :, i] * others
        Bp[:, :, m] = acc / kmag[:, None]
    return Bd, Bp


# ----------------------------------------------------------------------------- minimax LP
def minimax_fit(A, nonneg=False, reg=0.0, w=None):
    """min_c max_k w_k |A c - 1| (A already divided by the target; w = per-row weight, i.e. the
    inverse of a tolerance profile). Optional c >= 0 and a tiny L1 term `reg * sum|c|`. Returns
    (c, t) with t the weighted minimax error."""
    nk, M = A.shape
    wv = onp.ones(nk) if w is None else onp.asarray(w, float)
    A = A * wv[:, None]
    # variables: c+ (M), c- (M), t
    if nonneg:
        cost = onp.r_[reg * onp.ones(M), 1.0]
        A_ub = onp.block([[A, -onp.ones((nk, 1))], [-A, -onp.ones((nk, 1))]])
        b_ub = onp.r_[wv, -wv]
        bounds = [(0, None)] * M + [(0, None)]
        r = linprog(cost, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if r.status != 0:
            raise RuntimeError(r.message)
        return r.x[:M], r.x[M]
    cost = onp.r_[reg * onp.ones(2 * M), 1.0]
    A_ub = onp.block([[A, -A, -onp.ones((nk, 1))], [-A, A, -onp.ones((nk, 1))]])
    b_ub = onp.r_[wv, -wv]
    bounds = [(0, None)] * (2 * M) + [(0, None)]
    r = linprog(cost, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if r.status != 0:
        raise RuntimeError(r.message)
    c = r.x[:M] - r.x[M:2 * M]
    return c, r.x[-1]


def _col_scale(A):
    s = onp.max(onp.abs(A), axis=0)
    s[s == 0] = 1.0
    return s


def prune_fit(A, tol, nonneg=False, w=None):
    """Greedy backward elimination on the sigma grid: start from the LP optimum over all columns,
    repeatedly drop the column whose removal leaves the smallest minimax error, while it stays <= tol.
    Returns (active column indices, c on them, error). If the full grid misses tol, returns the full
    optimum."""
    sc = _col_scale(A)
    As = A / sc
    active = list(range(A.shape[1]))
    c, t = minimax_fit(As, nonneg, w=w)
    if t > tol:
        return active, c / sc, t
    # drop columns the LP already zeroed
    nz = [a for a, v in zip(active, c) if abs(v) > 1e-12 * max(abs(c).max(), 1e-300)]
    active = nz
    c, t = minimax_fit(As[:, active], nonneg, w=w)
    while len(active) > 1:
        best = None
        for drop in range(len(active)):
            trial = active[:drop] + active[drop + 1:]
            try:
                cc, tt = minimax_fit(As[:, trial], nonneg, w=w)
            except RuntimeError:
                continue
            if tt <= tol and (best is None or tt < best[2]):
                best = (trial, cc, tt)
        if best is None:
            break
        active, c, t = best
    return active, c / sc[active], t


# ----------------------------------------------------------------------------- one fit
@dataclass
class FitResult:
    kind: str                 # "delta" or "phi"
    k_lo: float
    k_hi: float
    h: float
    trunc: float
    nonneg: bool
    sigmas: onp.ndarray
    coeffs: onp.ndarray
    err_avg: float            # minimax error of the direction-averaged symbol, in-band
    err_all: float            # max over (k, direction) in-band
    kband: float | None = None
    extra: dict = field(default_factory=dict)

    @property
    def M(self):
        return len(self.sigmas)

    @property
    def sigma_max(self):
        return float(self.sigmas.max())

    @property
    def cond(self):
        """sum|c_m| B_m(0) / max|R|: the cancellation measure of doc P7 (B_m(0) = 1 for delta)."""
        return self.extra.get("cancel")


def fit_operator(kind, k_lo, k_hi, h, pk, sigma_min_h=0.6, sigma_max=None, ratio=2 ** 0.25,
                 trunc=4.0, nonneg=False, tol=1e-3, n_k=160, n_dir=96, prune=True, kband=None,
                 k_tight=None, w_low=1.0, target_fn=None):
    """Fit `kind` in {"delta","phi"} over |k| in [k_lo, k_hi]. sigma grid: geometric from
    sigma_min_h*h to sigma_max (default 4/k_lo), ratio `ratio`. Tolerance profile: the minimax
    error is weighted by 1 for k >= k_tight and by w_low below it (so the fit is held to `tol` above
    k_tight and to tol / w_low below); k_tight=None is a uniform weight."""
    if sigma_max is None:
        sigma_max = 4.0 / k_lo
    sig = sigma_min_h * h * ratio ** onp.arange(
        int(onp.floor(onp.log(sigma_max / (sigma_min_h * h)) / onp.log(ratio))) + 1)
    kk = onp.geomspace(k_lo, k_hi, n_k)
    dirs = fibonacci_dirs(n_dir)
    Bd, Bp = basis_3d(kk, sig, h, dirs, trunc, kband)
    td, tp = targets(kk, h, pk)
    B, T = (Bd, td) if kind == "delta" else (Bp, tp)
    if target_fn is not None:
        T = target_fn(kk)
    A = B.mean(1) / T[:, None]
    wv = None if k_tight is None else onp.where(kk >= k_tight, 1.0, w_low)
    if prune:
        act, c, t = prune_fit(A, tol, nonneg, w=wv)
    else:
        act = list(range(len(sig)))
        sc = _col_scale(A)
        c, t = minimax_fit(A / sc, nonneg, w=wv)
        c = c / sc
    act = onp.asarray(act)
    full = (B[:, :, act] @ c) / T[:, None]
    ev = onp.abs(A[:, act] @ c - 1)
    tight = kk >= (k_tight if k_tight is not None else k_lo)
    R_band = onp.abs(B.mean(1)[:, act] @ c)
    # cancellation: sum|c_m| * |B_m| at the band point where R is largest, over |R| there
    cancel = float(onp.max((onp.abs(B.mean(1)[:, act]) @ onp.abs(c)) / R_band))
    return FitResult(kind, k_lo, k_hi, h, trunc, nonneg, sig[act], c, float(t),
                     float(onp.max(onp.abs(full - 1))), kband,
                     extra=dict(cancel=cancel, n_grid=len(sig), k_tight=k_tight, w_low=w_low,
                                err_tight=float(ev[tight].max()),
                                err_loose=float(ev[~tight].max()) if (~tight).any() else 0.0,
                                sign_pattern="".join("+" if v > 0 else "-" for v in c)))


def eval_R(kvec_abs, res: FitResult):
    """R at arbitrary wavevectors (..., 3) (componentwise |k|), with |k| > 0."""
    kv = onp.abs(onp.asarray(kvec_abs, float))
    shp = kv.shape[:-1]
    kv = kv.reshape(-1, 3)
    kmag = onp.linalg.norm(kv, axis=-1)
    out = onp.zeros(len(kv))
    for s, c in zip(res.sigmas, res.coeffs):
        g = sym_g(kv.reshape(-1), s, res.h, res.trunc, res.kband).reshape(-1, 3)
        if res.kind == "delta":
            out += c * g.prod(-1)
        else:
            d = sym_d(kv.reshape(-1), s, res.h, res.trunc, res.kband).reshape(-1, 3)
            acc = 0.0
            for i in range(3):
                acc = acc + kv[:, i] * d[:, i] * onp.prod(onp.delete(g, i, axis=-1), axis=-1)
            out += c * acc / kmag ** 2
    return out.reshape(shp)


# ----------------------------------------------------------------------------- G2 isotropy
def angular_spread(res: FitResult, kmag, pk, n_dir=1000):
    """(max - min) over a Fibonacci sphere of R(k n)/T(k), at each |k| in `kmag`; plus the mean."""
    dirs = fibonacci_dirs(n_dir)
    out = []
    for k in onp.atleast_1d(kmag):
        R = eval_R(k * dirs, res)
        td, tp = targets(onp.array([k]), res.h, pk)
        T = td[0] if res.kind == "delta" else tp[0]
        q = R / T
        out.append((float(q.max() - q.min()), float(q.mean())))
    return out


def transverse_fraction(res: FitResult, kmag, n_dir=1000):
    """For the DoG displacement: max over directions of |Psi_perp| / |Psi_par| (continuum
    projection), at each |k|. Zero for an exact gradient."""
    dirs = fibonacci_dirs(n_dir)
    ad = onp.abs(dirs)
    out = []
    for k in onp.atleast_1d(kmag):
        kv = k * ad
        P = onp.zeros_like(kv)
        for s, c in zip(res.sigmas, res.coeffs):
            g = sym_g(kv.reshape(-1), s, res.h, res.trunc, res.kband).reshape(-1, 3)
            d = sym_d(kv.reshape(-1), s, res.h, res.trunc, res.kband).reshape(-1, 3)
            for i in range(3):
                P[:, i] += c * d[:, i] * onp.prod(onp.delete(g, i, axis=-1), axis=-1)
        par = onp.sum(P * ad, -1)
        perp = onp.linalg.norm(P - par[:, None] * ad, axis=-1)
        out.append(float(onp.max(perp / onp.abs(par))))
    return out


def laplacian7_control(kmag, h, pk, kind="phi", n_dir=1000, power=None):
    """Control: the target evaluated through the 7-point Laplacian symbol, T(sqrt(L_hat(k n))),
    divided by T(|k|); returns (max-min) over directions. `power` overrides T with |k|^power."""
    dirs = fibonacci_dirs(n_dir)
    out = []
    for k in onp.atleast_1d(kmag):
        kv = k * dirs
        Lh = (4 / h ** 2) * onp.sum(onp.sin(kv * h / 2) ** 2, -1)
        ke = onp.sqrt(Lh)
        if power is not None:
            q = (ke / k) ** power
        else:
            td, tp = targets(ke, h, pk)
            t0 = targets(onp.array([k]), h, pk)
            q = (td / t0[0][0]) if kind == "delta" else (tp / t0[1][0])
        out.append(float(q.max() - q.min()))
    return out


def symbol_1d_error(sigma, h, kmax, trunc=4.0, n=400, kband=None, floor=1e-2):
    """1D discrete symbol vs continuum over k <= kmax: (Gaussian, DoG) relative error, taken only
    where the continuum reference exceeds `floor` of its peak (a relative error where the Gaussian
    has underflowed is meaningless). DoG reference k exp(-k^2 s^2/2), peak 1/(s sqrt e)."""
    k = onp.linspace(1e-4, kmax, n)
    ref = onp.exp(-0.5 * (k * sigma) ** 2)
    m = ref > floor
    eg = onp.max(onp.abs(sym_g(k, sigma, h, trunc, kband) / ref - 1)[m])
    refd = k * ref
    md = refd > floor * refd.max()
    ed = onp.max(onp.abs(sym_d(k, sigma, h, trunc, kband) / refd - 1)[md])
    return float(eg), float(ed)


def fits_from_ledger(k_s=0.15, ledger=None, key="G1"):
    """(delta, phi) FitResults of a G1 fit at `k_s` (key "G1": the plan's fit; "G1_profile": the
    tolerance-profile fit the two-level assembly uses), read from results/ic_gates.json."""
    import json
    from .ledger import LEDGER
    G1 = json.load(open(ledger or LEDGER))[key]
    row = [r for r in G1["rows"] if abs(r["k_s"] - k_s) < 1e-9][0]
    cfg = G1["config"]
    out = []
    for kind in ["delta", "phi"]:
        d = row[kind]
        out.append(FitResult(kind, row["k_lo"], row["k_hi"], cfg["h"], cfg["trunc"], True,
                             onp.array(d["sigmas"]), onp.array(d["coeffs"]), d["err"],
                             d["err_all_dirs"], cfg["k_hi"]))
    return tuple(out)
