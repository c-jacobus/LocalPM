"""LAGRANGIAN_HALO_SURROGATE.md v3 -- the local-stencil, fully differentiable collapse model.

Turns the Lagrangian initial field into a set of *scale-space collapse operators* `O_l` that are
appended to the HEFT basis and profiled by the same linear least-squares solve. No halo finder,
no catalog, no root-find, no discrete event anywhere in the differentiated path (v3 sec 2/sec 14).

Construction (v3 sec 3), in one line: each Lagrangian site carries a smooth probability `p_l(q)`
of FIRST collapsing at level `l` of a fixed mass ladder; each level deposits its own field at a
gate-weighted centroid; everything downstream is linear in those fields.

    z_l = (delta_l - B_l) / tau_l                  tau_l^2 = sigma_B^2 + S_unres,l
    g_l = Phi(z_l)                                 probit gate
    p_l = g_l * prod_{l' > l} (1 - g_l')           first crossing at level l
    c_l = [p_l]_l                                  p_l smoothed with the level-l kernel
    dq_l = sigma_l^2 grad(c_l) / (c_l + eps_c)     mean-shift step toward the core centre
    x_l = q + Psi_l + (I + G_l) dq_l               G_l = dPsi_l/dq
    O_l(x) = sum_q p_l(q) K(x - x_l(q))

WHY EACH PIECE IS WHAT IT IS (v3 sec 2 -- each row of that table is a mistake already made):

* **No `R_c(q)` root-find.** `F(q,R)` is not monotone in `R`; roots are born and annihilated in
  pairs and the implicit-function gradient diverges at a tangency. Per-level gates plus a
  survival product replace it, and the soft-argmax-like `p_l` is C^inf in the level values while
  the root is the non-smooth object.
* **No clamp at a minimum level.** `M_l` are fixed constants; a point just under threshold simply
  has small `g_l` at every level and contributes `prod(1-g_l)` to "no collapse".
* **Mean-shift, not `q + Psi_l`.** Depositing at `q + Psi_l` inherits the patch offset: to first
  order it is `(I + dPsi_l/dq)(q - q_c)`, and in 1LPT at collapse that factor is ~0.44, so the
  offset is shrunk, not removed (v3 App. A.3). `dq_l` is the actual centroid correction and
  `(I + G_l)` transports it to Eulerian space at first order.
* **`s^2 = (2/3)(I1^2 - 3 I2)`, never `e, p`.** `e^2 - p^2` needs eigenvalue ORDERING and is not
  a symmetric function; `s^2` is (v3 App. A.4).
* **`log_ndtr`, never `1 - g`.** `log(1-g_l) = log Phi(-z_l)` is evaluated directly so the
  survival product stays accurate when every gate is near 1.

STREAMING (v3 sec 3.3). The cascade runs fine->coarse but the product needs the COARSER levels
first, so two passes: pass 1 accumulates `T(q) = sum_l log(1-g_l)`; pass 2 rebuilds the cascade
with a running partial sum `A_l = sum_{l' <= l} log(1-g_l')`, giving
`log prod_{l'>l}(1-g_l') = T - A_l`. Only one cascade state is resident at a time.

DECIMATION. Once the cumulative `sigma_l` exceeds two cells the ladder decimates by 2 (plain
subsampling, which adds no variance) and continues on the coarser grid. Coarse-level gates and
displacements are prolonged back to the fine Lagrangian lattice with a C^1 cubic B-spline, so
every deposit happens from the fine lattice. The aliasing price is bounded: at `sigma = 2` cells
the Gaussian response at the new Nyquist is `exp(-pi^2/2) ~ 0.007` (v3 App. A.6), and the
SECOND-MOMENT error is `exp(-pi^2 sigma^2 / 2 dx^2) ~ 2.5e-10`, which is why S0.1's exact-identity
gate survives decimation at all.

Conventions: float64 asserted at import (v3 sec 3 item 3 / S0.10); `sigma_l` is held fixed in
Mpc/h across resolution changes, never in units of `dx` (v3 sec 14); invariants never eigenvalues.
"""
from hyppm.settings import ENV  # the engine's settings layer (explicit Config settings -> environment -> default)
import dataclasses
from functools import partial

import numpy as onp
import jax

jax.config.update("jax_enable_x64", True)  # v3 S0.10, asserted at import

import jax.numpy as jnp
from jax.scipy.special import log_ndtr

# v3 sec 3.1: the ladder's own defaults, quoted for dx = 1.953125 Mpc/h (512^3 in 1 Gpc/h, and
# identically 128^3 in 250 Mpc/h -- the HMC box shares this dx exactly). `SIGMA_START` is a
# LENGTH in Mpc/h, so it transfers unchanged to any resolution; the pass counts are regenerated.
SIGMA_START = 0.863          # Mpc/h, level L_MIN
MASS_RATIO = 1.6             # target spacing in mass between adjacent levels
SIGMA_RATIO = MASS_RATIO ** (1.0 / 3.0)   # 1.16961 -- spacing in sigma
L_MIN, L_MAX = -2, 13        # -2..0 sub-grid (inactive until S4); 1..3 marginal; 4..13 the core
A_MAX = 0.25                 # v3 sec 3.1: keeps the response `1 - 4a sin^2(k dx/2)` non-negative
DECIMATE_SIGMA_CELLS = 2.0   # decimate once the cumulative sigma exceeds this many cells
DELTA_C = 1.686
SMT_CONSTANTS = (0.707, 0.485, 0.615)     # (a, beta, gamma), Sheth & Tormen 2002 eq. 2


# =================================================================================================
# sec 3.1 -- the ladder
# =================================================================================================
@dataclasses.dataclass(frozen=True)
class Level:
    index: int          # ladder index `l` (may be negative)
    sigma: float        # cumulative smoothing scale, Mpc/h
    n_pass: int         # number of three-tap passes ADDED at this level
    a: float            # the tap weight for those passes
    n_dec: int          # how many decimations have happened BEFORE this level's passes run
    decimate_after: bool   # decimate immediately after this level


@dataclasses.dataclass(frozen=True)
class Ladder:
    levels: tuple
    dx_fine: float
    res_fine: int

    @property
    def indices(self):
        return tuple(lv.index for lv in self.levels)

    def level(self, index):
        for lv in self.levels:
            if lv.index == index:
                return lv
        raise KeyError(index)

    def dx_at(self, n_dec):
        return self.dx_fine * (2 ** n_dec)

    def res_at(self, n_dec):
        return self.res_fine // (2 ** n_dec)

    def describe(self):
        rows = []
        for lv in self.levels:
            dx = self.dx_at(lv.n_dec)
            rows.append(dict(level=lv.index, sigma=lv.sigma, sigma_over_dx_fine=lv.sigma / self.dx_fine,
                             n_pass=lv.n_pass, a=lv.a, res=self.res_at(lv.n_dec), dx=dx,
                             decimate_after=lv.decimate_after))
        return rows


def build_ladder(dx_fine, res_fine, sigma_start=SIGMA_START, sigma_ratio=SIGMA_RATIO,
                 l_min=L_MIN, l_max=L_MAX, a_max=A_MAX,
                 decimate_sigma_cells=DECIMATE_SIGMA_CELLS, allow_decimation=True):
    """v3 sec 3.1, regenerated by script rather than hard-coded.

    `sigma_l = sigma_start * sigma_ratio^(l - l_min)`, and level `l` adds `m` three-tap passes of
    weight `a` with `2 m a dx^2 = sigma_l^2 - sigma_{l-1}^2`, `m` the smallest count keeping
    `a <= a_max`. Decimate by 2 immediately after any level whose cumulative sigma reaches
    `decimate_sigma_cells` cells of the CURRENT grid.
    """
    levels = []
    sigma_prev = 0.0
    n_dec = 0
    for i, l in enumerate(range(l_min, l_max + 1)):
        sigma = sigma_start * sigma_ratio ** (l - l_min)
        dx = dx_fine * (2 ** n_dec)
        dvar = sigma ** 2 - sigma_prev ** 2
        if dvar <= 0:
            raise ValueError(f"level {l}: non-increasing sigma")
        m = max(1, int(onp.ceil(dvar / (2.0 * a_max * dx ** 2))))
        a = dvar / (2.0 * m * dx ** 2)
        dec = bool(allow_decimation and sigma >= decimate_sigma_cells * dx
                   and res_fine // (2 ** (n_dec + 1)) >= 8 and l < l_max)
        levels.append(Level(index=l, sigma=sigma, n_pass=m, a=a, n_dec=n_dec, decimate_after=dec))
        if dec:
            n_dec += 1
        sigma_prev = sigma
    return Ladder(levels=tuple(levels), dx_fine=float(dx_fine), res_fine=int(res_fine))


# =================================================================================================
# the three-tap cascade, decimation, prolongation
# =================================================================================================
def smooth_axis(field, a, axis):
    """The `[a, 1-2a, a]` three-tap along ONE axis, periodic."""
    return a * jnp.roll(field, 1, axis=axis) + (1.0 - 2.0 * a) * field \
        + a * jnp.roll(field, -1, axis=axis)


def smooth_pass(field, a):
    """One separable `[a, 1-2a, a]` pass along all three axes, periodic.

    Per axis the Fourier response is `1 - 4a sin^2(k dx / 2)` and the added second moment is
    exactly `2 a dx^2` (taps sit at `+-dx`). Both are exact identities, gated by S0.1.
    """
    for ax in range(3):
        field = smooth_axis(field, a, ax)
    return field


def smooth_passes(field, a, n_pass):
    for _ in range(n_pass):
        field = smooth_pass(field, a)
    return field


def decimate(field):
    """Plain subsampling by 2 -- adds no variance (v3 sec 3.1). Trailing axes (e.g. a vector
    component axis) are left untouched."""
    return field[::2, ::2, ::2]


_B3 = onp.array([1.0, 3.0, 3.0, 1.0]) / 8.0   # cubic B-spline upsampling taps, even/odd split


def prolong(field, n_up=1):
    """C^1 cubic-B-spline prolongation by 2 per call, periodic (v3 sec 3.3).

    Upsampling by 2 with a cubic B-spline kernel splits into two phase filters: the samples that
    land ON a coarse site get `[1/8, 6/8, 1/8]` and those landing BETWEEN two coarse sites get
    `[1/2, 1/2]`. Both are C^1-consistent and both sum to 1, so a constant field prolongs to
    itself exactly -- checked by S0's prolongation identity.
    """
    for _ in range(n_up):
        field = _prolong_once(field)
    return field


def _prolong_once(field):
    out = field
    for ax in range(3):
        n = out.shape[ax]
        on_site = (0.125 * jnp.roll(out, 1, axis=ax) + 0.75 * out
                   + 0.125 * jnp.roll(out, -1, axis=ax))
        between = 0.5 * (out + jnp.roll(out, -1, axis=ax))
        stacked = jnp.stack([on_site, between], axis=ax + 1)
        new_shape = list(out.shape)
        new_shape[ax] = 2 * n
        out = stacked.reshape(new_shape)
    return out


def smooth_to_level(field, ladder, index, start_index=None):
    """Apply every cascade pass from `start_index` (default: the ladder's first level) through
    `index`, including any decimations along the way. `field` must live on the grid appropriate
    to `start_index`."""
    out = field
    for lv in ladder.levels:
        if start_index is not None and lv.index < start_index:
            continue
        out = smooth_passes(out, lv.a, lv.n_pass)
        if lv.index == index:
            return out
        if lv.decimate_after:
            out = decimate(out)
    return out


def cascade_iter(field, ladder):
    """Yield `(level, smoothed_field)` fine->coarse, decimating where the ladder says to.

    One cascade state is resident at a time. `field` starts on the fine grid.
    """
    out = field
    for lv in ladder.levels:
        out = smooth_passes(out, lv.a, lv.n_pass)
        yield lv, out
        if lv.decimate_after:
            out = decimate(out)


def level_response(ladder, index, kvecs, dx_fine=None):
    """Analytic cumulative Fourier response of the cascade at `index`, on the FINE grid's own
    k-vectors, ignoring decimation aliasing (which S0.1/S0.3 bound separately).

    `kvecs` is a sequence of three broadcastable arrays in h/Mpc.
    """
    dx_fine = ladder.dx_fine if dx_fine is None else dx_fine
    resp = 1.0
    for lv in ladder.levels:
        dx = dx_fine * (2 ** lv.n_dec)
        per_axis = 1.0
        for k in kvecs:
            per_axis = per_axis * (1.0 - 4.0 * lv.a * onp.sin(k * dx / 2.0) ** 2) ** lv.n_pass
        resp = resp * per_axis
        if lv.index == index:
            return resp
    return resp


# =================================================================================================
# sec 3.4 -- barriers
# =================================================================================================
def barrier_sc(S_l):
    return onp.full(onp.shape(S_l), DELTA_C, dtype=float)


def barrier_config(S_values, kind=None):
    """The barrier, selected per v3 sec 3.4. `HS_BARRIER` picks it; default "smt" is what every
    result before section 34 used, so an unset environment reproduces them exactly.

      "smt"  Sheth-Mo-Tormen moving barrier, (a, beta, gamma) = (0.707, 0.485, 0.615)
      "sc"   spherical collapse, B = delta_c, flat in S -- NO free parameters
      "cal"  the section-34 fit, read from `HS_CAL_ABG` as "a,beta,gamma"

    Section 34 measured SMT to be the WRONG barrier for an FoF target: its parameters are
    calibrated against spherical-overdensity masses, while FoF at b = 0.2 gives masses above SO,
    so the appropriate barrier is lower. "sc" cuts the mass-function slope error from +0.274 to
    +0.038 -- inside the seed-scatter floor -- and raises f_coll from 0.560 to 0.771 of truth,
    with zero fitted parameters.
    """
    import os as _os
    kind = (kind or ENV.get("HS_BARRIER", "smt")).lower()
    S = onp.asarray(S_values, dtype=float)
    if kind == "smt":
        return barrier_smt(S)
    if kind == "sc":
        return onp.full(S.shape, DELTA_C, dtype=float)
    if kind == "cal":
        a, b, g = (float(x) for x in ENV["HS_CAL_ABG"].split(","))
        nu2 = DELTA_C ** 2 / S
        return onp.sqrt(a) * DELTA_C * (1.0 + b * (a * nu2) ** (-g))
    raise ValueError(f"unknown HS_BARRIER={kind!r}")


def barrier_smt(S_l, constants=SMT_CONSTANTS):
    """Sheth & Tormen (2002) eq. 2 moving barrier:
    `B(S) = sqrt(a) delta_c [ 1 + beta ( S / (a delta_c^2) )^gamma ]`."""
    a, beta, gamma = constants
    S_l = onp.asarray(S_l, dtype=float)
    return onp.sqrt(a) * DELTA_C * (1.0 + beta * (S_l / (a * DELTA_C ** 2)) ** gamma)


# =================================================================================================
# sec 3.3 -- gates and first-crossing probabilities (two streaming passes)
# =================================================================================================
def _log_survival(delta_l, B_l, tau_l):
    """`log(1 - g_l) = log Phi(-z_l)`, evaluated directly -- never `log1p(-Phi(z))`."""
    return log_ndtr(-(delta_l - B_l) / tau_l)


def survival_totals(delta_L, ladder, B, tau):
    """Pass 1 (v3 sec 3.3): `T = sum_l log(1 - g_l)`, accumulated on each grid in turn and
    prolonged back so the FINE-grid total is complete.

    Returns a dict `{n_dec: T_on_that_grid}` where each entry already includes every coarser
    level's contribution prolonged down onto it. The fine-grid entry (`n_dec = 0`) is the full
    product; a coarse entry holds only levels at or beyond its own decimation.
    """
    per_grid = {}
    out = delta_L
    for lv in ladder.levels:
        out = smooth_passes(out, lv.a, lv.n_pass)
        term = _log_survival(out, B[lv.index], tau[lv.index])
        per_grid[lv.n_dec] = per_grid.get(lv.n_dec, 0.0) + term
        if lv.decimate_after:
            out = decimate(out)
    # fold coarse grids back down into finer ones, coarsest first
    for n_dec in sorted(per_grid, reverse=True)[:-1] if len(per_grid) > 1 else []:
        per_grid[n_dec - 1] = per_grid.get(n_dec - 1, 0.0) + prolong(per_grid[n_dec])
    return per_grid


def first_crossing_iter(delta_L, ladder, B, tau, totals):
    """Pass 2 (v3 sec 3.3): yield `(level, p_l, delta_l)` on each level's OWN grid.

    `log prod_{l' > l}(1 - g_l') = T_grid - A_l`, with `A_l` the running partial sum on the
    grid `l` lives on. On a decimated grid `T_grid` contains only levels at or beyond that
    decimation, which is exactly the set the product needs plus the ones `A_l` removes.
    """
    out = delta_L
    running = {}
    for lv in ladder.levels:
        out = smooth_passes(out, lv.a, lv.n_pass)
        z = (out - B[lv.index]) / tau[lv.index]
        log_g = log_ndtr(z)
        log_s = log_ndtr(-z)
        running[lv.n_dec] = running.get(lv.n_dec, 0.0) + log_s
        log_surv_above = totals[lv.n_dec] - running[lv.n_dec]
        yield lv, jnp.exp(log_g + log_surv_above), out
        if lv.decimate_after:
            out = decimate(out)


def no_collapse_probability(totals):
    """`prod_l (1 - g_l)` on the fine grid -- the complement that makes `sum_l p_l` close to 1."""
    return jnp.exp(totals[0])


# =================================================================================================
# sec 3.5 -- gate-weighted mean-shift centroid
# =================================================================================================
def _central_diff(field, dx, axis):
    return (jnp.roll(field, -1, axis=axis) - jnp.roll(field, 1, axis=axis)) / (2.0 * dx)


def uniform_cascade(sigma, dx, a_max=A_MAX):
    """`(n_pass, a)` for a cascade of EQUAL three-tap passes reaching scale `sigma` at spacing
    `dx`: the smallest `m` with `a = sigma^2/(2 m dx^2) <= a_max`."""
    m = max(1, int(onp.ceil(sigma ** 2 / (2.0 * a_max * dx ** 2))))
    return m, sigma ** 2 / (2.0 * m * dx ** 2)


def smooth_to_sigma(field, sigma, dx):
    """Smooth to scale `sigma` on the grid `field` already lives on (v3 sec 3.5's `[.]_l`).

    This replaces "re-run the ladder from its first level", which is wrong for a DECIMATED level
    in two independent ways: `p_l` already lives on the coarse grid, so the ladder's own
    decimation step would coarsen it a second time; and the pre-decimation passes' `a` values were
    solved for `dx_fine`, so applying them at `dx_coarse` adds 4x the intended variance per pass.
    A uniform cascade to the same `sigma` at the level's OWN `dx` is a valid level-`l` kernel by
    construction, is grid-consistent everywhere on the ladder, and carries the same second moment
    `sigma^2` -- which is the only property the mean-shift identity depends on.
    """
    m, a = uniform_cascade(sigma, dx)
    return smooth_passes(field, a, m)


def mean_shift_step(p_l, sigma_l, dx, ladder, index, eps_c=1e-12, moment="exact",
                    walk_on=None):
    """The gate-weighted mean-shift step (v3 sec 3.5). Two estimators of the same quantity:

    `moment="grad"` -- the doc's own `dq_l = sigma_l^2 grad(c_l)/(c_l + eps_c)`, with `grad` a
        central difference. Exact for a GAUSSIAN kernel in the CONTINUUM (App. A.1).

    `moment="exact"` (default) -- the exact discrete first moment of the actual cascade kernel,

            dq_l(q) = sum_{q'} (q' - q) K_l(q' - q) p_l(q')  /  sum_{q'} K_l(q' - q) p_l(q')

        accumulated through the cascade with no Gaussian assumption and no finite-difference
        gradient of the composite. Because the kernels commute and compose, the numerator obeys
        `N(K_1 K_2) = N(K_1) K_2 + K_1 N(K_2)`, and for one three-tap pass along axis `ax` the
        first-moment operator is exactly `2 a dx^2 D_ax` -- so a single extra field per axis,
        carried alongside `c`, gives the numerator exactly.

    WHY THE EXACT FORM IS THE DEFAULT, measured not assumed (S0.8). The `"grad"` estimator's
    error is dominated NOT by the cascade's non-Gaussianity but by the central difference itself:
    for a Gaussian of variance `S`, `D_c c / c = -e^{-dx^2/2S} sinh(x dx/S)/dx` against the exact
    `-x/S`, i.e. the step is short by `e^{-dx^2/2S}`. The residual offset is the small difference
    `1 - sigma^2/S`, so that few-per-cent shortfall is amplified by `sigma^2/(S - sigma^2)`.
    Measured at `sigma/dx = 8`: 15.7% total, of which an exact-Gaussian-kernel control still
    carries 11.0% -- and the analytic prediction for the FD factor alone is 12.2%. At production
    `sigma/dx = 1.1-4.6` the factor is far larger, so this is not a small-`dx` technicality.

    `eps_c` exists only to make the `0/0` case at `p_l = 0` safe under autodiff; the double-`where`
    pattern keeps the gradient finite there rather than NaN.
    """
    src = p_l if walk_on is None else walk_on
    if moment == "grad":
        c_l = smooth_to_sigma(src, sigma_l, dx)
        num = [sigma_l ** 2 * _central_diff(c_l, dx, ax) for ax in range(3)]
    elif moment == "exact":
        c_l, num = _exact_first_moment(src, sigma_l, dx)
    else:
        raise ValueError(moment)
    safe = c_l + eps_c
    ok = c_l > 0.0
    denom = jnp.where(ok, safe, 1.0)
    dq = jnp.stack([jnp.where(ok, n / denom, 0.0) for n in num], axis=-1)
    return dq, c_l


def _exact_first_moment_axis(p_l, sigma_l, dx, ax):
    """`(c_l, m_ax)` for ONE axis -- the same exact recursion as `_exact_first_moment`, carrying a
    single extra field instead of three.

    Three separate sweeps cost 3x the arithmetic of one combined sweep but hold one third of the
    moment state, which is what makes the 512^3 configuration fit at all: the combined form's
    working set (`c` + three `m` + the psi cascades + `p_l` + the survival totals) exceeds a 40 GiB
    device, and `dq` is consumed one component at a time by the caller anyway.
    """
    n_pass, a = uniform_cascade(sigma_l, dx)
    c = p_l
    m = jnp.zeros_like(p_l)
    others = [o for o in range(3) if o != ax]
    coef = 2.0 * a * dx ** 2
    for _ in range(n_pass):
        c_before = c
        m = smooth_pass(m, a)
        term = _central_diff(c_before, dx, ax)
        for other in others:
            term = smooth_axis(term, a, other)
        m = m + coef * term
        c = smooth_pass(c_before, a)
    return c, m


def _exact_first_moment(p_l, sigma_l, dx):
    """`(c_l, [m_x, m_y, m_z])` with `m_ax(q) = sum_{q'} (q'_ax - q_ax) K_l(q'-q) p_l(q')`, exact.

    Because the three-taps commute and compose, `N(K_1 K_2) = N(K_1) K_2 + K_1 N(K_2)`, and one
    pass along axis `ax` has first-moment operator exactly `2 a dx^2 D_ax` -- so carrying one
    extra field per axis alongside `c` gives the numerator with no Gaussian assumption and no
    finite difference of the composite. Cost: about 7x the stencil traffic of forming `c` alone,
    against v3 sec 3.5's own "roughly doubling" budget for the centroid cascade. Whether that
    buys anything at field level is what S1 and S2 decide; `moment="grad"` keeps the comparison
    to one switch.
    """
    n_pass, a = uniform_cascade(sigma_l, dx)
    c = p_l
    m = [jnp.zeros_like(p_l)] * 3
    coef = 2.0 * a * dx ** 2
    for _ in range(n_pass):
        c_before = c
        m = [smooth_pass(mi, a) for mi in m]
        for ax in range(3):
            term = _central_diff(c_before, dx, ax)
            for other in (o for o in range(3) if o != ax):
                term = smooth_axis(term, a, other)
            m[ax] = m[ax] + coef * term
        c = smooth_pass(c_before, a)
    return c, m


def displacement_jacobian(psi_l, dx):
    """`G_l[i][j] = dPsi_l_i / dq_j`, central differences. `psi_l` is `(..., 3)`.

    Materialises all NINE components -- 9.7 GiB at 512^3 in float64 -- so production code uses
    `apply_jacobian` (or `level_body`, which forms the contraction inline) instead. Kept for the
    unit tests, which run small.
    """
    return jnp.stack([jnp.stack([_central_diff(psi_l[..., i], dx, j) for j in range(3)], axis=-1)
                      for i in range(3)], axis=-2)   # (..., 3 (i), 3 (j))


def apply_jacobian(psi_l, v, dx):
    """`(G_l v)_i = sum_j (dPsi_l_i/dq_j) v_j`, accumulated one term at a time so the 3x3 tensor
    is never resident. Three mesh-sized outputs instead of nine."""
    return jnp.stack([sum(_central_diff(psi_l[..., i], dx, j) * v[..., j] for j in range(3))
                      for i in range(3)], axis=-1)


def transported_positions(q, psi_l, dq_l, dx):
    """`x_l = q + Psi_l + (I + G_l) dq_l` (v3 sec 3.5)."""
    return q + psi_l + dq_l + apply_jacobian(psi_l, dq_l, dx)


def hessian_invariants(field, dx):
    """`(J1, J2, J3)` of `H_ij = d_i d_j field`, by central differences -- the three SYMMETRIC
    invariants (trace, second invariant, determinant), never eigenvalues.

    A local maximum is exactly `H` negative-definite, which in invariants is
    `J1 < 0`, `J2 > 0`, `J3 < 0` (Sylvester). A FILAMENT ridge fails the last two: it is a maximum
    transverse to the ridge but flat or rising along it, so its smallest-magnitude curvature is
    near zero and `J3` is near zero rather than strongly negative. That is the discriminant this
    function exists to supply, and it needs no eigendecomposition -- which v3 sec 14 forbids, for
    the good reason that degeneracies are dense in exactly the filaments and sheets where it
    would matter.
    """
    H = {}
    for i in range(3):
        H[(i, i)] = (jnp.roll(field, -1, axis=i) - 2.0 * field
                     + jnp.roll(field, 1, axis=i)) / dx ** 2
    for i in range(3):
        for j in range(i + 1, 3):
            H[(i, j)] = _central_diff(_central_diff(field, dx, i), dx, j)
    J1 = H[(0, 0)] + H[(1, 1)] + H[(2, 2)]
    trH2 = (H[(0, 0)] ** 2 + H[(1, 1)] ** 2 + H[(2, 2)] ** 2
            + 2.0 * (H[(0, 1)] ** 2 + H[(0, 2)] ** 2 + H[(1, 2)] ** 2))
    J2 = 0.5 * (J1 ** 2 - trH2)
    J3 = (H[(0, 0)] * (H[(1, 1)] * H[(2, 2)] - H[(1, 2)] ** 2)
          - H[(0, 1)] * (H[(0, 1)] * H[(2, 2)] - H[(1, 2)] * H[(0, 2)])
          + H[(0, 2)] * (H[(0, 1)] * H[(1, 2)] - H[(1, 1)] * H[(0, 2)]))
    return J1, J2, J3


# HS_PEAK_VJP=1 (default since 2026-10-19; 0 = plain autodiff): peak_weight(mode="hessian") through a hand-written VJP that keeps only delta_l as
# the residual and recomputes the Hessian in the backward -- the autodiff backward held ~19 mask/intermediate buffers
# per level (the binding peak of the S3 chunk backward at C = 512; GRAVITY_SPLIT_RESULTS "Collapse tracer (S3) ...").
_PEAK_VJP = ENV.get("HS_PEAK_VJP", "1") == "1"


def _hess6(field, dx):
    """(H00, H11, H22, H01, H02, H12) exactly as hessian_invariants builds them (linear in field)."""
    d = [(jnp.roll(field, -1, axis=i) - 2.0 * field + jnp.roll(field, 1, axis=i)) / dx ** 2 for i in range(3)]
    o = [_central_diff(_central_diff(field, dx, i), dx, j) for i, j in ((0, 1), (0, 2), (1, 2))]
    return tuple(d) + tuple(o)


def _invariants6(H):
    h00, h11, h22, h01, h02, h12 = H
    J1 = h00 + h11 + h22
    trH2 = h00 ** 2 + h11 ** 2 + h22 ** 2 + 2.0 * (h01 ** 2 + h02 ** 2 + h12 ** 2)
    J2 = 0.5 * (J1 ** 2 - trH2)
    J3 = (h00 * (h11 * h22 - h12 ** 2) - h01 * (h01 * h22 - h12 * h02) + h02 * (h01 * h12 - h11 * h02))
    return J1, J2, J3


def _gates(J, sharp):
    out = []
    for x, sg in zip(J, (-1.0, 1.0, -1.0)):
        r = jnp.sqrt(jnp.mean(x ** 2)) + 1e-300
        out.append((x, sg, r, jax.scipy.special.ndtr(sg * x / (sharp * r))))
    return out


@partial(jax.custom_vjp, nondiff_argnums=(1, 2))
def _peak_weight_hessian_lean(delta_l, dx, sharp):
    g = _gates(_invariants6(_hess6(delta_l, dx)), sharp)
    return g[0][3] * g[1][3] * g[2][3]


def _pwl_fwd(delta_l, dx, sharp):
    return _peak_weight_hessian_lean(delta_l, dx, sharp), delta_l


def _pwl_bwd(dx, sharp, delta_l, wbar):
    H = _hess6(delta_l, dx)
    J = _invariants6(H)
    G = _gates(J, sharp)
    g1, g2, g3 = (t[3] for t in G)
    a = (wbar * g2 * g3, wbar * g1 * g3, wbar * g1 * g2)
    n = delta_l.size
    gJ = []
    for (x, sg, r, _), a_i in zip(G, a):
        u = sg * x / (sharp * r)
        t = a_i * jnp.exp(-0.5 * u * u) * (0.3989422804014327 * sg / (sharp * r))     # a_i phi(u) du/dx (direct)
        gJ.append(t - x * (jnp.sum(t * x) / (n * r * (r - 1e-300))))                 # the rms = sqrt(mean x^2) term
    gJ1, gJ2, gJ3 = gJ
    h00, h11, h22, h01, h02, h12 = H
    J1 = J[0]
    gH = (gJ1 + gJ2 * (J1 - h00) + gJ3 * (h11 * h22 - h12 ** 2),
          gJ1 + gJ2 * (J1 - h11) + gJ3 * (h00 * h22 - h02 ** 2),
          gJ1 + gJ2 * (J1 - h22) + gJ3 * (h00 * h11 - h01 ** 2),
          -2.0 * gJ2 * h01 + 2.0 * gJ3 * (h02 * h12 - h01 * h22),
          -2.0 * gJ2 * h02 + 2.0 * gJ3 * (h01 * h12 - h11 * h02),
          -2.0 * gJ2 * h12 + 2.0 * gJ3 * (h01 * h02 - h00 * h12))
    tr = jax.linear_transpose(lambda f: _hess6(f, dx), delta_l)
    return (tr(gH)[0],)


_peak_weight_hessian_lean.defvjp(_pwl_fwd, _pwl_bwd)


def peak_weight(delta_l, dx, mode="hessian", sharp=1.0):
    """A smooth, invariant-based PEAKNESS weight in `[0, 1]` for the level-`l` smoothed field.

    AMENDMENT to v3 sec 3.5, opened by measurement. Secs 4.2-4.5 localise the S1 failure to the
    mean-shift's DESTINATION: it correctly walks to the local maximum of `[p_l]_l`, and that
    maximum is a filament ridge rather than the proto-halo. `p_l` is a THRESHOLD statistic -- it is
    high wherever `delta_l > B_l`, which is a connected ridge region -- whereas a proto-halo is a
    PEAK. This supplies the missing peak condition, smoothly.

    `mode="lap"` uses `-J1 = -lap(delta_l)` alone (one stencil, cheapest);
    `mode="hessian"` uses all three invariants, which is what actually separates a ridge from a
    peak (a ridge has `J1 < 0` too).

    Gated with the same probit the rest of the model uses, so the result is C^inf. The scale of
    each invariant is taken from that invariant's own rms ON THIS LEVEL: the invariants carry
    different dimensions (`dx^-2`, `dx^-4`, `dx^-6`) and their magnitudes run over orders of
    magnitude across the ladder, so a fixed absolute scale would silently mean something different
    at every level. This is a NORMALISATION of a model component, not a threshold in an acceptance
    test -- the distinction this project's own skewness-floor lesson turns on.

    **Originally written for the CENTROID only; that is NOT how it is now used, and the change
    was made on measurement.** The first intent was to steer the mean-shift walk, leaving the
    deposit weight alone. But the same measurement that retired the centroid (sec 12) retired
    that plan with it: under `HS_CENTROID=raw` there is no walk left to steer. What the S2
    head-to-head actually does is multiply the DEPOSIT WEIGHT, `w_l = p_l * peak_weight(delta_l)`.

    Why that is legitimate, stated precisely because the distinction is easy to get wrong:

    * the PROBABILITIES are untouched, so the S0.6 closure identity
      `sum_l p_l + prod_l (1-g_l) = 1` still holds exactly -- `peak_weight` never enters
      `first_crossing_iter`, only what each level deposits once `p_l` is known;
    * the TOTAL DEPOSITED WEIGHT per level is genuinely reduced, and is no longer `sum p_l`. For
      the S2 fit this costs nothing -- each collapse operator carries a free coefficient, so any
      per-level CONSTANT rescale is absorbed exactly, and only the k-dependence the peak condition
      introduces can carry information. It is NOT free for anything that reads the deposited
      weight as a mass, which is why S3.1 (mass function) must be judged on the unweighted model.

    Measured outcome: this is what brings the mass ranges reaching below the ladder inside S2b
    (sec 15). `J2` and `J3` are genuinely new local invariants -- HEFT's own `O_lap` is `J1` and
    nothing else -- so the mechanism is not merely a reweighting of information the basis already
    had.
    """
    if mode == "hessian" and _PEAK_VJP:
        return _peak_weight_hessian_lean(delta_l, float(dx), float(sharp))
    J1, J2, J3 = hessian_invariants(delta_l, dx)
    def gate(x, sign):
        rms = jnp.sqrt(jnp.mean(x ** 2)) + 1e-300
        return jax.scipy.special.ndtr(sign * x / (sharp * rms))
    w = gate(J1, -1.0)
    if mode == "hessian":
        w = w * gate(J2, +1.0) * gate(J3, -1.0)
    elif mode != "lap":
        raise ValueError(mode)
    return w


def vnorm_weight(p_l, c_l, sigma, dx, eps_n=1.0):
    """v3 sec 12 V-norm: self-normalised core counting, `p_l -> p_l / (eps_N + N_K,l c_l)` with
    `N_K,l = (2 pi)^{3/2} sigma_l^3 / dx^3` the effective cell count of the level's own kernel.

    `N_K,l c_l` is the total first-crossing probability within one kernel volume, i.e. how many
    objects the core would otherwise be counted as; dividing by it makes each core sum to about
    one object whatever its size. `eps_N = 1` softens core birth so the map stays smooth as a core
    appears (a hard normalisation would divide by something arbitrarily small).

    OPENED BY MEASUREMENT, not by preference: v3 sec 12 gates this variant behind
    "`CV^2 > 0.2` in any core mass bin AND S2b missed or marginal", and S3.4 measures
    `CV^2 = 0.545 / 0.297 / 0.173` while S2b is missed on T_all and T13.

    Essentially free: `c_l` is already formed by the mean-shift step.
    """
    n_k = (2.0 * onp.pi) ** 1.5 * sigma ** 3 / dx ** 3
    return p_l / (eps_n + n_k * c_l)


# =================================================================================================
# sec 3.2 -- mass labels by variance matching
# =================================================================================================
def _tophat_window(x):
    x = onp.asarray(x, dtype=float)
    small = x < 1e-4
    xs = onp.where(small, 1.0, x)
    w = 3.0 * (onp.sin(xs) - xs * onp.cos(xs)) / xs ** 3
    return onp.where(small, 1.0 - x ** 2 / 10.0, w)


def sigma2_tophat(R, p_lin_fn, k_min=1e-4, k_max=2e2, n_k=4096):
    """`sigma^2_TH(R) = int P_lin(k) |W_TH(kR)|^2 k^2 dk / (2 pi^2)`."""
    k = onp.geomspace(k_min, k_max, n_k)
    integ = p_lin_fn(k) * _tophat_window(k * onp.atleast_1d(R)[:, None] if onp.ndim(R) else k * R) ** 2
    integ = integ * k ** 2
    return onp.trapezoid(integ, k, axis=-1) / (2.0 * onp.pi ** 2)


def mass_from_radius(R, rho_bar):
    return (4.0 / 3.0) * onp.pi * rho_bar * onp.asarray(R, dtype=float) ** 3


def radius_from_mass(M, rho_bar):
    return (3.0 * onp.asarray(M, dtype=float) / (4.0 * onp.pi * rho_bar)) ** (1.0 / 3.0)


def mass_for_variance(S_target, p_lin_fn, rho_bar, R_lo=0.05, R_hi=60.0, n_R=600):
    """`M_l` = the mass at which the TOP-HAT linear variance equals `S_l` (v3 sec 3.2).

    Monotone in `R`, so a log-grid plus monotone interpolation is exact enough and needs no
    root-find. This is a SETUP quantity, outside the differentiated path (sec 14's ban on
    root-finds is about the gradient path); it is nonetheless implemented without one.
    """
    R = onp.geomspace(R_lo, R_hi, n_R)
    s2 = onp.array([sigma2_tophat(r, p_lin_fn) for r in R])
    order = onp.argsort(s2)           # sigma^2 decreases with R, so sort ascending for interp
    R_of_s2 = onp.interp(onp.atleast_1d(S_target), s2[order], R[order])
    M = mass_from_radius(R_of_s2, rho_bar)
    return (M if onp.ndim(S_target) else float(M[0])), (R_of_s2 if onp.ndim(S_target) else float(R_of_s2[0]))


def unresolved_variance(sigma_l, p_lin_fn, k_nyq, n_k=2048, k_max_factor=40.0):
    """`S_unres,l = int_{outside the grid Nyquist CUBE} P_lin(k) exp(-k^2 sigma_l^2) d^3k/(2 pi)^3`.

    Done as the difference between the full isotropic integral and the part inside the cube, the
    latter by direct 3-D quadrature on a Cartesian grid -- the cube, not a sphere, because that is
    what a rectangular FFT grid actually resolves.
    """
    k = onp.geomspace(1e-4, k_max_factor * k_nyq, n_k)
    full = onp.trapezoid(p_lin_fn(k) * onp.exp(-k ** 2 * sigma_l ** 2) * k ** 2, k) / (2 * onp.pi ** 2)
    n1 = 192
    ax = (onp.arange(n1) + 0.5) * k_nyq / n1
    KX, KY, KZ = onp.meshgrid(ax, ax, ax, indexing="ij")
    KK = onp.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)
    dk = k_nyq / n1
    inside = 8.0 * onp.sum(p_lin_fn(KK) * onp.exp(-KK ** 2 * sigma_l ** 2)) * dk ** 3 / (2 * onp.pi) ** 3
    return max(full - inside, 0.0)


def resolved_variance_analytic(ladder, index, res, boxsize, p_lin_fn):
    """`S_res,l` from the analytic sum over grid modes with the EXACT discrete transfer function
    (the C2 cross-check against the measured `Var[delta_l]`)."""
    k1 = 2.0 * onp.pi * onp.fft.fftfreq(res, d=boxsize / res)
    kx = k1.reshape(-1, 1, 1)
    ky = k1.reshape(1, -1, 1)
    kz = k1.reshape(1, 1, -1)
    kk = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    resp = level_response(ladder, index, (kx, ky, kz))
    P = onp.where(kk > 0, p_lin_fn(onp.where(kk > 0, kk, 1.0)), 0.0)
    return float(onp.sum(P * resp ** 2) / boxsize ** 3)


# =================================================================================================
# sec 3.6 -- the operators
# =================================================================================================
def _deposit(pos, weight, res, boxsize, worder=3, mesh=None):
    from discodj.core.scatter_and_gather import scatter
    n = pos.shape[0]
    if mesh is None:
        mesh = jnp.zeros((res,) * 3, dtype=pos.dtype)
    return scatter(mesh, pos, n, res, boxsize, dtype_num=64, worder=worder,
                   weight=weight.reshape(-1, 1))


@dataclasses.dataclass(frozen=True)
class SurrogateConfig:
    ladder: Ladder
    B: dict                 # level index -> barrier value
    tau: dict               # level index -> gate width
    sigma_v_mpch: dict = None   # level index -> LOS dispersion length (redshift space only)
    active: tuple = None    # level indices to build operators for (default: all)
    # "raw" is the MEASURED default (see below); "v1"/"v2" are kept so the ablation stays one
    # switch and so a future use-case that needs object POSITIONS can still ask for a centroid.
    centroid: str = "raw"
    moment: str = "exact"   # "exact" (the discrete first moment) | "grad" (v3 sec 3.5's form)
    eps_c: float = 1e-12
    worder: int = 3
    n_q_fog: int = 5        # Gauss-Hermite nodes for the per-level FoG kernel
    checkpoint: bool = True


def level_body(p_l, psi_l0, psi_l1, psi_l2, sigma, dx, n_dec, res_fine, boxsize,
               moment="exact", eps_c=1e-12, centroid="raw"):
    """`(p_l, Psi_l) -> (pos, weight)` for ONE level: the whole per-level nonlinearity in one
    function, so a caller can wrap it in `jax.checkpoint` (v3 sec 4) with a single call.

    `centroid` selects what the level deposits at, and the default is `"raw"` ON MEASUREMENT:

      "raw"  `q + Psi`     -- the full PM displacement, the SAME positions at every level
      "v1"   `q + Psi_l`   -- the level-smoothed displacement, no centroid step
      "v2"   `q + Psi_l + (I + G_l) dq_l` -- v3 sec 3.5 as written

    v3 sec 3.5 prescribes `"v2"`. Measured, `"raw"` beats both alternatives on every target and at
    every `k` point of the S2b gate, and recovers T14's pass outright; `"v2"` in turn does not
    beat plain `q + Psi` on halo POSITIONS at any mean-shift bandwidth. So the two most expensive
    pieces of the construction -- the three exact-first-moment cascades per level, and the
    separate per-level cascade of `Psi` -- are also the two that were costing accuracy.

    Under `"raw"` every level deposits at the same positions, so a caller can replace `M`
    separate scatters by ONE shared-stencil multi-channel scatter
    (`hyppm.paint_scatter.scatter_multi`), which is a further structural saving rather than a
    tuned one.

    THIS IS A PRECONDITION, NOT AN OPTIMISATION. Without per-level rematerialisation the ladder
    is one unrolled graph -- ten levels, each a cascade of up to ~40 three-tap passes carrying `c`
    plus a first-moment field per axis, plus ten deposits and their VJPs -- and reverse mode keeps
    every intermediate live. Measured at RES=128: the gradient never reaches execution, failing
    inside cuFFT's own scratch allocator on a 40 GiB A100 under both the BFC and `platform`
    allocators. The smoothing passes are self-adjoint so they store no activations; only the
    nonlinearities come back, which is exactly what recomputation is cheap for.

    `sigma`, `dx`, `n_dec` must be STATIC under `jax.checkpoint`/`jax.jit` -- `sigma` and `dx` set
    the pass count, which is a Python loop bound. Passing them as traced values reproduces this
    project's own standing "a schedule resolved inside a traced function makes that function
    un-jit-able" trap verbatim.
    """
    psi_l = (psi_l0, psi_l1, psi_l2)
    q1 = jnp.arange(res_fine) * (boxsize / res_fine)
    if centroid in ("raw", "v1"):
        cols = []
        for i in range(3):
            # "v1" receives the LEVEL-smoothed Psi, which lives on the level's own (possibly
            # decimated) grid and must be prolonged; "raw" receives the full fine-grid Psi and
            # must not be. The weight is prolonged in both cases -- `p_l` is always on the level's
            # own grid. Getting this asymmetry wrong is a silent shape mismatch at level 9.
            xi = prolong(psi_l[i], n_dec) if (n_dec and centroid == "v1") else psi_l[i]
            shape = [1, 1, 1]
            shape[i] = res_fine
            cols.append((q1.reshape(shape) + xi).reshape(-1))
        w = p_l if not n_dec else prolong(p_l, n_dec) / (8.0 ** n_dec)
        return jnp.stack(cols, axis=-1), w.reshape(-1)
    dq = []
    for ax in range(3):
        if moment == "exact":
            c_l, num = _exact_first_moment_axis(p_l, sigma, dx, ax)
        else:
            c_l = smooth_to_sigma(p_l, sigma, dx)
            num = sigma ** 2 * _central_diff(c_l, dx, ax)
        dq.append(jnp.where(c_l > 0, num / jnp.where(c_l > 0, c_l + eps_c, 1.0), 0.0))
    cols = []
    for i in range(3):
        xi = psi_l[i] + dq[i] + sum(_central_diff(psi_l[i], dx, j) * dq[j] for j in range(3))
        if n_dec:
            xi = prolong(xi, n_dec)
        shape = [1, 1, 1]
        shape[i] = res_fine
        cols.append((q1.reshape(shape) + xi).reshape(-1))
    w = p_l if not n_dec else prolong(p_l, n_dec) / (8.0 ** n_dec)
    return jnp.stack(cols, axis=-1), w.reshape(-1)


_CKPT_LEVEL_BODY = jax.checkpoint(level_body, static_argnums=(4, 5, 6, 7, 8, 9, 10, 11))


def surrogate_operators(delta_L, psi_pm, boxsize, res_deposit, cfg, los_hat=None, v_par=None,
                        return_diagnostics=False):
    """Build `{level: O_l}` on the `res_deposit` Eulerian mesh (v3 sec 3.6).

    delta_L   (res,)*3        linear density at the target redshift, the project's growth convention
    psi_pm    (res,)*3 + (3,) the FULL PM displacement, Lagrangian-indexed
    v_par     (res,)*3        optional LOS velocity ALREADY in comoving Mpc/h, cascaded per level
                              and added along `los_hat` -- redshift space

    Traceable in `delta_L` and `psi_pm`. The only non-smooth element anywhere is the deposit
    kernel, which is C^1 (v3 sec 3.8).
    """
    ladder = cfg.ladder
    active = cfg.active if cfg.active is not None else ladder.indices
    res_fine = ladder.res_fine
    totals = survival_totals(delta_L, ladder, cfg.B, cfg.tau)
    # "raw" deposits every level at `q + Psi`, so the per-level Psi cascade -- a SEPARATE cascade
    # from delta_L's, and one of the two expensive pieces the measurement retired -- is skipped.
    psi_iters = (None if cfg.centroid == "raw"
                 else [cascade_iter(psi_pm[..., a], ladder) for a in range(3)])
    v_iter = cascade_iter(v_par, ladder) if v_par is not None else None
    body = _CKPT_LEVEL_BODY if cfg.checkpoint else level_body

    out, diag = {}, {}
    for lv, p_l, _ in first_crossing_iter(delta_L, ladder, cfg.B, cfg.tau, totals):
        psi_l = ([psi_pm[..., 0], psi_pm[..., 1], psi_pm[..., 2]] if psi_iters is None
                 else [next(it)[1] for it in psi_iters])
        v_l = next(v_iter)[1] if v_iter is not None else None
        if lv.index not in active:
            continue
        pos, w = body(p_l, psi_l[0], psi_l[1], psi_l[2], lv.sigma, ladder.dx_at(lv.n_dec),
                      lv.n_dec, res_fine, boxsize, cfg.moment, cfg.eps_c, cfg.centroid)
        if v_l is not None:
            vv = v_l if not lv.n_dec else prolong(v_l, lv.n_dec)
            pos = pos + vv.reshape(-1, 1) * jnp.asarray(los_hat).reshape(1, 3)
        sig_v = None if cfg.sigma_v_mpch is None else cfg.sigma_v_mpch.get(lv.index)
        out[lv.index] = _deposit_level(pos, w, res_deposit, boxsize, cfg.worder, sig_v,
                                       los_hat, cfg.n_q_fog)
        if return_diagnostics:
            diag[lv.index] = dict(p_sum=float(jnp.sum(w)))
    if return_diagnostics:
        diag["no_collapse"] = float(jnp.mean(no_collapse_probability(totals)))
        return out, diag
    return out


def decimate_n(field, n):
    for _ in range(n):
        field = decimate(field)
    return field


def _deposit_level(pos, weight, res, boxsize, worder, sigma_v_mpch, los_hat, n_q):
    """Deposit one level. In redshift space the kernel is the ordinary C^1 deposit convolved
    along the line of sight with a Gaussian of width `sigma_v(M_l)/(aH)`, applied by
    Gauss-Hermite quadrature (v3 sec 3.6) -- the level's dispersion is a CONSTANT per level, so
    the exact cell-integrated stencil the per-particle path needs is not required here.
    """
    if sigma_v_mpch is None or sigma_v_mpch <= 0.0:
        return _deposit(pos, weight, res, boxsize, worder)
    t, w = onp.polynomial.hermite.hermgauss(n_q)
    w = w / onp.sqrt(onp.pi)
    n_hat = jnp.asarray(los_hat, dtype=pos.dtype).reshape(1, 3)
    mesh = jnp.zeros((res,) * 3, dtype=pos.dtype)
    for ti, wi in zip(t, w):
        shifted = pos + (onp.sqrt(2.0) * sigma_v_mpch * ti) * n_hat
        mesh = _deposit(shifted, weight * wi, res, boxsize, worder, mesh=mesh)
    return mesh


def sigma_v_evrard(M, a=1.0, E_a=1.0, sigma_dm15=1082.9, alpha=0.3361):
    """Evrard et al. (2008) virial scaling `sigma_v = sigma_15 [ h(z) M / 1e15 ]^alpha`, km/s."""
    return sigma_dm15 * (E_a * onp.asarray(M, dtype=float) / 1e15) ** alpha
