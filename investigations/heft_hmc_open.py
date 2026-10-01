"""HMC over the initial phases with a survey window on the NON-PERIODIC forward model.
The prior domain is a periodic SUPER-BOX (`HH_BOX`, `HH_RES`); the observed footprint is a CUBE of
`HO_NC` cells at `HO_ORIGIN` inside it, and its galaxies are predicted by `hyppm.chunked.run_chunk`
(open boundaries, `HO_BUF` cells of buffer, 2LPT ghosts from the super-box field on a ghost mesh
decimated by `HO_GF`, particle-inflow BC) -- the IC outside the footprint enters ONLY through the
ghost potential and the buffer, never through a periodic image. The likelihood is a plain
real-space Gaussian on the footprint voxels (`N^-1 = n_bar dx^3`, ATLAS convention, no taper unless
`HO_TAPER=1`). `HW_START=truth`: the chain starts at the TRUTH inside the footprint and a prior
draw outside. Profiles are per shell of (signed, Chebyshev) distance from the footprint faces, and
the Fisher probes are banded by that distance too. Everything else is `heft_hmc_phases.py`.

Below: the original runner's docstring.

HMC posterior over the INITIAL PHASES of a periodic box, given RSD galaxies through the HEFT
forward model -- the single-box success (`heft_smooth_ns_movie.py`, LADDER_RESULTS.md secs 9-11,
`L = 250 Mpc/h`, `RES = 128`, `N_s = 8`) turned from a MAP into a sampler.

    stage 0   the success's own forward, prior, mock and noise (same RNG seeds, same objective)
    stage 1   MAP: warm start from the success's final iterate (`HH_MAP_INIT`), then L-BFGS at the
              FINAL objective (`s = N_s`, band open to the axis Nyquist) -- the "MAP fit"
    stage 2   the mass matrix: the shell-wise likelihood Fisher measured AT THE MAP (Rademacher
              probes, central differences), `M(k) = 1 + F(k)` -- the posterior's own diagonal
              curvature in whitened coordinates, log-log interpolated onto the rfft grid
    stage 3   HMC: leapfrog with kinetic energy `p^T M^-1 p / 2` (diagonal in k), momentum drawn
              from `N(0, M)`, step size adapted by dual averaging to a target acceptance during a
              warm-up, then FROZEN for the sampling phase; trajectory length jittered

COORDINATES. The chain runs on the real-space whitened field `s` (`RES^3` real numbers, one unit
of prior variance per cell, `log_prior(s) = -sum (s - mean s)^2 / 2`, mean mode decoupled), with
`delta_L = irfftn(rfftn(s) sqrt(P_lin(k)/dx^3))` -- the convention `whitened_fourier_coords.py`
settled for the HMC track (the FIX recorded in CLAUDE.md: unit variance in REAL space), rebuilt
here on the HEFT track's own `P_lin` (`heft_prior.build_p_lin_grid`, Quijote cosmology) so the
prior is IDENTICAL to the success's `build_whitening_heft` prior (verified at start-up:
`-2 log_prior / N` agrees for the same field). A real parametrization is what makes momentum
draws, kinetic energy and detailed balance trivially correct; the MAP track's complex rfft
coordinates need the `conj(g)` rule and a Hermitian-symmetric momentum, neither of which buys
anything here.

THE MASS MATRIX IS THE PRECONDITIONER THAT MADE THE MAP WORK, measured the same way (the
success's `build_mass_for_config`), but at the MAP rather than at the truth -- the ATLAS chain's
own lesson (ATLAS_WIENER_WARMSTART.md sec 15): calibrate where the chain lives. For a curvature
diagonal in `k` a probe `v` supported on one shell with `|v| = 1` gives `v.H.v = lambda(shell)`
exactly (Parseval), so the measured `F` IS the per-mode likelihood curvature in these units and
`M = 1 + F` is the posterior's.

Standing rules honoured: the absolute calibration checks at start-up (sigma_8 of the truth
against the grid's own band-limited prediction; skewness/max of the evolved galaxy field); the
directional-derivative gradient check (`HH_CHECK=1`); shell-aggregate-first spectral statistics.

Usage:
    HH_RES=128 HH_BOX=250 HH_MAP_INIT=/pscratch/.../smooth_ns_movie_tslavedfull_rs/frames.npz \
        HH_ITERS=300 HH_WARM=30 HH_NLEAP=10 HH_TAG=res128 python3 heft_hmc_phases.py
    HH_RES=32 HH_MAP_ITERS=10 HH_ITERS=6 HH_WARM=3 HH_NLEAP=4 HH_CHECK=1 HH_TAG=smoke32 ...
Env: HH_NS (8), HH_NBAR (3e-4), HH_EFOLDS (0 = the success's full elapsed-time substep budget;
     > 0 = Option A: tau at the box fundamental and a fixed e-fold budget per step),
     HH_MAP_ITERS (40), HH_EPS0 (0.2), HH_TARGET (0.7), HH_SEED (0), HH_WALL (chain wall budget,
     s), HH_PROBE (1 = build, check, time one gradient, exit), HH_SAVE_EVERY (1).
Outputs: `$PSCRATCH/hyppm_runs/hmc_phases_<TAG>/` -- `history.json`, `meta.json` + `frames.npz`
(house format plus `ic*`/`icm*`/`m*` running-mean slices), `samples/dL3d_NNNN.npy` (accepted
states), `dL_{true,map,mean,std}.npy`, `late_{true,map,mean}.npy`, `mass_hat.npy`, `s_final.npy`.

SURVEY WINDOW (`HH_WIN=1`). The ATLAS convention (`~/ATLAS/cg_wiener_design.md` sec 1.1): the
data are the galaxy field in the footprint, the noise is diagonal in real space with per-voxel
inverse variance `N^-1(x) = n_bar(x) dx^3` (the expected count per voxel), and the mask enters
ONLY through `N^-1 -> 0` outside the footprint -- no separate mask logic anywhere, the solution
there is pure prior. Here `n_bar(x) = N_BAR W(x)`, `W = 1` for `x_axis < HW_FRAC L` (observed) and
`0` beyond (unobserved), so the likelihood is `nll = sum_x N^-1(x) (LP[M](x) - d(x))^2 / 2` with
`LP` the success's own factor-6 smoothstep taper at the axis Nyquist applied as a low-pass to the
model AND the data (in the all-ones window this is the `HH_WIN=0` Fourier objective exactly, by
Parseval). The same noise realization (rng 12345) as the full-window run, so the observed half's
data are IDENTICAL to that run's. The window edge is normal to `HW_AXIS` (default 0 = x), i.e. a
plane containing the LOS (axis 2): an angular survey edge, so no LOS kernel crosses it.

THE MASS MATRIX FOLLOWS THE WINDOW. A k-diagonal `M = 1 + F(k)` gives an unobserved-region mode
at `k ~ 0.1-0.3` (curvature ~ 1, since it moves no observed galaxy) a mass of 10-100, i.e. it
would mix 3-10x slower than the observed half's own unconstrained modes and the posterior mean
there would not converge in a run. `HW_MASS=sandwich` uses the likelihood Fisher's own structure,
`M = I + T W T` with `T = sqrt(F_obs(k))` (the shell Fisher measured with probes localized in the
footprint) -- exact sampling `p = xi_1 + T sqrt(W) xi_2`, `M^-1 p` by preconditioned CG with the
block preconditioner `P^-1 = W (1+F)^-1 W + (1-W)` (ATLAS's mean-noise Fourier diagonal,
split by region), fixed iteration counts so the leapfrog map stays deterministic, odd in `p` and
volume-preserving (any odd velocity function does; the accept uses `K = p.M^-1 p/2` from a
longer, tighter solve -- validated at start-up: symmetry, residuals, `2K/(N-1) = 1`).
REGIONAL MASS (`HW_MASS=regional`, the default after the first windowed run). The sandwich
`I + T W T` over-masses the UNOBSERVED side at low k: `T = sqrt(F)` is a k-space filter with gain
`~57` at `k = 0.04`, so it reaches across the edge and an unobserved-side low-k direction gets a
mass `~1 + F/4` (hundreds) although its curvature is only what the gravitational coupling gives.
MEASURED on the first run: the unobserved half's `k < 0.058` content was 94% self-correlated
across 160 iterations (frozen), `0.058-0.133` 41%. The regional mass puts the window OUTSIDE and
the k-filter INSIDE, with a Fisher measured separately per region by region-localized probes:
`M = I + B_o F_o B_o + B_u F_u B_u`, `B_o = sqrt(W)`, `B_u = sqrt(1-W)`, so an unobserved-side
mode never sees the footprint's Fisher. Exact draws `p = xi_1 + B_o sqrt(F_o) xi_2 + B_u sqrt(F_u)
xi_3`; PCG inverse with the matching block preconditioner (nearly exact away from the edge).
BLOCK UPDATES (`HW_BLOCK=1`, regional mass only). MEASURED: swapping a state's unobserved-side
`k < 0.058` content for the MAP's or the truth's costs thousands of nats -- the unobserved large
scales are locked to compensating modes near the edge inside the footprint (a narrow degenerate
valley), and moving along it is a slow collective motion at the `eps ~ 0.006` the stiff nonlinear
footprint directions allow. So every `HW_BLOCK_EVERY`-th iteration is an HMC move restricted to
the UNOBSERVED cells (momentum `p = (1-W)(xi_1 + B_u sqrt(F_u) xi_2)`, mass `(1-W) M (1-W)`, force
`(1-W) grad U`), a valid Gibbs-style component update with ITS OWN dual-averaged step size
(`HW_BLOCK_EPS0`, `HW_BLOCK_NLEAP`): nothing there enters the likelihood except through the smooth
gravitational coupling, so the restricted moves take much larger steps and explore the unobserved
side's conditional posterior quickly; the full updates still carry the valley motion.
Env: HW_AXIS (0), HW_FRAC (0.5), HW_EDGE (0 cells = hard edge), HW_MASS (regional|sandwich|diag),
HW_CG_V (150, velocity solves), HW_CG_K (250, kinetic-energy solves) -- MEASURED at RES=128:
50 velocity iterations leave a 1% residual and the leapfrog then integrates a kinetic term that
differs from the exact one by up to |r|^2 |p|^2 ~ 200 nats, so dH swung +-20-160 even at
eps = 0.001; 150 iterations (residual ~2e-7) cost 4 s per 30-step trajectory; HW_START (draw: the chain
starts at the windowed MAP in the footprint and at an INDEPENDENT prior draw outside it, so a
posterior mean -> 0 there is mixing, not the start; map: start at the MAP everywhere),
HW_DRAW_SEED (11), HW_START_SMOOTH (3 cells, edge of the MAP-init window).
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("SMOOTH_RES", os.environ.get("HH_RES", "128"))
os.environ.setdefault("SMOOTH_BOXSIZE", os.environ.get("HH_BOX", "250.0"))

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
jax.config.update("jax_compilation_cache_dir", "/pscratch/sd/c/cjacobus/jax_cache")
jax.config.update("jax_persistent_cache_min_compile_time_secs", 3)
import jax.numpy as jnp

from hyppm.inference import heft_common as hc
from hyppm import hyperbolic, driver, calibration as cal
from hyppm.inference.heft_rsd_forward import build_q_grid, LOS, CS, WORDER
from hyppm.inference.heft_prior import build_whitening_heft, build_p_lin_grid
from hyppm.inference.heft_p3_1_map import rAcosdphi_by_kshell, summarize_r, backtracking_step
from hyppm.inference.heft_p3_1_map_improve import hermitian_weight, smoothstep_taper
from hyppm.inference.heft_p3_1_bias_vs_phase import ARMS, med_abs_dphi
from hyppm.inference.heft_operators_jax import build_operators_jax, OPERATOR_NAMES
from hyppm.ic.local_2lpt import fft_2lpt_psi1
from hyppm.inference.heft_common import wrap_pm_diff
from hyppm.paint import deposit_plain, build_los_svd_basis, deposit_los_svd_multi
from hyppm.paint_fused_scan import deposit_los_fused_scan
from hyppm.dispersion import sigma_v_lagrangian
import dataclasses
from discodj.core.scatter_and_gather import scatter
from hyppm import bullfrog, kernelsplit
from hyppm.inference.fisher_mass_matrix_lib import build_mass_hat

RES = int(os.environ.get("HH_RES", 128))
BOX = float(os.environ.get("HH_BOX", 250.0))
N_S = int(os.environ.get("HH_NS", 8))
N_BAR = float(os.environ.get("HH_NBAR", 3.0e-4))
EFOLDS = float(os.environ.get("HH_EFOLDS", 0.0))
WIN = bool(int(os.environ.get("HH_WIN", "0")))
HW_AXIS = int(os.environ.get("HW_AXIS", 0))
HW_FRAC = float(os.environ.get("HW_FRAC", 0.5))
HW_EDGE = float(os.environ.get("HW_EDGE", 0.0))
HW_MASS = os.environ.get("HW_MASS", "regional")
HW_CG_V = int(os.environ.get("HW_CG_V", 150))
HW_CG_K = int(os.environ.get("HW_CG_K", 250))
HW_START = os.environ.get("HW_START", "draw")
HW_DRAW_SEED = int(os.environ.get("HW_DRAW_SEED", 11))
HW_START_SMOOTH = float(os.environ.get("HW_START_SMOOTH", 3.0))
HW_INIT_MASK = bool(int(os.environ.get("HW_INIT_MASK", "1")))   # 0: HH_MAP_INIT is already windowed
HW_BLOCK = bool(int(os.environ.get("HW_BLOCK", "0")))        # alternate full and unobserved-block HMC updates
HW_BLOCK_EVERY = int(os.environ.get("HW_BLOCK_EVERY", 2))    # every k-th iteration is a block update
HW_BLOCK_NLEAP = int(os.environ.get("HW_BLOCK_NLEAP", 10))
HW_BLOCK_EPS0 = float(os.environ.get("HW_BLOCK_EPS0", 0.3))
TAG = os.environ.get("HH_TAG", f"{'win' if WIN else 'res'}{RES}")
MAP_INIT = os.environ.get("HH_MAP_INIT", "")
MAP_ITERS = int(os.environ.get("HH_MAP_ITERS", 40))
N_LEAP = int(os.environ.get("HH_NLEAP", 10))
N_WARM = int(os.environ.get("HH_WARM", 30))
N_ITERS = int(os.environ.get("HH_ITERS", 200))
EPS0 = float(os.environ.get("HH_EPS0", 0.2))
TARGET_ACC = float(os.environ.get("HH_TARGET", 0.7))
SEED = int(os.environ.get("HH_SEED", 0))
WALL = float(os.environ.get("HH_WALL", 1e9))
PROBE = bool(int(os.environ.get("HH_PROBE", "0")))
CHECK = bool(int(os.environ.get("HH_CHECK", "1")))
SAVE_EVERY = int(os.environ.get("HH_SAVE_EVERY", 1))
DEPOSIT = os.environ.get("HH_DEPOSIT", "scan")      # "scan" (chunked, bounded memory) | "multi" (the success's)
DEP_CHUNKS = int(os.environ.get("HH_DEP_CHUNKS", 8))
OUT = Path(f"/pscratch/sd/c/cjacobus/hyppm_runs/hmc_phases_{TAG}")
(OUT / "samples").mkdir(parents=True, exist_ok=True)

TRUE_BIAS = ARMS["full"]
TRUE_DISP = dict(sigma0_kms=300.0, c1=0.6, c2=0.2, cs=0.15)
DX = BOX / RES
R_L = 2.0 * DX
LAM = onp.pi / R_L
TAPER_W = 6.0
K_CORNER = onp.pi * RES / BOX                     # axis Nyquist: the success's final band
N_CELLS = max(4, int(round(24 * 1.953125 / DX)))  # the success's LOS kernel extent, physical
SHAPE = (RES,) * 3
N_DOF = RES ** 3
PROF_SMOOTH = 2.0                                  # cells: the smoothed x-profile's Gaussian sigma

# ---- open-chunk geometry (the footprint cube and its buffer inside the periodic super-box)
NC = int(os.environ.get("HO_NC", RES // 2))                       # footprint cube side, cells
BUF = int(os.environ.get("HO_BUF", max(N_CELLS + 1, 13 if DX < 4.0 else N_CELLS + 1)))
GF = int(os.environ.get("HO_GF", 1))                              # ghost-mesh decimation
ORIGIN = int(os.environ.get("HO_ORIGIN", (RES - NC) // 2))        # same on every axis
HO_TAPER = bool(int(os.environ.get("HO_TAPER", "0")))
HO_FAR_BLOCK = bool(int(os.environ.get("HO_FAR_BLOCK", "0")))   # every 2nd block update moves ONLY the far cells
HO_FAR_NLEAP = int(os.environ.get("HO_FAR_NLEAP", 20))
HO_FAR_EPS0 = float(os.environ.get("HO_FAR_EPS0", 0.1))
assert RES % NC == 0, "HO_NC must divide HH_RES (chunk_infer_openbc tiles the box)"
assert BUF > N_CELLS, f"buffer {BUF} cells must exceed the LOS kernel half-extent {N_CELLS}"
os.environ["CO_BOX"] = str(BOX); os.environ["CO_RES"] = str(RES)
os.environ["CO_NCHUNK"] = str(RES // NC); os.environ["CO_BUF"] = str(BUF)
os.environ["CO_GHOST_FACTOR"] = str(GF); os.environ.setdefault("CO_CORRECTION", "0")
import chunk_infer_openbc as CO
from hyppm.inference import smooth_step_schedule as SS
from hyppm import chunked
assert CO.NC == NC and CO.BUF == BUF and CO.RES_G == RES and abs(CO.BOX - BOX) < 1e-9
NL, BOX_L, RES_GH, DX_GH = CO.NL, CO.BOX_L, CO.RES_GH, CO.DX_GH
OUT = Path(f"/pscratch/sd/c/cjacobus/hyppm_runs/hmc_open_{TAG}")
(OUT / "samples").mkdir(parents=True, exist_ok=True)


def _dist_map():
    """Signed Chebyshev distance (cells) of every cell from the footprint cube's faces, periodic:
    -1 for the face layer inside, -2 next, ...; +1 for the first layer outside, +2, ... ."""
    i = onp.arange(RES)
    inside = (i >= ORIGIN) & (i < ORIGIN + NC)
    depth = onp.where(inside, onp.minimum(i - ORIGIN, ORIGIN + NC - 1 - i), 0)
    out1 = onp.minimum((ORIGIN - i) % RES, (i - (ORIGIN + NC - 1)) % RES)   # 0 inside
    out1 = onp.where(inside, 0, out1)
    D, O = onp.meshgrid(depth, depth, depth, indexing="ij"), onp.meshgrid(out1, out1, out1, indexing="ij")
    dout = onp.maximum(onp.maximum(O[0], O[1]), O[2])
    din = onp.minimum(onp.minimum(D[0], D[1]), D[2])
    return onp.where(dout > 0, dout, -(din + 1)).astype(onp.int64)


DIST = _dist_map()
DIST_VALUES = [int(v) for v in onp.unique(DIST)]


def window_profile(edge_cells):
    """1-D profile along ONE axis of the footprint cube: 1 for cell centres in [ORIGIN, ORIGIN+NC),
    0 outside, a smoothstep over `edge_cells` at both faces. The 3-D window is its outer product."""
    x = onp.arange(RES) + 0.5

    def rise(lo):
        if edge_cells <= 0:
            return (x >= lo).astype(onp.float64)
        t = onp.clip((x - lo) / edge_cells + 0.5, 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    return rise(ORIGIN) * (1.0 - rise(ORIGIN + NC))


def window_3d(w1):
    return w1[:, None, None] * w1[None, :, None] * w1[None, None, :]


def slab_profiles(a, ref, ref_s, smooth):
    """Per DISTANCE SHELL (signed Chebyshev distance from the footprint faces, `DIST_VALUES`)
    correlation and rms ratio of `a` against `ref`, native and after a `PROF_SMOOTH`-cell Gaussian:
    the 'resolved structure vs distance from the survey edge' diagnostic. Aggregate first, ratio after."""
    out = {}
    for tag, x, r in (("", a, ref), ("s", smooth(a), ref_s)):
        xx = onp.bincount(DIST.ravel() - DIST.min(), weights=(x * x).ravel())
        rr = onp.bincount(DIST.ravel() - DIST.min(), weights=(r * r).ravel())
        xr = onp.bincount(DIST.ravel() - DIST.min(), weights=(x * r).ravel())
        keep = onp.bincount(DIST.ravel() - DIST.min()) > 0
        xx, rr, xr = xx[keep], rr[keep], xr[keep]
        out["prof_r" + tag] = [float(v) for v in xr / onp.sqrt(onp.maximum(xx * rr, 1e-300))]
        out["prof_a" + tag] = [float(v) for v in onp.sqrt(xx / onp.maximum(rr, 1e-300))]
    return out


# ---------------------------------------------------------------------------------------------
# the forward: `heft_smooth_ns_movie.make_forward_at_s` at fixed `s = N_S`, transcribed with
# the substep budget as an explicit parameter (`EFOLDS = 0` reproduces it exactly)
# ---------------------------------------------------------------------------------------------
def option_a(cosmo):
    """Option A: `tau` critical at the LOCAL mesh's lowest Dirichlet mode; `m` from `EFOLDS`."""
    k_min = onp.sqrt(3.0) * onp.pi / ((NL + 1) * DX)
    tau = float(hyperbolic.critical_damping(CS, k_min))
    deta = float(hyperbolic.max_stable_deta(DX, CS, safety=0.9))
    m = int(onp.ceil(2.0 * max(EFOLDS, 5.0) / (tau * deta)))
    return tau, deta, m


def resolve_fixed(cosmo, s_val, deta, m):
    sd = SS.bullfrog_schedule_smooth(cosmo, hc.A_INI, 1.0, s_val, dtype_num=64, n_max=N_S)
    n = sd["n_steps"]
    return bullfrog.BullFrogSchedule(
        alpha=tuple(float(v) for v in sd["alpha"]), beta=tuple(float(v) for v in sd["beta"]),
        ddrift1=tuple(float(v) for v in sd["ddrift1"]),
        ddrift2=tuple(float(v) for v in sd["ddrift2"]),
        m_n=tuple(int(m) for _ in range(n)), deta_n=tuple(float(deta) for _ in range(n)),
        all_a=tuple(float(v) for v in sd["all_a"]), all_D=tuple(float(v) for v in sd["all_D"]))


def make_forward(cosmo):
    """The §27 chunk forward (`chunk_infer_rsd_smooth.make_core`) on ONE chunk -- the footprint cube
    plus its buffer -- with 2LPT ghosts from the super-box field, Option A's fixed relaxation budget,
    the HEFT weights and LOS-dispersion kernel from the super-box operators. Returns the core's
    redshift-space galaxy field EMBEDDED in a zero super-box array (the runner's whole-box shape),
    and with `with_real=True` the real-space one too."""
    q_loc, q_gh = CO.q_local_flat(), CO.q_ghost_flat()
    lo = ORIGIN - BUF
    gidx = chunked.build_ghost_idx(lo, lo + NL, lo, lo + NL, lo, lo + NL, CO.GF, RES_GH)
    tau, deta, m_fix = option_a(cosmo)
    sched = resolve_fixed(cosmo, float(N_S), deta, m_fix)
    growth = float(1.0 * cosmo.Dplusda(1.0))
    aH = 1.0 * 100.0 * float(cosmo.E(1.0))
    basis = [None]
    n = NL ** 3
    sl = (slice(BUF, BUF + NC),) * 3
    origin = (ORIGIN,) * 3

    def core(psi1_patch, W_patch, sig_patch, gp_ghost, with_real):
        x, _n, _b, _r, pi = chunked.run_chunk(
            cosmo, q_loc, psi1_patch.reshape(-1, 3), jnp.zeros((n, 3)),
            q_gh, gp_ghost.reshape(-1, 3), jnp.zeros((RES_GH ** 3, 3)),
            NL, BOX_L, DX, RES_GH, BOX, DX_GH,
            0, NL, 0, NL, 0, NL,
            hc.A_INI, 1.0, sched.n_steps, cs=CS, shell_width=CO.SHELL,
            chunk_size_local=CO.CHUNK_LOCAL, chunk_size_ghost=None, n_chunks_ghost=1,
            apply_correction=CO.APPLY_CORR, correction_coeffs=CO.CORR,
            warmstart_step0=CO.WS0, warmstart_per_step=0, use_checkpoint=True,
            schedule=sched, tau=tau, return_momentum=True, ghost_idx=gidx)
        w = W_patch.reshape(-1, 1)
        v_par = jnp.sum(pi * LOS, axis=-1, keepdims=True) * growth
        pos_s = x + v_par * LOS
        d_s = deposit_los_fused_scan(pos_s, w, sig_patch.reshape(-1), NL, BOX_L, basis[0],
                                     axis=2, chunk=CO.CHUNK_LOCAL)
        if not with_real:
            return d_s[sl]
        return d_s[sl], deposit_plain(x, w, NL, BOX_L, worder=3)[sl]

    def embed(c):
        return jax.lax.dynamic_update_slice(jnp.zeros(SHAPE), c, origin)

    def composite(d_hat, with_real=False):
        delta_L = jnp.fft.irfftn(d_hat, s=SHAPE)
        psi1 = fft_2lpt_psi1(delta_L, BOX)
        ops = jax.checkpoint(lambda d: build_operators_jax(d, BOX, LAM))(delta_L)
        W = sum(TRUE_BIAS[nm] * ops[nm] for nm in OPERATOR_NAMES)
        sig = sigma_v_lagrangian(ops, **TRUE_DISP) / aH
        gp_gh = psi1 if GF == 1 else fft_2lpt_psi1(CO.fourier_truncate(delta_L, RES_GH), BOX)
        if basis[0] is None:      # built ONCE, eagerly, from the truth's own sigma_x population
            sg = onp.asarray(jax.lax.stop_gradient(sig)).ravel()
            basis[0] = build_los_svd_basis(sg, DX, n_cells=N_CELLS, n_modes=5)
            print(f"    LOS SVD basis: n_cells={N_CELLS} (+-{N_CELLS*DX:.1f} Mpc/h), 5 modes; "
                  f"sigma_x median {onp.median(sg):.3f} Mpc/h ({onp.median(sg)/DX:.2f} cells), "
                  f"p99 {onp.percentile(sg, 99):.2f}, max {sg.max():.2f}", flush=True)
        out = core(CO.extract(psi1, origin), CO.extract(W, origin), CO.extract(sig, origin),
                   gp_gh, with_real)
        if not with_real:
            return embed(out)
        return embed(out[0]), embed(out[1])

    info = dict(tau=tau, m_n=[int(v) for v in sched.m_n], deta_n=[float(v) for v in sched.deta_n],
                n_steps=int(sched.n_steps), total_substeps=int(sum(sched.m_n)),
                efolds=max(EFOLDS, 5.0), loop="run_chunk", deposit="scan",
                nc=NC, buf=BUF, nl=NL, gf=GF, res_ghost=RES_GH, origin=ORIGIN,
                box_local=BOX_L, k_min=float(onp.sqrt(3.0) * onp.pi / ((NL + 1) * DX)))
    return composite, info


def main():
    t_all = time.time()
    cosmo = hc.build_cosmo()
    fwd, finfo = make_forward(cosmo)
    print(f"=== HMC over initial phases [{TAG}]: L={BOX:.0f} RES={RES} dx={DX:.4f} N_s={N_S} "
          f"substeps={finfo['total_substeps']} (m_n={finfo['m_n']}) tau={finfo['tau']:.5f} "
          f"efolds={EFOLDS:g} ===", flush=True)
    print(f"    GPU: {jax.devices()}", flush=True)

    # ---- whitening: real-space `s`, the HEFT track's own P_lin (identical prior to the success)
    p_lin, weight, kmag = build_p_lin_grid(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    kmag = onp.asarray(kmag)
    kpos = jnp.asarray(kmag > 0)
    sqrt_var = jnp.where(kpos, jnp.sqrt(jnp.where(kpos, p_lin, 1.0) / DX ** 3), 0.0)
    inv_sqrt_var = jnp.where(kpos, 1.0 / jnp.where(kpos, sqrt_var, 1.0), 0.0)
    w_H = jnp.asarray(hermitian_weight((RES, RES, RES // 2 + 1)))

    def s_to_dhat(s):
        return jnp.fft.rfftn(s) * sqrt_var

    def dhat_to_s(dhat):
        return jnp.fft.irfftn(dhat * inv_sqrt_var, s=SHAPE)

    def log_prior(s):
        return -0.5 * jnp.sum((s - jnp.mean(s)) ** 2)

    # ---- truth and mock: the success's own (heft_prior draw rng 0, noise rng 12345)
    s2x, x2s, log_prior_x, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    x_true = s2x(draw(onp.random.default_rng(0))).at[0, 0, 0].set(0.0)
    dhat_true = x2s(x_true)
    s_true = dhat_to_s(dhat_true)
    dL_true = onp.asarray(jnp.fft.irfftn(dhat_true, s=SHAPE))
    rt = float(jnp.max(jnp.abs(s_to_dhat(s_true) - dhat_true)) / jnp.max(jnp.abs(dhat_true)))
    print(f"    whitening: std(s_true)={float(jnp.std(s_true)):.4f}, -2 log_prior(s_true)/N="
          f"{-2*float(log_prior(s_true))/N_DOF:.4f} (success's x-space: "
          f"{-2*float(log_prior_x(x_true))/N_DOF:.4f}); round trip {rt:.1e}", flush=True)
    p_tgt = onp.where(kmag > 0, onp.asarray(p_lin), 0.0)
    cal.assert_linear_amplitude(dL_true, BOX, hc.QUIJOTE_COSMO_KWARGS["sigma8"],
                                label="truth delta_L", raise_on_fail=False, p_target_grid=p_tgt)

    t0 = time.time()
    d_clean, d_clean_real = jax.lax.stop_gradient(fwd(dhat_true, with_real=True))
    d_clean.block_until_ready()
    var_d = float(jnp.var(d_clean))
    noise_var = 1.0 / (N_BAR * DX ** 3)
    d_target = d_clean + jnp.asarray(onp.random.default_rng(12345).normal(
        scale=onp.sqrt(noise_var), size=d_clean.shape))
    D_data = jnp.fft.rfftn(d_target)
    m_real = onp.asarray(d_clean_real)
    print(f"    mock: one forward {time.time()-t0:.1f}s | var(delta_g^s)={var_d:.4e} | "
          f"noise_var={noise_var:.4e} (rms noise/signal {onp.sqrt(noise_var/var_d):.2f})",
          flush=True)
    cal.assert_evolved_is_nonlinear(m_real / max(m_real.mean(), 1e-30) - 1.0,
                                    label="real-space galaxy field (bias-weighted)",
                                    raise_on_fail=False, p_target_grid=p_tgt, boxsize=BOX)

    # ---- the objective: the success's FINAL objective (s = N_s, band open to the axis Nyquist)
    norm_ll = 1.0 / (N_DOF * noise_var)
    taper = smoothstep_taper(kmag, K_CORNER, TAPER_W) if HO_TAPER else onp.ones_like(kmag)
    Wl = jnp.asarray((taper ** 2) * onp.asarray(w_H))
    win_info = None
    if WIN:
        # ATLAS: the mask is N^-1(x) -> 0; the likelihood is a real-space diagonal Gaussian on the
        # low-passed galaxy field, `N^-1 = n_bar dx^3` (expected counts per voxel) in the footprint
        w1 = window_profile(HW_EDGE)
        W_np = window_3d(w1)
        W_j = jnp.asarray(W_np)
        sqrtW_j = jnp.sqrt(W_j)
        Ninv = W_j * (N_BAR * DX ** 3)
        f_obs, N_obs = float(W_np.mean()), float(W_np.sum())
        taper_hat = jnp.asarray(taper)

        def lowpass(a):
            return jnp.fft.irfftn(jnp.fft.rfftn(a) * taper_hat, s=SHAPE)

        d_lp = lowpass(d_target)
        d_obs = onp.asarray(W_j * d_lp)

        def U_aux(s):
            M = fwd(s_to_dhat(s))
            r = lowpass(M) - d_lp
            nll = 0.5 * jnp.sum(Ninv * r * r)
            return nll - log_prior(s), (M, nll)

        U_vg = jax.jit(jax.value_and_grad(U_aux, has_aux=True))
        U_val = jax.jit(U_aux)
        # absolute gate on the likelihood normalization: at the truth the residual is the low-
        # passed noise, so E[nll(s_true)] = N_obs <taper^2>_k / 2 exactly
        exp_nll = 0.5 * N_obs * float(onp.sum(onp.asarray(w_H) * taper ** 2) / N_DOF)
        nll_true = float(U_val(s_true)[1][1])
        print(f"    WINDOW: footprint cube [{ORIGIN*DX:.1f}, {(ORIGIN+NC)*DX:.1f}) Mpc/h on every axis "
              f"({NC} cells, edge {HW_EDGE:g} cells) in a {BOX:.0f} Mpc/h super-box; chunk NL={NL} "
              f"(+{BUF} = {BUF*DX:.1f} Mpc/h buffer), ghost mesh {RES_GH}^3; f_obs={f_obs:.4f}, "
              f"N_obs={N_obs:.0f} voxels, N^-1 = n_bar dx^3 = {N_BAR*DX**3:.4e} counts/voxel, "
              f"taper={'on' if HO_TAPER else 'OFF (plain real-space Gaussian)'}", flush=True)
        print(f"    WINDOW GATE: nll(s_true)={nll_true:.6e} vs E[nll] = N_obs<taper^2>/2 = "
              f"{exp_nll:.6e}  ratio {nll_true/exp_nll:.4f} (expect 1 +- {onp.sqrt(2/N_obs):.4f})",
              flush=True)
        win_info = dict(kind="cube", origin=ORIGIN, nc=NC, buf=BUF, nl=NL, gf=GF, res_ghost=RES_GH,
                        dist_values=DIST_VALUES, taper=HO_TAPER,
                        axis=HW_AXIS, frac=HW_FRAC, edge_cells=HW_EDGE, f_obs=f_obs, N_obs=N_obs,
                        ninv_voxel=N_BAR * DX ** 3, x_edge=(ORIGIN + NC) * DX, mass=HW_MASS,
                        cg_v=HW_CG_V, cg_k=HW_CG_K, start=HW_START, draw_seed=HW_DRAW_SEED,
                        nll_true=nll_true, nll_true_expected=exp_nll, prof_smooth=PROF_SMOOTH)
    else:
        def U_aux(s):
            M = fwd(s_to_dhat(s))
            rk = jnp.fft.rfftn(M) - D_data
            nll = 0.5 * norm_ll * jnp.sum(Wl * jnp.abs(rk) ** 2)
            return nll - log_prior(s), (M, nll)

        U_vg = jax.jit(jax.value_and_grad(U_aux, has_aux=True))
        U_val = jax.jit(U_aux)

    def grad_nll(s):
        (_, _), g = U_vg(s)
        return g - (s - jnp.mean(s))

    # ---- start: the success's MAP (warm start), the TRUTH in the footprint, or a prior draw
    if WIN and HW_START == "truth":
        s = s_true * jnp.asarray(window_3d(window_profile(HW_START_SMOOTH)))
        print(f"    start: the TRUTH inside the footprint (edge smoothed over {HW_START_SMOOTH:g} "
              f"cells), zero outside; the MAP polish then relaxes the edge zone", flush=True)
    elif MAP_INIT and Path(MAP_INIT).exists():
        if MAP_INIT.endswith(".npz"):
            x0 = jnp.asarray(onp.load(MAP_INIT)["x_final"])
            s = dhat_to_s(x2s(x0))
        elif Path(MAP_INIT).name.startswith("s_"):
            s = jnp.asarray(onp.load(MAP_INIT).astype(onp.float64))   # already whitened `s`
        else:
            s = dhat_to_s(jnp.fft.rfftn(jnp.asarray(onp.load(MAP_INIT).astype(onp.float64))))
        print(f"    start: warm start from {MAP_INIT}", flush=True)
        if WIN and HW_INIT_MASK:
            # keep the warm start only inside the footprint (smoothed edge); the unobserved
            # region starts at the prior mean, which is where its MAP is far from the edge
            s = s * jnp.asarray(window_3d(window_profile(HW_START_SMOOTH)))
            print(f"    start: warm start kept in the footprint only (edge smoothed over "
                  f"{HW_START_SMOOTH:g} cells); zero outside", flush=True)
    else:
        s = dhat_to_s(x2s(s2x(draw(onp.random.default_rng(7))).at[0, 0, 0].set(0.0)))
        print("    start: prior draw (rng 7) -- a COLD start; the production run warm-starts",
              flush=True)
    s = s - jnp.mean(s)

    t0 = time.time()
    (U0, (M0, nll0)), g0 = U_vg(s)
    U0.block_until_ready()
    t_compile = time.time() - t0
    t0 = time.time()
    for _ in range(2):
        (U0, (M0, nll0)), g0 = U_vg(s)
        U0.block_until_ready()
    t_grad = (time.time() - t0) / 2
    print(f"    U(start)={float(U0):.6e} (nll {float(nll0):.6e}, -log_prior "
          f"{-float(log_prior(s)):.6e}); value+grad {t_grad:.2f}s (compile {t_compile:.0f}s)",
          flush=True)
    if CHECK:
        v = dhat_to_s(x2s(s2x(draw(onp.random.default_rng(99))).at[0, 0, 0].set(0.0))) * 1e-3
        v = v - jnp.mean(v)
        an = float(jnp.sum(g0 * v))
        fp, fm = float(U_val(s + v)[0]), float(U_val(s - v)[0])
        fd = (fp - fm) / 2.0
        print(f"    GRAD CHECK: analytic {an:.6e}  finite-diff {fd:.6e}  rel "
              f"{abs(an-fd)/max(abs(fd),1e-30):.2e}", flush=True)

    # ---- diagnostics machinery (the success's shells and k-bins; aggregate first, then ratio)
    k_edges = onp.geomspace(2 * onp.pi / BOX, K_CORNER * 1.001, 6)
    k_corner_max = onp.sqrt(3.0) * K_CORNER
    kb_edges = onp.geomspace(2 * onp.pi / BOX * 0.999, k_corner_max * 1.001, 23)
    kb_idx = onp.digitize(kmag.ravel(), kb_edges) - 1
    kb_ok = (kb_idx >= 0) & (kb_idx < len(kb_edges) - 1)
    kb_w = onp.asarray(w_H).ravel()[kb_ok]
    kb_i = kb_idx[kb_ok]
    kb_n = onp.bincount(kb_i, weights=kb_w, minlength=len(kb_edges) - 1)
    kb_cen = onp.sqrt(kb_edges[:-1] * kb_edges[1:])
    D_truth = onp.fft.rfftn(onp.asarray(d_clean)).ravel()[kb_ok]
    S_truth = onp.asarray(dhat_true).ravel()[kb_ok]

    def _ratios(a_hat, b_hat):
        pa = onp.bincount(kb_i, weights=kb_w * onp.abs(a_hat) ** 2, minlength=len(kb_edges) - 1)
        pb = onp.bincount(kb_i, weights=kb_w * onp.abs(b_hat) ** 2, minlength=len(kb_edges) - 1)
        xr = onp.bincount(kb_i, weights=kb_w * onp.real(a_hat * onp.conj(b_hat)),
                          minlength=len(kb_edges) - 1)
        good = (kb_n > 0) & (pa > 0) & (pb > 0)
        pr = onp.where(good, pa / onp.where(pb > 0, pb, 1.0), onp.nan)
        rr = onp.where(good, xr / onp.sqrt(onp.where(good, pa * pb, 1.0)), onp.nan)
        return pr, rr

    def fl(v):
        return [None if not onp.isfinite(x) else float(x) for x in v]

    from scipy.ndimage import gaussian_filter

    def smooth(a):
        return gaussian_filter(onp.asarray(a, dtype=onp.float64), PROF_SMOOTH, mode="wrap")

    dL_true_s = smooth(dL_true)

    def diag_of(dhat, M, dL=None):
        tbl = rAcosdphi_by_kshell(dhat, dhat_true, kmag, k_edges)
        pr_l, r_l = _ratios(onp.fft.rfftn(onp.asarray(M)).ravel()[kb_ok], D_truth)
        pr_i, r_i = _ratios(onp.asarray(dhat).ravel()[kb_ok], S_truth)
        out = {"cos": [float(t[5]) if onp.isfinite(t[5]) else 0.0 for t in tbl],
               "r_shell": [float(t[3]) if onp.isfinite(t[3]) else 0.0 for t in tbl],
               "A_shell": [float(t[4]) if onp.isfinite(t[4]) else 0.0 for t in tbl],
               "med": med_abs_dphi(dhat, dhat_true, kmag, k_edges),
               "pk_late": fl(pr_l), "r_late": fl(r_l), "pk_ini": fl(pr_i), "r_ini": fl(r_i)}
        if WIN:
            if dL is None:
                dL = onp.asarray(jnp.fft.irfftn(dhat, s=SHAPE))
            out.update(slab_profiles(onp.asarray(dL, dtype=onp.float64), dL_true, dL_true_s, smooth))
        return out

    # ---- stage 2a: mass matrix at the START (preconditioner for the MAP polish)
    def measure_mass(s_ref, label, eps_fd=1e-2, seed=42):
        """Shell-wise likelihood Fisher by Rademacher-style shell probes and central differences.
        With a window the probe is LOCALIZED IN THE FOOTPRINT (`v = W v_shell / |W v_shell|`), so
        `F_obs(k) = <v, H_lik v>` is the curvature of a footprint mode -- what `M = I + T W T`
        must reproduce for `|v| = 1` (`<v, M v> = 1 + <Wv, F Wv>`). The full-box probe divided by
        `f_obs` is printed alongside: the two agree for a homogeneous forward model."""
        prng = onp.random.default_rng(seed)
        centers = []
        fams = ([("obs", W_np), ("un", 1.0 - W_np),
                 ("un_near", (1.0 - W_np) * (DIST <= BUF)),
                 ("un_mid", (1.0 - W_np) * (DIST > BUF) * (DIST <= 2 * BUF)),
                 ("un_far", (1.0 - W_np) * (DIST > 2 * BUF)), ("full", None)]
                if WIN else [("full", None)])
        if WIN:
            print(f"    [mass@{label}] probe families: obs (footprint), un (all outside), un_near "
                  f"(1..{BUF} cells outside), un_mid ({BUF+1}..{2*BUF}), un_far (>{2*BUF}, "
                  f"{int(((1.0 - W_np) * (DIST > 2 * BUF)).sum())} cells)", flush=True)
        vals = {f: [] for f, _ in fams}
        t0 = time.time()

        def curv(v):
            v = jnp.asarray(v / onp.linalg.norm(v))
            gp, gm = grad_nll(s_ref + eps_fd * v), grad_nll(s_ref - eps_fd * v)
            return float(jnp.sum(v * (gp - gm))) / (2 * eps_fd)   # +: grad_nll, not grad_loglik

        for i in range(len(k_edges) - 1):
            lo, hi = k_edges[i], k_edges[i + 1]
            mask = (kmag >= lo) & (kmag < hi)
            n = int(mask.sum())
            if n == 0:
                continue
            wh = onp.fft.rfftn(prng.normal(size=SHAPE))
            v0 = onp.fft.irfftn(onp.where(mask, wh, 0.0), s=SHAPE)
            centers.append(float(onp.sqrt(lo * hi)))
            line = f"    [mass@{label}] shell k=[{lo:.4f},{hi:.4f}) n={n:7d} "
            for fam, m in fams:
                if m is not None and float(onp.abs(m).sum()) == 0.0:
                    vals[fam].append(0.0); line += f" F_{fam}=       n/a"; continue
                F = curv(v0 if m is None else v0 * m)
                vals[fam].append(F)
                line += f" F_{fam}={F:11.4e}"
            if WIN:
                line += f"  [full/f_obs={vals['full'][-1]/f_obs:11.4e}]"
            print(line, flush=True)
        out = dict(k=centers, **{"F_" + f: v for f, v in vals.items()})
        key = "obs" if WIN else "full"
        out["mass_obs"] = build_mass_hat(onp.asarray(centers),
                                         onp.asarray([max(v, 0.0) for v in vals[key]]), RES, BOX)
        if WIN:
            out["mass_un"] = build_mass_hat(onp.asarray(centers),
                                            onp.asarray([max(v, 0.0) for v in vals["un"]]), RES, BOX)
            out["mass_far"] = build_mass_hat(onp.asarray(centers),
                                             onp.asarray([max(v, 0.0) for v in vals["un_far"]]), RES, BOX)
        print(f"    mass matrix ({label}) built in {time.time()-t0:.0f}s; obs range "
              f"[{float(out['mass_obs'].min()):.3f}, {float(out['mass_obs'].max()):.3e}]"
              + (f"; un range [{float(out['mass_un'].min()):.3f}, {float(out['mass_un'].max()):.3e}]"
                 if WIN else ""), flush=True)
        return out

    def kmul(a, h):
        return jnp.fft.irfftn(jnp.fft.rfftn(a) * h, s=SHAPE)

    def zm(a):
        return a - jnp.mean(a)

    def make_mass_ops(mm):
        """(kinetic, velocity, draw_p, precond) for a mass matrix. Diagonal: `M(k) = 1 + F(k)`.
        Sandwich (window): `M = Pi (I + T W T) Pi`, `T = sqrt(F_obs(k))`, `Pi` the zero-mean
        projector; `M^-1` by PCG with `P^-1 = Pi [W (1+F)^-1 W + (1-W)] Pi` (symmetric PSD, so a
        valid preconditioner), a FIXED iteration count (`HW_CG_V` for the velocity inside the
        leapfrog, `HW_CG_K` for the two kinetic energies per trajectory). Regional (window):
        `M = Pi (I + B_o F_o B_o + B_u F_u B_u) Pi` with per-region Fishers, preconditioner
        `Pi [B_o (1+F_o)^-1 B_o + B_u (1+F_u)^-1 B_u] Pi`."""
        mass = mm["mass_obs"]
        inv_mass = jnp.where(kpos, 1.0 / mass, 0.0)
        if WIN and HW_MASS == "regional":
            F_o = jnp.maximum(mass - 1.0, 0.0)
            F_u = jnp.maximum(mm["mass_un"] - 1.0, 0.0)
            T_o, T_u = jnp.sqrt(F_o), jnp.sqrt(F_u)
            Di_o, Di_u = 1.0 / mass, 1.0 / mm["mass_un"]
            B_o, B_u = sqrtW_j, jnp.sqrt(1.0 - W_j)

            def apply_M(v):
                return zm(v + B_o * kmul(B_o * v, F_o) + B_u * kmul(B_u * v, F_u))

            def apply_Pinv(r):
                return zm(B_o * kmul(B_o * r, Di_o) + B_u * kmul(B_u * r, Di_u))

            def pcg(b, n_iter):
                b = zm(b)
                z = apply_Pinv(b)

                def body(i, c):
                    x, r, q, rz = c
                    Mq = apply_M(q)
                    den = jnp.sum(q * Mq)
                    alpha = jnp.where(den > 0, rz / den, 0.0)
                    x = x + alpha * q
                    r = r - alpha * Mq
                    z = apply_Pinv(r)
                    rz2 = jnp.sum(r * z)
                    return x, r, z + jnp.where(rz > 0, rz2 / rz, 0.0) * q, rz2

                x, r, _, _ = jax.lax.fori_loop(0, n_iter, body,
                                               (jnp.zeros_like(b), b, z, jnp.sum(b * z)))
                return x

            def kinetic(p):
                return 0.5 * jnp.sum(p * pcg(p, HW_CG_K))

            def velocity(p):
                return pcg(p, HW_CG_V)

            def draw_p(key):
                k1, k2, k3 = jax.random.split(key, 3)
                w1 = jax.random.normal(k1, SHAPE, dtype=jnp.float64)
                w2 = jax.random.normal(k2, SHAPE, dtype=jnp.float64)
                w3 = jax.random.normal(k3, SHAPE, dtype=jnp.float64)
                return zm(w1 + B_o * kmul(w2, T_o) + B_u * kmul(w3, T_u))

            def precond(g):
                return pcg(g, HW_CG_K)

            # ---- block (unobserved cells only) operators: M_un = (1-W) M (1-W) on the block
            Wu = 1.0 - W_j

            def apply_M_un(v):
                return Wu * (v + B_u * kmul(B_u * v, F_u))

            def apply_Pinv_un(r):
                return Wu * kmul(Wu * r, Di_u)

            def pcg_un(b, n_iter):
                b = Wu * b
                z = apply_Pinv_un(b)

                def body(i, c):
                    x, r, q, rz = c
                    Mq = apply_M_un(q)
                    den = jnp.sum(q * Mq)
                    alpha = jnp.where(den > 0, rz / den, 0.0)
                    x = x + alpha * q
                    r = r - alpha * Mq
                    z = apply_Pinv_un(r)
                    rz2 = jnp.sum(r * z)
                    return x, r, z + jnp.where(rz > 0, rz2 / rz, 0.0) * q, rz2

                x, r, _, _ = jax.lax.fori_loop(0, n_iter, body,
                                               (jnp.zeros_like(b), b, z, jnp.sum(b * z)))
                return x

            block = dict(
                kinetic=lambda p: 0.5 * jnp.sum(p * pcg_un(p, HW_CG_K)),
                velocity=lambda p: pcg_un(p, HW_CG_V),
                draw_p=lambda key: Wu * (jax.random.normal(jax.random.split(key)[0], SHAPE, dtype=jnp.float64)
                                         + B_u * kmul(jax.random.normal(jax.random.split(key)[1], SHAPE,
                                                                        dtype=jnp.float64), T_u)),
                mask=Wu, apply_M=apply_M_un, pcg=pcg_un)

            # ---- far block: ONLY the cells more than 2 BUF outside the footprint, whose likelihood
            # Fisher is ~0 except for the modes longer than the footprint (`F_far(k)`), so this
            # block can take steps of order the prior's own scale
            Wf = jnp.asarray((1.0 - W_np) * (DIST > 2 * BUF))
            F_f = jnp.maximum(mm["mass_far"] - 1.0, 0.0)
            T_f = jnp.sqrt(F_f)
            Di_f = 1.0 / mm["mass_far"]
            B_f = jnp.sqrt(Wf)

            def apply_M_far(v):
                return Wf * (v + B_f * kmul(B_f * v, F_f))

            def apply_Pinv_far(r):
                return Wf * kmul(Wf * r, Di_f)

            def pcg_far(b, n_iter):
                b = Wf * b
                z = apply_Pinv_far(b)

                def body(i, c):
                    x, r, q, rz = c
                    Mq = apply_M_far(q)
                    den = jnp.sum(q * Mq)
                    alpha = jnp.where(den > 0, rz / den, 0.0)
                    x = x + alpha * q
                    r = r - alpha * Mq
                    z = apply_Pinv_far(r)
                    rz2 = jnp.sum(r * z)
                    return x, r, z + jnp.where(rz > 0, rz2 / rz, 0.0) * q, rz2

                x, r, _, _ = jax.lax.fori_loop(0, n_iter, body,
                                               (jnp.zeros_like(b), b, z, jnp.sum(b * z)))
                return x

            def draw_p_far(key):
                k1, k2 = jax.random.split(key, 2)
                w1 = jax.random.normal(k1, SHAPE, dtype=jnp.float64)
                w2 = jax.random.normal(k2, SHAPE, dtype=jnp.float64)
                return Wf * (w1 + B_f * kmul(w2, T_f))

            block_far = dict(
                kinetic=lambda p: 0.5 * jnp.sum(p * pcg_far(p, HW_CG_K)),
                velocity=lambda p: pcg_far(p, HW_CG_V), draw_p=draw_p_far, mask=Wf,
                apply_M=apply_M_far, pcg=pcg_far)
            return kinetic, velocity, draw_p, precond, (apply_M, pcg, block, block_far)
        if not (WIN and HW_MASS == "sandwich"):
            sqrt_mass = jnp.where(kpos, jnp.sqrt(mass), 0.0)

            def kinetic(p):
                ph = jnp.fft.rfftn(p)
                return 0.5 / N_DOF * jnp.sum(w_H * jnp.abs(ph) ** 2 * inv_mass)

            def velocity(p):
                return kmul(p, inv_mass)

            def draw_p(key):
                w = jax.random.normal(key, SHAPE, dtype=jnp.float64)
                return kmul(w, sqrt_mass)

            return kinetic, velocity, draw_p, velocity, None
        T_hat = jnp.sqrt(jnp.maximum(mass - 1.0, 0.0))     # 0 at k=0 by construction
        D_inv = 1.0 / mass

        def apply_M(v):
            return zm(v + kmul(W_j * kmul(v, T_hat), T_hat))

        def apply_Pinv(r):
            return zm(W_j * kmul(W_j * r, D_inv) + (1.0 - W_j) * r)

        def pcg(b, n_iter):
            b = zm(b)
            z = apply_Pinv(b)

            def body(i, c):
                x, r, q, rz = c
                Mq = apply_M(q)
                den = jnp.sum(q * Mq)
                alpha = jnp.where(den > 0, rz / den, 0.0)
                x = x + alpha * q
                r = r - alpha * Mq
                z = apply_Pinv(r)
                rz2 = jnp.sum(r * z)
                return x, r, z + jnp.where(rz > 0, rz2 / rz, 0.0) * q, rz2

            x, r, _, _ = jax.lax.fori_loop(0, n_iter, body,
                                           (jnp.zeros_like(b), b, z, jnp.sum(b * z)))
            return x

        def kinetic(p):
            return 0.5 * jnp.sum(p * pcg(p, HW_CG_K))

        def velocity(p):
            return pcg(p, HW_CG_V)

        def draw_p(key):
            k1, k2 = jax.random.split(key)
            w1 = jax.random.normal(k1, SHAPE, dtype=jnp.float64)
            w2 = jax.random.normal(k2, SHAPE, dtype=jnp.float64)
            return zm(w1 + kmul(sqrtW_j * w2, T_hat))

        def precond(g):
            return pcg(g, HW_CG_K)

        return kinetic, velocity, draw_p, precond, (apply_M, pcg)

    def validate_mass_ops(ops, label):
        """Symmetry of M, PCG residuals at the two iteration counts, and the chi^2 of a draw:
        E[p.M^-1 p] = N - 1 (one draw: 1 +- sqrt(2/N))."""
        apply_M, pcg = ops[0], ops[1]
        kr = jax.random.PRNGKey(1234)
        ka, kb, kc = jax.random.split(kr, 3)
        u = zm(jax.random.normal(ka, SHAPE, dtype=jnp.float64))
        v = zm(jax.random.normal(kb, SHAPE, dtype=jnp.float64))
        sym = abs(float(jnp.sum(u * apply_M(v)) - jnp.sum(apply_M(u) * v))) / abs(float(jnp.sum(u * apply_M(v))))
        p = draw_p(kc)
        pn = float(jnp.linalg.norm(p))
        res = {}
        t0 = time.time()
        for n in sorted({10, 50, 100, HW_CG_V, HW_CG_K}):
            x = jax.jit(lambda b: pcg(b, n))(p)
            x.block_until_ready()
            res[n] = float(jnp.linalg.norm(apply_M(x) - p)) / pn
        t_solve = (time.time() - t0)
        xk = pcg(p, HW_CG_K)
        chi2 = 2.0 * 0.5 * float(jnp.sum(p * xk)) / (N_DOF - 1)
        # timing of the velocity solve (jitted, warm)
        vel_j = jax.jit(lambda b: pcg(b, HW_CG_V))
        vel_j(p).block_until_ready()
        t0 = time.time()
        for _ in range(3):
            vel_j(p).block_until_ready()
        t_v = (time.time() - t0) / 3
        print(f"    [mass ops@{label}] symmetry {sym:.1e}; PCG residual |Mx-p|/|p|: "
              + ", ".join(f"n={n}: {r:.1e}" for n, r in res.items())
              + f"; 2K/(N-1) = {chi2:.4f} (expect 1 +- {onp.sqrt(2/N_DOF):.4f}); velocity solve "
              f"{t_v*1e3:.0f} ms (n={HW_CG_V})", flush=True)
        return dict(symmetry=sym, residuals={str(k): v for k, v in res.items()}, chi2=chi2,
                    t_velocity_s=t_v)

    mm0 = measure_mass(s, "start")
    kinetic, velocity, draw_p, precond, mops = make_mass_ops(mm0)
    if mops is not None:
        validate_mass_ops(mops, "start")
    if PROBE:
        ms = jax.local_devices()[0].memory_stats() or {}
        print(f"    device memory: peak {ms.get('peak_bytes_in_use', 0)/2**30:.2f} GiB, in use "
              f"{ms.get('bytes_in_use', 0)/2**30:.2f} GiB, limit {ms.get('bytes_limit', 0)/2**30:.2f} GiB",
              flush=True)
        print(f"PROBE done in {time.time()-t_all:.0f}s", flush=True)
        return

    # ---- stage 1: MAP polish (preconditioned L-BFGS, the success's loop, real inner product)
    hist_map = []
    f_scalar = lambda z: float(U_val(z)[0])
    s_hist, y_hist, rho_hist = [], [], []
    G = g0
    f_cur = float(U0)
    t0 = time.time()
    for it in range(MAP_ITERS):
        q = G
        alphas = []
        for s_v, y_v, r_v in zip(reversed(s_hist), reversed(y_hist), reversed(rho_hist)):
            a_i = r_v * float(jnp.sum(s_v * q)); q = q - a_i * y_v; alphas.append(a_i)
        z = precond(q)
        if y_hist:
            den = float(jnp.sum(y_hist[-1] * precond(y_hist[-1])))
            gam = float(jnp.sum(s_hist[-1] * y_hist[-1])) / den if den > 0 else 1.0
            if gam > 0:
                z = z * gam
        for (s_v, y_v, r_v), a_i in zip(zip(s_hist, y_hist, rho_hist), reversed(alphas)):
            b_i = r_v * float(jnp.sum(y_v * z)); z = z + s_v * (a_i - b_i)
        slope = -float(jnp.sum(G * z))
        if slope >= 0:
            s_hist, y_hist, rho_hist = [], [], []
            z = precond(G); slope = -float(jnp.sum(G * z))
        s_new, f_new, lr = backtracking_step(f_scalar, s, f_cur, z, slope, 1.0)
        if lr == 0.0:
            print(f"    MAP it={it}: line search failed; stopping the polish", flush=True)
            break
        (_, (_, _)), G_new = U_vg(s_new)
        sv, yv = s_new - s, G_new - G
        sy = float(jnp.sum(sv * yv))
        if sy > 1e-12 * onp.sqrt(max(float(jnp.sum(sv * sv)) * float(jnp.sum(yv * yv)), 1e-300)):
            s_hist.append(sv); y_hist.append(yv); rho_hist.append(1.0 / sy)
            if len(s_hist) > 10:
                s_hist.pop(0); y_hist.pop(0); rho_hist.pop(0)
        s, f_cur, G = s_new, f_new, G_new
        hist_map.append(dict(it=it, loss=f_cur, lr=lr, gnorm=float(jnp.linalg.norm(G))))
        if it % 5 == 0 or it == MAP_ITERS - 1:
            tbl = rAcosdphi_by_kshell(s_to_dhat(s), dhat_true, kmag, k_edges)
            print(f"    MAP it={it:3d} loss={f_cur:.6e} lr={lr:.2e} |g|={hist_map[-1]['gnorm']:.3e} "
                  f"cos={' '.join('%+.3f' % t[5] for t in tbl)} ({time.time()-t0:.0f}s)",
                  flush=True)
    (U_map, (M_map, nll_map)), G = U_vg(s)
    s_map = s
    dhat_map = s_to_dhat(s_map)
    diag_map = diag_of(dhat_map, M_map)
    print(f"    MAP: U={float(U_map):.6e} nll={float(nll_map):.6e} |g|={float(jnp.linalg.norm(G)):.3e} "
          f"cos={' '.join('%+.3f' % c for c in diag_map['cos'])} "
          f"A={' '.join('%.2f' % a for a in diag_map['A_shell'])}", flush=True)
    onp.save(OUT / "dL_true.npy", dL_true.astype(onp.float32))
    onp.save(OUT / "late_true.npy", onp.asarray(d_clean).astype(onp.float32))
    onp.save(OUT / "dL_map.npy", onp.asarray(jnp.fft.irfftn(dhat_map, s=SHAPE)).astype(onp.float32))
    onp.save(OUT / "late_map.npy", onp.asarray(M_map).astype(onp.float32))
    onp.save(OUT / "s_map.npy", onp.asarray(s_map))

    # ---- stage 2b: the mass matrix AT THE MAP (where the chain lives)
    mm = measure_mass(s_map, "MAP")
    m_cen, m_val = mm["k"], mm["F_obs" if WIN else "F_full"]
    onp.save(OUT / "mass_hat.npy", onp.asarray(mm["mass_obs"]).astype(onp.float32))
    if WIN:
        onp.save(OUT / "mass_hat_un.npy", onp.asarray(mm["mass_un"]).astype(onp.float32))
    kinetic, velocity, draw_p, precond, mops = make_mass_ops(mm)
    mass_val = validate_mass_ops(mops, "MAP") if mops is not None else None
    draw_p = jax.jit(draw_p)

    # ---- stage 3: HMC
    @jax.jit
    def trajectory(s, p, g, eps, n_leap):
        def body(i, carry):
            s, p, g, U, M, nll = carry
            p = p - 0.5 * eps * g
            s = s + eps * velocity(p)
            (U, (M, nll)), g = U_vg(s)
            p = p - 0.5 * eps * g
            return s, p, g, U, M, nll
        (U0, (M0, nll0)), _ = U_vg(s)
        return jax.lax.fori_loop(0, n_leap, body, (s, p, g, U0, M0, nll0))

    kinetic_j = jax.jit(kinetic)
    block = mops[2] if (mops is not None and len(mops) > 2) else None
    block_far = mops[3] if (mops is not None and len(mops) > 3) else None
    use_block = bool(HW_BLOCK and block is not None)
    use_far = bool(use_block and HO_FAR_BLOCK and block_far is not None)
    if HW_BLOCK and block is None:
        print("    WARNING: HW_BLOCK=1 needs HW_MASS=regional under a window; block updates disabled",
              flush=True)
    if use_block:
        Wu_j, vel_un, kin_un = block["mask"], block["velocity"], block["kinetic"]

        @jax.jit
        def trajectory_un(s, p, g, eps, n_leap):
            def body(i, carry):
                s, p, g, U, M, nll = carry
                p = p - 0.5 * eps * Wu_j * g
                s = s + eps * vel_un(p)
                (U, (M, nll)), g = U_vg(s)
                p = p - 0.5 * eps * Wu_j * g
                return s, p, g, U, M, nll
            (U0, (M0, nll0)), _ = U_vg(s)
            return jax.lax.fori_loop(0, n_leap, body, (s, p, g, U0, M0, nll0))

        kin_un_j = jax.jit(kin_un)
        draw_p_un = jax.jit(block["draw_p"])
        # a first check of the block operator: chi^2 of a draw and the PCG residual on the block
        pb = draw_p_un(jax.random.PRNGKey(4321))
        xb = block["pcg"](pb, HW_CG_K)
        n_un = float(jnp.sum(Wu_j))
        print(f"    [block ops] 2K/N_un = {float(jnp.sum(pb*xb))/n_un:.4f} (expect 1 +- {onp.sqrt(2/n_un):.4f}); "
              f"PCG residual {float(jnp.linalg.norm(block['apply_M'](xb)-pb))/float(jnp.linalg.norm(pb)):.1e} "
              f"at n={HW_CG_K}; block updates every {HW_BLOCK_EVERY} its, L_un={HW_BLOCK_NLEAP}, "
              f"eps_un0={HW_BLOCK_EPS0}", flush=True)
        mu_un, log_eps_bar_un, H_bar_un, t_un = onp.log(10.0 * HW_BLOCK_EPS0), 0.0, 0.0, 0
        eps_un = HW_BLOCK_EPS0
    if use_far:
        Wf_j, vel_far, kin_far = block_far["mask"], block_far["velocity"], block_far["kinetic"]

        @jax.jit
        def trajectory_far(s, p, g, eps, n_leap):
            def body(i, carry):
                s, p, g, U, M, nll = carry
                p = p - 0.5 * eps * Wf_j * g
                s = s + eps * vel_far(p)
                (U, (M, nll)), g = U_vg(s)
                p = p - 0.5 * eps * Wf_j * g
                return s, p, g, U, M, nll
            (U0, (M0, nll0)), _ = U_vg(s)
            return jax.lax.fori_loop(0, n_leap, body, (s, p, g, U0, M0, nll0))

        kin_far_j = jax.jit(kin_far)
        draw_p_far = jax.jit(block_far["draw_p"])
        pf = draw_p_far(jax.random.PRNGKey(4322))
        xf = block_far["pcg"](pf, HW_CG_K)
        n_far = float(jnp.sum(Wf_j))
        print(f"    [far block ops] {int(n_far)} cells (> {2*BUF} cells outside); 2K/N_far = "
              f"{float(jnp.sum(pf*xf))/n_far:.4f} (expect 1 +- {onp.sqrt(2/n_far):.4f}); PCG residual "
              f"{float(jnp.linalg.norm(block_far['apply_M'](xf)-pf))/float(jnp.linalg.norm(pf)):.1e}; "
              f"far-block updates take every 2nd block slot, L_far={HO_FAR_NLEAP}, eps_far0={HO_FAR_EPS0}",
              flush=True)
        mu_far, log_eps_bar_far, H_bar_far, t_far = onp.log(10.0 * HO_FAR_EPS0), 0.0, 0.0, 0
        eps_far = HO_FAR_EPS0
    key = jax.random.PRNGKey(SEED)
    rng = onp.random.default_rng(SEED + 1)
    # dual averaging (Hoffman & Gelman 2014) on log eps during warm-up
    mu, log_eps_bar, H_bar = onp.log(10.0 * EPS0), 0.0, 0.0
    gamma_da, t0_da, kappa_da = 0.05, 10.0, 0.75
    eps = EPS0
    s = s_map
    if WIN and HW_START in ("draw", "truth"):
        # the footprint at the windowed MAP, the unobserved region at an INDEPENDENT prior draw
        # (uncorrelated with the truth and with the MAP): the running mean's decay toward zero
        # there is then a measurement of mixing, and any r > 0 that develops is information
        s_draw = dhat_to_s(x2s(s2x(draw(onp.random.default_rng(HW_DRAW_SEED))).at[0, 0, 0].set(0.0)))
        s = zm(W_j * s_map + (1.0 - W_j) * s_draw)
        print(f"    chain start: MAP in the footprint, prior draw (rng {HW_DRAW_SEED}) outside; "
              f"std(s) = {float(jnp.std(s)):.4f}", flush=True)
    (U_cur, (M_cur, nll_cur)), g_cur = U_vg(s)
    onp.save(OUT / "s_start.npy", onp.asarray(s))
    diag_start = diag_of(s_to_dhat(s), M_cur)
    print(f"    chain start: U={float(U_cur):.6e} cos={' '.join('%+.3f' % c for c in diag_start['cos'])} "
          f"A={' '.join('%.2f' % a for a in diag_start['A_shell'])}", flush=True)
    zc, yc = RES // 2, RES // 2
    frames = {}
    meta = []
    hist = []
    n_acc_total, n_acc_sample, n_sample = 0, 0, 0
    sum_s = onp.zeros(SHAPE)
    sumsq_s = onp.zeros(SHAPE)
    sum_M = onp.zeros(SHAPE)
    sum_dL = onp.zeros(SHAPE)
    sumsq_dL = onp.zeros(SHAPE)
    t_run = time.time()
    print(f"    HMC: n_leap~{N_LEAP} (jittered 0.8-1.2x), warm-up {N_WARM} its (dual averaging "
          f"to acc={TARGET_ACC}), then {N_ITERS-N_WARM} sampling its; eps0={EPS0}", flush=True)
    n_full = 0
    for it in range(N_ITERS):
        t_it = time.time()
        key, k_p, k_u = jax.random.split(key, 3)
        is_block = use_block and (it % HW_BLOCK_EVERY == HW_BLOCK_EVERY - 1)
        is_far = bool(is_block and use_far and ((it // HW_BLOCK_EVERY) % 2 == 1))
        if is_far:
            p0 = draw_p_far(k_p)
            n_leap = int(rng.integers(max(1, int(0.8 * HO_FAR_NLEAP)), int(1.2 * HO_FAR_NLEAP) + 1))
            H0 = float(U_cur) + float(kin_far_j(p0))
            s1, p1, g1, U1, M1, nll1 = trajectory_far(s, p0, g_cur, eps_far, n_leap)
            H1 = float(U1) + float(kin_far_j(p1))
        elif is_block:
            p0 = draw_p_un(k_p)
            n_leap = int(rng.integers(max(1, int(0.8 * HW_BLOCK_NLEAP)), int(1.2 * HW_BLOCK_NLEAP) + 1))
            H0 = float(U_cur) + float(kin_un_j(p0))
            s1, p1, g1, U1, M1, nll1 = trajectory_un(s, p0, g_cur, eps_un, n_leap)
            H1 = float(U1) + float(kin_un_j(p1))
        else:
            p0 = draw_p(k_p)
            n_leap = int(rng.integers(max(1, int(0.8 * N_LEAP)), int(1.2 * N_LEAP) + 1))
            H0 = float(U_cur) + float(kinetic_j(p0))
            s1, p1, g1, U1, M1, nll1 = trajectory(s, p0, g_cur, eps, n_leap)
            H1 = float(U1) + float(kinetic_j(p1))
        dH = H1 - H0
        a_prob = float(onp.exp(min(0.0, -dH))) if onp.isfinite(dH) else 0.0
        accept = bool(float(jax.random.uniform(k_u)) < a_prob)
        if accept:
            s, U_cur, M_cur, nll_cur, g_cur = s1, U1, M1, nll1, g1
            n_acc_total += 1
        warm = it < N_WARM
        if warm and is_far:
            t_far += 1
            H_bar_far = (1 - 1 / (t_far + t0_da)) * H_bar_far + (TARGET_ACC - a_prob) / (t_far + t0_da)
            log_eps_f = mu_far - onp.sqrt(t_far) / gamma_da * H_bar_far
            eta_f = t_far ** (-kappa_da)
            log_eps_bar_far = eta_f * log_eps_f + (1 - eta_f) * log_eps_bar_far
            eps_far = float(onp.exp(log_eps_f))
        elif warm and is_block:
            t_un += 1
            H_bar_un = (1 - 1 / (t_un + t0_da)) * H_bar_un + (TARGET_ACC - a_prob) / (t_un + t0_da)
            log_eps_u = mu_un - onp.sqrt(t_un) / gamma_da * H_bar_un
            eta_u = t_un ** (-kappa_da)
            log_eps_bar_un = eta_u * log_eps_u + (1 - eta_u) * log_eps_bar_un
            eps_un = float(onp.exp(log_eps_u))
        elif warm:
            n_full += 1
            t = n_full
            H_bar = (1 - 1 / (t + t0_da)) * H_bar + (TARGET_ACC - a_prob) / (t + t0_da)
            log_eps = mu - onp.sqrt(t) / gamma_da * H_bar
            eta = t ** (-kappa_da)
            log_eps_bar = eta * log_eps + (1 - eta) * log_eps_bar
            eps = float(onp.exp(log_eps))
        if warm and it == N_WARM - 1:
            eps = float(onp.exp(log_eps_bar))
            msg = f"    warm-up done: eps frozen at {eps:.4f}"
            if use_block:
                eps_un = float(onp.exp(log_eps_bar_un)) if t_un > 0 else eps_un
                msg += f", block eps_un frozen at {eps_un:.4f}"
            if use_far:
                eps_far = float(onp.exp(log_eps_bar_far)) if t_far > 0 else eps_far
                msg += f", far-block eps_far frozen at {eps_far:.4f}"
            print(msg, flush=True)
        if not warm:
            n_sample += 1
            n_acc_sample += int(accept)
            s_np = onp.asarray(s)
            sum_s += s_np; sumsq_s += s_np ** 2; sum_M += onp.asarray(M_cur)
        # diagnostics of the CURRENT state and of the running posterior mean
        dhat_cur = s_to_dhat(s)
        dL_cur64 = onp.asarray(jnp.fft.irfftn(dhat_cur, s=SHAPE))
        if not warm:
            sum_dL += dL_cur64; sumsq_dL += dL_cur64 ** 2
        d = diag_of(dhat_cur, M_cur, dL_cur64)
        dL_cur = dL_cur64.astype(onp.float32)
        M_np = onp.asarray(M_cur).astype(onp.float32)
        if n_sample > 0:
            s_mean = jnp.asarray(sum_s / n_sample)
            M_mean = sum_M / n_sample
            dhat_mean = s_to_dhat(s_mean)
            dL_mean64 = onp.asarray(jnp.fft.irfftn(dhat_mean, s=SHAPE))
            dm = diag_of(dhat_mean, M_mean, dL_mean64)
            dL_mean = dL_mean64.astype(onp.float32)
            dL_std = onp.sqrt(onp.maximum(sumsq_dL / n_sample - (sum_dL / n_sample) ** 2, 0.0))
        else:
            dm = None
            dL_mean, M_mean = dL_cur, M_np
            dL_std = onp.zeros(SHAPE)
        i = len(meta)
        frames[f"ic{i}"] = dL_cur[:, :, zc]
        frames[f"f{i}"] = M_np[:, :, zc]
        frames[f"h{i}"] = M_np[:, yc, :]
        frames[f"icm{i}"] = dL_mean[:, :, zc]
        frames[f"m{i}"] = onp.asarray(M_mean, dtype=onp.float32)[:, :, zc]
        frames[f"sd{i}"] = dL_std[:, :, zc].astype(onp.float32)
        rec = {"it": it, "s": float(N_S), "n_g": RES, "k_max": float(K_CORNER),
               "n_s": float(N_S), "nlp": float(U_cur), "nll": float(nll_cur),
               "accept": accept, "a_prob": a_prob, "dH": float(dH), "eps": float(eps),
               "kind": "far" if is_far else ("block" if is_block else "full"),
               "eps_un": float(eps_un) if use_block else None, "eps_far": float(eps_far) if use_far else None,
               "n_leap": n_leap, "phase": "warm" if warm else "sample", "n_sample": n_sample,
               "wall": time.time() - t_it}
        rec.update(d)
        if dm is not None:
            rec.update({k + "_mean": v for k, v in dm.items()})
        meta.append(rec)
        hist.append({k: v for k, v in rec.items()})
        if accept and (it % SAVE_EVERY == 0):
            onp.save(OUT / "samples" / f"dL3d_{it:04d}.npy", dL_cur)
        print(f"  it={it:4d} [{'W' if warm else 'S'}{'f' if is_far else ('b' if is_block else ' ')}] acc={int(accept)} p={a_prob:.2f} "
              f"dH={dH:+.2f} eps={(eps_far if is_far else (eps_un if is_block else eps)):.4f} L={n_leap} U={float(U_cur):.4e} "
              f"cos={' '.join('%+.3f' % c for c in d['cos'])}"
              + (f" | mean cos={' '.join('%+.3f' % c for c in dm['cos'])} "
                 f"A={' '.join('%.2f' % a for a in dm['A_shell'])}" if dm else "")
              + f" ({time.time()-t_it:.0f}s, {time.time()-t_run:.0f}s)", flush=True)
        with open(OUT / "history.json", "w") as fh:
            json.dump(dict(tag=TAG, res=RES, boxsize=BOX, n_s=N_S, n_bar=N_BAR,
                           noise_var=noise_var, efolds=EFOLDS, forward=finfo,
                           n_leap=N_LEAP, n_warm=N_WARM, n_iters=N_ITERS, eps0=EPS0,
                           target_acc=TARGET_ACC, k_edges=[float(v) for v in k_edges],
                           mass_shells={k: v for k, v in mm.items() if not k.startswith("mass_")},
                           window=win_info,
                           mass_ops=mass_val, map=dict(
                               U=float(U_map), nll=float(nll_map), iters=hist_map, **diag_map),
                           history=hist), fh, indent=1)
        if time.time() - t_run > WALL:
            print(f"    wall budget {WALL:.0f}s reached after {it+1} iterations", flush=True)
            break

    # ---- finalize: posterior mean / std, frames, meta (house format + extras)
    wall = time.time() - t_run
    if n_sample > 0:
        s_mean = sum_s / n_sample
        s_std = onp.sqrt(onp.maximum(sumsq_s / n_sample - s_mean ** 2, 0.0))
        M_mean = sum_M / n_sample
        dhat_mean = s_to_dhat(jnp.asarray(s_mean))
        dL_mean = onp.asarray(jnp.fft.irfftn(dhat_mean, s=SHAPE))
        onp.save(OUT / "dL_mean.npy", dL_mean.astype(onp.float32))
        onp.save(OUT / "s_mean.npy", s_mean.astype(onp.float32))
        onp.save(OUT / "s_std.npy", s_std.astype(onp.float32))
        onp.save(OUT / "late_mean.npy", M_mean.astype(onp.float32))
        onp.save(OUT / "dL_std.npy", onp.sqrt(onp.maximum(
            sumsq_dL / n_sample - (sum_dL / n_sample) ** 2, 0.0)).astype(onp.float32))
        # posterior std of delta_L per cell (diagonal only): std_s scaled through the whitening
        # is NOT a per-cell map; the per-cell std of delta_L needs the samples -- computed from
        # the saved accepted states by the figure script. Here: the mean's diagnostics.
        dm = diag_of(dhat_mean, M_mean)
        print(f"    posterior mean over {n_sample} samples ({n_acc_sample} accepted, "
              f"{n_acc_sample/max(n_sample,1):.2f}): cos={' '.join('%+.3f' % c for c in dm['cos'])} "
              f"A={' '.join('%.2f' % a for a in dm['A_shell'])}", flush=True)
    onp.save(OUT / "s_final.npy", onp.asarray(s))
    onp.savez_compressed(
        OUT / "frames.npz",
        truth=onp.asarray(d_clean)[:, :, zc].astype(onp.float32),
        data=onp.asarray(d_target)[:, :, zc].astype(onp.float32),
        truth_real=onp.asarray(d_clean_real)[:, :, zc].astype(onp.float32),
        truth_los=onp.asarray(d_clean)[:, yc, :].astype(onp.float32),
        truth_real_los=onp.asarray(d_clean_real)[:, yc, :].astype(onp.float32),
        truth_ini=dL_true[:, :, zc].astype(onp.float32),
        map_ini=onp.load(OUT / "dL_map.npy")[:, :, zc],
        map_late=onp.asarray(M_map)[:, :, zc].astype(onp.float32),
        x_final=onp.asarray(s2x(s_to_dhat(s))),
        **({"window": W_np[:, :, zc].astype(onp.float32), "window_1d": w1.astype(onp.float32),
            "data_obs": d_obs[:, :, zc].astype(onp.float32),
            "data_obs_los": d_obs[:, yc, :].astype(onp.float32)} if WIN else {}),
        **frames)
    (OUT / "meta.json").write_text(json.dumps(
        {"res": RES, "boxsize": BOX, "dx": DX, "z": 0.0, "n_bar": N_BAR, "noise_var": noise_var,
         "var_d": var_d, "noise_frac": noise_var / var_d, "R_L": R_L, "lam": LAM,
         "n_q": f"svd5/{N_CELLS}", "n_s_final": N_S, "n_stops": 1, "ramp_frac": 0.0,
         "taper_width": TAPER_W, "k_max": float(K_CORNER), "k_target": float(K_CORNER),
         "n_compiles": 1, "mode": "hmc", "reset_hist": False, "n_stops_req": 1,
         "sigma_v_kms": TRUE_DISP["sigma0_kms"], "sigma_x_med_cells": 3.0 / DX,
         "wall_s": wall, "k_edges": [float(v) for v in k_edges],
         "kb_cen": [float(v) for v in kb_cen], "k_corner": float(K_CORNER),
         "window": win_info, "mass_ops": mass_val,
         "hmc": {"n_leap": N_LEAP, "n_warm": N_WARM, "n_iters": len(meta), "eps_final": eps,
                 "block": (dict(every=HW_BLOCK_EVERY, n_leap=HW_BLOCK_NLEAP, eps_un_final=eps_un,
                                far=use_far, n_leap_far=HO_FAR_NLEAP,
                                eps_far_final=(eps_far if use_far else None))
                           if use_block else None),
                 "accept_total": n_acc_total / max(len(meta), 1),
                 "accept_sampling": n_acc_sample / max(n_sample, 1), "n_sample": n_sample,
                 "map_U": float(U_map), "map_cos": diag_map["cos"],
                 "map_A": diag_map["A_shell"], "forward": finfo},
         "rungs": [{"n_s": N_S, "n_g": RES, "k_max": float(K_CORNER), "iters": len(meta),
                    "taper_width": TAPER_W}], "meta": meta}, indent=1))
    print(f"saved {OUT}  ({len(meta)} iterations, {wall:.0f}s chain, "
          f"{time.time()-t_all:.0f}s total)\nDONE", flush=True)


if __name__ == "__main__":
    main()
