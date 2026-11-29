"""Lightcone-native field-level HMC on the chunked split-gravity mosaic: an NCH x NCH x 1 plane of
cubic chunks (dx = 1.953 Mpc/h, the collapse tracer's calibration), observer at the centre, the data
the REDSHIFT-SPACE LIGHTCONE galaxy field of `lightcone_mosaic.py` -- each particle seen at the epoch
its distance from the observer equals the light-shell radius, radial RSD, radial FoG, the collapse
tracer evaluated on delta_L D(a_obs)/D(1).

Model: eps -> global FFT 2LPT ICs -> per-step long range from the analytic 2LPT density (as
`chunk_hmc_mosaic`) -> per chunk (pmap over 4 GPUs; NCH^2 chunks in STAGGERED groups of 4): BullFrog
N_P steps with the lightcone crossing selected per step bracket -> lightcone painting -> overlap-add.

Gradient: the reversible adjoint of `chunk_hmc_mosaic.back`, with cotangents INJECTED at every step
boundary. A particle crossing in bracket b at fraction t has
    xl = x_b + (x_b+1 - x_b) t,  pl = pi_b + (pi_b+1 - pi_b) t,  Dl = D_b + (D_b+1 - D_b) t,
t implicit in f(t) = |xl - obs| - r(Dl) = 0. With the painting's cotangents (gxl, gpl, gDl),
    gt = gxl.(dx) + gpl.(dpi) + gDl dD,   f_t = rhat.(dx) - r'(Dl) dD,   lam = -gt / f_t
    -> x_b+1 += t (gxl + lam rhat),  x_b += (1 - t)(gxl + lam rhat),  pi_b+1 += t gpl,  pi_b += (1 - t) gpl.
The reverse scan reconstructs (x_b, pi_b) exactly as the mosaic's adjoint does, so no history is stored.

Likelihood (ATLAS form, the window only through N^-1): the residual is whitened in REAL space,
h = (g - d) W(x) / sigma(x), sigma^2(x) = gbar(r) / (n_bar dx^3) (Poisson on the lightcone's own
expected abundance at that radius), W = 1 inside the observed sphere r <= R_obs, 0 outside; then the
multiscale taper acts on h: U_lik = (1/2N) sum_k wH T(k) |h_k|^2 (exact target: 1/2 sum_x h^2).
Start: the Wiener constrained realisation (user default), response calibrated through the lightcone
model and the window. Mass: 1 + F_lc(k) x (taper-matched ratio), F_lc = |R_h(k)|^2 / f_obs from the
same calibration (the lightcone's own Fisher, not the z = 0 box's).

    python lightcone_hmc_mosaic.py check C B        gradient vs central finite differences
    python lightcone_hmc_mosaic.py smoke C B        forward + gradient timing, peak memory
    python lightcone_hmc_mosaic.py run C B N_ITER L EPS N_SCALE TAG
Env: LH_NCH (4), LH_NP (12), LH_ROBS (0 = the in-plane half width), LH_OBSZ (0.5).
"""
from hyppm.settings import ENV  # the engine's settings layer (explicit Config settings -> environment -> default)
# (the persistent compile-cache keys of this module's programs do not depend on its line numbers: hyppm/jaxcache.py)
import json
from functools import partial
import os
import sys
import time
from pathlib import Path

import numpy as onp

# Default BullFrog steps per force mesh (2026-11-09, user: "Make 8 steps with in-loop PGD the 1x default, 2x with no PGD and 16 steps";
# P3M_VS_PGD_2026-11-02.md sec 10): 1x -> 8 (the 1x dynamics converge by 8 steps; with the fused in-loop PGD = the 2x/12 power at 1/3 the
# cost), 2x -> 16 (the 2x mesh improves to 16, nothing more at 24); both from 2LPT at a = 0.1. Was 12 at both since 2026-10-15. An explicit
# LH_NP wins; a run's stamp (pm_order.json n_p) beats both.
_NP_DEFAULT = "8" if ENV.get("LH_MF", "1") == "1" else "16"
ENV.setdefault("LC_NP", ENV.get("LH_NP", _NP_DEFAULT))
pass  # (sys.path self-insert removed on promotion into hyppm, 2026-10-01)
# LH_ALLOC (2026-10-19, user decision): the GPU allocator. auto (default) = JAX's BFC pool at 95% of the GPU for the HEFT
# tracer (one C = 512 HEFT chunk 12.7 + 17.0 -> 12.1 + 14.6 s: the platform allocator pays a real cudaMalloc / free of every
# call's tens-of-GiB temporary), the platform allocator otherwise; platform / bfc force one. BFC is per-configuration, not
# universal: it OOMs the S3 collapse tracer at C = 512, B = 32 (fragmentation) -- GRAVITY_SPLIT_RESULTS "HEFT chunk, IC
# stage". It PREALLOCATES the GPU: set LH_ALLOC=platform to share a GPU between processes. Must run before the backend starts
# (DI.init below is the first device touch on the production path); it overrides the launchers' platform export.
_ALLOC = ENV.get("LH_ALLOC", "auto")
assert _ALLOC in ("auto", "bfc", "platform"), _ALLOC
if _ALLOC == "bfc" or (_ALLOC == "auto" and ENV.get("LH_TRACER") == "heft"):
    _bk = getattr(sys.modules.get("jax._src.xla_bridge"), "_backends", None)
    if _bk:
        print("[alloc] WARNING: the JAX backend is already initialised; LH_ALLOC=bfc cannot take effect", flush=True)
    ENV.update(XLA_PYTHON_CLIENT_ALLOCATOR="default", XLA_PYTHON_CLIENT_PREALLOCATE="true",
                      XLA_PYTHON_CLIENT_MEM_FRACTION=ENV.get("LH_ALLOC_FRAC", "0.95"))
else:
    # platform for every non-HEFT tracer under auto too: a process that exports nothing would otherwise get JAX's default
    # BFC pool at 75% (the S3 C = 512 chunk OOMed that way, 2026-10-20; the launchers export platform themselves)
    ENV.update(XLA_PYTHON_CLIENT_ALLOCATOR="platform", XLA_PYTHON_CLIENT_PREALLOCATE="false")
from hyppm.lightcone import dist as DI  # noqa: E402
DI.init()
if ENV.get("XLA_PYTHON_CLIENT_ALLOCATOR") == "default" and DI.RANK == 0:
    print(f"[alloc] BFC pool, {float(ENV['XLA_PYTHON_CLIENT_MEM_FRACTION']):.0%} of each GPU preallocated "
          f"(LH_ALLOC={_ALLOC})", flush=True)
from hyppm.lightcone import prof as PF  # noqa: E402
from hyppm.lightcone import shard as SH  # noqa: E402                                           # LH_DIST=1: jax.distributed, before any device is touched
from hyppm.lightcone import chunk_hmc_mosaic as M  # noqa: E402
from hyppm.lightcone import lightcone_mosaic as LM  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

NCH = int(ENV.get("LH_NCH", 4))
NP = int(ENV.get("LH_NP", _NP_DEFAULT))  # BullFrog steps from a = 0.1: 8 at 1x / 16 at 2x since 2026-11-09 (was 12; 16 from 0.01 before 2026-10-15)
OBSZ = float(ENV.get("LH_OBSZ", 0.5))
M.N_P = NP
DT, DX = M.DT, M.DX
NDEV = int(ENV.get("LH_NDEV", 4))          # GPUs per chunk group (= per rank); 4 on Perlmutter
MAIN = DI.RANK == 0                                 # False on non-zero ranks of a multi-node run (no file writes)
NZA = int(ENV.get("LH_NZ", 1))                # active chunks along z (the plane: 1)
# LH_RECOMPUTE=1: keep neither the per-group lightcone caches nor the IC windows between the forward and the
# gradient -- regenerate them group by group inside the gradient (+1 chunk forward per gradient). The caches
# are ~8 GB of host memory per group at C = 256; a 4 x 4 x 1 Gpc/h run holds 8 groups per node.
RECOMP = ENV.get("LH_RECOMPUTE", "0") == "1"
def _gpu_mem():
    """the smallest local GPU's memory in bytes (0 if unknown)."""
    try:
        import subprocess
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout.split()
        return min(int(v) for v in out) * 2 ** 20
    except Exception:
        return 0


# DEVICE-RESIDENT mode (LH_DEVCACHE): full = IC windows, lightcone caches and window cotangents stay on the
# GPUs (>= 70 GiB GPUs); lite = the same but the IC windows are regenerated on the GPUs at each use instead of
# stored (40 GB GPUs); off = host mode. auto picks by GPU memory (the FFT-free plane only; checked in build).
_DC = ENV.get("LH_DEVCACHE", "auto")         # auto: full on >= 70 GiB GPUs, lite on 40 GB; off = host mode
DEVMODE = ({"1": "full", "full": "full", "lite": "lite", "0": "off", "off": "off"}[_DC] if _DC != "auto" else
           ("full" if _gpu_mem() > 70 * 2 ** 30 else "lite" if _gpu_mem() > 38 * 2 ** 30 else "off"))
_MEMLEAN = "1" if DEVMODE != "off" else "0"
SERIAL = ENV.get("LH_SERIAL_LEVELS", _MEMLEAN) == "1"
BWD_BARRIER = ENV.get("LH_BWD_BARRIER", "1") == "1"     # paint adjoint finished before the reverse N-body loop   # one painting level at a time (GPU memory)
PV_CKPRE = ENV.get("LH_PV_CKPRE", _MEMLEAN) == "1"      # paint adjoint: recompute the ladder prefix
PV_NZ = ENV.get("LH_PV_NZ", "0") == "1"                 # paint adjoint: draw each level's FoG noise in turn
ROOT = ENV.get("LH_ROOT", "illinois")        # lightcone crossing root finder: illinois | bisect | newton (opt-in draft, 2026-11-15)
NEWT = int(ENV.get("LH_NEWT", 2))             # LH_ROOT=newton: iterations
# LH_FORCE (2026-10-23): the chunk N-body force. "split" (default) = the production split: the long range from the per-epoch 2LPT
# potential windows (global or lptbc), the all-fine open short range, two gathers. "convf" = the convolution-shaped step of
# documentation/PM_CONVOLUTION_DESIGN.md (harness QH_LRSRC=convf, gradient convf_grad_c512.py): the long range EVOLVED -- per step
# w_k = B_k + far(RS(own deposit)), B_k = PW_k - far(RS(2LPT lattice + ghosts at epoch k)) precomputed per forward, far = the open
# multilevel Gaussian-sum far field (hyppm.gravity.split.multilevel_conv), short range multilevel on the same deposit, ONE
# 3-channel gather; explicit transpose as a custom VJP. Open tile (CH_GHOST > 0) and 1x mesh only. Pinned per run (pm_order.json).
# DEFAULT "auto" since 2026-10-23 (user: "make convf the default"): convf on the open tile at the 1x mesh, split otherwise (the
# periodic local box and MF > 1 have no convf path). A run stamps the RESOLVED force; runs without the field stay split.
FORCE = ENV.get("LH_FORCE", "auto")
assert FORCE in ("auto", "split", "convf", "pyr"), FORCE
# LH_MF (2026-11-04, user: "port the pyramid into lightcone_hmc_mosaic and make it the default"): the chunk's short-range force mesh
# at DX / MF (chunk_hmc_mosaic.make_chunk MF). Pinned per run (pm_order.json `mf`; a run without the field was made at MF = 1).
# LH_FORCE=pyr (= "auto" on the open tile at MF = 2): the convf long range (B_k + far(RS(own lattice-mesh deposit))) merged into the
# PYRAMID short range on the fine mesh (hyppm/gravity/split/pyramid_sr.make_fast: Gaussian cascade on 2 levels with transfer
# compensation, Pallas passes, hand-coded adjoint) -- one fine potential, one fine derivative, one fine gather.
# PM_CONVOLUTION_DESIGN.md "Pyramid short range on the 2x mesh" and the sections after it.
# EXPLICIT, default 1 (user, 2026-11-04: "The resolution should always be specified when these are called, or default 1x, let the
# memory and other flexible aspects then fit to the hardware"): LH_MF=1|2 or make_lc_chunk(mf=); never chosen from the hardware.
# What adapts to the device is the MEMORY layout at the chosen MF (build: plan_mem -> LH_LCCACHE_PARK / LH_BWD_SPLIT).
MF = ENV.get("LH_MF", "1")
if MF == "auto":
    raise SystemExit("LH_MF=auto was removed (2026-11-04): give the force mesh explicitly, LH_MF=1 (default) or 2; the memory layout "
                     "adapts to the device at that resolution")
MF = int(MF)
assert MF in (1, 2), MF


def device_usable_gib():
    """this process's usable device memory (GiB): the BFC pool's limit when it reports one, else the card's total from nvidia-smi
    (x 0.98: the CUDA context and library workspaces)."""
    try:
        st = jax.local_devices()[0].memory_stats() or {}
        if st.get("bytes_limit"):
            return st["bytes_limit"] / 2 ** 30
    except Exception:  # noqa: BLE001
        pass
    try:
        import subprocess
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()
        return 0.98 * min(int(v) for v in out) / 1024.0
    except Exception:  # noqa: BLE001
        return 0.0


def resolve_mf(C):
    return MF
# LH_PGD (2026-11-02, user: "make the PGD a stated default in production forward, with a free alpha"): Potential Gradient Descent
# (hyppm.gravity.pgd; Dai, Feng & Seljak 2018) applied ONCE to each chunk's crossing positions before RSD and painting:
# x' = x + alpha grad[K (*) delta], K = O_l O_s / k^2 as a fitted Gaussian sum on the chunk's own open mesh (FFT-free, chunk-local,
# explicit adjoint). "auto" (default) = OFF for a new run since 2026-11-13 (was ON 2026-11-02 .. 11-13; LH_PGD=on to build it), pinned in pm_order.json (`pgd`: on, k_l, k_s) like the force; a pre-existing
# run without the field stays OFF. alpha is a FREE parameter: forward(pgd_alpha=) / grad_through(pgd_alpha=) take any value (default
# LH_PGD_ALPHA = 0.015, the value that flattens the z = 0 matter power at dx = 1.95 on Quijote fid512; the Abacus z = 0.2 state of
# REALISTIC_HALO_MODEL 7.57 needs 0.1 -- state-dependent, hence free) and last["g_pgd"] is dU/dalpha. Measurements and the comparison
# with the P3M pair force: documentation/P3M_VS_PGD_2026-11-02.md, P3M_HALO_CORRECTION_DESIGN sec 11.7.
PGD_MODE = ENV.get("LH_PGD", "auto")
assert PGD_MODE in ("auto", "on", "off"), PGD_MODE
PGD_KL, PGD_KS = float(ENV.get("LH_PGD_KL", 0.35)), float(ENV.get("LH_PGD_KS", 1.6))
# LH_PGD_KIND (2026-11-05, user: "wire this as the default over standard PGD"; P3M_VS_PGD_2026-11-02.md sec 5): "loop" (DEFAULT for a new run)
# = PGD INSIDE the BullFrog loop as a band-passed extra force, acc(x_mid) + g S(x_mid) on steps > LH_PGD_K (6), S = grad[K (*) delta]
# of the chunk's own evolved deposit -- a kick, so the reversible adjoint carries it and dU/dg comes out of the reverse scan; it keeps
# the evolved field's one-point statistics (sec 5 item 3) where the post-hoc displacement over-compresses cores. "post" = the
# 2026-11-02 post-hoc displacement of the crossing positions. Pinned per run (pgd.kind); a stamp without a kind is "post".
# The free amplitude is the same argument (forward(pgd_alpha=), last["g_pgd"]); its default per kind: loop g 0.6 (LH_PGD_G; fid512
# z = 0, 1x, 12 steps), post alpha 0.015 (LH_PGD_ALPHA).
# LH_PGD_KIND=bank (2026-11-06, user: "port the gains to the mosaic and lightcone"; documentation/P3M_VS_PGD_2026-11-02.md sec 7-7.3): the
# in-loop force as a k-SHAPED extra gravity, grad[(sum_j g_j K_j) (*) delta], K_j = b_j(k) O_s(k) / k^2 on log-k bands (LH_PGD_BANK_EDGES,
# k_lo LH_PGD_BANK_KLO, widths up to LH_PGD_BANK_SMAX) sharing ONE Gaussian-width set (hyppm.gravity.pgd.fit_band_bank): one FFT-free
# synthesis per kick for any gain vector, explicit adjoint (pgd.make_bank_open). The gains are a free VECTOR (forward(pgd_alpha=vector),
# last["g_pgd"] = dU/dgains); default LH_PGD_GAINS = the matter calibration on 18 Abacus c000 boxes (1x, 12 steps from a = 0.1, z = 0.2;
# results/pgdband_gain_prior.json holds its mean and marginalisation covariance, and the galaxy-joint one for potential-width HEFT).
# Replaces T(k) in the field likelihood (no transfer on the field, no band terms: SAMPLING_RESULTS 9.88). Pinned like the other kinds.
PGD_KIND = ENV.get("LH_PGD_KIND", "loop")
assert PGD_KIND in ("loop", "post", "bank"), PGD_KIND
# the in-loop force acts on the second half of the steps (steps > PGD_K): NP // 2 by default (2026-11-09; was a fixed 6 for NP = 12), pinned
PGD_K = int(ENV.get("LH_PGD_K", NP // 2))
# Default = the REDUCED bank (no band below k 0.08: 5 bands, 15 Gaussians up to 15 Mpc/h, 28-cell halo) -- same P and 1 - r as the
# 6-band one on all 19 calibration boxes, at the cost of the single-band in-loop PGD (C = 128 2x2x1 gate: 2.21 / 3.76 s fwd / grad vs
# 2.23 / 3.85 loop, 4.68 / 7.81 full bank). The 6-band bank: LH_PGD_BANK_EDGES=0.08,0.15,0.25,0.4,0.65 LH_PGD_BANK_KLO=0.03
# LH_PGD_BANK_SMAX=40 with LH_PGD_GAINS from results/pgdband_gain_prior.json:matter_full6.
PGD_BANK = dict(edges=tuple(float(v) for v in ENV.get("LH_PGD_BANK_EDGES", "0.15,0.25,0.4,0.65").split(",")),
                k_lo=float(ENV.get("LH_PGD_BANK_KLO", 0.08)), smax=float(ENV.get("LH_PGD_BANK_SMAX", 15.0)))
PGD_GAINS0 = (0.0383, 0.0942, 0.2313, 0.4202, 0.9467)


def pgd_default(kind):
    """the default PGD amplitude of a kind: loop g (scalar), post alpha (scalar), bank gains (vector)."""
    if kind == "bank":
        v = ENV.get("LH_PGD_GAINS")
        return onp.asarray([float(x) for x in v.split(",")] if v else PGD_GAINS0, onp.float64)
    return float(ENV.get("LH_PGD_G", 0.6)) if kind == "loop" else float(ENV.get("LH_PGD_ALPHA", 0.015))


PGD_ALPHA0 = pgd_default(PGD_KIND)
# LH_PGD_FUSE (2026-11-09 default): None = auto (fused where supported), True = 1 (required), False = 0 (unfused); a run's stamp beats it
PGD_FUSE_ON = {"1": True, "0": False}.get(ENV.get("LH_PGD_FUSE", "auto"), None)
# LH_GR_INTERLEAVE=1 (default; 2026-10-23): smoothing + restriction (and the transposed prolongation + smoothing) interleaved per
# axis (long_range.gaussian_restrict / prolong_gaussian): 13.0 -> 7.3 ms on the long-range source's 400^3 padded window at C = 256,
# 4.7 -> 2.2 ms for convf's anti-alias; equal up to float32 summation order (max rel 3e-7). 0 = the composed operators.
if ENV.get("LH_GR_INTERLEAVE", "1") == "1":
    GR = lambda f, sg, h, F: M.lr.gaussian_restrict(f, sg, h, F, 5)
    PG = lambda c, F, sg, h: M.lr.prolong_gaussian(c, F, sg, h, 5)
else:
    GR = lambda f, sg, h, F: M.lr.restrict_lagrange(M.lr.gaussian_fine(f, sg, h), F, 5)
    PG = lambda c, F, sg, h: M.lr.gaussian_fine(M.lr.prolong_lagrange(c, F, 5), sg, h)
ABL = ENV.get("LH_ABL", "")                   # gradient-check ablations only

# ---- TRACER CHANNELS (REALISTIC_HALO_MODEL.md S2). Default off: the painted galaxy field is one field, exactly as
# before. LH_TRACER_BASIS=J > 0: the forward keeps J galaxy channels G_j = sum_l B_j(l) P_l, P_l the level-l painted
# field (fixed coefficient C_l included), B_j linear hats on the level index (a PARTITION OF UNITY over levels
# 4..13), so sum_j G_j is the old field exactly and coefficients c_j rescale the mass weighting smoothly
# (s_l = sum_j c_j B_j(l) multiplies level l). LH_TRACER_MATTER=1 adds one channel: the unweighted core-owned matter
# at its redshift-space position (O_1, no FoG). forward(...) returns the field at the reference coefficients C0
# (galaxy channels 1, matter 0) unless channels=True; grad_through(..., cvec) takes the coefficients the cotangent
# was formed with (by the envelope theorem the profiled objective's gradient is the fixed-c gradient).
TRACER_NB = int(ENV.get("LH_TRACER_BASIS", 0))
TRACER_MAT = ENV.get("LH_TRACER_MATTER", "0") == "1"
# S3 (LH_TRACER_SPLIT=1): every hat splits into a CENTRAL channel (deposited at the redshift-space position, no FoG)
# and a SATELLITE channel with a DETERMINISTIC Fingers-of-God kernel -- the 3-node Gauss-Hermite expectation of a radial
# Gaussian (nodes 0, +-sqrt(3) sigma; weights 2/3, 1/6, 1/6: exact through the 5th moment), replacing the frozen
# per-particle draws. Width sigma_sat,l(a) = LH_FOG_ALPHA x sigma_add,l x E(a)^(alpha_v - 1) / a: the simulation-measured
# mass dependence (sigma_add, z = 0) carried to the particle's epoch by the virial scaling sigma_v ~ (E M)^alpha_v
# (Evrard+08, alpha_v = 0.3361) and the comoving conversion v / (a H). Reference c0: centrals 1 - f_sat, satellites
# f_sat (LH_FSAT0, default 0.30, the calibration HOD's).
TRACER_SPLIT = ENV.get("LH_TRACER_SPLIT", "0") == "1"
FOG_ALPHA = float(ENV.get("LH_FOG_ALPHA", 1.0))
# LH_FSAT0: one value (every hat) or one per hat ("0.15,0.3,0.45", low -> high mass); LH_TRACER_C0_MAT: the O_1
# reference coefficient (default 0). Both define the reference c0 -- and therefore the MOCK's truth (7.13: a truth
# strictly inside the constrained parametrisation, O_1 > 0 and satellite fractions rising with mass).
_fs = [float(v) for v in ENV.get("LH_FSAT0", "0.30").split(",")]
FSAT0 = _fs[0] if len(_fs) == 1 else onp.asarray(_fs)
C0_MAT = float(ENV.get("LH_TRACER_C0_MAT", 0.0))
assert not (TRACER_MAT or TRACER_SPLIT) or TRACER_NB > 0, "the matter / split channels need LH_TRACER_BASIS >= 1"
NGAL = TRACER_NB * (2 if TRACER_SPLIT else 1)          # galaxy channels (central hats, then satellite hats)
NCHAN = NGAL + (1 if TRACER_MAT else 0) if TRACER_NB > 0 else 0


def tracer_basis(nb, levels):
    """(nb, n_levels) linear hats on the level index, nodes evenly spaced over the ladder; columns sum to 1."""
    lv = onp.asarray(levels, onp.float64)
    if nb <= 1:
        return onp.ones((1, len(lv)))
    nodes = onp.linspace(lv[0], lv[-1], nb)
    h = nodes[1] - nodes[0]
    B = onp.maximum(0.0, 1.0 - onp.abs(lv[None, :] - nodes[:, None]) / h)
    assert onp.allclose(B.sum(0), 1.0)
    return B


TRACER_B = tracer_basis(TRACER_NB, M.LEVELS) if TRACER_NB > 0 else onp.zeros((0, len(M.LEVELS)))
# (2026-11-16) M.LEVELS = the collapse levels THIS spacing resolves (hs_collapse_anneal.resolved_levels: 4 .. 13 at 1000 / 512, 9 .. 13 at
# 1000 / 256, 13 alone at 1000 / 128); the hats span that set, so a hat's mass range depends on the spacing -- coefficients are per spacing.
assert TRACER_NB <= max(len(M.LEVELS), 1), (f"LH_TRACER_BASIS={TRACER_NB} hats but dx = {M.DX:g} Mpc/h resolves only the collapse levels {M.LEVELS}")
_fsv = onp.broadcast_to(onp.asarray(FSAT0, float), (TRACER_NB,)) if TRACER_NB > 0 else onp.zeros(0)
TRACER_C0 = onp.concatenate(([1.0 - _fsv, _fsv] if TRACER_SPLIT else [onp.ones(TRACER_NB)])
                            + [onp.full(1 if TRACER_MAT else 0, C0_MAT)]).astype(onp.float32)

# ---- HEFT + FoG MIXTURE TRACER (REALISTIC_HALO_MODEL.md 7.20-7.23; LH_TRACER=heft -- the DEFAULT TRACER for new work by
# user decision 2026-10-06, but not the code default: "ladder" stays the default so queued ladder runs are byte-identical).
# The LOCAL HEFT operators (hyppm/tracer/heft_local.py: O_1, O_delta, O_delta2, O_s2, O_lap from the chunk's delta_L and
# psi1, local stencils only) at the particle's growth; galaxy field
#     g = dep(s, sum_n a_n O_n) + GH_sigma(s, sum_n b_n O_n)
# (dep: CIC at the redshift-space position; GH_sigma: the 3-node Gauss-Hermite LOS kernel, width sigma(a) =
# sigma_1 E(a)^(alpha_v - 1)/a), i.e. the FoG mixture (1 - f_s) delta + f_s Gaussian with a = c (1 - f_s), b = c f_s.
# The FoG parameters (f_s, sigma_1) are a RUNTIME ARGUMENT of the chunk functions (HEFT_FOG, settable without a recompile)
# and the adjoint returns their gradient (last["g_fog"]). LH_HEFT_MODE picks the channel set the driver sees:
#   channels (default): 5 channels G_n = (1 - f_s) C_n + f_s S_n, coefficients c (20 deposits / chunk);
#   split:   10 channels C_1..5 (central), S_1..5 (satellite) -- a = c(1-f_s), b = c f_s are then the LINEAR
#            coefficients, so a fixed-IC fit profiles c AND f_s exactly (bias inference; 20 deposits);
#   combined: 1 channel at the reference c0 and HEFT_FOG (4 deposits / chunk: the held-coefficient MAP).
# TRACER_C0 = LH_HEFT_C0 (5 numbers, abacus_heft_local_calib.py) mapped to the mode's channels; hold it in a MAP with
# LA_TRACER_FIXED=1 LA_TRACER_C_HOLD=<TRACER_C0 as printed by the driver>.
TRACER_KIND = ENV.get("LH_TRACER", "ladder")
HEFT = TRACER_KIND == "heft"
# LH_TRACER=none (2026-11-16, user: "The basic model should be DM only ... run with/without galaxies"): no galaxy layer. The model's
# first output IS the matter field (the tile's own real-space deposit of its crossing positions, one TSC deposit instead of two), and
# the gradient is the VJP of that deposit: no operators, no RSD, no FoG.
NOTRACER = TRACER_KIND == "none"
FOG_POT = False                                     # LH_HEFT_FOG_KIND=potential (HEFT only; set below)
assert TRACER_KIND in ("ladder", "heft", "none"), TRACER_KIND
if NOTRACER:
    assert TRACER_NB == 0, "LH_TRACER=none has no channels: leave LH_TRACER_BASIS unset"
if HEFT:
    assert TRACER_NB == 0, "LH_TRACER=heft replaces the ladder's channels: leave LH_TRACER_BASIS unset"
    HEFT_MODE = ENV.get("LH_HEFT_MODE", "channels")
    assert HEFT_MODE in ("channels", "split", "combined"), HEFT_MODE
    HEFT_FOG = onp.asarray([float(ENV.get("LH_HEFT_FS", 0.0)), float(ENV.get("LH_HEFT_SIG", 0.0))],
                           onp.float32)                            # (f_s, sigma at a = 1 [Mpc/h]); mutable at runtime
    HEFT_RS = float(ENV.get("LH_HEFT_RS", 0.0)) or None     # operator smoothing (default 1/Lambda, heft_local)
    # LH_HEFT_ORTHO=<json from heft_local.ortho_constants>: the Lagrangian-orthogonalised basis (7.24); unset = raw basis
    HEFT_ORTHO = (json.load(open(ENV["LH_HEFT_ORTHO"])) if ENV.get("LH_HEFT_ORTHO") else None)
    assert 0.0 <= HEFT_FOG[0] < 1.0 and HEFT_FOG[1] >= 0.0
    HEFT_C = onp.asarray([float(v) for v in ENV.get("LH_HEFT_C0", "1,0,0,0,0").split(",")], onp.float32)
    assert HEFT_C.shape == (5,), "LH_HEFT_C0 needs 5 coefficients (O_1, O_delta, O_delta2, O_s2, O_lap)"
    # LH_HEFT_FOG_KIND=potential (2026-11-09, user: "Get the production up to speed for 512^3 with Potential-FoG HEFT and IC gradients";
    # CLAUDE.md "HEFT redshift-space dispersion = the POTENTIAL width"; best practice SAMPLING_RESULTS 9.83 sec 5): every particle moves along its
    # LOS by sigma_i xi_i (xi_i frozen, hashed from its GLOBAL lattice coordinates: tiling-invariant), sigma_i = alpha sqrt(w softplus((psi_i - D0) / w)
    # / 3), psi = K (*) (rho(crossing positions) - 1) with K = PGD's band kernel O_l O_s / k^2 (k_l LH_PGD_KL, k_s LH_PGD_KS) by the FFT-free
    # Gaussian sum with its explicit symmetric adjoint, rematerialised; D0 LH_FOG_D0 30 (Mpc/h)^2, w LH_FOG_W 0.05 D0, alpha LH_FOG_ALPHA 1.2 = HEFT_FOG[1]
    # (free: last["g_fog"][1] = dU/dalpha). One deposit of the operator weights at the displaced position replaces the central + satellite mixture.
    # DEFAULT since 2026-11-09 (the user's 2026-11-05 decision "adopt the potential-FoG instead of the kernel as default", now that it is
    # ported): LH_HEFT_FOG_KIND=auto -> potential in the channels / combined modes, the mixture in split mode (the mixture's own calibration
    # layout) or when its parameters LH_HEFT_FS / LH_HEFT_SIG are given explicitly. Pinned per run (pm_order.json heft_fog, pin_run): runs
    # stamped before it keep the mixture.
    _fk = ENV.get("LH_HEFT_FOG_KIND", "auto")
    assert _fk in ("auto", "mixture", "potential"), _fk
    if _fk == "auto":
        _fk = "mixture" if (HEFT_MODE == "split" or ENV.get("LH_HEFT_FS") or ENV.get("LH_HEFT_SIG")) else "potential"
    FOG_POT = _fk == "potential"
    HEFT_FOG_MIX = HEFT_FOG.copy()
    # the potential width's (D0, alpha) PER GRID SPACING (2026-11-16, user: "set new default HEFT values"): the band potential is shallower on
    # a coarser grid (its k_s is above the Nyquist at 256 per Gpc/h), so the 512-tier values disperse too few particles there. 256 per
    # Gpc/h: D0 10, alpha 2.2 -- the bracketed optimum of the tier-to-tier transfer scan (DIFFPM_DESIGN.md 7.2: the 256 tier then reproduces
    # the 512 tier's galaxy field to ~0.5% in power at k <= 0.2 with refitted coefficients). A transfer value, not an Abacus calibration.
    # Other spacings: the 512-tier values, uncalibrated. Pinned per run (pm_order.json heft_fog_pot).
    FOG_POT_TIER = {512: (30.0, 1.2), 256: (10.0, 2.2)}.get(int(round(1000.0 / DX)) if abs(1000.0 / DX - round(1000.0 / DX)) < 1e-6 else -1, (30.0, 1.2))
    HEFT_FOG_POT = onp.asarray([0.0, float(ENV.get("LH_FOG_ALPHA", FOG_POT_TIER[1]))], onp.float32)
    FOG_D0 = float(ENV.get("LH_FOG_D0", FOG_POT_TIER[0]))
    FOG_W = float(ENV.get("LH_FOG_W", 0.05 * FOG_D0))
    if FOG_POT:
        assert HEFT_MODE in ("channels", "combined"), "LH_HEFT_FOG_KIND=potential: channels or combined mode (no central / satellite split)"
        HEFT_FOG[:] = HEFT_FOG_POT
    NGAL = NCHAN = dict(channels=5, split=10, combined=1)[HEFT_MODE]
    TRACER_C0 = dict(channels=HEFT_C, split=onp.concatenate([HEFT_C * (1 - HEFT_FOG[0]), HEFT_C * HEFT_FOG[0]]),
                     combined=onp.ones(1))[HEFT_MODE].astype(onp.float32)


def rprime(D, Dt, rt):
    """dr/dD of the piecewise-linear r(D) the selection bisects on: its SEGMENT slope (a smoothed
    table gradient differs at the per-cent level near knots and breaks the implicit derivative)."""
    return jax.vmap(jax.grad(lambda d: jnp.interp(d, Dt, rt)))(D)


# LH_LC_CROSS (2026-11-10, user: "work now on the exact lightcone crossing"): the in-step path the crossing is solved on, as weights of the
# bracket ends (x0, p0) -> (x1, p1) at the D-fraction t (D = D0 + dD t; p = dx/dD, BullFrog's momentum; its drift halves are exactly dD / 2):
#   linear  -- the chord: xl = x0 + (x1 - x0) t, pl = p0 + (p1 - p0) t (the original rule; runs stamped before 2026-11-10)
#   dkd     -- the integrator's own path: drift with p0 to the mid-step kick, then with p1 (xl = x0 + t dD p0 for t <= 1/2, x1 - (1 - t) dD p1
#              after; pl = p0 / p1): exact for the drift-kick-drift step, a kink at the kick
#   hermite -- the cubic matching positions AND velocities at both ends (pl = its D-derivative)
# Pinned per run (pm_order.json `crossing`). LH_LC_STOP (default 1): a chunk's step k runs only while one of its particles has not crossed
# yet (lax.cond per device; the reverse pass skips the same steps, recovered from the crossing brackets) -- exact, no geometric margin.
# DEFAULT hermite for new runs (2026-11-10: lc_cross_accuracy.py, interpolation error vs a 64-step crossing at 8 steps: position rms 0.0004 vs the
# chord's 0.008 Mpc/h, LOS RSD shift 0.005 vs 0.022; FD gradient gate equal to the chord's); runs stamped before keep "linear" (pin_run)
LC_CROSS = ENV.get("LH_LC_CROSS", "hermite")
assert LC_CROSS in ("linear", "dkd", "hermite"), LC_CROSS
LC_STOP = ENV.get("LH_LC_STOP", "1") == "1"
# LH_LC_MARGIN (Mpc/h, default 80): the forward's B_k precompute skips epochs a chunk can no longer reach -- bracket k is needed only while
# r(D_k) >= (the chunk mesh's nearest distance to the observer) - margin (margin >= the largest particle displacement); the dynamics
# stop is capped at the same bracket, and particles still uncrossed there are counted in the forward's unfound output (must be 0)
LC_MARGIN = float(ENV.get("LH_LC_MARGIN", 80.0))


def cross_weights(t, dD):
    """(X, P, dX, dP): xl = sum_j X_j e_j, pl = sum_j P_j e_j over e = (x0, p0, x1, p1), and their t-derivatives."""
    one, z = jnp.ones_like(t), jnp.zeros_like(t)
    if LC_CROSS == "linear":
        return (1 - t, z, t, z), (z, 1 - t, z, t), (-one, z, one, z), (z, -one, z, one)
    if LC_CROSS == "dkd":
        a = t <= 0.5
        f, g = jnp.where(a, one, z), jnp.where(a, z, one)
        return ((f, jnp.where(a, t * dD, z), g, jnp.where(a, z, -(1 - t) * dD)), (z, f, z, g),
                (z, f * dD, z, g * dD), (z, z, z, z))
    t2, t3 = t * t, t * t * t
    h = (2 * t3 - 3 * t2 + 1, (t3 - 2 * t2 + t) * dD, -2 * t3 + 3 * t2, (t3 - t2) * dD)
    h1 = (6 * t2 - 6 * t, (3 * t2 - 4 * t + 1) * dD, -6 * t2 + 6 * t, (3 * t2 - 2 * t) * dD)
    h2 = (12 * t - 6, (6 * t - 4) * dD, -12 * t + 6, (6 * t - 2) * dD)
    return h, tuple(v / dD for v in h1), h1, tuple(v / dD for v in h2)


def cross_comb(W, x0, p0, x1, p1):
    return W[0][:, None] * x0 + W[1][:, None] * p0 + W[2][:, None] * x1 + W[3][:, None] * p1


def crossing_vjp(gxl, gpl, gDl, x0, p0, x1, p1, rh, rp, t, dD):
    """VJP of the lightcone crossing xl = X(t) . e, pl = P(t) . e (e = (x0, p0, x1, p1), cross_weights), Dl = D0 + dD t with t
    implicit in |xl - obs| - r(Dl) = 0 (rh: the unit vector obs -> xl, rp = dr/dD at Dl). Returns the cotangents at (x0, p0, x1, p1)."""
    X, P, dX, dP = cross_weights(t, dD)
    xt, pt = cross_comb(dX, x0, p0, x1, p1), cross_comb(dP, x0, p0, x1, p1)
    gt = jnp.sum(gxl * xt, -1) + jnp.sum(gpl * pt, -1) + gDl * dD
    ft = jnp.sum(rh * xt, -1) - rp * dD
    lam = -gt / jnp.where(jnp.abs(ft) > 1e-12, ft, 1e-12)
    if ABL == "nolam":                                  # ablation: drop the implicit crossing-time term
        lam = 0.0 * lam
    jx = gxl + lam[:, None] * rh
    return tuple(X[j][:, None] * jx + P[j][:, None] * gpl for j in range(4))


def _slot_map(f, v):
    """f on a cache entry -- except the host-resident pair-acceleration cache of LH_PP_CACHE, which the B_k slot carries as (B_k, APP):
    f (pin / unpin / place) applies to B_k only, APP stays where the forward put it."""
    return ((f(v[0]),) + tuple(v[1:])) if isinstance(v, tuple) else f(v)


# ---- the memory planner's on-disk memo (LH_PLAN_CACHE, 2026-11-21) ----
_PLAN_PREFIX = ("LH_", "CH_", "PG_", "HYPPM_", "IC_", "SEPCONV_", "SR_", "PYR_", "PP_", "XLA_", "JAX_", "TF_", "NVIDIA_", "CUDA_VISIBLE")
_SRC_HASH = []


def _src_hash():
    """sha256 over every engine source file (hyppm/, diffpm/): any code change is a new key (computed once per process, ~0.1 s)."""
    if not _SRC_HASH:
        import hashlib
        h = hashlib.sha256()
        root = Path(__file__).resolve().parents[2]
        for pkg in ("hyppm", "diffpm"):
            for f in sorted((root / pkg).rglob("*.py")):
                h.update(str(f.relative_to(root)).encode()); h.update(f.read_bytes())
        _SRC_HASH.append(h.hexdigest())
    return _SRC_HASH[0]


def _plan_key(fused, geo):
    """the key: source hash, the explicit settings layer, every engine-prefixed environment variable (switches read at TRACE time are
    covered by the environment, not only by the read record), the settings read so far, the geometry, device kind and jax version."""
    import hashlib
    from hyppm import settings as _S
    env = {k: v for k, v in os.environ.items() if k.startswith(_PLAN_PREFIX)}
    rd = {k: v["value"] for k, v in _S.snapshot().items()}
    rec = dict(src=_src_hash(), explicit=_S.explicit(), env=env, read=rd, geo=repr(geo), fused=bool(fused), jax=jax.__version__,
               dev=jax.devices()[0].device_kind, x64=bool(jax.config.jax_enable_x64))
    return hashlib.sha256(json.dumps(rec, sort_keys=True, default=str).encode()).hexdigest()[:32]


def _plan_dir():
    from hyppm import _data
    return _data.scratch() / "hyppm_plan_cache"


def _plan_load(key):
    try:
        return json.loads((_plan_dir() / f"{key}.json").read_text())
    except Exception:  # noqa: BLE001  (missing / unreadable: plan afresh)
        return None


def _plan_store(key, out):
    try:
        d = _plan_dir(); d.mkdir(parents=True, exist_ok=True)
        tmp = d / f"{key}.json.{os.getpid()}"
        tmp.write_text(json.dumps(out)); os.replace(tmp, d / f"{key}.json")
    except Exception:  # noqa: BLE001  (a read-only scratch must not fail the build)
        pass


from hyppm.lightcone import lc_lut, lc_convf, lc_heft_fog  # noqa: E402  (blocks split out of make_lc_chunk)


def make_lc_chunk(C, B, cosmo, sched, src, T, mf=None):
    """Per-chunk lightcone forward and its adjoint (built on make_chunk's step and painting pieces)."""
    _late = {}                                           # filled below: names defined later that the split-out blocks' functions use
    MFc = int(mf) if mf is not None else resolve_mf(C)
    if DI.RANK == 0:
        print(f"[build] short-range force mesh dx / {MFc} ({'make_lc_chunk(mf=)' if mf is not None else 'LH_MF=' + str(MF)})", flush=True)
    CH = M.make_chunk(C, B, cosmo, sched, src, MF=MFc)
    R = CH["raw"]
    L = CH["L"]
    Lp, G = CH["Lp"], CH["G"]                           # the open tile (CH_GHOST): psi windows / mesh of Lp = L + 2G
    n = L ** 3
    BOXL = L * DX
    ch = min(n, 2 ** 21)
    CONSTS = jnp.asarray(R["consts"], DT)
    allD = jnp.asarray(onp.asarray(sched["all_D"], dtype=onp.float64)[:NP + 1], DT)
    Dt, rt, aDpt = (jnp.asarray(T[k], DT) for k in ("D", "r", "aDp"))
    D1 = float(T["D1"])
    growth_is = lambda q, a, b: tuple(v.astype(DT) for v in M.driver.initial_state(cosmo, q, a, b, M.A_INI))
    sig = {l: float(R["sig_los"][l]) for l in M.LEVELS}

    # r(D) inside bracket k is read from a short CONTIGUOUS slice of the same (Dt, rt) table that covers the bracket
    # with a 2-knot margin: the same knots and the same jnp.interp arithmetic as the whole table (bit-identical), but
    # the per-particle binary search runs over KS entries instead of 6000 (GRAVITY_SPLIT_RESULTS, "Speed changes
    # applied"). rprime (the crossing adjoint) keeps the whole table: same segments, same slopes.
    _Dth, _aDh = onp.asarray(Dt), onp.asarray(allD)
    _i0 = onp.searchsorted(_Dth, _aDh[:-1], "right") - 3
    _i1 = onp.searchsorted(_Dth, _aDh[1:], "left") + 3
    KS = int(min(len(_Dth), (_i1 - _i0).max() + 1))
    SUB0 = jnp.asarray(onp.clip(_i0, 0, len(_Dth) - KS), jnp.int32)

    # LH_RPRIME=lut (OPT-IN draft, 2026-11-15; default "interp" = rprime's vmap(grad(interp)) over the whole table): the SAME segment
    # slope of the same piecewise-linear r(D), found without a per-particle binary search. A uniform-in-D lookup table with cells
    # narrower than half the smallest knot spacing gives a segment index that is at most 2 below the true one (1-cell safety margin for
    # the float32 cell index); two comparisons against the next knots finish it. back_lc's per-step recompute of dr/dD (LH_BLC_RECOMP)
    # was 47 ms of a 126 ms reverse step at C = 256 with the binary search.
    # DEFAULT "lut" since 2026-11-16 (user: "Make the 6 switches above default"), with LH_INTERP / LH_BLC_BARRIER / LH_FOG_REMAT=0 /
    # PG_PALLAS / PG_PALLAS_PAINT: each gated equivalent to the previous path at the run-to-run floor (CODE_AUDIT addenda 2026-11-15);
    # "interp" restores the binary search.
    RPRIME_LUT = ENV.get("LH_RPRIME", "lut") == "lut"
    # LH_INTERP=lut (OPT-IN draft, 2026-11-15): the same lookup for every per-particle VALUE interpolation on the D table -- r(D) inside
    # the crossing root finder (8 evaluations per step with the Illinois rule), a D'(D) in the RSD shift, a(D) in the painting --
    # jnp.interp's own arithmetic on the segment the table lookup finds (no binary search).
    INTERP_LUT = ENV.get("LH_INTERP", "lut") == "lut"            # default since 2026-11-16
    if RPRIME_LUT or INTERP_LUT:
        # moved to hyppm/lightcone/lc_lut.py (2026-11-17): lookup-table slope / interpolation of the lightcone tables r(D), a D'(D) (LH_RPRIME / LH_INTERP = lut)
        _o = lc_lut.build(sys.modules[__name__], _late, Dt, INTERP_LUT, RPRIME_LUT, T, _Dth, rt)
        interp_lut, rprime_lut = (_o[_k] for _k in ('interp_lut', 'rprime_lut'))
    interp_D = (lambda D, fp: interp_lut(D, fp)) if INTERP_LUT else (lambda D, fp: jnp.interp(D, Dt, fp))

    def select(x0, p0, x1, p1, D0, D1_, st, obs, k):
        """bisection for the crossing in bracket [D0, D1_] (lightcone_mosaic.chunk's rule). A bracket in which no
        particle crosses skips the root finder (lax.cond, per device): nothing is updated there anyway."""
        xl, pl, Dl, tt, bb, found = st
        Dk = jax.lax.dynamic_slice(Dt, (SUB0[k],), (KS,))
        rk = jax.lax.dynamic_slice(rt, (SUB0[k],), (KS,))
        dD = D1_ - D0
        f = lambda t: jnp.linalg.norm(cross_comb(cross_weights(t, dD)[0], x0, p0, x1, p1) - obs, axis=-1) - (interp_lut(D0 + dD * t, rt) if INTERP_LUT else jnp.interp(D0 + dD * t, Dk, rk))
        f1 = jnp.linalg.norm(x1 - obs, axis=-1) - jnp.interp(D1_, Dk, rk)
        cross = (~found) & (f1 >= 0)
        if ROOT == "newton":
            t = jax.lax.cond(jnp.any(cross), lambda: root_newton(x0, p0, x1, p1, obs, D0, dD, Dk, rk, f1), lambda: jnp.zeros(x0.shape[0], DT))
        else:
            t = jax.lax.cond(jnp.any(cross), lambda: root(f, f1, x0.shape[0]), lambda: jnp.zeros(x0.shape[0], DT))
        c3 = cross[:, None]
        Wx, Wp, _, _ = cross_weights(t, dD)
        return (jnp.where(c3, cross_comb(Wx, x0, p0, x1, p1), xl), jnp.where(c3, cross_comb(Wp, x0, p0, x1, p1), pl),
                jnp.where(cross, D0 + (D1_ - D0) * t, Dl), jnp.where(cross, t, tt), jnp.where(cross, k, bb),
                found | cross)

    def root_newton(x0, p0, x1, p1, obs, D0, dD, Dk, rk, f1):
        """LH_ROOT=newton (2026-11-15, opt-in draft): the same root as `root` by Newton from the chord guess -- f(0) costs no path evaluation,
        each iteration evaluates the path, its t-derivative (cross_weights' dX) and r(D) with its SEGMENT slope (the piecewise-linear table the
        adjoint's rprime differentiates). LH_NEWT iterations (default 2) against Illinois' 6 path evaluations."""
        def rv(D):
            i = jnp.clip(jnp.searchsorted(Dk, D, side="right") - 1, 0, KS - 2)
            s_ = (rk[i + 1] - rk[i]) / (Dk[i + 1] - Dk[i])
            return rk[i] + s_ * (D - Dk[i]), s_
        f0 = jnp.linalg.norm(x0 - obs, axis=-1) - rv(D0 + 0.0 * f1)[0]
        den = f0 - f1
        t = jnp.clip(f0 / jnp.where(den != 0, den, 1.0), 0.0, 1.0)
        for _ in range(NEWT):
            X, _, dX, _ = cross_weights(t, dD)
            d = cross_comb(X, x0, p0, x1, p1) - obs
            nr = jnp.linalg.norm(d, axis=-1)
            r_, s_ = rv(D0 + dD * t)
            fp = jnp.sum(d * cross_comb(dX, x0, p0, x1, p1), -1) / jnp.clip(nr, 1e-6) - s_ * dD
            t = jnp.clip(t - (nr - r_) / jnp.where(jnp.abs(fp) > 1e-12, fp, 1e-12), 0.0, 1.0)
        return t

    def root(f, f1, n_):
        """the crossing fraction t in [0, 1] of f(t) = |x(t) - obs| - r(D(t)) = 0, f(1) = f1."""
        if ROOT == "illinois":
            # regula falsi with the Illinois modification on the SAME f: 6 evaluations reach the float32
            # residual floor of 24 bisections, 2.9x cheaper (bench_lc_select.py)
            z = jnp.zeros(n_, DT)
            sec = lambda lo, hi, flo, fhi: jnp.clip(jnp.where(fhi != flo, lo - flo * (hi - lo) / jnp.where(fhi != flo, fhi - flo, 1),
                                                              0.5 * (lo + hi)), lo, hi)

            def ill(_, c):
                lo, hi, flo, fhi, side = c
                t = sec(lo, hi, flo, fhi)
                ft = f(t)
                neg = ft < 0
                return (jnp.where(neg, t, lo), jnp.where(neg, hi, t),
                        jnp.where(neg, ft, jnp.where(side == 1, 0.5 * flo, flo)),
                        jnp.where(neg, jnp.where(side == -1, 0.5 * fhi, fhi), ft), jnp.where(neg, -1, 1).astype(jnp.int32))
            lo, hi, flo, fhi, _ = jax.lax.fori_loop(0, 6, ill, (z, z + 1, f(z), f1, jnp.zeros(n_, jnp.int32)))
            return sec(lo, hi, flo, fhi)

        def bis(_, lh):
            lo, hi = lh
            mid = 0.5 * (lo + hi)
            neg = f(mid) < 0
            return jnp.where(neg, mid, lo), jnp.where(neg, hi, mid)
        lo, hi = jax.lax.fori_loop(0, 24, bis, (jnp.zeros(n_, DT), jnp.ones(n_, DT)))
        return 0.5 * (lo + hi)

    nwin = Lp // FC + 2 * HCW                           # the force window covers the whole (open) mesh
    s0 = FC * HCW - HF4

    def fwin(win):
        """the long-range force on the local grid from the step's coarse L0 potential window."""
        fine = M.lr.prolong_lagrange(win, FC, 5)[s0:s0 + Lp + 2 * HF4, s0:s0 + Lp + 2 * HF4, s0:s0 + Lp + 2 * HF4]
        return (-M.lr.grad4_fine(fine, DX)[:, HF4:-HF4, HF4:-HF4, HF4:-HF4]).astype(DT)

    # ---- LH_FORCE=convf: the convolution-shaped step (see FORCE at the top; ported from investigations/convf_grad_c512.py)
    CONVF = FORCE in ("convf", "pyr") or (FORCE == "auto" and G > 0)
    PYR = CONVF and CH["MF"] == 2
    FCACHE = False                                         # (bound by lc_convf below; the memory planner's cache key reads it on every path)
    if CONVF:
        # moved to hyppm/lightcone/lc_convf.py (2026-11-17): the convolution-shaped force (LH_FORCE = convf / pyr): deposit, multilevel short range, far field + B_k, explicit transposes
        _o = lc_convf.build(sys.modules[__name__], _late, CH, CONVF, G, Lp, PYR, R, nwin, s0, src)
        _cvo = _o                                          # (kept: `_o` is reused below)
        BOXLp, D4, E4, FCACHE, GDL, M1, NF, NW3, PADF, RS_raw, _l, accel, accel_g, accel_uw, chs, dep_nf, far, field, field_from, field_lin, field_lin_T, field_parts, gat_F, make_prep_vjp, prep, sr_der, sr_pot, step_cf = (_o[_k] for _k in ('BOXLp', 'D4', 'E4', 'FCACHE', 'GDL', 'M1', 'NF', 'NW3', 'PADF', 'RS_raw', '_l', 'accel', 'accel_g', 'accel_uw', 'chs', 'dep_nf', 'far', 'field', 'field_from', 'field_lin', 'field_lin_T', 'field_parts', 'gat_F', 'make_prep_vjp', 'prep', 'sr_der', 'sr_pot', 'step_cf'))

    # LH_PP_CACHE (2026-11-21; auto = on with LH_PP on GPU since the same day, user; P3M only): the forward scan emits each step's pair acceleration into PINNED HOST memory (XLA
    # streams the scan output at ~24 GB/s, 2.3 GB per step at C = 512), and the reverse scan rebuilds the step from that value -- running
    # only the pair VJP kernel instead of the forward pair kernel + its VJP. The cache rides in the B_k slot as the pair (B_k, APP).
    pp_force_L = _cvo.get("pp_force") if CONVF else None
    _ppc = ENV.get("LH_PP_CACHE", "auto")                  # DEFAULT since 2026-11-21 (user): auto = on with LH_PP on a GPU backend (pinned host)
    PPC = pp_force_L is not None and (_ppc == "1" or (_ppc == "auto" and jax.default_backend() == "gpu" and DEVMODE != "off"))
    # LH_STATE_CACHE=1 (2026-11-22, opt-in; DIFFPM_DESIGN.md sec 17): the forward scan also streams each step's START state (x, pi) to pinned
    # host memory, and the reverse scan takes the exact states instead of RECONSTRUCTING them backwards from a recomputed force: every VJP is
    # then evaluated on the true trajectory. The reconstruction error, amplified by the stiff pair forces of bound cores, was most of the
    # "chaotic adjoint" at small softening (sec 17.2: the pair cache alone cut the eps 0.1 dx HMC energy error 10x). 2 x 12 n B per step.
    SC = CONVF and ENV.get("LH_STATE_CACHE", "0") == "1"
    XC = PPC or SC                                         # the B_k slot carries (B_k, APP | None, X | None, PI | None)
    if XC:
        accel_mesh_L, pp_vjp_L = _cvo["accel_mesh"], _cvo["pp_vjp"]
        assert G > 0 and not FCACHE, "LH_PP_CACHE / LH_STATE_CACHE: the open convf tile without LH_BWD_FCACHE"

    def geo_kmax(obs):
        """the last bracket any particle of this chunk can still cross in (LC_STOP; NP - 1 otherwise): the chunk mesh [0, L DX)^3 (local
        frame), its nearest distance to the observer less LC_MARGIN; bracket k is reachable while r(D_k) >= that distance."""
        if not LC_STOP:
            return jnp.int32(NP - 1)
        dmin = jnp.linalg.norm(jnp.maximum(0.0, jnp.maximum(-obs, obs - L * DX)))
        rk = jnp.interp(allD[:NP], Dt, rt)
        return jnp.maximum(jnp.sum(rk >= dmin - LC_MARGIN) - 1, 0).astype(jnp.int32)

    def dynamics_lc(p1, p2, FL, q, obs, pga=None, ppc=None):
        PPC_ = PPC if ppc is None else ppc             # ppc=False: the forward-only program (no pair cache to stream)
        SC_ = SC if ppc is None else (SC and ppc)       # ... and no state cache either
        XC_ = PPC_ or SC_
        (p1, p1g), (p2, p2g) = R["psi_split"](p1), R["psi_split"](p2)
        x0, pi0 = growth_is(q, p1, p2)
        st0 = (jnp.zeros_like(x0), jnp.zeros_like(pi0), jnp.zeros(n, DT), jnp.zeros(n, DT),
               jnp.full(n, -1, jnp.int32), jnp.zeros(n, bool))
        kgeo = geo_kmax(obs)
        if CONVF:
            FL = prep(p1, p2, p1g, p2g, FL, q, kgeo if LC_STOP else None)      # the per-epoch long-range input becomes B_k

        FC_ON = CONVF and FCACHE and not PGDLOOP

        def body(carry, xs):
            x, pi, st = carry
            c, FLn, k = xs

            def run():
                if FC_ON:
                    x_mid = x + c[0] * pi
                    A, uw = accel_uw(x_mid, R["ghost_pos"](p1g, p2g, k), FLn)
                    pi1 = c[2] * pi + c[3] * A
                    x1 = x_mid + c[1] * pi1
                    return (x1, pi1, select(x, pi, x1, pi1, allD[k], allD[k + 1], st, obs, k)), uw
                if PPC_:                                 # step_cf's arithmetic, the pair term kept as this step's output
                    x_mid = x + c[0] * pi
                    app = pp_force_L(x_mid)
                    A = accel_mesh_L(x_mid, R["ghost_pos"](p1g, p2g, k), FLn) + app
                    pi1 = c[2] * pi + c[3] * A
                    x1 = x_mid + c[1] * pi1
                    return (x1, pi1, select(x, pi, x1, pi1, allD[k], allD[k + 1], st, obs, k)), app
                if CONVF:
                    x1, pi1 = step_cf(x, pi, FLn, c, R["ghost_pos"](p1g, p2g, k), (pga * PGD_MASK[k]) if PGDLOOP else None)
                else:
                    x1, pi1 = R["step"](x, pi, fwin(FLn), (c[0], c[1], c[2], c[3]), R["ghost_pos"](p1g, p2g, k))
                return x1, pi1, select(x, pi, x1, pi1, allD[k], allD[k + 1], st, obs, k)
            if FC_ON:                                   # + this step's (w, u) as the scan output (zeros for a step never run)
                if LC_STOP:
                    return jax.lax.cond(jnp.all(st[5]) | (k > kgeo), lambda: ((x, pi, st), jnp.zeros(NW3 + Lp ** 3, DT)), run)
                return run()
            if XC_:                                      # + the step's pair acceleration and / or its START state, streamed to pinned host
                def run_x():
                    o_ = run()
                    return o_ if PPC_ else (o_, None)
                if LC_STOP:
                    cr, app = jax.lax.cond(jnp.all(st[5]) | (k > kgeo), lambda: ((x, pi, st), jnp.zeros_like(x) if PPC_ else None), run_x)
                else:
                    cr, app = run_x()
                H_ = lambda a: jax.device_put(a, jax.memory.Space.Host)
                return cr, (H_(app) if PPC_ else None, H_(x) if SC_ else None, H_(pi) if SC_ else None)
            if LC_STOP:                                 # the chunk-wise stop: no step once every particle of the chunk has crossed
                return jax.lax.cond(jnp.all(st[5]) | (k > kgeo), lambda: (x, pi, st), run), None
            return run(), None
        (x, pi, st), UW = jax.lax.scan(body, (x0, pi0, st0), (CONSTS, FL, jnp.arange(NP, dtype=jnp.int32)))
        if FC_ON:
            return x, pi, st, UW                        # (NP, nwin^3 + Lp^3) in B_k's slot (LH_BWD_FCACHE)
        if XC_:
            return x, pi, st, (FL,) + tuple(UW)         # (B_k, APP, X, PI): the caches (NP, n, 3) in pinned host memory (None if off)
        return (x, pi, st, FL) if CONVF else (x, pi, st)          # convf: FL is B_k here (cached for the backward)

    # ---- painting on the lightcone: radial RSD, radial FoG (fixed per-level Gaussian draws: the model
    # is deterministic), collapse tracer on delta_L D(a_obs)/D(1). Prefix once, one checkpointed part per level.
    def pos_rsd(xl, pl, Dl, obs):
        rv = xl - obs
        rh = rv / jnp.clip(jnp.linalg.norm(rv, axis=-1, keepdims=True), 1e-6)
        s = xl + jnp.sum(pl * rh, -1, keepdims=True) * interp_D(Dl, aDpt)[:, None] * rh
        return s, rh

    def level_part(o, sa, s, rh, own, nz, l):
        w = R["level_weight"](o, sa, own, l)
        return M.scatter_multi_scan(s + nz[:, None] * sig[l] * rh, w.reshape(-1, 1), L, BOXL, ch)[0].reshape((L,) * 3)
    lvl = {l: jax.checkpoint(lambda o, sa, s, rh, own, nz, _l=l: level_part(o, sa, s, rh, own, nz, _l)) for l in M.LEVELS}

    def fog_noise(key):
        return {l: jax.random.normal(jax.random.fold_in(key, l), (n,), DT) for l in M.LEVELS}

    Bj = jnp.asarray(TRACER_B, DT)                       # (NB, n_levels)
    dep_matter = lambda s, own: M.scatter_multi_scan(s, own.reshape(-1, 1), L, BOXL, ch)[0].reshape((L,) * 3)
    # S3: central / satellite deposits per level (see TRACER_SPLIT)
    _cfg = M.A.load_collapse_config()
    sadd = {l: float(_cfg[4][l]) / float(_cfg[5]) for l in M.LEVELS}          # sigma_add,l = sigma_los,l / gamma
    at_ = jnp.asarray(T["a"], DT)
    OM = float(M.hc.QUIJOTE_COSMO_KWARGS["Omega_c"] + M.hc.QUIJOTE_COSMO_KWARGS["Omega_b"])
    GH = ((0.0, 2.0 / 3.0), (3.0 ** 0.5, 1.0 / 6.0), (-(3.0 ** 0.5), 1.0 / 6.0))
    dep = lambda pos, w: M.scatter_multi_scan(pos, w, L, BOXL, ch)[0].reshape((L,) * 3)
    # ---- PGD (2026-11-02, LH_PGD): every chunk particle (buffer included) sources the band-passed potential on the chunk's own open
    # mesh; every particle is displaced; alpha is traced (a free parameter of the forward). The shift sits between the crossing
    # positions and the painting (real space, before RSD / FoG); its VJP chains through the gather, the explicit adjoint of the
    # Gaussian-sum potential, and the deposit (jax.vjp of pgd_shift in chunk_bwd).
    # LH_PGD=auto = OFF for a new run at every mesh since 2026-11-13 (user: "Take out the in-loop PGD, remove that as default"); was ON at
    # the 1x mesh (2026-11-02 .. 11-13). LH_PGD=on still builds it; runs stamped with PGD on keep it (pin_run).
    PGDON = PGD_MODE == "on"
    PGDLOOP = PGDON and PGD_KIND in ("loop", "bank")
    assert not (SC and PGDLOOP), "LH_STATE_CACHE is not wired into the in-loop PGD reverse step"
    PGDBANK = PGDON and PGD_KIND == "bank"
    assert not PGDLOOP or CONVF, "LH_PGD_KIND=loop / bank is built for the convf / pyr chunk force (the open tile); use LH_PGD_KIND=post elsewhere"
    assert str(ENV.get("LH_PP", "0")) in ("", "0") or CONVF, \
        "LH_PP (P3M pair correction) is built for the convf / pyramid force on the open tile (CH_GHOST > 0); this chunk uses another force"
    PGDPOST = PGDON and not PGDLOOP
    if PGDON:
        from ..gravity import pgd as PGDM                  # (not `PG`: that name is the module-level paint_gather alias)
        SDP, PGINFO = PGDM.fit_kernel(DX, PGD_KL, PGD_KS)
    if PGDBANK:
        BANKD = PGDM.fit_band_bank(DX, edges=PGD_BANK["edges"], k_lo=PGD_BANK["k_lo"], sigma_max=PGD_BANK["smax"])
        BANKOP = PGDM.make_bank_open(BANKD)
        assert len(BANKD["C"]) == len(onp.atleast_1d(PGD_ALPHA0)), f"LH_PGD_GAINS has {len(onp.atleast_1d(PGD_ALPHA0))} entries, the bank {len(BANKD['C'])} bands"
    if PGDLOOP:
        PGD_MASK = jnp.asarray((onp.arange(NP) >= PGD_K).astype(onp.float64), DT)   # steps PGD_K+1..NP
        def pgd_S(x_mid):
            """S = grad[K (*) delta] at the particles: delta = the chunk's own evolved CIC deposit on its Lp^3 open mesh (no ghosts:
            the open-edge error stays in the buffer), K = O_l O_s / k^2 as the fitted Gaussian sum (explicit adjoint)."""
            xm = x_mid + GDL
            ins = jnp.all((xm >= 0.0) & (xm < BOXLp), axis=-1)
            pos = jnp.where(ins[:, None], xm, 0.5 * BOXLp)
            rho = M.scatter_multi_scan(pos, ins.astype(DT)[:, None], Lp, BOXLp, chs, M.PM_ORDER)[0].reshape((Lp,) * 3) - 1.0
            F = PGDM.displacement_field_open(rho, SDP).astype(DT)
            return M.gather_multi(F, pos, Lp, BOXLp, chs, M.PM_ORDER) * ins[:, None].astype(DT)

        def pgd_force(x_mid, gg):
            """the in-loop extra force at amplitude gg: loop = gg S(x_mid) (gg scalar); bank = grad[(sum_j gg_j K_j) (*) delta] (gg the gain
            vector; same deposit / gather as pgd_S, the bank's explicit adjoint)."""
            if not PGDBANK:
                return gg * pgd_S(x_mid)
            xm = x_mid + GDL
            ins = jnp.all((xm >= 0.0) & (xm < BOXLp), axis=-1)
            pos = jnp.where(ins[:, None], xm, 0.5 * BOXLp)
            rho = M.scatter_multi_scan(pos, ins.astype(DT)[:, None], Lp, BOXLp, chs, M.PM_ORDER)[0].reshape((Lp,) * 3) - 1.0
            F = BANKOP(rho, gg.astype(rho.dtype)).astype(DT)
            return M.gather_multi(F, pos, Lp, BOXLp, chs, M.PM_ORDER) * ins[:, None].astype(DT)
        def pgd_shift(xl, pga):
            # the unit weights built in-graph (a captured (n, 1) device constant was 0.71 GiB resident at C = 512)
            rho = dep(xl, jnp.ones((n, 1), DT) + 0.0 * xl[:1, :1]) * jnp.asarray(L ** 3 / n, DT) - 1.0
            F = PGDM.displacement_field_open(rho, SDP)
            return xl + pga * M.gather_multi(F, xl, L, BOXL, ch, M.PM_ORDER)
    else:
        pgd_shift = lambda xl, pga: xl
    # The FUSED in-loop PGD (2026-11-09; DEFAULT since 2026-11-09, user: "make this default for In-loop PGD"; P3M_VS_PGD_2026-11-02.md sec 9):
    # the single-band in-loop force inside the convf field (one deposit / derivative / gather), skipped on the g = 0 steps (LH_PGD_SKIP0), its
    # Gaussian sum multilevel (LH_PGD_ML); the PGD overhead on the dynamics +90% -> +19% / +14% (fwd / grad), fields equal to 9e-5. Applies where it
    # is built (1x convf, LH_PGD_KIND=loop); the 2x pyramid and the gain bank keep the unfused force. Pinned per run (pgd.fuse, pin_run): runs
    # stamped before it keep the unfused form. LH_PGD_FUSE=0 = the unfused form; =1 on an unsupported configuration is refused.
    _fuse_ok = PGDLOOP and CONVF and not PYR and not PGDBANK
    if PGD_FUSE_ON is True and not _fuse_ok and PGDLOOP:
        raise SystemExit("LH_PGD_FUSE=1 is built for the 1x convf tile with LH_PGD_KIND=loop only (not the 2x pyramid or the gain bank)")
    PGD_FUSE = _fuse_ok and PGD_FUSE_ON is not False
    PGD_SKIP0 = ENV.get("LH_PGD_SKIP0", "1") == "1"
    if PGD_FUSE:
        if ENV.get("LH_PGD_ML", "1") == "1":
            pgd_pot = M.sg.make_open_multilevel(SDP, Lp)[1]["potential"]
        else:
            from ..ic import sepconv as _SC
            _sdp = SDP[0]
            pgd_pot = lambda r: _SC.synthesize_fine(jnp.pad(r, _sdp.halo), _sdp, _sdp.halo, fields=("delta",))["delta"]
    _late.update({_k: _v for _k, _v in locals().items() if _k in ('PGD_FUSE', 'PGD_SKIP0', 'pgd_force', 'pgd_pot')})   # names the split-out blocks read at trace time
    # LH_FOG_KERNEL (REALISTIC_HALO_MODEL.md 7.49): "gh" (default, byte-identical) = the 3-node Gauss-Hermite kernel above,
    # which deposits THREE DISCRETE IMAGES along the LOS whenever sqrt(3) sigma exceeds ~1 cell (LADDER_RESULTS sec 11:
    # retired from the periodic pipeline for exactly this; the mosaic kept it). "exact" = the established replacement
    # (hyppm.paint.deposit_los_gauss_exact): taps at FIXED offsets j dx along rh, j = -LH_FOG_NCELLS .. +LH_FOG_NCELLS,
    # each weighted by the exact cell-integrated Gaussian mass for that particle's sigma (binning deconvolved,
    # sigma' = sqrt(sigma^2 - dx^2/12) floored at dx / sqrt(48); renormalised: mass exact). Consecutive taps are one cell
    # apart, so the deposit kernel overlaps them and no image can form; sigma enters through the WEIGHTS (smooth in sigma).
    FOG_EXACT = ENV.get("LH_FOG_KERNEL", "gh") == "exact"
    FOG_NC = int(ENV.get("LH_FOG_NCELLS", 10))
    FOFF = jnp.asarray(onp.arange(-FOG_NC, FOG_NC + 1) * DX, DT)

    def fog_taps(sg):
        """(2 FOG_NC + 1, n) normalised cell-integrated Gaussian weights at offsets FOFF for per-particle widths sg."""
        se = jnp.sqrt(jnp.maximum(sg ** 2 - DX ** 2 / 12.0, (DX / 2.0) ** 2 / 12.0))
        den = (2.0 ** 0.5) * se[None, :]
        Kt = 0.5 * (jax.scipy.special.erf((FOFF[:, None] + DX / 2.0) / den) - jax.scipy.special.erf((FOFF[:, None] - DX / 2.0) / den))
        return Kt / jnp.sum(Kt, axis=0, keepdims=True)

    def fog_dep(s, rh, sg, w):
        """the satellite (FoG) deposit of weights w (n, C) at widths sg (n,): exact taps or the legacy GH nodes."""
        if not FOG_EXACT:
            return sum(gw * dep(s + (gx * sg)[:, None] * rh, w) for gx, gw in GH)
        Kt = fog_taps(sg)
        acc, _ = jax.lax.scan(lambda a, x2: (a + dep(s + x2[0] * rh, w * x2[1][:, None]), None),
                              jnp.zeros((L,) * 3, DT), (FOFF, Kt))
        return acc

    def fog_factor(Dl):
        """E(a)^(alpha_v - 1) / a at each particle's crossing epoch (1 at a = 1)."""
        a = interp_D(Dl, at_)
        E = jnp.sqrt(OM / a ** 3 + 1.0 - OM)
        return E ** (0.3361 - 1.0) / a

    def level_split(o, sa, s, rh, own, sf, l):
        w = R["level_weight"](o, sa, own, l).reshape(-1, 1)
        return dep(s, w), fog_dep(s, rh, (FOG_ALPHA * sadd[l]) * sf, w)
    lvs = {l: jax.checkpoint(lambda o, sa, s, rh, own, sf, _l=l: level_split(o, sa, s, rh, own, sf, _l)) for l in M.LEVELS}

    # S3 painting with the levels and deposits SEQUENTIAL BY CONSTRUCTION (GRAVITY_SPLIT_RESULTS, "1 Gpc/h chunks" and
    # "Memory changes applied"): a fori_loop over the levels of each resolution group (the per-level weight is the
    # production closure, chosen by lax.switch) and a scan over the deposits of a level. The optimization_barrier chain
    # did not stop XLA overlapping ~6 levels at L = 576 (forward 48, backward 176 GiB temporaries); this is 22 / 53.
    # Same arithmetic, float32 summation order aside.
    _Os = jax.eval_shape(R["prefix"], jax.ShapeDtypeStruct((L,) * 3, DT))[0]
    S3_GROUPS = {}
    for _il, _l in enumerate(M.LEVELS):
        S3_GROUPS.setdefault(_Os[_l].shape, []).append((_il, _l))
    S3_GROUPS = list(S3_GROUPS.values())
    GHX = jnp.asarray([g_[0] for g_ in GH[1:]], DT)                # satellite nodes after the central one
    GHW = jnp.asarray([g_[1] for g_ in GH[1:]], DT)
    GH0W = float(GH[0][1])

    def s3_wfun(grp):
        br = [lambda o, sa, own, _l=l: R["level_weight"](o, sa, own, _l) for _, l in grp]
        return jax.checkpoint(lambda i, o, sa, own: jax.lax.switch(i, br, o, sa, own))

    s3_sg = lambda grp: jnp.asarray([FOG_ALPHA * sadd[l] for _, l in grp], DT)

    # LH_S3_FAST=1 (default; 2026-10-16), exact up to float32 summation order: (1) the GH satellite node 0 sits at the
    # central's position with the central's weight, so it REUSES the central deposit (41 -> 31 deposits per forward);
    # (2) a level adds into the <= 2 channels its hat column touches instead of a dense (NB, L^3) broadcast; (3) in the
    # adjoint the deposit VJP is linear in the weight (paint_gather._s_bwd: the gathered cotangent does not depend on
    # w, the position term is w times its gradient), so ONE gather of gct at s serves the centred node of every level and
    # the matter channel (41 -> 22 deposit adjoints). LH_S3_FAST: 1 (default) = (1) + (2) and, in the adjoint, the central
    # and satellite-node-0 cotangents merged into ONE deposit VJP at s (41 -> 31; no new live buffers); 2 = also (3), which
    # holds G0 and the accumulated weight through the level loop (+4.3 GiB backward temporaries at C = 512: use at
    # C <= 256); 0 = the previous path (A/B and the gate).
    S3_MODE = int(ENV.get("LH_S3_FAST", "1"))
    S3_FAST = S3_MODE >= 1
    _Bn = onp.asarray(TRACER_B)
    if _Bn.shape[0]:                                     # S3 / ladder channels only (HEFT and the plain ladder: none)
        _hot = [onp.nonzero(_Bn[:, il])[0] for il in range(_Bn.shape[1])]
        assert all(len(h_) <= 2 for h_ in _hot), "S3 fast path assumes hat columns with <= 2 nonzeros"
        _J = onp.asarray([[int(h_[0]) if len(h_) else 0, int(h_[-1]) if len(h_) else 0] for h_ in _hot], onp.int32)
        _Jb = onp.asarray([[_Bn[j0, il] if len(_hot[il]) else 0.0, _Bn[j1, il] if j1 != j0 else 0.0]
                           for il, (j0, j1) in enumerate(_J)])
    else:
        _J, _Jb = onp.zeros((_Bn.shape[1], 2), onp.int32), onp.zeros((_Bn.shape[1], 2))

    def paint_s3(s, rh, sf, Ost, own, cv=None):
        """the S3 channel stack (central hats, satellite hats[, matter]) from the stacked prefix Ost. cv (the channel
        coefficients, HELD): return the COMBINED field sum_i cv_i G_i instead -- one L^3 accumulator, level l adding
        sc_l cen_l + ss_l sat_l (sc_l = sum_j cv_j B_j(l), the adjoint's own split), exact by linearity."""
        comb = cv is not None
        if comb:
            cv = jnp.asarray(cv, DT)
            scv, ssv = jnp.einsum("j,jl->l", cv[:TRACER_NB], Bj), jnp.einsum("j,jl->l", cv[TRACER_NB:NGAL], Bj)
        Gc = jnp.zeros(((L,) * 3) if comb else ((NCHAN,) + (L,) * 3), DT)
        for grp, (Og, SAg) in zip(S3_GROUPS, Ost):
            wf, SG = s3_wfun(grp), s3_sg(grp)
            BL = jnp.stack([Bj[:, il] for il, _ in grp])
            JJ = jnp.asarray(onp.stack([_J[il] for il, _ in grp]))
            JB = jnp.asarray(onp.stack([_Jb[il] for il, _ in grp]), DT)
            if comb:
                SCg, SSg = jnp.stack([scv[il] for il, _ in grp]), jnp.stack([ssv[il] for il, _ in grp])

            def body(i, Gc):
                w = wf(i, Og[i], SAg[i], own).reshape(-1, 1)
                sg = SG[i] * sf[:, None]
                cen = dep(s, w)
                if FOG_EXACT:                                # 7.49: exact taps (sg is (n, 1) here)
                    sat = fog_dep(s, rh, sg[:, 0], w)
                else:
                    sat0 = GH0W * (cen if S3_FAST else dep(s + (0.0 * sg) * rh, w))
                    sat, _ = jax.lax.scan(lambda acc, x2: (acc + x2[1] * dep(s + (x2[0] * sg) * rh, w), None), sat0, (GHX, GHW))
                if comb:
                    return Gc + SCg[i] * cen + SSg[i] * sat
                if S3_FAST:
                    j0, j1, b0, b1 = JJ[i, 0], JJ[i, 1], JB[i, 0], JB[i, 1]
                    return (Gc.at[j0].add(b0 * cen).at[j1].add(b1 * cen)
                            .at[TRACER_NB + j0].add(b0 * sat).at[TRACER_NB + j1].add(b1 * sat))
                bl = BL[i][:, None, None, None]
                return Gc.at[:TRACER_NB].add(bl * cen[None]).at[TRACER_NB:NGAL].add(bl * sat[None])
            Gc = jax.lax.fori_loop(0, len(grp), body, Gc)
        if TRACER_MAT:
            Gc = Gc + cv[NGAL] * dep_matter(s, own) if comb else Gc.at[NGAL].set(dep_matter(s, own))
        return Gc

    def s3_prefix(d, D):
        """the prefix stacked per resolution group (inside one function, so a checkpoint holds no dict + stack)."""
        O, SA = R["prefix"](d * (D / D1).reshape((L,) * 3))
        return [(jnp.stack([O[l] for _, l in grp]), jnp.stack([SA[l] for _, l in grp])) for grp in S3_GROUPS]

    # LH_TRACER=heft (see HEFT at the top). Operators once per call; the central deposit and the 3 GH satellite deposits
    # of a weight are one checkpointed unit; fog = (f_s, sigma_1) is an ARGUMENT (traced: no recompile per value).
    def heft_w(dL, p1, Dl):
        from hyppm.tracer import heft_local as HLc
        ops = HLc.operators(dL, p1.reshape((L,) * 3 + (3,)), DX, HEFT_RS, ortho=HEFT_ORTHO).reshape(5, -1)
        return ops * HLc.growth_weights(Dl / D1)

    # The tile's tracer deposit and its window (2026-11-22; DIFFPM_DESIGN.md 14.4). A tile deposits its core-owned particles on its own
    # PERIODIC window; a tracer particle whose redshift-space position (displacement + RSD + FoG) leaves the window used to be WRAPPED to
    # the tile's opposite side: a phantom clump one window away from where it belongs (~12 per Gpc^3 above 15 particles at B = 16 with
    # the potential FoG).
    #   LH_PAINT_NOWRAP=1 (DEFAULT since 2026-11-22, user: "Make NOWRAP default and pin it"; pinned per run as `paint_nowrap`): a
    #     particle outside the window is not painted (a stop-gradient factor on its weight): missing at its true place instead of
    #     added at a wrong one.
    #   LH_PAINT_EXT=1 (opt-in, pinned `paint_ext`; HEFT with the potential FoG on the open tile): the tracer is deposited on the
    #     GHOST-EXTENDED window Lg = L + 2 G (the room is B + G cells past the core instead of B) and the mosaic overlap-adds / cuts
    #     windows of that size for the tracer field; the matter field keeps the L window (real-space displacements stay inside B).
    _NOWRAP = ENV.get("LH_PAINT_NOWRAP", "1") == "1"
    EXT = G if (ENV.get("LH_PAINT_EXT", "0") == "1" and HEFT and FOG_POT and G > 0 and not PAINT_LOCAL) else 0
    Lg = L + 2 * EXT
    if EXT:
        dep_g = lambda pos, w: M.scatter_multi_scan(pos + EXT * DX, w, Lg, Lg * DX, ch)[0].reshape((Lg,) * 3)
    else:
        dep_g = dep

    def _inwin(s):
        return jax.lax.stop_gradient(jnp.all((s >= (0.5 - EXT) * DX) & (s < BOXL + (EXT - 1.0) * DX), axis=-1).astype(DT))

    def heft_cen(s, w):
        if _NOWRAP:
            w = w * _inwin(s)
        return dep_g(s, w.reshape(-1, 1))

    def heft_sat(s, rh, sgp, w):
        return fog_dep(s, rh, sgp, w.reshape(-1, 1))
    heft_cen_ck, heft_sat_ck = jax.checkpoint(heft_cen), jax.checkpoint(heft_sat)

    # the 5 operator channels in ONE multi-channel scatter per position (2026-10-15): the channels / split forward did 5
    # central + 15 satellite single-channel deposits; scatter_multi_scan shares the index and kernel-weight work across
    # channels. Same per-channel arithmetic.
    depm = lambda pos, W: M.scatter_multi_scan(pos, W, L, BOXL, ch).reshape((W.shape[1],) + (L,) * 3)

    def heft_cen5(s, W):
        if _NOWRAP:
            W = W * _inwin(s)[None, :]
        if EXT:
            return M.scatter_multi_scan(s + EXT * DX, W.T, Lg, Lg * DX, ch).reshape((W.shape[0],) + (Lg,) * 3)
        return depm(s, W.T)

    def heft_sat5(s, rh, sgp, W):
        if not FOG_EXACT:
            return sum(gw * depm(s + (gx * sgp)[:, None] * rh, W.T) for gx, gw in GH)
        Kt = fog_taps(sgp)                                 # 7.49: exact taps, one multi-channel scatter per tap
        acc, _ = jax.lax.scan(lambda a, x2: (a + depm(s + x2[0] * rh, (W * x2[1][None, :]).T), None),
                              jnp.zeros((W.shape[0],) + (L,) * 3, DT), (FOFF, Kt))
        return acc
    heft_cen5_ck, heft_sat5_ck = jax.checkpoint(heft_cen5), jax.checkpoint(heft_sat5)

    def heft_ab(cvec, fog):
        """(a, b): the per-operator central and satellite coefficients of the combined field sum_i cvec_i G_i."""
        c = jnp.asarray(TRACER_C0 if cvec is None else cvec, DT)
        fs = fog[0]
        if HEFT_MODE == "split":
            return c[:5], c[5:]
        cc = jnp.asarray(HEFT_C, DT) * c[0] if HEFT_MODE == "combined" else c
        return cc * (1.0 - fs), cc * fs

    if HEFT and FOG_POT:
        # moved to hyppm/lightcone/lc_heft_fog.py (2026-11-17): the HEFT potential-width LOS dispersion (LH_HEFT_FOG_KIND = potential)
        _o = lc_heft_fog.build(sys.modules[__name__], _late, BOXL, L, ch, dep, heft_cen5_ck, heft_cen_ck, heft_w, n, pos_rsd)
        fog_sigma, heft_pot_field = (_o[_k] for _k in ('fog_sigma', 'heft_pot_field'))

    def heft_pot_coef(cvec):
        c = jnp.asarray(TRACER_C0 if cvec is None else cvec, DT)
        return jnp.asarray(HEFT_C, DT) * c[0] if HEFT_MODE == "combined" else c

    def paint_heft(xl, pl, Dl, dL, p1, own, obs, fog):
        if FOG_POT:
            if HEFT_MODE == "combined":
                return heft_pot_field(xl, pl, Dl, dL, p1, own, obs, fog[1], heft_pot_coef(None))[None]
            return heft_pot_field(xl, pl, Dl, dL, p1, own, obs, fog[1])
        s, rh = pos_rsd(xl, pl, Dl, obs)
        sgp = fog[1] * fog_factor(Dl)
        W = heft_w(dL, p1, Dl) * own.reshape(1, -1)
        if HEFT_MODE == "combined":
            a, b = heft_ab(None, fog)
            return (heft_cen_ck(s, jnp.einsum("i,in->n", a, W)) + heft_sat_ck(s, rh, sgp, jnp.einsum("i,in->n", b, W)))[None]
        Cm, Sm = heft_cen5_ck(s, W), heft_sat5_ck(s, rh, sgp, W)          # (5, L, L, L) each
        if HEFT_MODE == "split":
            return jnp.concatenate([Cm, Sm])
        return (1.0 - fog[0]) * Cm + fog[0] * Sm

    def paint_vjp_heft(xl, pl, Dl, dL, p1, own, obs, gct, cvec, fog):
        """the combined field = ONE central deposit of sum_n a_n O_n + ONE GH satellite deposit of sum_n b_n O_n (4
        scatters whatever the mode): its VJP wrt (xl, pl, Dl, dL, p1) and wrt fog = (f_s, sigma_1) -- p1 enters through
        the tidal operator, f_s through (a, b), sigma_1 through the satellite positions."""
        def comb(xl, pl, Dl, dL, p1, fog):
            if FOG_POT:
                return heft_pot_field(xl, pl, Dl, dL, p1, own, obs, fog[1], heft_pot_coef(cvec))
            s, rh = pos_rsd(xl, pl, Dl, obs)
            a, b = heft_ab(cvec, fog)
            W = heft_w(dL, p1, Dl) * own.reshape(1, -1)
            return heft_cen_ck(s, jnp.einsum("i,in->n", a, W)) + \
                heft_sat_ck(s, rh, fog[1] * fog_factor(Dl), jnp.einsum("i,in->n", b, W))
        return jax.vjp(comb, xl, pl, Dl, dL, p1, fog)[1](gct)

    def paint(xl, pl, Dl, dL, own, obs, key, cv=None):
        s, rh = pos_rsd(xl, pl, Dl, obs)
        if NCHAN and TRACER_SPLIT:
            return paint_s3(s, rh, fog_factor(Dl), s3_prefix(dL, Dl), own, cv)
        O, SA = R["prefix"](dL * (Dl / D1).reshape((L,) * 3))
        nzs = fog_noise(key)
        if NCHAN:
            # the channel stack (REALISTIC_HALO_MODEL.md S2/S3): each level deposited once, split over the hats
            G = jnp.zeros((NCHAN,) + (L,) * 3, DT)
            sf = fog_factor(Dl) if TRACER_SPLIT else None
            for il, l in enumerate(M.LEVELS):
                o_l, sa_l = O[l], SA[l]
                if SERIAL:
                    o_l, sa_l, G = jax.lax.optimization_barrier((o_l, sa_l, G))
                bl = Bj[:, il][:, None, None, None]
                if TRACER_SPLIT:
                    cen, sat = lvs[l](o_l, sa_l, s, rh, own, sf)
                    G = G.at[:TRACER_NB].add(bl * cen[None]).at[TRACER_NB:NGAL].add(bl * sat[None])
                else:
                    G = G.at[:TRACER_NB].add(bl * lvl[l](o_l, sa_l, s, rh, own, nzs[l])[None])
            if TRACER_MAT:
                G = G.at[NGAL].set(dep_matter(s, own))
            return G
        if not SERIAL:
            return sum(lvl[l](O[l], SA[l], s, rh, own, nzs[l]) for l in M.LEVELS)
        g = jnp.zeros((L,) * 3, DT)
        for l in M.LEVELS:
            o_l, sa_l, g = jax.lax.optimization_barrier((O[l], SA[l], g))
            g = g + lvl[l](o_l, sa_l, s, rh, own, nzs[l])
        return g

    def matter_vjp(xs, pl, Dl, dL, own, gct):
        """LH_TRACER=none: the cotangents of the matter field (the first output) wrt (xl, pl, Dl, dL): only the deposit's positions."""
        gxl = jax.vjp(lambda x_: M.scatter_multi_scan(x_, own.reshape(-1, 1), L, BOXL, ch)[0].reshape((L,) * 3), xs)[1](gct.reshape((L,) * 3))[0]
        return gxl, jnp.zeros_like(pl), jnp.zeros_like(Dl), jnp.zeros_like(dL)

    def chunk_fwd(p1, p2, dL, FL, q, own, obs, key, fog=None, cv=None, pga=None, ppc=None):
        if QGRAPH:
            q, own = lattice_q_own(L, B, C, p1.reshape(-1)[0])
        x, pi, st, *Bc = dynamics_lc(p1, p2, FL, q, obs, pga, ppc)
        xl, pl, Dl, tt, bb, found = st
        p1i = R["psi_split"](p1)[0]                      # the evolved window's psi_1 (HEFT's tidal operator)
        xs = pgd_shift(xl, pga) if PGDPOST else xl       # post-hoc PGD: the painted positions; xl (the crossing positions) stays the cache
        own, cmask = paint_own(own, L)
        m = M.scatter_multi_scan(xs, own.reshape(-1, 1), L, BOXL, ch)[0].reshape((L,) * 3)
        g = m if NOTRACER else (paint_heft(xs, pl, Dl, dL, p1i, own, obs, fog) if HEFT else paint(xs, pl, Dl, dL, own, obs, key, cv))
        if cmask is not None:                            # LH_PAINT_LOCAL: keep the core cells only
            m, g = m * cmask, g * cmask
        return (g, m, x, pi, xl, pl, Dl, tt, bb, jnp.sum(~found)) + tuple(Bc)    # convf: + B_k (NP, nwin^3) at index 10

    def paint_vjp(xl, pl, Dl, dL, own, obs, key, gct, cvec=None):
        """cotangents of the painted field wrt (xl, pl, Dl, dL), level by level (memory as chunk_bwd). With tracer
        channels, gct is the cotangent of the COMBINED field sum_i cvec_i G_i: level l takes s_l gct with
        s_l = sum_j cvec_j B_j(l), the matter channel cvec_m gct."""
        sl = (jnp.ones(len(M.LEVELS), DT) if not TRACER_NB or cvec is None else
              jnp.einsum("j,jl->l", jnp.asarray(cvec, DT)[:TRACER_NB], Bj))
        if TRACER_SPLIT:
            return paint_vjp_split(xl, pl, Dl, dL, own, obs, gct, sl,
                                   jnp.einsum("j,jl->l", jnp.asarray(cvec, DT)[TRACER_NB:NGAL], Bj),
                                   jnp.asarray(cvec, DT)[NGAL] if TRACER_MAT else None)
        nzs = fog_noise(key) if not PV_NZ else None
        (s, rh), vjp_pos = jax.vjp(lambda a, b, c: pos_rsd(a, b, c, obs), xl, pl, Dl)
        pre = lambda d, D: R["prefix"](d * (D / D1).reshape((L,) * 3))
        (O, SA), vjp_pre = jax.vjp(jax.checkpoint(pre) if PV_CKPRE else pre, dL, Dl)
        gO, gSA = {}, {}
        gs, grh = jnp.zeros_like(s), jnp.zeros_like(rh)
        for l in M.LEVELS:
            o_l, sa_l = O[l], SA[l]
            if SERIAL:
                # the level adjoints are independent, so XLA overlaps them: ~5 x 3.3 GiB live at once (the chunk
                # backward's 19.9 GiB temporary). The barrier makes level l start after level l-1 has finished.
                o_l, sa_l, gs, grh = jax.lax.optimization_barrier((o_l, sa_l, gs, grh))
            nz_l = nzs[l] if not PV_NZ else jax.random.normal(jax.random.fold_in(key, l), (n,), DT) + 0.0 * gs[:, 0]
            _, vjp = jax.vjp(lambda o, sa, a, b, _l=l, _nz=nz_l: lvl[_l](o, sa, a, b, own, _nz), o_l, sa_l, s, rh)
            a, b, c, d = vjp(gct * sl[M.LEVELS.index(l)])
            gO[l], gSA[l], gs, grh = a, b, gs + c, grh + d
        if TRACER_MAT and cvec is not None:
            gs = gs + jax.vjp(lambda a: dep_matter(a, own), s)[1](jnp.asarray(cvec, DT)[NGAL] * gct)[0]
        gdL, gDl_pre = vjp_pre((gO, gSA))
        gxl, gpl, gDl = vjp_pos((gs, grh))
        return gxl, gpl, gDl + gDl_pre, gdL

    def paint_vjp_split(xl, pl, Dl, dL, own, obs, gct, sc, ss, cm):
        """S3's adjoint: level l's central deposit takes sc_l gct, its satellite deposit ss_l gct; the FoG epoch factor
        is differentiated through Dl. Levels sequential (fori_loop; level i's cotangents written back into slot i of the
        stacked prefix, so inputs and cotangents share one buffer), deposits sequential (scan), the per-level weight
        checkpointed, each deposit differentiated wrt its position only (the chain to s, rh, sf applied by hand)."""
        (s, rh, sf), vjp_pos = jax.vjp(lambda a, b, c: pos_rsd(a, b, c, obs) + (fog_factor(c),), xl, pl, Dl)
        OS, vjp_pre = jax.vjp(jax.checkpoint(s3_prefix), dL, Dl)
        gs, grh, gsf = jnp.zeros_like(s), jnp.zeros_like(rh), jnp.zeros_like(sf)
        if S3_MODE == 2:
            # the centred node of every level shares the position s: its weight cotangent is k_l G0 (G0 = gct gathered
            # at s, held through the level loop), its position cotangent k_l w_l grad G0 -- accumulated as the weight
            # Wc = sum_l k_l w_l (+ the matter channel's cm own) and applied by ONE position adjoint after the loop
            # (holding grad G0 through the loop instead costs +2.8 GiB at C = 512)
            g01 = jax.vjp(lambda w_: dep(s, w_), jnp.ones((s.shape[0], 1), DT))[1](gct)[0]
            Wc = jnp.zeros((s.shape[0], 1), DT)
            nx = GHX                                             # only the off-centre GH nodes deposit per level
        elif S3_MODE == 1:
            nx = jnp.concatenate([jnp.zeros(1, DT), GHX])        # merged central + node 0, then the +-sqrt(3) nodes
            Wc = jnp.zeros((1, 1), DT)                           # unused
        else:
            nx = jnp.concatenate([jnp.zeros(2, DT), GHX])        # central, then the 3 GH satellite nodes
            Wc = jnp.zeros((1, 1), DT)                           # unused
        gOS = []
        for grp, (Og, SAg) in zip(S3_GROUPS, OS):
            wf, SG = s3_wfun(grp), s3_sg(grp)
            SC = jnp.stack([sc[il] for il, _ in grp])
            SS = jnp.stack([ss[il] for il, _ in grp])

            def body(i, c):
                Og, SAg, gs, grh, gsf, Wc = c
                sgl = SG[i]
                w, vjp_w = jax.vjp(lambda a_, b_: wf(i, a_, b_, own), Og[i], SAg[i])
                w = w.reshape(-1, 1)
                if FOG_EXACT:
                    # 7.49: the central deposit, then the exact taps; sigma = sgl sf enters the tap WEIGHTS, so the epoch
                    # factor's cotangent is sgl (dK/dsigma . (weight cotangent) w), dK/dsigma exact by forward mode
                    sg_ = sgl * sf
                    Kt, dKt = jax.jvp(fog_taps, (sg_,), (jnp.ones_like(sg_),))
                    gp, gw = jax.vjp(dep, s, w)[1](gct * SC[i])
                    gs = gs + gp

                    def tap(c2, x2):
                        gs, grh, gsf, gw = c2
                        off, k, dk = x2
                        gp, d = jax.vjp(dep, s + off * rh, w * k[:, None])[1](gct * SS[i])
                        return (gs + gp, grh + off * gp, gsf + sgl * (d[:, 0] * w[:, 0]) * dk, gw + d * k[:, None]), None
                    (gs, grh, gsf, gw), _ = jax.lax.scan(tap, (gs, grh, gsf, gw), (FOFF, Kt, dKt))
                    go, gsa = vjp_w(gw.reshape(-1))
                    return Og.at[i].set(go), SAg.at[i].set(gsa), gs, grh, gsf, Wc
                if S3_MODE == 2:
                    kc = SC[i] + SS[i] * GH0W                    # central + satellite node 0, same position
                    nk = SS[i] * GHW
                    Wc, gw0 = Wc + kc * w, kc * g01
                elif S3_MODE == 1:
                    nk = jnp.concatenate([(SC[i] + SS[i] * GH0W)[None], SS[i] * GHW])
                    gw0 = jnp.zeros_like(w)
                else:
                    nk = jnp.concatenate([SC[i][None], SS[i][None] * GH0W, SS[i] * GHW])
                    gw0 = jnp.zeros_like(w)

                def node(c2, x2):
                    gs, grh, gsf, gw = c2
                    gx, k = x2
                    off = gx * (sgl * sf[:, None])
                    _, vj = jax.vjp(dep, s + off * rh, w)
                    gp, d = vj(gct * k)
                    return (gs + gp, grh + off * gp, gsf + jnp.sum(gp * rh, -1) * (gx * sgl), gw + d), None
                (gs, grh, gsf, gw), _ = jax.lax.scan(node, (gs, grh, gsf, gw0), (nx, nk))
                go, gsa = vjp_w(gw.reshape(-1))
                return Og.at[i].set(go), SAg.at[i].set(gsa), gs, grh, gsf, Wc
            Og, SAg, gs, grh, gsf, Wc = jax.lax.fori_loop(0, len(grp), body, (Og, SAg, gs, grh, gsf, Wc))
            gOS.append((Og, SAg))
        if S3_MODE == 2:
            if cm is not None:
                Wc = Wc + (cm * own)[:, None]
            gs = gs + jax.vjp(lambda a: dep(a, Wc), s)[1](gct)[0]
        elif cm is not None:
            gs = gs + jax.vjp(lambda a: dep_matter(a, own), s)[1](cm * gct)[0]
        gdL, gDl_pre = vjp_pre(gOS)
        gxl, gpl, gDl = vjp_pos((gs, grh, gsf))
        return gxl, gpl, gDl + gDl_pre, gdL

    def back_lc(x, pi, FL, inj, obs, p1g=None, p2g=None, pga=None):
        """reverse scan with per-boundary injections; returns cotangents at (x0, pi0), FL and (open tile) the ghost
        shell's (psi_1, psi_2): the LPT boundary layer's gradient path."""
        gxl, gpl, gDl, xl, Dl, tt, bb = inj
        # LH_BLC_RECOMP=1 (default, 2026-11-04 memory audit (b)): the crossing's unit vector rh and dr/dD rp are recomputed INSIDE each
        # reverse step (cheap, elementwise) instead of held as full particle arrays through the whole loop (C = 512: 2.14 + 0.71 GiB plus
        # rv); the "+ 0 k" makes them step-dependent so XLA's loop-invariant code motion cannot hoist them back out
        BLC_RECOMP = ENV.get("LH_BLC_RECOMP", "1") == "1"

        def rh_rp(k):
            z = 0.0 * k.astype(DT) if BLC_RECOMP else 0.0
            rv_ = xl - obs + z
            return rv_ / jnp.clip(jnp.linalg.norm(rv_, axis=-1, keepdims=True), 1e-6), rprime(Dl + z, Dt, rt)
        if not BLC_RECOMP:
            rh0, rp0 = rh_rp(jnp.int32(0))

        def rh_rp_step(x0, p0, x1, p1, k):
            """(memory audit (b)) the crossing position and epoch of bracket k's crossers rebuilt from the bracket ends and the crossing
            fraction (xl = X(t) . (x0, p0, x1, p1), Dl = D_k + dD t, exactly select()'s definitions), so neither xl nor Dl is held through the
            reverse loop. Only the crossers of bracket k use them (m below); the others' values are irrelevant."""
            xl_ = cross_comb(cross_weights(tt, allD[k + 1] - allD[k])[0], x0, p0, x1, p1)
            rv_ = xl_ - obs
            Dl_ = allD[k] + (allD[k + 1] - allD[k]) * tt
            return rv_ / jnp.clip(jnp.linalg.norm(rv_, axis=-1, keepdims=True), 1e-6), (rprime_lut(Dl_) if RPRIME_LUT else rprime(Dl_, Dt, rt))

        # the chunk-wise stop (LC_STOP): the forward ran steps 0 .. max(bb) when every particle crossed (all of them otherwise)
        kmax = jnp.minimum(jnp.where(jnp.all(bb >= 0), jnp.max(bb), NP - 1), geo_kmax(obs))

        def body(carry, xs):
            if LC_STOP:
                return jax.lax.cond(xs[2] <= kmax, lambda: body_run(carry, xs),
                                    lambda: (carry, jnp.zeros((nwin,) * 3, DT) if (CONVF and FCACHE and not PGDLOOP) else
                                             jnp.zeros_like(xs[1][0] if XC else xs[1])))
            return body_run(carry, xs)

        def body_run(carry, xs):
            x, pi, xb, pib, ga, gb, gpg = carry
            c, FLn, k = xs
            if not BLC_RECOMP:
                rh, rp = rh0, rp0
            d1, d2, al, be = c[0], c[1], c[2], c[3]
            x_mid = x - d2 * pi
            if CONVF and PGDLOOP:                           # + the in-loop PGD force, its amplitude a VJP input (dU/dg)
                gk = pga * PGD_MASK[k]
                if PGD_FUSE:                                # DRAFT: the fused field's own VJP (dU/dg from its explicit transpose)
                    A_, vjp5 = jax.vjp(lambda xm, w, a, b, gg: accel_g(xm, R["ghost_pos"](a, b, k), w, gg), x_mid, FLn, p1g, p2g, gk)
                else:
                    A_, vjp5 = jax.vjp(lambda xm, w, a, b, gg: accel(xm, R["ghost_pos"](a, b, k), w) + pgd_force(xm, gg), x_mid, FLn, p1g, p2g, gk)

                def vjp(ct):
                    *o, dgg = vjp5(ct)
                    return tuple(o) + (dgg,)
            elif CONVF and FCACHE:                          # FLn = this step's cached (w, u): no deposit / potential / far field
                F_ = jax.lax.stop_gradient(field_from(FLn[NW3:].reshape((Lp,) * 3), FLn[:NW3].reshape((nwin,) * 3)))
                A_, vg_ = jax.vjp(gat_F, F_, x_mid)

                def vjp(ct):
                    Gc, gx1 = vg_(ct)
                    mb, wb = field_lin_T(Gc)
                    gx2, da_, db_ = jax.vjp(lambda xm, a, b: dep_nf(xm, R["ghost_pos"](a, b, k)), x_mid, p1g, p2g)[1](mb)
                    return gx1 + gx2, wb, da_, db_
            elif CONVF and XC:                              # FLn = (B_k, APP, X, PI): the mesh VJP + the pair VJP only
                Bk_ = FLn[0]
                Dv_ = lambda a: jax.device_put(a, jax.memory.Space.Device)
                if SC:                                      # the exact start state of this step: no reconstruction
                    x0c, pi0c = Dv_(FLn[2]), Dv_(FLn[3])
                    x_mid = x0c + d1 * pi0c
                A_m, vjp_m = jax.vjp(lambda xm, w, a, b: accel_mesh_L(xm, R["ghost_pos"](a, b, k), w), x_mid, Bk_, p1g, p2g)
                A_ = A_m + Dv_(FLn[1]) if PPC else A_m      # (only used to reconstruct, i.e. without the state cache)
                _ppv = pp_force_L is not None

                def vjp(ct):
                    gx_, gw_, ga_, gb_ = vjp_m(ct)
                    return (gx_ + pp_vjp_L(x_mid, ct) if _ppv else gx_), gw_, ga_, gb_
            elif CONVF:                                     # FLn is B_k here; its cotangent goes to prep's VJP in chunk_bwd
                A_, vjp = jax.vjp(lambda xm, w, a, b: accel(xm, R["ghost_pos"](a, b, k), w), x_mid, FLn, p1g, p2g)
            elif G:
                A_, vjp = jax.vjp(lambda xm, w, a, b: R["acc"](xm, fwin(w), R["ghost_pos"](a, b, k)), x_mid, FLn, p1g, p2g)
            else:
                A_, vjp = jax.vjp(lambda xm, w: R["acc"](xm, fwin(w)), x_mid, FLn)
            if CONVF and SC:
                x0, pi0 = x0c, pi0c
            else:
                pi0 = (pi - be * A_) / al
                x0 = x_mid - d1 * pi0
            if BLC_RECOMP:
                rh, rp = rh_rp_step(x0, pi0, x, pi, k)
                if ENV.get("LH_BLC_BARRIER", "1") == "1":     # default since 2026-11-16: materialise rh / rp once per step (CODE_AUDIT addendum 2026-11-15)
                    rh, rp = jax.lax.optimization_barrier((rh, rp))
            # the crossing injections of bracket k: its END (boundary k + 1) and START (boundary k)
            m = (bb == k).astype(DT)
            jx0, jp0, jx1, jp1 = crossing_vjp(gxl, gpl, gDl, x0, pi0, x, pi, rh, rp, tt, allD[k + 1] - allD[k])
            m3 = m[:, None]
            xb, pib = xb + m3 * jx1, pib + m3 * jp1
            pib1 = pib + d2 * xb
            if CONVF and PGDLOOP:
                gx, gF, da, db, dgg = vjp(pib1)
                ga, gb = ga + be * da, gb + be * db
                gpg = gpg + be * dgg * PGD_MASK[k]
            elif G:
                gx, gF, da, db = vjp(pib1)
                ga, gb = ga + be * da, gb + be * db
            else:
                gx, gF = vjp(pib1)
            xb_mid = xb + be * gx
            xb0, pib0 = xb_mid + m3 * jx0, al * pib1 + d1 * xb_mid + m3 * jp0
            return (x0, pi0, xb0, pib0, ga, gb, gpg), be * gF
        z = jnp.zeros_like(x)
        zg = jnp.zeros_like(p1g) if G else jnp.zeros((0, 3), DT)
        g0 = jnp.zeros(jnp.shape(pga), DT) if (PGDLOOP and pga is not None) else jnp.zeros((), DT)   # bank: one entry per gain
        (_, _, xb, pib, ga, gb, gpg), gF = jax.lax.scan(body, (x, pi, z, z, zg, zg, g0), (CONSTS, FL, jnp.arange(NP, dtype=jnp.int32)),
                                                        reverse=True)
        return xb, pib, gF, ga, gb, gpg

    def chunk_bwd(p1, p2, dL, FL, x, pi, xl, pl, Dl, tt, bb, gct, q, own, obs, key, cvec=None, fog=None, pga=None):
        if QGRAPH:
            q, own = lattice_q_own(L, B, C, p1.reshape(-1)[0])
        own, cmask = paint_own(own, L)
        gct = gct if cmask is None else gct * cmask       # LH_PAINT_LOCAL: the cotangent of the kept (core) cells only
        (p1i, p1g), (p2i, p2g) = R["psi_split"](p1), R["psi_split"](p2)
        if PGDPOST:                                       # the painted positions and the PGD chain (to xl and to alpha)
            xs, vjp_shift = jax.vjp(pgd_shift, xl, pga)
        else:
            xs = xl
        if NOTRACER:
            gxl, gpl, gDl, gdL = matter_vjp(xs, pl, Dl, dL, own, gct)
        elif HEFT:
            gxl, gpl, gDl, gdL, gp1h, gfog = paint_vjp_heft(xs, pl, Dl, dL, p1i, own, obs, gct, cvec, fog)
        else:
            gxl, gpl, gDl, gdL = paint_vjp(xs, pl, Dl, dL, own, obs, key, gct, cvec)
        if PGDPOST:
            gxl, gpga = vjp_shift(gxl)
        else:
            gpga = jnp.zeros(jnp.shape(pga) if pga is not None else (), DT)
        if BWD_BARRIER:
            # 2026-10-16: finish the paint adjoint (incl. its prefix VJP -> gdL) BEFORE the reverse N-body loop starts;
            # otherwise XLA may keep paint temporaries live through back_lc (S3, C = 512: chunk backward peak in back_lc)
            gxl, gpl, gDl, gdL = jax.lax.optimization_barrier((gxl, gpl, gDl, gdL))
        # LH_BWD_LATE_SPLIT=1 (default, 2026-11-04 memory audit): the windows' interior halves p1i / p2i (2 x 2.14 GiB at C = 512) are NOT held
        # through the reverse N-body loop: the precompute / 2LPT-start VJPs are built AFTER back_lc, from a re-split of the windows tied to
        # back_lc's output (so XLA can neither hoist nor CSE it back to the top)
        LATE = ENV.get("LH_BWD_LATE_SPLIT", "1") == "1"
        if CONVF and not LATE:
            # FL IS the forward's cached B_k here (the mosaic passes it instead of the potential windows): the precompute's primal
            # is unused, so XLA drops its deposits / restriction / far field and keeps only the VJP (B_k is affine in the windows:
            # their values do not enter it)
            prep_vjp = make_prep_vjp(p1i, p2i, p1g, p2g, q, FL[0] if XC else FL)
        FLk = FL
        xb0, pib0, gFL, ga, gb, gpgl = back_lc(x, pi, FLk, (gxl, gpl, gDl, xl, Dl, tt, bb), obs, p1g, p2g, pga)
        gpga = gpga + gpgl                                 # in-loop PGD: dU/dg from the reverse scan (0 for post / off)
        if LATE:
            p1_, p2_, xb0 = jax.lax.optimization_barrier((p1, p2, xb0))
            (p1i, p1g), (p2i, p2g) = R["psi_split"](p1_), R["psi_split"](p2_)
            if CONVF:
                prep_vjp = make_prep_vjp(p1i, p2i, p1g, p2g, q, FL[0] if XC else FL)
        _, vjp_is = jax.vjp(lambda a, b: growth_is(q, a, b), p1i, p2i)
        gp1, gp2 = vjp_is((xb0, pib0))
        if CONVF:
            c1, c2, c1g, c2g, gFL = prep_vjp(gFL)
            gp1, gp2, ga, gb = gp1 + c1, gp2 + c2, ga + c1g, gb + c2g
        if HEFT:
            gp1 = gp1 + gp1h
        gp1, gp2 = R["psi_merge"](gp1, ga), R["psi_merge"](gp2, gb)      # (Lp^3, 3): the IC window's layout
        if HEFT:
            return gp1, gp2, gdL, gFL, gfog, gpga
        return gp1, gp2, gdL, gFL, gpga

    # ---- the backward in THREE calls (LH_BWD_SPLIT, 2026-11-04 memory audit): chunk_bwd holds everything all its stages need for its
    # whole duration. Split, the reverse N-body loop (the 55 GiB block at C = 512, MF = 2) runs WITHOUT the IC windows (re-uploaded for
    # the last call) and without the crossing state (xl, pl, Dl: only the paint VJP reads them; back_lc rebuilds what it needs from
    # x0, x1, tt -- LH_BLC_RECOMP). Same arithmetic as chunk_bwd (gate: lightcone_hmc_mosaic equivalence test, mem_audit).
    def bwd_paint(p1, p2, dL, xl, pl, Dl, gct, q, own, obs, key, cvec=None, fog=None, pga=None):
        if QGRAPH:
            q, own = lattice_q_own(L, B, C, p1.reshape(-1)[0])
        own, cmask = paint_own(own, L)
        gct = gct if cmask is None else gct * cmask
        (p1i, p1g), (p2i, p2g) = R["psi_split"](p1), R["psi_split"](p2)
        if PGDPOST:
            xs, vjp_shift = jax.vjp(pgd_shift, xl, pga)
        else:
            xs = xl
        if NOTRACER:
            gxl, gpl, gDl, gdL = matter_vjp(xs, pl, Dl, dL, own, gct)
            gp1h, gfog = jnp.zeros((1,), DT), jnp.zeros((2,), DT)
        elif HEFT:
            gxl, gpl, gDl, gdL, gp1h, gfog = paint_vjp_heft(xs, pl, Dl, dL, p1i, own, obs, gct, cvec, fog)
        else:
            gxl, gpl, gDl, gdL = paint_vjp(xs, pl, Dl, dL, own, obs, key, gct, cvec)
            gp1h, gfog = jnp.zeros((1,), DT), jnp.zeros((2,), DT)
        if PGDPOST:
            gxl, gpga = vjp_shift(gxl)
        else:
            gpga = jnp.zeros(jnp.shape(pga) if pga is not None else (), DT)
        return gxl, gpl, gDl, gdL, gp1h, gfog, gpga, p1g, p2g

    def bwd_nbody(FL, x, pi, tt, bb, gxl, gpl, gDl, obs, p1g, p2g, pga=None):
        assert ENV.get("LH_BLC_RECOMP", "1") == "1", "the split backward needs LH_BLC_RECOMP=1 (no xl / Dl in the loop)"
        z1 = jnp.zeros((1, 3), DT)
        return back_lc(x, pi, FL, (gxl, gpl, gDl, z1, jnp.zeros((1,), DT), tt, bb), obs, p1g, p2g, pga)

    def bwd_end(p1, p2, q, xb0, pib0, gFL, ga, gb, gp1h):
        if QGRAPH:
            q, _o = lattice_q_own(L, B, C, p1.reshape(-1)[0])
        (p1i, p1g), (p2i, p2g) = R["psi_split"](p1), R["psi_split"](p2)
        _, vjp_is = jax.vjp(lambda a, b: growth_is(q, a, b), p1i, p2i)
        gp1, gp2 = vjp_is((xb0, pib0))
        if CONVF:
            prep_vjp = make_prep_vjp(p1i, p2i, p1g, p2g, q, gFL)
            c1, c2, c1g, c2g, gFL = prep_vjp(gFL)
            gp1, gp2, ga, gb = gp1 + c1, gp2 + c2, ga + c1g, gb + c2g
        if HEFT:
            gp1 = gp1 + gp1h
        return R["psi_merge"](gp1, ga), R["psi_merge"](gp2, gb), gFL

    def plan_gib(fused=False):
        """(2026-11-04, hardware-adaptive memory layout) XLA's compiled memory plan -- args + outputs + temporaries - aliased, GiB, per device,
        compile only, nothing allocated on the GPU -- of the chunk forward and of each call of the split backward, from abstract shapes of
        this chunk's geometry (lattice L^3, window Lp^3, ghost shell, NP epochs, the long-range window)."""
        SD = jax.ShapeDtypeStruct
        n_, ng_ = L ** 3, Lp ** 3 - L ** 3
        pw_shape = (NP,) + ((nwin,) * 3 if CONVF else tuple(CH.get("pw_shape", (nwin,) * 3)))
        W = SD((Lp ** 3, 3), DT)
        dL_ = SD((L, L, L), DT)
        gct_ = SD((Lg, Lg, Lg), DT)                         # the painted field's cotangent window (LH_PAINT_EXT: the ghost-extended one)
        FL_ = SD(pw_shape, DT)
        _fc = CONVF and FCACHE and not PGDLOOP              # LH_BWD_FCACHE: the cached slot is (NP, nwin^3 + Lp^3), not B_k's shape
        FLc_ = SD((NP, nwin ** 3 + Lp ** 3), DT) if _fc else FL_
        if XC:                                              # LH_PP_CACHE / LH_STATE_CACHE: the slot is (B_k, APP, X, PI), the caches in pinned host
            _hsd = SD((NP, n_, 3), DT, sharding=jax.sharding.SingleDeviceSharding(jax.devices()[0], memory_kind="pinned_host"))
            FLc_ = (FL_, _hsd if PPC else None, _hsd if SC else None, _hsd if SC else None)
        q_, own_ = SD((1, 3), DT), SD((1,), DT)
        obs_ = SD((3,), DT)
        key_ = jax.random.PRNGKey(0)
        fog_ = SD((2,), DT)
        pga_ = SD(onp.shape(PGD_ALPHA0), DT)
        out = {}
        # LH_PLAN_CACHE=1 (default, 2026-11-21): the plan is a pure function of (engine source, settings, chunk geometry, device kind, jax),
        # so it is memoised on disk under that key. Each plan lowers a full chunk program (~12 s of tracing per plan at C = 512 even when
        # the compile itself hits the persistent cache): a warm relaunch's build went 64 -> ~5 s.
        _pkey = None
        if ENV.get("LH_PLAN_CACHE", "1") == "1":
            _pkey = _plan_key(fused, (L, Lg, _NOWRAP, Lp, nwin, NP, pw_shape, str(DT), CONVF, FCACHE, PGDLOOP, HEFT, onp.shape(PGD_ALPHA0)))
            _hit = _plan_load(_pkey)
            if _hit is not None:
                return _hit

        def pl(name, f, *a):
            try:
                ma = jax.jit(f).lower(*a).compile().memory_analysis()
                out[name] = (ma.argument_size_in_bytes + ma.output_size_in_bytes + ma.temp_size_in_bytes - ma.alias_size_in_bytes) / 2 ** 30
            except Exception as e:  # noqa: BLE001
                out[name] = float("inf")
                out[name + "_error"] = repr(e)[:200]
        fargs = (W, W, dL_, FL_, q_, own_, obs_, key_) + ((fog_,) if HEFT else ()) + (pga_,)
        pl("fwd", (lambda *a: chunk_fwd(*a[:8], fog=a[8], pga=a[9])) if HEFT else (lambda *a: chunk_fwd(*a[:8], pga=a[8])), *fargs)
        v3, v1 = SD((n_, 3), DT), SD((n_,), DT)
        pl("bwd_paint", lambda *a: bwd_paint(*a[:11], cvec=None, fog=a[11], pga=a[12]),
           W, W, dL_, v3, v3, v1, gct_, q_, own_, obs_, key_, fog_, pga_)
        pl("bwd_nbody", bwd_nbody, FLc_, v3, v3, v1, SD((n_,), jnp.int32), v3, v3, v1, obs_, SD((ng_, 3), DT), SD((ng_, 3), DT), pga_)
        pl("bwd_end", bwd_end, W, W, q_, v3, v3, FL_, SD((ng_, 3), DT), SD((ng_, 3), DT), SD((1,), DT))
        if fused:                                           # the one-call backward with the cache resident (x, pi, xl, pl, Dl, tt, bb)
            pl("bwd", (lambda *a: chunk_bwd(*a[:16], cvec=None, fog=a[16], pga=a[17])) if HEFT else
               (lambda *a: chunk_bwd(*a[:16], cvec=None, pga=a[16])),
               W, W, dL_, FLc_, v3, v3, v3, v3, v1, v1, SD((n_,), jnp.int32), gct_, q_, own_, obs_, key_, *((fog_,) if HEFT else ()), pga_)
        # bytes of one chunk's forward cache (x, pi, xl, pl, Dl, tt, bb + FL): what stays on the GPU per chunk when it is NOT parked
        out["cache"] = (4 * n_ * 3 * 4 + 3 * n_ * 4 + int(onp.prod((FLc_[0] if XC else FLc_).shape)) * 4) / 2 ** 30   # device bytes (APP is on the host)
        if _pkey is not None and not any(k.endswith("_error") for k in out):
            _plan_store(_pkey, out)
        return out

    _dv = DI.local_devices(NDEV)
    bwd_split = dict(
        paint=jax.pmap(lambda *a: bwd_paint(*a[:11], cvec=a[11], fog=a[12], pga=a[13]),
                       in_axes=(0, 0, 0, 0, 0, 0, 0, None, None, 0, None, None, None, None), devices=_dv, axis_name="gpu"),
        nbody=jax.pmap(bwd_nbody, in_axes=(0,) * 8 + (0, 0, 0, None), devices=_dv, axis_name="gpu", donate_argnums=(0, 1, 2, 3, 4, 5, 6, 7)),
        end=jax.pmap(bwd_end, in_axes=(0, 0, None, 0, 0, 0, 0, 0, 0), devices=_dv, axis_name="gpu"))

    ax8 = (0, 0, 0, 0, None, None, 0, None)
    fax = (None,) if HEFT else ()                      # the HEFT fog argument (broadcast)
    # the PGD alpha is the LAST positional argument of every pmapped function (broadcast); explicit wrappers keep the keyword slots
    _fwd_pm = (lambda *a: chunk_fwd(*a[:8], fog=a[8], pga=a[9])) if HEFT else (lambda *a: chunk_fwd(*a[:8], pga=a[8]))
    _bwd_pm = (lambda *a: chunk_bwd(*a[:17], fog=a[17], pga=a[18])) if HEFT else (lambda *a: chunk_bwd(*a[:17], pga=a[17]))
    return dict(sc=SC, accel_mesh=(_cvo["accel_mesh"] if CONVF else None), pp_force=(_cvo.get("pp_force") if CONVF else None), R=R,
                frame_geo=(dict(GDL=_cvo["GDL"], BOXLp=float(_cvo["BOXLp"])) if CONVF else None),   # (2026-11-21) for pair-force measurements
                L=L, Lg=Lg, paint_nowrap=_NOWRAP, Lp=Lp, G=G, CH=CH, nwin=nwin, convf=CONVF, ppc=PPC, pgd=PGDON, pgd_kind=(PGD_KIND if PGDON else None), pgd_fused=PGD_FUSE,
                fwd=jax.pmap(_fwd_pm, in_axes=ax8 + fax + (None,), devices=DI.local_devices(NDEV), axis_name="gpu"),
                # LH_PP_CACHE: the same forward WITHOUT the pair cache, for forward-only calls (keep=False): no 2.3 GB / step to the host
                fwd_nc=(jax.pmap((lambda *a: chunk_fwd(*a[:8], fog=a[8], pga=a[9], ppc=False)) if HEFT else (lambda *a: chunk_fwd(*a[:8], pga=a[8], ppc=False)),
                                 in_axes=ax8 + fax + (None,), devices=DI.local_devices(NDEV), axis_name="gpu") if XC else None),
                # S3 with HELD coefficients: the combined field per chunk (one L^3 output instead of NCHAN; forward(cvec=))
                fwd_c=(jax.pmap(lambda *a: chunk_fwd(*a[:8], None, a[8], a[9]), in_axes=ax8 + (None, None),
                                devices=DI.local_devices(NDEV), axis_name="gpu") if NCHAN and TRACER_SPLIT and not HEFT else None),
                # LH_BWD_DONATE=1 (default, 2026-11-04 memory audit): the backward's FL (= convf / pyr B_k), the lightcone cache (x, pi, xl, pl, Dl,
                # tt, bb) and the window cotangent are DONATED -- fresh per-chunk copies the caller drops right after the call -- so XLA can
                # reuse their ~11 GiB (C = 512) as the backward's scratch
                bwd=jax.pmap(_bwd_pm, in_axes=(0,) * 12 + (None, None, 0, None, None) + fax + (None,), devices=DI.local_devices(NDEV), axis_name="gpu",
                             donate_argnums=(tuple(range(3, 12)) if ENV.get("LH_BWD_DONATE", "1") == "1" else ())),
                # the same with the IC WINDOWS (P1, P2, dL) donated too: their cotangents (same shapes) are then written into the windows'
                # buffers (C = 512: 5.3 GiB of outputs not allocated). Only for windows re-uploaded per use (lite / parked), never for the
                # full device mode's kept windows (Wg), which later loops read again.
                bwd_dw=jax.pmap(_bwd_pm, in_axes=(0,) * 12 + (None, None, 0, None, None) + fax + (None,), devices=DI.local_devices(NDEV),
                                axis_name="gpu", donate_argnums=tuple(range(0, 12))),
                bwd_split=bwd_split, plan_gib=plan_gib,
                raw=dict(heft_pot_field=(heft_pot_field if HEFT and FOG_POT else None), heft_pot_coef=(heft_pot_coef if HEFT else None), heft_w=(heft_w if HEFT else None),
                         chunk_fwd=chunk_fwd, chunk_bwd=chunk_bwd, bwd_paint=bwd_paint, bwd_nbody=bwd_nbody, bwd_end=bwd_end, paint=paint, paint_heft=paint_heft, fog_sigma=(fog_sigma if HEFT and FOG_POT else None), dynamics_lc=dynamics_lc, growth_is=growth_is,
                         paint_vjp=paint_vjp, back_lc=back_lc, lvl=lvl, prefix=R["prefix"], pos_rsd=pos_rsd, fwin=fwin,
                         convf=(dict(accel=accel, prep=prep, field=field, field_lin=field_lin, field_lin_T=field_lin_T, dep_nf=dep_nf,
                                     RS_raw=RS_raw, far=far, M1=M1, NF=NF, **({} if PYR else dict(sr_pot=sr_pot, sr_der=sr_der, field_parts=field_parts, field_from=field_from, D4=D4, PADF=PADF, HF4=HF4, E4=E4, s0=s0, nwin=nwin))) if CONVF else None)))


# long range = the split gravity's L0 potential (lightcone_big.py's production path): per window, the
# core-owned 2LPT deposit, Gaussian-smoothed (sigma = 1.8 F dx) and Lagrange-restricted LOCALLY on a
# zero-padded grid (exact: PADLR covers the smoothing + restriction reach), overlap-added into the global
# coarse grid; one periodic L0 solve per step; each chunk prolongs a coarse window (halo HCW) and takes
# the 4th-order gradient inside its step. Nothing fine and global is ever held.
FC, HCW, HF4, PADLR = 4, 4, 2, 48
SIG_LR = 1.8 * FC * DX
# LH_LP_ORDER: mass assignment of the 2LPT long-range SOURCE deposits (3 = TSC, the default; 2 = CIC). The source is then
# Gaussian-smoothed at SIG_LR = 14 Mpc/h, so the assignment kernel should not matter -- gated before any default change.
# 2026-10-23: under the convf force (LH_FORCE) the default is 2 = CIC (set in build): convf's B_k subtracts the window's own 2LPT mass
# deposited with CIC, so a TSC source left a TSC - CIC residual inside the window; CIC is consistent, cheaper (7.5 vs 17.7 ms per epoch at
# C = 256) and closer to Quijote at every band (fid512, one C = 512 chunk: P - 1 -1.00 -> -0.91% at k 0.1-0.2, 1 - r 2.78e-4 -> 2.71e-4;
# PM_CONVOLUTION_DESIGN.md). An exported LH_LP_ORDER wins.
LP_ORDER = int(ENV.get("LH_LP_ORDER", 3))
PAD = int(ENV.get("LH_PAD", 0))              # super-box padding, chunks per side in x, y (0: periodic plane)
PADZ = int(ENV.get("LH_PADZ", PAD))           # ... and in z
# LH_LR: the long range's elliptic solve. "lptbc" (DEFAULT since 2026-10-22, user: inference entirely chunk-parallel after the
# ICs; built 2026-10-15): each chunk solves on its own coarse window, Dirichlet values from the LPT potential built from the
# FFT-free IC's coarse fields (hyppm.gravity.split.lpt_bc) -- no global solve; LH_LR_MARGIN coarse cells (at least) beyond
# the chunk's potential window. "global" (the production mode until 2026-10-22): one periodic L0 solve per step on the global
# coarse grid. A run directory keeps the mode it started with (pin_run; pre-existing runs without a stamp stay global).
LR_MODE = ENV.get("LH_LR", "lptbc")
# LH_LR_MARGIN (default 12 since 2026-10-22, was 4): coarse cells beyond the chunk's potential window on the Dirichlet window. The
# local solve's error against the seamless box is set by this margin, not by the chunk buffer: 4.4e-4 / 3.6e-5 (galaxy P / 1 - r,
# 2 x 2 x 2 of C = 256 + 24, worst shell) at the 7-cell window the rounding gave with margin 4, 8.7e-5 / 1.0e-5 at 13 cells
# (margin 12, window 115^3), for +1% forward (GRAVITY_SPLIT_RESULTS "The open tile BUILT").
LR_MARGIN = int(ENV.get("LH_LR_MARGIN", 12))
assert LR_MODE in ("global", "lptbc"), LR_MODE


def pin_run(stamp, legacy, write=True):
    _stamp_existed = Path(stamp).exists()                 # (before this call adds fields: a run made before a new pinned field)
    """pin a run directory's dynamics (chunk_hmc_mosaic.pin_dynamics) and sync this module's and lightcone_mosaic's step
    counts to it -- call before build(). Since 2026-10-22 the stamp also pins the LONG RANGE (`lr`: global | lptbc): a run
    keeps the mode it started with whatever LH_LR says later (an explicit contradicting LH_LR is refused, like CH_PM_ORDER).
    A stamp without `lr` (every run before this date) takes the CURRENT mode -- the launcher's export or the module default --
    and records it: the BGS_ANY runs of 2026-10-15/16 ran lptbc by export with no stamp, so a missing field never implies
    "global"; their launchers keep exporting it."""
    global NP, LR_MODE
    d = M.pin_dynamics(stamp, legacy, NP, write)
    NP = int(d["n_p"])
    LM.NP = NP
    M.N_P = NP
    stamp = Path(stamp)
    cur = json.load(open(stamp)) if stamp.exists() else {}
    env = ENV.get("LH_LR")
    if "lr" in cur:
        if env is not None and env != cur["lr"]:
            raise SystemExit(f"LH_LR={env} but {stamp.parent} was made with the '{cur['lr']}' long range (stamped); use a new tag")
        LR_MODE, why = cur["lr"], "stamped in this run"
    elif legacy and env is None:
        # a run with saved state from before the stamp (2026-10-22) was made under the OLD default, global, unless its launcher
        # exports LH_LR (the BGS_ANY runs: lptbc by export)
        LR_MODE, why = "global", "pre-existing run without a stamp -> the old default, now stamped"
        if write and stamp.exists():
            stamp.write_text(json.dumps(dict(cur, lr=LR_MODE)))
    else:
        why = "from the environment / module default" + (", now stamped" if write and stamp.exists() else "")
        if write and stamp.exists():
            stamp.write_text(json.dumps(dict(cur, lr=LR_MODE)))
    assert LR_MODE in ("global", "lptbc"), LR_MODE
    d["lr"] = LR_MODE
    print(f"[pm] long range: {LR_MODE} -- {why}", flush=True)
    # the open tile's ghost layer (CH_GHOST), pinned the same way (a run keeps the tile it started with)
    envg = ENV.get("CH_GHOST")
    cur = json.load(open(stamp)) if stamp.exists() else {}
    if "ghost" in cur:
        if envg is not None and ENV.get("CH_GHOST_DEFAULTED") != "1" and int(envg) != int(cur["ghost"]):      # a defaulted width is not a request
            raise SystemExit(f"CH_GHOST={envg} but {stamp.parent} was made with a {cur['ghost']}-cell ghost layer (stamped); use a new tag")
        M.GHOST, whyg = int(cur["ghost"]), "stamped in this run"
    elif legacy and (envg is None or ENV.get("CH_GHOST_DEFAULTED") == "1"):
        # pre-existing runs were made with the periodic tile (the driver's ENV.setdefault marks its default)
        M.GHOST, whyg = 0, "pre-existing run without a stamp -> the periodic tile, now stamped"
        if write and stamp.exists():
            stamp.write_text(json.dumps(dict(cur, ghost=0)))
    else:
        whyg = "from the environment / module default" + (", now stamped" if write and stamp.exists() else "")
        if write and stamp.exists():
            stamp.write_text(json.dumps(dict(cur, ghost=M.GHOST)))
    d["ghost"] = M.GHOST
    print(f"[pm] tile: {'OPEN, ' + str(M.GHOST) + '-cell 2LPT ghost layer' if M.GHOST else 'periodic local box'} -- {whyg}", flush=True)
    # the short-range force mesh (LH_MF, 2026-11-04), pinned the same way; a run without the field was made at MF = 1
    global MF
    envm = ENV.get("LH_MF")
    cur = json.load(open(stamp)) if stamp.exists() else {}
    if "mf" in cur:
        if envm is not None and str(envm) != str(cur["mf"]):
            raise SystemExit(f"LH_MF={envm} but {stamp.parent} was made with MF = {cur['mf']} (stamped); use a new tag")
        MF, whym = int(cur["mf"]), "stamped in this run"
    elif legacy and envm is None:
        MF, whym = 1, "pre-existing run without a stamp -> the 1x mesh, now stamped"
        if write and stamp.exists():
            stamp.write_text(json.dumps(dict(cur, mf=MF)))
    else:
        whym = "from the environment / module default" + (", now stamped" if write and stamp.exists() else "")
        if write and stamp.exists():
            stamp.write_text(json.dumps(dict(cur, mf=MF)))
    d["mf"] = MF
    print(f"[pm] short-range force mesh: dx / {MF} -- {whym}", flush=True)
    # the chunk force (LH_FORCE, 2026-10-23), pinned the same way; a run without the field was made with the split force
    global FORCE
    envf = ENV.get("LH_FORCE")
    cur = json.load(open(stamp)) if stamp.exists() else {}
    if "force" in cur:
        if envf is not None and envf != cur["force"]:
            raise SystemExit(f"LH_FORCE={envf} but {stamp.parent} was made with the '{cur['force']}' force (stamped); use a new tag")
        FORCE, whyf = cur["force"], "stamped in this run"
    elif legacy and envf is None:
        FORCE, whyf = "split", "pre-existing run without a stamp -> the split force, now stamped"
        if write and stamp.exists():
            stamp.write_text(json.dumps(dict(cur, force=FORCE)))
    else:
        whyf = "from the environment / module default" + (", now stamped" if write and stamp.exists() else "")
        if write and stamp.exists():
            stamp.write_text(json.dumps(dict(cur, force=FORCE)))
    if FORCE == "auto":                                   # resolved against the (pinned) tile and mesh: convf / pyr on the open tile
        FORCE = ("pyr" if MF == 2 else "convf") if M.GHOST > 0 else "split"   # the convf family (pyr at the 2x mesh)
        whyf += f" (auto -> {FORCE})"
        if write and stamp.exists():
            stamp.write_text(json.dumps(dict(json.load(open(stamp)), force=FORCE)))
    d["force"] = FORCE
    print(f"[pm] chunk force: {FORCE} -- {whyf}", flush=True)
    # PGD (2026-11-02), pinned the same way: a run keeps the PGD state and band it started with; a run without the field was made
    # without PGD (off), whatever LH_PGD says now (an explicit contradicting LH_PGD / band is refused)
    global PGD_MODE, PGD_KL, PGD_KS, PGD_KIND, PGD_K, PGD_ALPHA0, PGD_FUSE_ON
    envp = ENV.get("LH_PGD")
    cur = json.load(open(stamp)) if stamp.exists() else {}
    if "pgd" in cur:
        pc = cur["pgd"]
        if envp is not None and envp != "auto" and (envp == "on") != bool(pc["on"]):
            raise SystemExit(f"LH_PGD={envp} but {stamp.parent} was made with PGD {'on' if pc['on'] else 'off'} (stamped); use a new tag")
        if pc["on"] and (abs(pc["k_l"] - PGD_KL) > 1e-9 or abs(pc["k_s"] - PGD_KS) > 1e-9) and (ENV.get("LH_PGD_KL") or ENV.get("LH_PGD_KS")):
            raise SystemExit(f"LH_PGD_KL/KS={PGD_KL}/{PGD_KS} but {stamp.parent} was made with the band {pc['k_l']}/{pc['k_s']} (stamped); use a new tag")
        PGD_MODE, PGD_KL, PGD_KS, whyp = ("on" if pc["on"] else "off"), float(pc["k_l"]), float(pc["k_s"]), "stamped in this run"
        kind0 = pc.get("kind", "post")                       # runs stamped before 2026-11-05 used the post-hoc displacement
        if ENV.get("LH_PGD_KIND") and ENV["LH_PGD_KIND"] != kind0 and pc["on"]:
            raise SystemExit(f"LH_PGD_KIND={ENV['LH_PGD_KIND']} but {stamp.parent} was made with PGD kind '{kind0}' (stamped); use a new tag")
        if kind0 != PGD_KIND:
            PGD_KIND = kind0
            PGD_ALPHA0 = pgd_default(PGD_KIND)
        if kind0 == "bank" and "bank" in pc:                 # the bank's bands are part of the run's model: the stamp beats the environment
            PGD_BANK.update(edges=tuple(pc["bank"]["edges"]), k_lo=float(pc["bank"]["k_lo"]), smax=float(pc["bank"]["smax"]))
        PGD_K = int(pc.get("k", PGD_K))
        if "fuse" not in pc:                                 # stamped before the fused in-loop PGD (2026-11-09): keep the unfused form
            if ENV.get("LH_PGD_FUSE") == "1" and pc["on"] and kind0 == "loop":
                raise SystemExit(f"LH_PGD_FUSE=1 but {stamp.parent} was made with the unfused in-loop PGD (stamped); use a new tag")
            PGD_FUSE_ON = False
        else:
            PGD_FUSE_ON = None if pc["fuse"] else False
    elif legacy and envp is None:
        PGD_MODE, whyp = "off", "pre-existing run without a stamp -> no PGD, now stamped"
        if write and stamp.exists():
            stamp.write_text(json.dumps(dict(cur, pgd=dict(on=False, k_l=PGD_KL, k_s=PGD_KS))))
    else:
        PGD_MODE = "on" if PGD_MODE == "on" else "off"     # auto = off for a new run (2026-11-13; was on at 1x 2026-11-02 .. 11-13)
        whyp = "from the environment / module default" + (", now stamped" if write and stamp.exists() else "")
        if write and stamp.exists():
            stamp.write_text(json.dumps(dict(cur, pgd=dict(on=PGD_MODE == "on", k_l=PGD_KL, k_s=PGD_KS, kind=PGD_KIND, k=PGD_K, fuse=PGD_FUSE_ON is not False,
                                                           **({"bank": dict(PGD_BANK)} if PGD_KIND == "bank" else {})))))
    d["pgd"] = dict(on=PGD_MODE == "on", k_l=PGD_KL, k_s=PGD_KS, kind=PGD_KIND, k=PGD_K, fuse=PGD_FUSE_ON is not False,
                    **({"bank": dict(PGD_BANK)} if PGD_KIND == "bank" else {}))
    print(f"[pm] PGD: {PGD_MODE}" + (f" -- kind {PGD_KIND}" + (f" (in-loop force, steps > {PGD_K})" if PGD_KIND == "loop" else
                                                            f" (in-loop k-shaped gain bank, edges {PGD_BANK['edges']}, steps > {PGD_K})" if PGD_KIND == "bank" else " (post-hoc displacement)")
          + f", k_l {PGD_KL}, k_s {PGD_KS}; amplitude free, default {PGD_ALPHA0}" if PGD_MODE == "on" else "") + f" -- {whyp}", flush=True)
    if HEFT:                                              # the HEFT LOS dispersion kind (2026-11-09), pinned the same way
        global FOG_POT
        cur = json.load(open(stamp)) if stamp.exists() else {}
        envk = ENV.get("LH_HEFT_FOG_KIND")
        if "heft_fog" in cur:
            kind, whyf = cur["heft_fog"], "stamped in this run"
            if envk in ("mixture", "potential") and envk != kind:
                raise SystemExit(f"LH_HEFT_FOG_KIND={envk} but {stamp.parent} was made with the '{kind}' FoG (stamped); use a new tag")
        elif legacy or _stamp_existed:
            if envk == "potential":
                raise SystemExit(f"LH_HEFT_FOG_KIND=potential but {stamp.parent} was made before the potential FoG (mixture); use a new tag")
            kind, whyf = "mixture", "run made before the potential FoG (2026-11-09) -> mixture, now stamped"
        else:
            kind, whyf = ("potential" if FOG_POT else "mixture"), "new run"
        if (kind == "potential") != FOG_POT:
            FOG_POT = kind == "potential"
            HEFT_FOG[:] = HEFT_FOG_POT if FOG_POT else HEFT_FOG_MIX
            assert not FOG_POT or HEFT_MODE in ("channels", "combined"), "potential FoG needs the channels or combined mode"
        if write and stamp.exists():
            stamp.write_text(json.dumps(dict(json.load(open(stamp)), heft_fog=kind)))
        d["heft_fog"] = kind
        if FOG_POT:                                       # the potential width's (D0, alpha), pinned (2026-11-16: per-spacing defaults)
            global FOG_D0, FOG_W
            cur = json.load(open(stamp)) if stamp.exists() else {}
            if "heft_fog_pot" in cur:
                pd_, pa_ = (float(v) for v in cur["heft_fog_pot"])
            elif legacy or _stamp_existed:
                pd_, pa_ = 30.0, 1.2                      # every run made before the per-spacing defaults
            else:
                pd_, pa_ = FOG_D0, round(float(HEFT_FOG_POT[1]), 6)
            for nm_, v_ in (("LH_FOG_D0", pd_), ("LH_FOG_ALPHA", pa_)):
                if ENV.get(nm_) is not None and abs(float(ENV[nm_]) - v_) > 1e-5 and ("heft_fog_pot" in cur or legacy or _stamp_existed):
                    raise SystemExit(f"{nm_}={ENV[nm_]} but {stamp.parent} was made with {v_:g} (stamped / made before the per-spacing defaults); use a new tag")
            if pd_ != FOG_D0 and ENV.get("LH_FOG_W") is None:
                FOG_W = 0.05 * pd_
            FOG_D0 = pd_
            HEFT_FOG_POT[1] = pa_
            HEFT_FOG[:] = HEFT_FOG_POT
            if write and stamp.exists():
                stamp.write_text(json.dumps(dict(json.load(open(stamp)), heft_fog_pot=[pd_, pa_])))
            d["heft_fog_pot"] = [pd_, pa_]
        print(f"[pm] HEFT FoG: {kind}" + (f" (alpha {HEFT_FOG[1]:g}, D0 {FOG_D0:g}, w {FOG_W:g})" if FOG_POT else f" (f_s {HEFT_FOG[0]:g}, sigma_1 {HEFT_FOG[1]:g})")
              + f" -- {whyf}", flush=True)
    # the lightcone crossing's in-step path (2026-11-10), pinned the same way; runs made before it keep the chord
    global LC_CROSS
    cur = json.load(open(stamp)) if stamp.exists() else {}
    envc = ENV.get("LH_LC_CROSS")
    if "crossing" in cur:
        ck, whyc = cur["crossing"], "stamped in this run"
        if envc and envc != ck:
            raise SystemExit(f"LH_LC_CROSS={envc} but {stamp.parent} was made with the '{ck}' crossing (stamped); use a new tag")
    elif legacy or _stamp_existed:
        if envc and envc != "linear":
            raise SystemExit(f"LH_LC_CROSS={envc} but {stamp.parent} was made before the crossing choice (linear); use a new tag")
        ck, whyc = "linear", "run made before 2026-11-10 -> linear chord, now stamped"
    else:
        ck, whyc = LC_CROSS, "new run"
    LC_CROSS = ck
    if write and stamp.exists():
        stamp.write_text(json.dumps(dict(json.load(open(stamp)), crossing=ck)))
    d["crossing"] = ck
    print(f"[pm] lightcone crossing: {ck} -- {whyc}; chunk-wise stop {'on' if LC_STOP else 'off'} (exact)", flush=True)
    # the fine IC synthesis' pass structure (IC_CASCADE, default "1" since 2026-11-15: hyppm/ic/sepconv_cascade.py), pinned the same way:
    # the cascade form is the same fitted operator to ~5e-5 in psi, not to roundoff, so a run keeps the form it started with
    from hyppm.ic import sepconv as _scv
    envi = ENV.get("IC_CASCADE")
    cur = json.load(open(stamp)) if stamp.exists() else {}
    if "ic_cascade" in cur:
        ci, whyi = str(cur["ic_cascade"]), "stamped in this run"
        if envi is not None and envi != ci:
            raise SystemExit(f"IC_CASCADE={envi} but {stamp.parent} was made with IC_CASCADE={ci} (stamped); use a new tag")
    elif legacy or _stamp_existed:
        if envi is not None and envi != "0":
            raise SystemExit(f"IC_CASCADE={envi} but {stamp.parent} was made before the cascade synthesis (the original passes); use a new tag")
        ci, whyi = "0", "run made before 2026-11-15 -> the original pass list, now stamped"
    else:
        ci, whyi = _scv.CASCADE, "new run"
    _scv.CASCADE = ci
    if write and stamp.exists():
        stamp.write_text(json.dumps(dict(json.load(open(stamp)), ic_cascade=ci)))
    d["ic_cascade"] = ci
    # the short range's CIC-window compensation (SR_CICC, gravity/split/short_range_gsum.py; 2026-11-19), pinned the same way: it changes
    # the force operator, so a run keeps the kernel it started with; a run stamped before it keeps the uncompensated fit ("0")
    from hyppm.gravity.split import short_range_gsum as _sgm
    envk = ENV.get("SR_CICC")
    cur = json.load(open(stamp)) if stamp.exists() else {}
    if "sr_cicc" in cur:
        ck_, whyk = str(cur["sr_cicc"]), "stamped in this run"
        if envk is not None and envk != ck_:
            raise SystemExit(f"SR_CICC={envk} but {stamp.parent} was made with SR_CICC={ck_} (stamped); use a new tag")
    elif legacy or _stamp_existed:
        if envk is not None and envk != "0":
            raise SystemExit(f"SR_CICC={envk} but {stamp.parent} was made before the CIC-compensated short range; use a new tag")
        ck_, whyk = "0", "run made before 2026-11-19 -> the uncompensated short range, now stamped"
    else:
        ck_, whyk = str(_sgm.SR_CICC), "new run"
    _sgm.SR_CICC = ck_
    if write and stamp.exists():
        stamp.write_text(json.dumps(dict(json.load(open(stamp)), sr_cicc=ck_)))
    d["sr_cicc"] = ck_
    print(f"[pm] short-range CIC compensation: {ck_} -- {whyk}", flush=True)
    # the P3M pair correction (LH_PP, opt-in, 2026-11-21; P3M_HALO_CORRECTION_DESIGN.md sec 14): it changes the dynamics, so a run keeps
    # the setting it started with; runs stamped before it are "0"
    envp = ENV.get("LH_PP")
    cur = json.load(open(stamp)) if stamp.exists() else {}
    if "pp" in cur:
        pp_, whyp = str(cur["pp"]), "stamped in this run"
        if envp is not None and envp != pp_:
            raise SystemExit(f"LH_PP={envp} but {stamp.parent} was made with LH_PP={pp_} (stamped); use a new tag")
    elif legacy or _stamp_existed:
        if envp not in (None, "0"):
            raise SystemExit(f"LH_PP={envp} but {stamp.parent} was made before the P3M option; use a new tag")
        pp_, whyp = "0", "run made before 2026-11-21 -> no pair correction, now stamped"
    else:
        pp_, whyp = str(envp or "0"), "new run"
        if pp_ == "1":                                  # stamp the explicit setting, so "1" can change meaning without touching old runs
            pp_ = "0.15:2" if int(d.get("mf", 1)) == 1 else f"0.15:{float(ENV.get('LH_PP_RCUT2X', 1.5)):g}"   # (2x mesh: 16.8)
    ENV["LH_PP"] = pp_
    # LH_PP_GRAD (the softened adjoint) changes only the gradient, not the model: recorded, not pinned
    d["pp_grad"] = str(ENV.get("LH_PP_GRAD", ""))
    d["pp_gw"] = str(ENV.get("LH_PP_GW", ""))           # (2026-11-22) the level-weighted adjoint: gradient only, recorded, not pinned
    if write and stamp.exists():
        stamp.write_text(json.dumps(dict(json.load(open(stamp)), pp=pp_)))
    d["pp"] = pp_
    print(f"[pm] P3M pair correction: {pp_} -- {whyp}", flush=True)
    # the physics inputs (HYPPM_PHYSICS, default "diffpm" since 2026-11-16: hyppm/physics.py -- DiffPM cosmology + BullFrog
    # coefficients + CAMB spectrum + IC kernels refitted to it), pinned the same way: a run made before keeps "legacy"
    from hyppm import physics as _phy
    envp = ENV.get("HYPPM_PHYSICS")
    cur = json.load(open(stamp)) if stamp.exists() else {}
    if "physics" in cur:
        pm_, whyp = str(cur["physics"]), "stamped in this run"
        if envp is not None and envp != pm_:
            raise SystemExit(f"HYPPM_PHYSICS={envp} but {stamp.parent} was made with physics '{pm_}' (stamped); use a new tag")
    elif legacy or _stamp_existed:
        if envp is not None and envp != "legacy":
            raise SystemExit(f"HYPPM_PHYSICS={envp} but {stamp.parent} was made before 2026-11-16 (legacy physics); use a new tag")
        pm_, whyp = "legacy", "run made before 2026-11-16 -> DISCO-DJ cosmology + Eisenstein-Hu spectrum, now stamped"
    else:
        pm_, whyp = _phy.MODE, "new run"
    _phy.MODE = pm_
    if write and stamp.exists():
        stamp.write_text(json.dumps(dict(json.load(open(stamp)), physics=pm_)))
    d["physics"] = pm_
    print(f"[pm] physics inputs: {pm_} -- {whyp}", flush=True)
    # the cosmology's spectrum (2026-11-17: the Config's cosmology reaches the engine), pinned with the physics: the kernel-fit tag of the
    # table the run was made with; a run stamped before it was made with the packaged Quijote table (legacy physics: Eisenstein-Hu)
    cur = json.load(open(stamp)) if stamp.exists() else {}
    tag_now = _phy.base_tag() if pm_ == "diffpm" else "eh_quijote"
    if "spectrum" in cur:
        sp_, whys = str(cur["spectrum"]), "stamped in this run"
    elif legacy or _stamp_existed:
        sp_, whys = (_phy.SPECTRUM_TAG if pm_ == "diffpm" else "eh_quijote"), "run made before the configurable cosmology -> the Quijote fiducial, now stamped"
    else:
        sp_, whys = tag_now, "new run"
    if sp_ != tag_now:
        raise SystemExit(f"this process's spectrum table is '{tag_now}' but {stamp.parent} was made with '{sp_}' ({whys}); use a new tag")
    if write and stamp.exists():
        stamp.write_text(json.dumps(dict(json.load(open(stamp)), spectrum=sp_)))
    d["spectrum"] = sp_
    print(f"[pm] spectrum: {sp_} -- {whys}", flush=True)
    # the IC's level count (HYPPM_IC_LEVELS, hyppm/physics.py: "auto" = the three-level IC with the BAO level where it is built),
    # pinned with the physics: a diffpm-physics run stamped before the BAO level became the default keeps two levels
    envl = ENV.get("HYPPM_IC_LEVELS")
    cur = json.load(open(stamp)) if stamp.exists() else {}
    if "ic_levels" in cur:
        il, whyl = cur["ic_levels"], "stamped in this run"
        if envl is not None and str(envl) != str(il):
            raise SystemExit(f"HYPPM_IC_LEVELS={envl} but {stamp.parent} was made with {il} IC levels (stamped); use a new tag")
    elif legacy or _stamp_existed:
        if envl is not None and str(envl) != "2":
            raise SystemExit(f"HYPPM_IC_LEVELS={envl} but {stamp.parent} was made before the BAO level (two IC levels); use a new tag")
        il, whyl = 2, "run made before the BAO level -> two IC levels, now stamped"
    else:
        il, whyl = _phy.ic_levels(M.DX), "new run"
    _phy.IC_LEVELS = int(il)
    if write and stamp.exists():
        stamp.write_text(json.dumps(dict(json.load(open(stamp)), ic_levels=int(il))))
    d["ic_levels"] = int(il)
    print(f"[pm] IC levels: {il} ({'fine + coarse + BAO level' if int(il) == 3 else 'fine + coarse'}) -- {whyl}", flush=True)
    # the IR level (HYPPM_IC_IR, hyppm/physics.ic_ir; opt-in since 2026-11-20): a different coarse operator (band refit + one FFT at
    # 16 dx), so pinned like the level count -- a run stamped without it stays without it
    envr = ENV.get("HYPPM_IC_IR")
    cur = json.load(open(stamp)) if stamp.exists() else {}
    if "ic_ir" in cur:
        ir_, whyr = int(cur["ic_ir"]), "stamped in this run"
    elif legacy or _stamp_existed:
        ir_, whyr = 0, "run made before the IR level, now stamped"
    else:
        ir_, whyr = int(_phy.ic_ir()), "new run"
    if envr is not None and int(envr) != ir_:
        raise SystemExit(f"HYPPM_IC_IR={envr} but {stamp.parent} has ic_ir = {ir_} ({whyr}); use a new tag")
    ENV["HYPPM_IC_IR"] = str(ir_)
    if write and stamp.exists():
        stamp.write_text(json.dumps(dict(json.load(open(stamp)), ic_ir=ir_)))
    d["ic_ir"] = ir_
    print(f"[pm] IC IR level: {'on (band-refit coarse + one FFT at 16 dx)' if ir_ else 'off'} -- {whyr}", flush=True)
    print(f"[pm] fine IC synthesis: {'cascade (exact halo)' if ci == '1' else 'cascade (zero-filled)' if ci == 'zf' else 'original passes'} -- {whyi}", flush=True)
    # the tracer deposit's window rule (2026-11-22, DIFFPM_DESIGN.md 14.4): LH_PAINT_NOWRAP (default 1 for a new run: a particle outside
    # the tile's window is not painted instead of wrapped) and LH_PAINT_EXT (opt-in: the ghost-extended tracer window). Both change the
    # tracer field (1e-3 rel rms in a few cells), so both are pinned; a run made before them keeps the wrapping L window.
    for nm_, key_, new_ in (("LH_PAINT_NOWRAP", "paint_nowrap", "1"), ("LH_PAINT_EXT", "paint_ext", "0")):
        envp = ENV.get(nm_)
        cur = json.load(open(stamp)) if stamp.exists() else {}
        if key_ in cur:
            pv, whyp = str(int(cur[key_])), "stamped in this run"
        elif legacy or _stamp_existed:
            pv, whyp = "0", "run made before the window rule, now stamped"
        else:
            pv, whyp = (envp if envp is not None else new_), "new run"
        if envp is not None and str(envp) != pv:
            raise SystemExit(f"{nm_}={envp} but {stamp.parent} has {key_} = {pv} ({whyp}); use a new tag")
        ENV[nm_] = pv
        if write and stamp.exists():
            stamp.write_text(json.dumps(dict(json.load(open(stamp)), **{key_: int(pv)})))
        d[key_] = int(pv)
        print(f"[pm] tracer deposit, {key_}: {pv} -- {whyp}", flush=True)
    return d


# LH_QGRAPH=1 (default, 2026-11-04 memory audit item 3): the chunk's Lagrangian lattice q (L^3 x 3) and core-ownership mask own (L^3)
# are rebuilt IN-GRAPH from iota inside every chunk function instead of being resident device arguments (2.14 + 0.71 GiB at C = 512).
# Anchored on a traced input (0 x one element), like the ghost lattice, so XLA cannot constant-fold them into the executable (the
# reason they became arguments in the first place). The caller then passes (1, 3) / (1,) placeholders. Values identical to q_host / own_host.
QGRAPH = ENV.get("LH_QGRAPH", "1") == "1"


# LH_PAINT_LOCAL=1 (OPT-IN, 2026-11-20; DIFFPM_DESIGN.md sec 14 step 3; user: "painting should be per-tile and absolutely local"): a tile
# paints EVERY particle it evolves (core + buffer) and keeps only its CORE cells, instead of painting its core-owned particles into the
# whole window and folding the buffer cells into the neighbours. The output windows are then zero outside the core and the cotangent is
# read on the core only, so nothing a tile paints is needed by another tile (the fold of zeros stays until the tile runtime drops it).
# Not the same field: a particle that travels further than the buffer (displacement + RSD + FoG) is lost / gained at the seam -- gated.
PAINT_LOCAL = ENV.get("LH_PAINT_LOCAL", "0") == "1"


def paint_own(own, L_):
    """(the painting weight of the window's particles, the mask of kept cells or None). own: the core mask on the L_^3 lattice."""
    if not PAINT_LOCAL:
        return own, None
    return jnp.ones_like(own), own.reshape((L_,) * 3)


def lattice_q_own(L_, B_, C_, anchor):
    ax = jnp.arange(L_, dtype=DT) * DX + 0.0 * anchor
    q = jnp.stack(jnp.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
    i = jnp.arange(L_)
    c1 = ((i >= B_) & (i < B_ + C_)).astype(DT)
    own = (c1[:, None, None] * c1[None, :, None] * c1[None, None, :]).reshape(-1)
    return q, own


def make_lpt_coarse(T, BT, src):
    """Core-owned 2LPT deposits at every step's source epoch on cubic windows of T core cells (+ BT
    buffer), smoothed and restricted to the L0 grid locally: (N_P, (T + 2 BT + 2 PADLR) / FC)^3 each."""
    LT = T + 2 * BT
    assert (LT + 2 * PADLR) % FC == 0 and BT % FC == 0 and T % FC == 0
    ax = onp.arange(LT) * DX
    q = onp.stack(onp.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3).astype(onp.float32)
    own = onp.zeros((LT,) * 3, onp.float32)
    own[BT:BT + T, BT:BT + T, BT:BT + T] = 1.0
    SRC = jnp.asarray(src, DT)
    ch = min(LT ** 3, 2 ** 21)
    # LH_LP_COARSE=1 (opt-in, 2026-11-26; the forward-cost item "cheaper long-range source deposits"): the source is deposited from 2^3-BLOCK
    # particles -- each block's mean psi_1 / psi_2 at the block centre, carrying the block's owned mass -- on a 2x coarser grid, then smoothed
    # (the same SIG_LR = 14 Mpc/h Gaussian) and restricted by FC / 2 to the same L0 grid. 8x fewer particles and an 8x smaller grid per
    # epoch; the operator changes only below ~2 dx, where the 14 Mpc/h smoothing has already removed the source. Gates:
    # results/gate_lp_coarse_*.json. Its VJP is autodiff through the block means (the tape is 8x smaller than the fine one).
    # LH_LP_COARSE=2: every particle (no block mean) deposited on the 2x coarser grid -- the block mean of =1 also drops the displacement spread
    # INSIDE a block, a smoothing that grows with D^2 (=1 with the moment fix: still -0.48% matter power at k 0.05-0.2); =2 keeps the scatter's
    # cost, saves the 8x larger smoothing grid, and its kernel difference is a pure second moment (CIC(2 dx) - CIC(dx) = dx^2 / 2 per axis).
    _lpcm = ENV.get("LH_LP_COARSE", "0")
    LPC, LPC2 = _lpcm in ("1", "2"), _lpcm == "2"
    if LPC:
        assert LT % 2 == 0 and BT % 2 == 0 and PADLR % 2 == 0 and FC % 2 == 0, (LT, BT, PADLR, FC)
    LTc = LT // 2

    def _blk(a, red):                                       # (LT^3, k) -> (LTc^3, k): block mean (red = mean) or sum
        k_ = a.shape[-1]
        a6 = a.reshape(LTc, 2, LTc, 2, LTc, 2, k_)
        return (a6.mean if red == "mean" else a6.sum)(axis=(1, 3, 5)).reshape(-1, k_)

    def dep(p1, p2, q, own):
        if QGRAPH:
            q, own = lattice_q_own(LT, BT, T, p1.reshape(-1)[0])
        if LPC2:
            SIG_C2 = float(onp.sqrt(SIG_LR ** 2 - 0.5 * DX ** 2))

            def one(de):
                d = M.scatter_multi_scan(q + de[0] * p1 + de[1] * p2, own.reshape(-1, 1), LTc, LT * DX, ch, LP_ORDER)[0].reshape((LTc,) * 3)
                return GR(jnp.pad(d, PADLR // 2), SIG_C2, 2 * DX, FC // 2) * (1.0 / 8.0)
            return jax.lax.map(one, SRC)
        if LPC:
            qc, p1c, p2c = _blk(q, "mean"), _blk(p1.reshape(-1, 3), "mean"), _blk(p2.reshape(-1, 3), "mean")
            wc = _blk(own.reshape(-1, 1), "sum")
            # second-moment match: 8 particles at +-dx/2 deposited with CIC(dx) spread the block by 5 dx^2 / 12 per axis, one particle with
            # CIC(2 dx) by 8 dx^2 / 12 -> the Gaussian narrows by dx^2 / 4 (first version without it: -0.7% matter power at k 0.05-0.2;
            # the source must match the fine deposit B_k's 2LPT reference subtracts). LH_LP_COARSE_SIGFIX=0: without.
            SIG_C = float(onp.sqrt(SIG_LR ** 2 - (0.25 * DX ** 2 if ENV.get("LH_LP_COARSE_SIGFIX", "1") == "1" else 0.0)))
            chc = min(LTc ** 3, 2 ** 21)

            def one(de):
                d = M.scatter_multi_scan(qc + de[0] * p1c + de[1] * p2c, wc, LTc, LT * DX, chc, LP_ORDER)[0].reshape((LTc,) * 3)
                return GR(jnp.pad(d, PADLR // 2), SIG_C, 2 * DX, FC // 2) * (1.0 / 8.0)     # density per FINE cell, as the fine deposit
            return jax.lax.map(one, SRC)

        def one(de):
            d = M.scatter_multi_scan(q + de[0] * p1 + de[1] * p2, own.reshape(-1, 1), LT, LT * DX, ch, LP_ORDER)[0].reshape((LT,) * 3)
            return GR(jnp.pad(d, PADLR), SIG_LR, DX, FC)
        return jax.lax.map(one, SRC)

    # LH_LP_BWD (2026-11-16): the deposit's VJP. "vjp" = autodiff through the epoch map, which keeps a (N_P, 3, LT^3) tape -- at 16 epochs on
    # a C = 512 window that is 7.7e9 elements (31 GiB) and XLA cannot build its transpose ("Autotuning failed ... wrapped_transpose"): every
    # 16-step C = 512 run failed there. "scan" = the same sum written epoch by epoch (one epoch's position cotangent at a time, accumulated
    # into psi_1 and psi_2 with the epoch's (D, E)): no tape. "auto" (default) = scan only where the tape exceeds 2^32 elements, i.e. only
    # where "vjp" cannot run; the two agree to float32 summation order (gate: investigations/gate_lp_bwd_scan.py).
    _lpb = ENV.get("LH_LP_BWD", "auto")
    assert _lpb in ("auto", "vjp", "scan"), _lpb
    LP_BWD_SCAN = (_lpb == "scan" or (_lpb == "auto" and len(src) * 3 * LT ** 3 > 2 ** 32)) and not LPC   # coarse: the vjp of dep (8x smaller tape)

    def dep_bwd(p1, p2, gd, q, own):
        if not LP_BWD_SCAN:
            return jax.vjp(lambda a, b: dep(a, b, q, own), p1, p2)[1](gd)
        if QGRAPH:
            q, own = lattice_q_own(LT, BT, T, p1.reshape(-1)[0])
        w = own.reshape(-1, 1)

        def one_pos(pos):
            return GR(jnp.pad(M.scatter_multi_scan(pos, w, LT, LT * DX, ch, LP_ORDER)[0].reshape((LT,) * 3), PADLR), SIG_LR, DX, FC)

        def body(carry, xs):
            a1, a2 = carry
            de, g = xs
            gp = jax.vjp(one_pos, q + de[0] * p1 + de[1] * p2)[1](g)[0]
            return (a1 + de[0] * gp, a2 + de[1] * gp), None
        (a1, a2), _ = jax.lax.scan(body, (jnp.zeros_like(p1), jnp.zeros_like(p2)), (SRC, gd))
        return a1, a2
    return dict(L=LT, Lc=(LT + 2 * PADLR) // FC, q=jnp.asarray(q), own=jnp.asarray(own.reshape(-1)), bwd_one=dep_bwd, bwd_scan=LP_BWD_SCAN,
                fwd=jax.pmap(dep, in_axes=(0, 0, None, None), devices=DI.local_devices(NDEV), axis_name="gpu"),
                bwd=jax.pmap(dep_bwd, in_axes=(0, 0, 0, None, None), devices=DI.local_devices(NDEV), axis_name="gpu"))


def light_global(C, cosmo, nxy, nz):
    """make_global's schedule, source epochs and k-grid only: its FFT-IC arrays (T, 1/k^2 on GPU 0, ~9 GB at
    2048^2 x 512) are not needed by the FFT-free ICs. K on the host, float32."""
    shape = (nxy * C, nxy * C, nz * C)
    KX, KY, KZ = M.kgrid(shape, DX)
    K = onp.sqrt(onp.asarray(KX, onp.float32) ** 2 + onp.asarray(KY, onp.float32) ** 2 + onp.asarray(KZ, onp.float32) ** 2)
    sched = M.schedule(cosmo, NP)
    a_tab = onp.geomspace(M.A_INI, M.A_END, 4000)
    D_tab = onp.asarray([float(cosmo.Dplus(a)) for a in a_tab])
    src = []
    for n in range(NP):
        Ds = float(sched["all_D"][n] + sched["ddrift1"][n])
        src.append((Ds, float(M.forcesplit.growth_E(cosmo, float(onp.interp(Ds, D_tab, a_tab))))))
    return dict(shape=shape, sched=sched, src=src, K=K, kvb=(KX, KY, KZ), ics=None)


def window_idx(lo, n, shape):
    return [(lo[a] + onp.arange(n)) % shape[a] for a in range(3)]


def plan_mem(LC, C, B, chunks_per_dev):
    """-> (lean, why): whether this device needs the lean memory layout (parked cache + 3-call backward) at LC's force mesh."""
    dev_gib = device_usable_gib()
    if C <= 256 and dev_gib >= 70.0:
        return False, f"C = {C} on a {dev_gib:.0f} GiB device (resident measured to fit: 23 GiB at the 2x mesh)"
    bfc = ENV.get("XLA_PYTHON_CLIENT_ALLOCATOR") == "default"
    margin = float(ENV.get("LH_MEM_MARGIN_GB", 2.0))
    # BFC fragmentation allowance, measured on the LEAN layout (C = 512 at 2x: plan 71.6 GiB, BFC limit 75.2, OOM placing a 49.8 GiB block; the
    # platform allocator peaks at 70.6) and since 2026-11-09 applied to the RESIDENT layout too: C = 512 at 1x with the in-loop PGD (fused or not)
    # planned 69.4 / 72.9 GiB resident and OOMed on BFC placing a 45 / 49 GiB block, while the PGD-off plan 61.7 ran (with the allowance: 69.7
    # resident, kept; 77.4 / 80.9, now lean).
    frag = float(ENV.get("LH_MEM_BFC_FRAG_GB", 8.0)) if bfc else 0.0
    resid = float(ENV.get("LH_MEM_RESID_B", 30)) * (C + 2 * B) ** 3 / 2 ** 30
    p = LC["plan_gib"](fused=True)
    others = max(int(onp.ceil(chunks_per_dev)) - 1, 0) * p["cache"]
    need_res = max(p["fwd"], p["bwd"]) + resid + others + margin + frag
    need_lean = max(p["fwd"], p["bwd_paint"], p["bwd_nbody"], p["bwd_end"]) + resid + margin + frag
    why = (f"plans (GiB) fwd {p['fwd']:.1f}, bwd {p['bwd']:.1f} | split {p['bwd_paint']:.1f} / {p['bwd_nbody']:.1f} / {p['bwd_end']:.1f}; "
           f"resident layout needs {need_res:.1f}, lean {need_lean:.1f} (incl. inputs {resid:.1f}, other caches {others:.1f}, margin "
           f"{margin:.1f}{', + BFC allowance %.1f on both' % frag if frag else ''}) vs device {dev_gib:.1f}")
    # BFC CONTIGUITY (2026-11-13): the resident layout's fused backward needs ONE contiguous temporary of ~p["bwd"]; on the BFC pool, with the
    # resident caches already placed, that block failed at C = 512 without the in-loop PGD (B = 16: 47.0 GiB, fatal; B = 24: 39.8 GiB, a slow
    # recovery) although the flat allowance passed. Measured fractions p["bwd"] / (device - inputs - margin): B = 8 0.68 (ran), 16 0.76, 24 0.82.
    # Above LH_MEM_BFC_BWD_FRAC on BFC the lean layout is taken (its three backward calls are ~1/3 smaller each). 0.755 since 2026-11-28 (was
    # 0.72): the C = 512, B = 16, 1x tile at fraction 0.75 ran the resident layout cleanly in 4 configurations (distance classes centre / at the
    # observer / 1 Gpc/h below, with and without the IC stage + adjoint; peak 60.2-61.4 GiB of 75.3) and is 0.65 s faster per forward + gradient
    # than lean (DIFFPM_DESIGN.md 21.2); 0.76 is the recorded fatal case above, so the cap stays below it.
    bwd_frac = p["bwd"] / max(dev_gib - resid - margin, 1e-9)
    bfc_cap = float(ENV.get("LH_MEM_BFC_BWD_FRAC", 0.755))
    if bfc and bwd_frac > bfc_cap:
        return True, why + f" -- BFC: the fused backward's temporary is {bwd_frac:.2f} of the free pool (> {bfc_cap}), lean layout"
    if need_res <= dev_gib:
        return False, why
    if need_lean > dev_gib:
        why += (" -- WARNING: even the lean layout is over the estimate (conservative by ~3 GiB at C = 512); running lean"
                + ("; the platform allocator (LH_ALLOC=platform) removes the BFC allowance" if bfc else "")
                + "; a smaller C or LH_MF=1 would fit")
    return True, why


def build(C, B, seed=0, frame=None):
    """NCH x NCH x 1 ACTIVE chunks (dynamics, lightcone, galaxies). PAD = 0: the periodic plane (the
    prior domain is the active region itself). PAD > 0: a periodic SUPER-BOX of (NCH + 2 PAD) C x
    (NCH + 2 PAD) C x (1 + 2 PADZ) C cells around them (PHASE_RESULTS sec 32's geometry): the prior
    and the long-range 2LPT source cover the whole super-box, the dynamics only the active chunks,
    whose buffers take real (non-periodic) neighbours -- periodic images sit >= PAD chunks away."""
    pk = M.gf.load_pk()
    cosmo = M.hc.build_cosmo()
    NXC, NZC = NCH + 2 * PAD, NZA + 2 * PADZ
    if ENV.get("LH_IC", "fftfree") == "fftfree":
        G = light_global(C, cosmo, NXC, NZC)
    else:
        G = M.make_global(C, pk, cosmo, nz_chunks=NZC, nxy_chunks=NXC)
    T = LM.tables(cosmo, M)
    LC = make_lc_chunk(C, B, cosmo, G["sched"], G["src"], T)
    global LP_ORDER
    if LC["convf"] and "LH_LP_ORDER" not in ENV:
        LP_ORDER = 2
    if DI.RANK == 0:
        print(f"[build] chunk force {('pyr (2x mesh)' if LC['CH']['MF'] == 2 else 'convf') if LC['convf'] else 'split'}; long-range source deposits order {LP_ORDER}; "
              f"PGD {('on, kind %s (k_l %g, k_s %g, amplitude default %s, free%s)' % (PGD_KIND, PGD_KL, PGD_KS, onp.round(PGD_ALPHA0, 4), ', steps > %d' % PGD_K if PGD_KIND in ('loop', 'bank') else '')) + ('; FUSED into the convf field' if LC.get('pgd_fused') else '') if LC['pgd'] else 'off'}"
              + (f"; HEFT FoG = POTENTIAL width (alpha {HEFT_FOG[1]:g}, D0 {FOG_D0:g}, w {FOG_W:g}; band k_l {PGD_KL:g} k_s {PGD_KS:g})" if HEFT and FOG_POT else ""), flush=True)
    CH = LC["CH"]
    shape = G["shape"]
    L = LC["L"]
    chunks = [(PAD + i, PAD + j, PADZ + kz) for i in range(NCH) for j in range(NCH) for kz in range(NZA)]
    # the fine-grid frame: the whole box (single process; LH_DIST round-robin), or this rank's x-slab of whole
    # chunk columns plus a halo (LH_SHARD): then only the chunks whose cores lie in the slab are evolved here
    SHARD = frame is not None and frame.sharded
    if frame is None:
        frame = SH.GlobalFrame(shape)
    if SHARD:
        assert PAD == 0 and PADZ == 0 and ENV.get("LH_IC", "fftfree") == "fftfree", "sharded: FFT-free plane only"
        chunks = [c for c in chunks if frame.owns(c, C)]       # slab: x-columns; pencil (2026-11-14): (x, y) block
    mine = (lambda v: list(v)) if SHARD else DI.mine
    assert len(chunks) % NDEV == 0 and jax.local_device_count() >= NDEV
    groups = mine([chunks[i:i + NDEV] for i in range(0, len(chunks), NDEV)])     # THIS rank's groups
    # LH_ZOOM_RING=k (2026-11-22, with LH_ZOOM; DIFFPM_DESIGN.md sec 19): only the tiles within k tiles (periodic) of the zoom get IC windows
    # and 2LPT long-range deposits -- an active tile's local long-range solve reads the source only within its own window (asserted
    # below); the source's box mean, the one global number, is exactly 1 (mass-conserving deposits of a density) and taken as that.
    ZRING, ZLP = None, None
    if ENV.get("LH_ZOOM", "") and ENV.get("LH_ZOOM_RING", "") != "":
        _zr0 = [tuple(int(v) for v in a.split(":")) for a in ENV["LH_ZOOM"].split(",")]
        _zr0 = _zr0 * 3 if len(_zr0) == 1 else _zr0
        ZRING = int(ENV["LH_ZOOM_RING"])
        _nch = [shape[a] // C for a in range(3)]

        def _near(c):
            for a in range(3):
                lo_, hi_ = _zr0[a]
                d_ = min(min((lo_ - c[a]) % _nch[a], (c[a] - hi_ + 1) % _nch[a]) if not (lo_ <= c[a] < hi_) else 0, _nch[a])
                if d_ > ZRING:
                    return False
            return True
        ZLP = [all(_near(c) for c in g) for g in groups]   # the groups whose 2LPT long-range deposits are made (their ICs always are:
        assert not SHARD, "LH_ZOOM_RING: single-process frames only (so far)"      # the IC's global coarse stages sum EVERY tile's passes)
        # LH_ZOOM_ICEXT=1 (2026-11-23, DIFFPM_DESIGN.md 19.2): the IC runs on the zoom + ring tiles ONLY; the outside tiles' coarse
        # contributions (pass-1 noise restriction, pass-2 coarse 2LPT source, box sums) come from the caller through
        # fftfree_ic_chunked.ZEXT (a parent tier, or a reference), and their cotangents go back through it
        if ENV.get("LH_ZOOM_ICEXT", "0") == "1":
            groups = [g for g, k_ in zip(groups, ZLP) if k_]
            ZLP = [True] * len(groups)
    chunks = [c for g in groups for c in g]
    lshape = frame.lshape                                  # the fine arrays this rank holds
    cshape = tuple(n_ // FC for n_ in shape)
    # window index sets are PER-AXIS (3, n) int32: a window is a periodic box, so 3 n ints replace the n^3 flat indices
    # (GRAVITY_SPLIT_RESULTS, "Memory changes applied")
    ravel = lambda idx, shp=shape: jnp.asarray(onp.stack(idx).astype(onp.int32))
    flat = {c: frame.axes((c[0] * C - B, c[1] * C - B, c[2] * C - B), L) for c in chunks}
    obs_g = onp.array([0.5 * shape[0] * DX, 0.5 * shape[1] * DX, (PADZ + OBSZ * NZA) * C * DX])
    obs_loc = {c: jnp.asarray(obs_g - onp.array([(c[0] * C - B) * DX, (c[1] * C - B) * DX, (c[2] * C - B) * DX]), DT)
               for c in chunks}
    QO = ((jnp.zeros((1, 3), DT), jnp.zeros((1,), DT)) if QGRAPH else
          (jnp.asarray(CH["q_host"]), jnp.asarray(CH["own_host"])))
    key = jax.random.PRNGKey(777)                      # the FoG draws: fixed, part of the model
    N = int(onp.prod(shape))
    fl_grp = [onp.stack([flat[c] for c in grp]) for grp in groups]                 # (4, 3, L) each, host

    # the long-range source windows: the active chunks themselves on the periodic plane, 4 cubic tiles of
    # NZ cells on a super-box (one pmap group). Each gives its smoothed, restricted coarse deposit on a
    # coarse window starting at (fine origin - PADLR) / FC.
    if PAD == 0 and PADZ == 0:
        LP = make_lpt_coarse(C, B, G["src"])
        LP["q"], LP["own"] = QO                      # the same lattice and core ownership as the chunks: one copy on GPU 0
        lp_orig = [[(c[0] * C - B, c[1] * C - B, c[2] * C - B) for c in grp] for grp in groups]
    else:
        Tt = shape[2]
        assert shape[0] % Tt == 0 and shape[1] % Tt == 0, (shape, Tt)
        tiles = [(tx, ty) for tx in range(shape[0] // Tt) for ty in range(shape[1] // Tt)]
        assert len(tiles) % NDEV == 0, (shape, Tt, len(tiles))
        LP = make_lpt_coarse(Tt, B, G["src"])
        lp_orig = [[(t[0] * Tt - B, t[1] * Tt - B, -B) for t in tiles[i:i + NDEV]] for i in range(0, len(tiles), NDEV)]
    lp_grp = fl_grp if (PAD == 0 and PADZ == 0) else [onp.stack([frame.axes(o, LP["L"]) for o in grp]) for grp in lp_orig]
    for grp in lp_orig:
        for o in grp:
            assert all((v - PADLR) % FC == 0 for v in o), o
    lpc_grp = [jnp.stack([ravel(window_idx(tuple((v - PADLR) // FC for v in o), LP["Lc"], cshape), cshape)
                          for o in grp]).astype(jnp.int32) for grp in lp_orig]
    # each active chunk's coarse potential window (halo HCW coarse cells)
    for c in chunks:
        assert all((v * C - B) % FC == 0 for v in c)
    pw_grp = [jnp.stack([ravel(window_idx(tuple((v * C - B - LC["G"]) // FC - HCW for v in c), LC["nwin"], cshape), cshape)
                         for c in grp]).astype(jnp.int32) for grp in groups]
    print(f"[build] prior domain {shape} cells = {onp.asarray(shape) * DX} Mpc/h; active {NCH}x{NCH}x1 chunks of "
          f"{C} (+{B}) at chunk offset ({PAD},{PAD},{PADZ}); long-range source on {len(lp_grp) * NDEV} "
          f"windows of {LP['L']}^3" + (f"; OPEN tile: {LC['G']}-cell 2LPT ghost layer, mesh {LC['Lp']}^3" if LC["G"] else
                                        "; periodic local box"), flush=True)

    def make_io(Lw, gshape=lshape):
        # fl: (4, 3, Lw) per-axis window indices; a window is f[..., ix[:, None, None], iy[None, :, None], iz[None, None, :]]
        box = lambda a: (a[0][:, None, None], a[1][None, :, None], a[2][None, None, :])

        @jax.jit
        def ext(f, fl):
            """global (..., NX, NY, NZ) -> (4, ..., Lw, Lw, Lw) windows of one group (one gather each)."""
            return jnp.stack([f[(Ellipsis,) + box(fl[d])] for d in range(NDEV)])

        @partial(jax.jit, donate_argnums=0)
        def plc(out, loc, fl):
            """overlap-ADD one group's windows into the global (..., NX, NY, NZ) (ext's adjoint; repeated indices of a
            window that wraps add up). The accumulator is DONATED: updated in place, no second global copy."""
            for d in range(NDEV):
                out = out.at[(Ellipsis,) + box(fl[d])].add(jnp.asarray(loc[d], out.dtype))
            return out
        parts = lambda p, fl: jnp.moveaxis(ext(p, fl), 1, -1).reshape(NDEV, Lw ** 3, 3)
        unparts = lambda gp: jnp.moveaxis(jnp.asarray(gp).reshape(NDEV, Lw, Lw, Lw, 3), -1, 1)
        return ext, plc, parts, unparts
    ext, plc, parts, unparts = make_io(L)

    # the OUTPUT overlap-add as contiguous slab adds (2026-10-15, profile: the scatter-add plc of the galaxy channels +
    # matter was 33% of a C = 512 forward). A window is a periodic box: along each axis its indices are a few contiguous
    # runs (one inside the box, up to three when it wraps / exceeds the period), so the window adds as a product of slabs
    # (dynamic_slice + add + dynamic_update_slice). Run LENGTHS are static (chunks with the same wrap pattern share one
    # compile), run starts are data; the accumulator is donated. Same sums as plc (order differs only where a wrapping
    # window repeats a cell): roundoff.
    def _runs(idx):
        out, s0 = [], 0
        for i in range(1, len(idx) + 1):
            if i == len(idx) or idx[i] != idx[i - 1] + 1:
                out.append((int(idx[s0]), s0, i - s0))
                s0 = i
        return out

    @partial(jax.jit, static_argnums=(3,), donate_argnums=0)
    def _plc_slabs(out, loc, starts, lens):
        lead = out.ndim - 3
        for d in range(NDEV):
            for i, lx in enumerate(lens[d][0]):
                for j, ly in enumerate(lens[d][1]):
                    for k, lz in enumerate(lens[d][2]):
                        z0 = (jnp.zeros((), jnp.int32),) * lead           # one index dtype throughout (x64 makes 0 int64)
                        so = z0 + (starts[d, 0, i, 0], starts[d, 1, j, 0], starts[d, 2, k, 0])
                        si = z0 + (starts[d, 0, i, 1], starts[d, 1, j, 1], starts[d, 2, k, 1])
                        shp = out.shape[:lead] + (lx, ly, lz)
                        blk = jax.lax.dynamic_slice(jnp.asarray(loc[d], out.dtype), si, shp)
                        out = jax.lax.dynamic_update_slice(out, jax.lax.dynamic_slice(out, so, shp) + blk, so)
        return out

    def make_slab_plan(fl_host):
        runs = [[_runs(onp.asarray(fl_host[d][a])) for a in range(3)] for d in range(NDEV)]
        lens = tuple(tuple(tuple(r[2] for r in runs[d][a]) for a in range(3)) for d in range(NDEV))
        nr = max(len(runs[d][a]) for d in range(NDEV) for a in range(3))
        st = onp.zeros((NDEV, 3, nr, 2), onp.int32)
        for d in range(NDEV):
            for a in range(3):
                for i, (o, s_, _) in enumerate(runs[d][a]):
                    st[d, a, i] = (o, s_)
        return st, lens
    SLAB = ENV.get("LH_PLC_SLABS", "1") == "1"
    slab_plans = [make_slab_plan(f) for f in fl_grp] if SLAB else None
    # LH_PAINT_EXT: the tracer field's windows are the ghost-extended ones (Lg = L + 2 EXTm, origin EXTm cells further out); the
    # frame's halo must hold them (frame.axes asserts it)
    Lg = LC["Lg"]
    EXTm = (Lg - L) // 2
    if EXTm:
        flg_grp = [onp.stack([frame.axes((c[0] * C - B - EXTm, c[1] * C - B - EXTm, c[2] * C - B - EXTm), Lg) for c in grp]) for grp in groups]
        slab_plans_g = [make_slab_plan(f) for f in flg_grp] if SLAB else None
        ext_g, plc_g, _, _ = make_io(Lg)
        print(f"[build] tracer deposit on the ghost-extended window {Lg}^3 (LH_PAINT_EXT: {B + EXTm} cells past the core)", flush=True)
    else:
        flg_grp, slab_plans_g, ext_g, plc_g = fl_grp, slab_plans, ext, plc

    def plc_out(out, loc, i, gal=False):
        """overlap-add group i's output windows (galaxy channels / matter) into the global host field. gal: the TRACER field's windows."""
        if not SLAB:
            return (plc_g(out, loc, flg_L[i]) if gal else plc(out, loc, fl_L[i]))
        st, lens = (slab_plans_g if gal else slab_plans)[i]
        # the slab starts on the ACCUMULATOR's device: under the GPU driver the default device is GPU 0, and a GPU-resident
        # index array dragged the host overlap-add 4x slower (2026-10-27)
        return _plc_slabs(out, loc, jax.device_put(st, next(iter(out.devices()))), lens)
    ext_t, plc_t, parts_t, unparts_t = make_io(LP["L"])
    ext_lc, plc_lc, _, _ = make_io(LP["Lc"], cshape)            # coarse source windows
    ext_pw, plc_pw, _, _ = make_io(LC["nwin"], cshape)          # coarse potential windows
    LPTBC = LR_MODE == "lptbc"
    if LPTBC:
        from hyppm.gravity.split import lpt_bc as LBC
        assert ENV.get("LH_IC", "fftfree") == "fftfree", "LH_LR=lptbc takes its boundary potential from the FFT-free IC"
        assert PAD == 0 and PADZ == 0, "LH_LR=lptbc: periodic plane only (so far)"
        nwin_ = LC["nwin"]
        n_s = LBC.window_size(nwin_ + 2 * LR_MARGIN - 2 * LBC.J)
        WT = n_s + 2 * LBC.J
        off_s = (WT - nwin_) // 2
        pt_taps, g_taps = LBC.coef_to_point_taps(FC), LBC.gauss_taps(1.8)
        HB = LBC.halo(pt_taps, g_taps)
        o_pw = lambda c: tuple((v * C - B - LC["G"]) // FC - HCW for v in c)
        sw_grp = [jnp.stack([ravel(window_idx(tuple(o - off_s + LBC.J for o in o_pw(c)), n_s, cshape), cshape)
                             for c in grp]).astype(jnp.int32) for grp in groups]
        cb_grp = [jnp.stack([ravel(window_idx(tuple(o - off_s - HB for o in o_pw(c)), WT + 2 * HB, cshape), cshape)
                             for c in grp]).astype(jnp.int32) for grp in groups]
        ext_sw, plc_sw, _, _ = make_io(n_s, cshape)                    # interior source windows
        if ZRING is not None:                                # every ZOOM tile's source window inside the deposited tiles' cores (- B)
            _cov = [((_zr0[a][0] - ZRING) * C + B, (_zr0[a][1] + ZRING) * C - B) for a in range(3)]
            for grp in groups:
                for c in grp:
                    if all(_zr0[a][0] <= c[a] < _zr0[a][1] for a in range(3)):
                        o_ = o_pw(c)
                        for a in range(3):
                            w0 = FC * (o_[a] - off_s + LBC.J); w1 = w0 + FC * n_s
                            assert _cov[a][0] <= w0 and w1 <= _cov[a][1], ("LH_ZOOM_RING too small: a zoom tile's long-range source window "
                                                                          "reaches tiles without deposits", c, a, (w0, w1), _cov[a])
            if DI.RANK == 0:
                print(f"[build] LH_ZOOM_RING={ZRING}: {sum(ZLP)} of {len(groups)} tile groups make 2LPT long-range deposits (all make ICs); zoom source windows reach "
                      f"{(FC * n_s - C) // 2} cells beyond a tile core (covered: ring {ZRING * C} - B {B})", flush=True)
        # LH_LR_FRAME=1 (OPT-IN, 2026-11-21; DIFFPM_DESIGN.md 14.1 "long-range source on a coarse frame"): the 2LPT long-range source is
        # assembled on THIS RANK's block of the coarse grid extended by a halo (the fine frame's class on the coarse lattice) and completed
        # by a NEIGHBOUR exchange (fold the halo onto its owners, refill it), instead of a (N_P, whole coarse grid) array per rank and a
        # global allreduce (1.7 GiB through the collective at the 5 x 5 x 1 Gpc/h layer: the profile's f.solve 4.5 s / b.solve 5.2 s).
        # The same sum, so the same values up to summation order. The source's box mean stays one scalar per epoch (a reduction).
        LRF = None
        if ENV.get("LH_LR_FRAME", "0") == "1":
            assert SHARD and PAD == 0 and PADZ == 0, "LH_LR_FRAME needs a sharded frame on the periodic plane"
            from hyppm.lightcone import shard as _SH
            _blk = isinstance(frame, _SH.BlockFrame)
            _oc = tuple(v // FC for v in ((frame.x0, frame.y0, frame.z0) if _blk else (frame.x0, 0, 0)))
            _nc = tuple(v // FC for v in (frame.n if _blk else (frame.nx,) + tuple(shape[1:])))
            _extc = frame.ext if _blk else (True, False, False)
            _wins = [(tuple((v - PADLR) // FC for v in o), LP["Lc"]) for grp in lp_orig for o in grp] + \
                    [(tuple(o - off_s + LBC.J for o in o_pw(c)), n_s) for grp in groups for c in grp]
            _Hc = max([max(_oc[a_] - lo[a_], lo[a_] + n_ - (_oc[a_] + _nc[a_])) for lo, n_ in _wins for a_ in range(3) if _extc[a_]] + [1])
            cfr = (_SH.BlockFrame(cshape, frame.grid, frame.coord, _Hc) if _blk else _SH.SlabFrame(cshape, _oc[0], _nc[0], _Hc))
            _cax = lambda lo, n_: jnp.asarray(onp.asarray(cfr.axes(tuple(int(v) for v in lo), n_)).astype(onp.int32))
            LRF = dict(frame=cfr, H=_Hc,
                       lpc=[jnp.stack([_cax(tuple((v - PADLR) // FC for v in o), LP["Lc"]) for o in grp]) for grp in lp_orig],
                       sw=[jnp.stack([_cax(tuple(o - off_s + LBC.J for o in o_pw(c)), n_s) for c in grp]) for grp in groups])
            _ncell = float(onp.prod(cshape))

            def lr_sync(a_ext):
                """extended raw sums -> the complete source on the extended block, box mean removed: fold onto the owners, subtract the
                global mean (one scalar per epoch), refill the halo. Symmetric (pre o post), so it is its own adjoint."""
                own_ = cfr.post_dev(a_ext)
                sm = DI.allreduce(onp.asarray(jnp.sum(own_, axis=(1, 2, 3), dtype=jnp.float64 if jax.config.jax_enable_x64 else jnp.float32),
                                              onp.float64))
                own_ = own_ - jnp.asarray(sm / _ncell, DT)[:, None, None, None]
                return cfr.pre_dev(own_)
            LRF["sync"] = lr_sync
            print(f"[build] long-range source on a coarse frame: block {_nc} + halo {_Hc} of the {cshape} coarse grid, neighbour exchange "
                  f"(LH_LR_FRAME=1)", flush=True)
        ext_cb, plc_cb, _, _ = make_io(WT + 2 * HB, cshape)            # IC coarse coefficient windows (+ halo)
        DE_ = jnp.asarray(onp.asarray(G["src"], onp.float64), DT)
        # LH_LR_NV / LH_LR_NDC: the local Dirichlet solve's V-cycles / defect corrections (default lpt_bc.NV, NDC = 2, 2 since 2026-10-22)
        loc_fn = LBC.make_local(FC * DX, n_s, nwin_, off_s, pt_taps, g_taps,
                                n_v=int(ENV.get("LH_LR_NV", LBC.NV)), n_dc=int(ENV.get("LH_LR_NDC", LBC.NDC)))
        LOC = jax.pmap(lambda r_, a_, b_: loc_fn(r_, a_, b_, DE_), devices=DI.local_devices(NDEV), axis_name="gpu")
        LOC_B = jax.pmap(lambda r_, a_, b_, g_: jax.vjp(lambda u, v, w: loc_fn(u, v, w, DE_), r_, a_, b_)[1](g_),
                         devices=DI.local_devices(NDEV), axis_name="gpu")
        wraps = [WT + 2 * HB > m_ for m_ in cshape]
        print(f"[build] long range: chunk-LOCAL Dirichlet solves with LPT BCs on {WT}^3 coarse windows ({n_s}^3 interior; "
              f"{off_s} cells = {off_s * FC * DX:.0f} Mpc/h beyond the {nwin_}^3 potential window), no global solve"
              + (f"; WARNING: windows exceed the periodic box along {[a for a, w_ in enumerate(wraps) if w_]} (they wrap)"
                 if any(wraps) else ""), flush=True)
    OBS = [jnp.stack([obs_loc[c] for c in grp]) for grp in groups]
    ics_j = jax.jit(G["ics"]) if G["ics"] is not None else None
    # one periodic L0 solve per step; the fixed-count map is symmetric, so its VJP is the same solve
    solve_all = jax.jit(lambda acc: jax.lax.map(lambda r: M.lr.solve_periodic(r, FC * DX, 2, 2), acc))
    ics_vjp = jax.jit(lambda e, a, b, c: jax.vjp(G["ics"], e)[1]((a, b, c))[0]) if G["ics"] is not None else None
    dev0 = jax.local_devices()[0]
    devs = jax.local_devices()[:NDEV]
    if DI.NPROC > 1:
        # multi-process: a device_put into a PmapSharding is treated as a possible cross-host transfer and
        # rejected ("pmap doesn't use OpSharding"); per-shard placement onto the LOCAL GPUs is purely local
        sh = lambda a: jax.device_put_sharded([a[i] for i in range(NDEV)], devs)
    else:
        sh = lambda a: jax.device_put(a, jax.sharding.PmapSharding.default(a.shape, 0, devs))   # (4, ...) -> one per GPU
    # XFER_FAST (LH_XFER_FAST=1, default; 2026-10-20, results/bench-xfer-*.out on one 4-GPU node, bit-equal): a pmap-sharded
    # (4, 576^3) stack reaches GPU 0 in 17.5 ms as four per-shard copies (device_put of the whole array: 145 ms, staged
    # through the host), and a 2 GiB field reaches the host in 82 ms through pinned host memory (833 ms pageable)
    XFER_FAST = ENV.get("LH_XFER_FAST", "1") == "1"

    def to0(a):
        if XFER_FAST and isinstance(a, jax.Array) and len(a.sharding.device_set) > 1:
            sh_ = sorted(a.addressable_shards, key=lambda s_: s_.index[0] if isinstance(s_.index[0], int) else (s_.index[0].start or 0))
            return jnp.concatenate([jax.device_put(s_.data, dev0).reshape((-1,) + a.shape[1:]) for s_ in sh_])
        return jax.device_put(a, dev0)

    # observed-region geometry on the global grid: distance from the observer (true offsets inside the
    # active slab), and the active z slab itself (the whole z range on the periodic plane)
    r_glob = slab = active = None
    # LH_FWD_LEAN=1 (opt-in, 2026-11-23; DIFFPM_DESIGN.md sec 20: forward-only runs of very large boxes in one process): no whole-box
    # host arrays beyond the noise and ONE output field -- the global radius / active masks are not built, the delta_L cores are not
    # collected, with LH_TRACER=none the tracer output IS the matter array (one accumulator), and the outputs stay on the host.
    FWD_LEAN = ENV.get("LH_FWD_LEAN", "0") == "1"
    if not SHARD and not FWD_LEAN:                         # the sharded driver builds its own (owned slab) geometry
        X = [(onp.arange(n_) + 0.5) * DX - o for n_, o in zip(shape, obs_g)]
        X = [x_.astype(onp.float32) for x_ in X]
        r_glob = onp.sqrt(X[0][:, None, None] ** 2 + X[1][None, :, None] ** 2 + X[2][None, None, :] ** 2)   # float32
        zc = onp.arange(shape[2])
        slab = onp.broadcast_to(((zc >= PADZ * C) & (zc < (PADZ + NZA) * C))[None, None, :], shape)
        active = onp.zeros(shape, bool)
        active[PAD * C:(PAD + NCH) * C, PAD * C:(PAD + NCH) * C, PADZ * C:(PADZ + NZA) * C] = True

    # GPU memory: a chunk's backward wants one ~20 GiB temporary (L = 320), so the global fine fields
    # (ICs, galaxy/matter fields, IC cotangents) and the per-group lightcone caches live in HOST memory; the
    # fine-window gathers and overlap-adds run on the CPU backend (the same jitted ext/plc, placed by
    # their inputs). Only the coarse L0 grids stay on GPU 0. LH_HOST=0 keeps everything on GPU 0 (small C).
    host_mode = ENV.get("LH_HOST", "1") == "1"
    cpu = jax.local_devices(backend="cpu")[0]
    def _toH(a):
        if XFER_FAST and isinstance(a, jax.Array) and len(a.sharding.device_set) == 1:
            d_ = next(iter(a.devices()))
            if d_.platform != "cpu":                        # pinned D2H, then a zero-copy numpy view onto the CPU device (a
                # pinned_host array is still a GPU-device array in host memory space: CPU-backend gathers reject it)
                a = onp.asarray(jax.device_put(a, jax.sharding.SingleDeviceSharding(d_, memory_kind="pinned_host")))
        elif XFER_FAST and isinstance(a, jax.Array) and len(a.sharding.device_set) > 1 and \
                all(d_.platform != "cpu" for d_ in a.sharding.device_set):
            # 2026-10-27: a pmap-sharded group output (4, ...) -- per shard, pinned D2H into ONE preallocated host array (the
            # pageable whole-array path was the production HMC's f.plc_xfer: 14.5 s per gradient at 4 x 4 x 2 of C = 256)
            sh_ = sorted(a.addressable_shards, key=lambda s_: s_.index[0] if isinstance(s_.index[0], int) else (s_.index[0].start or 0))
            hs = [jax.device_put(s_.data, jax.sharding.SingleDeviceSharding(s_.device, memory_kind="pinned_host")) for s_ in sh_]
            out = onp.empty(a.shape, a.dtype)
            r0 = 0
            for h_ in hs:
                v = onp.asarray(h_).reshape((-1,) + a.shape[1:])
                out[r0:r0 + v.shape[0]] = v
                r0 += v.shape[0]
            a = out
        return jax.device_put(a, cpu)
    toH = _toH if host_mode else to0
    fl_H = [toH(f) for f in fl_grp]
    flg_L = [toH(f) for f in flg_grp] if EXTm else fl_H     # the painted (tracer) field's windows, this rank's
    _fl_dev = {}

    def fl_dev(i, fl):
        """group i's window indices on GPU 0 (cached): the window cut of a GPU-resident cotangent (LH_OUT_GPU)."""
        if i not in _fl_dev:
            _fl_dev[i] = to0(jnp.asarray(onp.asarray(fl)))
        return _fl_dev[i]
    _gal_out = EXTm > 0 and not NOTRACER
    lp_H = [toH(f) for f in lp_grp]
    park = (lambda t: tuple(onp.asarray(v) for v in t)) if host_mode else (lambda t: t)

    # ---- the initial conditions, as per-group windows (LH_IC default fftfree since 2026-10-19, user; was fft -- the
    # production driver always forced fftfree). LH_IC=fft: one global FFT synthesis (GPU 0), windows
    # cut from it. LH_IC=fftfree: the chunked FFT-free two-level synthesis (fftfree_ic_chunked.py) -- no
    # global fine field, no FFT; its adjoint takes the per-window cotangents directly.
    IC_MODE = ENV.get("LH_IC", "fftfree")
    plane = PAD == 0 and PADZ == 0
    icf = {}
    Lp, GH = LC["Lp"], LC["G"]                         # the open tile's psi window / ghost layer (G is the global pieces)
    if GH:
        assert IC_MODE == "fftfree" and plane, "the open tile (CH_GHOST > 0) is wired for the FFT-free periodic plane only"
    tp = lambda p: jnp.moveaxis(jnp.asarray(p), 1, -1).reshape(NDEV, Lp ** 3, 3)

    # DEVICE-RESIDENT mode (LH_DEVCACHE, auto on >= 70 GiB GPUs, FFT-free plane): the IC windows, the
    # lightcone caches and the window cotangents stay on the group's GPUs between the forward and the
    # adjoint (no host round trips, no regeneration, no lightcone re-run); host mode is the 40 GB fallback
    def _dev_mem():
        try:
            v = min(int((d.memory_stats() or {}).get("bytes_limit", 0)) for d in devs)
            if v > 0:
                return v
            import subprocess
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True).stdout.split()
            return min(int(v) for v in out) * 2 ** 20
        except Exception:
            return 0
    DEVC = DEVMODE != "off" and IC_MODE == "fftfree" and plane
    DEVFULL = DEVC and DEVMODE == "full"
    # auto: full mode keeps ~7 window fields (delta, psi_1, psi_2) PER CHUNK on the group's GPUs, so it scales with the
    # chunk count: 8 x 304^3 is 6 GB, 32 x 304^3 is 25 GB and ran out of an 80 GB A100 (2026-10-15, 4x4x2 C = 256 on
    # one GPU). Above LH_DEVFULL_GB (default 16) of resident windows per GPU auto falls back to lite (regenerate).
    _win_gb = len(chunks) / NDEV * 7 * L ** 3 * 4 / 1e9
    if DEVFULL and _DC == "auto" and _win_gb > float(ENV.get("LH_DEVFULL_GB", 16)):
        DEVFULL = False
        if DI.RANK == 0:
            print(f"[build] full device mode would keep {_win_gb:.1f} GB of IC windows per GPU -> lite", flush=True)
    # LH_PLC_DEV: auto (default) = accumulate the forward's output fields on GPU 0 in full device mode when they are small
    # (< 8 GB: the DESI slab's 6 fields are 3.2 GB); 1 / 0 force. Exact (gate: fields 1e-8), -14% forward at C = 512.
    _pd = ENV.get("LH_PLC_DEV", "auto")
    _out_bytes = int(onp.prod(lshape)) * ((NCHAN if NCHAN else 1) + 1) * 4
    PLC_DEV = (_pd == "1") or (_pd == "auto" and DEVFULL and _out_bytes < 8e9)
    # THE MEMORY LAYOUT FITS THE DEVICE (user, 2026-11-04: "The resolution should always be specified ..., let the memory and other
    # flexible aspects then fit to the hardware"). Two layouts at the GIVEN force mesh:
    #   resident : the forward caches stay on the GPU, one fused backward call (fastest: C = 256 at 2x 3.0 / 4.7 s, 23 GiB);
    #   lean     : caches + noise parked in pinned host memory (LH_LCCACHE_PARK), backward in three calls (LH_BWD_SPLIT; C = 256 at 2x
    #              3.16 / 5.32 s, 16.9 GiB; C = 512 at 2x 24.2 / 44.1 s, 70.6 GiB).
    # auto (both switches) = resident if it fits this device and allocator, else lean. "Fits" is from XLA's compiled memory plans (plan_mem,
    # compile only) + resident inputs (LH_MEM_RESID_B bytes per lattice particle, 30) + the other chunks' caches on this GPU + a margin
    # (LH_MEM_MARGIN_GB, 2; + LH_MEM_BFC_FRAG_GB, 8, for the LEAN layout on the BFC pool, which must PLACE the split backward's ~50 GiB block:
    # C = 512 at 2x fails on BFC at a 75.2 GiB limit with a true peak of 70.6; the resident layout on BFC matches its plan). On >= 70 GiB devices C <= 256 skips the planning compile (resident: measured 23 GiB
    # at 2x). LH_LCCACHE_PARK / LH_BWD_SPLIT = 0 | 1 force a layout; the choice is exact either way (gate_bwd_split_inprocess.py).
    _lcp = ENV.get("LH_LCCACHE_PARK", "auto")
    _bsp = ENV.get("LH_BWD_SPLIT", "auto")
    lean = None
    if DEVC and "auto" in (_lcp, _bsp):
        lean, why_mem = plan_mem(LC, C, B, len(chunks) / NDEV)
        if DI.RANK == 0:
            print(f"[build] memory layout at MF {LC['CH']['MF']}: {'lean (cache parked, 3-call backward)' if lean else 'resident (fused backward)'} -- "
                  f"{why_mem}", flush=True)
    LCPARK = DEVC and ((_lcp == "1") or (_lcp == "auto" and bool(lean)))
    SPLITB0 = (_bsp == "1") or (_bsp == "auto" and LCPARK)
    from hyppm.ic import fftfree_ic_chunked as FICP
    PLC_DEV_C = (_pd == "1") or (_pd == "auto" and DEVFULL and int(onp.prod(lshape)) * 2 * 4 < 8e9)   # combined output
    if DI.RANK == 0:
        print(f"[build] device-resident mode: {('full' if DEVFULL else 'lite') if DEVC else 'off'} (GPU {_dev_mem() / 2 ** 30:.0f} GiB); "
              f"serial paint levels {SERIAL}, prefix recompute {PV_CKPRE}; lightcone cache parked on the host {LCPARK}", flush=True)
    unparts_p = jax.pmap(lambda gp: jnp.moveaxis(gp.reshape(Lp, Lp, Lp, 3), -1, 0), devices=devs, axis_name="gpu")
    # the open tile: the long-range SOURCE deposits (lpt_dep, core-owned, on the L^3 lattice) read the psi windows' interior,
    # and their psi cotangents are embedded back into the Lp^3 window layout (zero on the ghost shell)
    pin_p = jax.pmap(lambda p: p.reshape(Lp, Lp, Lp, 3)[GH:GH + L, GH:GH + L, GH:GH + L].reshape(-1, 3), devices=devs, axis_name="gpu") \
        if GH else (lambda p: p)
    emb_p = jax.pmap(lambda g: jnp.zeros((3, Lp, Lp, Lp), DT).at[:, GH:GH + L, GH:GH + L, GH:GH + L].set(
        jnp.moveaxis(g.reshape(L, L, L, 3), -1, 0)), devices=devs, axis_name="gpu") if GH else unparts_p
    if GH:
        assert DEVC, "the open tile needs a device-resident mode (LH_DEVCACHE=full|lite)"
    add_p = jax.pmap(lambda a, b: a + b, devices=devs, axis_name="gpu")
    core_p = jax.pmap(lambda d: d[B:B + C, B:B + C, B:B + C], devices=devs, axis_name="gpu")
    _sh0 = sh

    def sh(a):
        # already one window per GPU (a pmap output). NOT an isinstance(PmapSharding) test: under jax.distributed
        # a pmap output carries another sharding type, and re-sharding it crashed the 4-node smoke (59055796).
        # Compare the DEVICE SET, not its size: with LH_NDEV=1 a host (CPU) array also has one device and was passed
        # through to the GPU pmap unplaced ("incompatible devices", 2026-10-07)
        if isinstance(a, jax.Array) and a.sharding.device_set == set(devs):
            return a
        return _sh0(a)

    # this rank's chunk groups (all of them unless LH_DIST): every loop below runs over these, and the host
    # sums over groups are completed by DI.allreduce
    fl_L, pw_L, OBS_L, lpc_L, lp_L, grp_L = fl_H, pw_grp, OBS, lpc_grp, lp_H, groups    # already this rank's
    # LH_ZOOM=x0:x1,y0:y1,z0:z1 (2026-11-22, the seamless zoom; DIFFPM_DESIGN.md sec 19): only the tiles with x0 <= cx < x1 (etc.) run the
    # N-body, crossing and painting; EVERY tile of the plane still gives its IC windows and its 2LPT long-range deposit (forward and
    # adjoint), so an active tile is computed exactly as in the all-tile mosaic: no apron at the zoom's faces, nothing periodic there.
    _zm = ENV.get("LH_ZOOM", "")
    if _zm:
        _zr = [tuple(int(v) for v in a.split(":")) for a in _zm.split(",")]
        _zr = _zr * 3 if len(_zr) == 1 else _zr
        _in = lambda c: all(_zr[a][0] <= c[a] < _zr[a][1] for a in range(3))
        ZACT = [_in(grp[0]) for grp in grp_L]
        assert all(all(_in(c) == ZACT[i] for c in grp) for i, grp in enumerate(grp_L)), "LH_ZOOM: a device group mixes zoom and outside tiles"
        assert any(ZACT), "LH_ZOOM: no tile of this rank in the zoom"
        if DI.RANK == 0:
            print(f"[build] LH_ZOOM: {sum(ZACT)} of {len(ZACT)} tile groups active (tiles {_zr}); every tile gives its ICs and 2LPT "
                  f"long-range deposit, only the active ones evolve", flush=True)
    else:
        ZACT = [True] * len(grp_L)
    # LH_ACTIVE_R=<Mpc/h> (opt-in, 2026-11-23; sec 20): a full-sky lightcone on the periodic plane -- only the tile groups with a tile
    # whose core comes within R of the observer run the N-body, crossing and painting; every tile still gives its ICs and its 2LPT
    # long-range deposit (as LH_ZOOM). Particles of the far tiles that never cross the light shell are counted, not asserted.
    _ar = float(ENV.get("LH_ACTIVE_R", 0) or 0)
    if _ar > 0:
        def _dmin(c):
            lo = onp.array([c[0] * C, c[1] * C, c[2] * C]) * DX - obs_g
            d = onp.maximum(onp.maximum(lo, -(lo + C * DX)), 0.0)
            return float(onp.sqrt((d ** 2).sum()))
        ZACT = [za and any(_dmin(c) < _ar for c in grp) for za, grp in zip(ZACT, grp_L)]
        if DI.RANK == 0:
            print(f"[build] LH_ACTIVE_R = {_ar:.0f} Mpc/h: {sum(ZACT)} of {len(ZACT)} tile groups active", flush=True)
    ar_dev = lambda a: to0(jnp.asarray(DI.allreduce(onp.asarray(a)))) if DI.NPROC > 1 else a
    # fine outputs: sharded -> fold the halo back onto the owners; round-robin -> sum over ranks
    _fold0 = (lambda a: jax.device_put(frame.post(onp.asarray(a)), cpu)) if SHARD else \
        ((lambda a: toH(jnp.asarray(DI.allreduce(onp.asarray(a))))) if DI.NPROC > 1 else (lambda a: a))

    # LH_FOLD_DEV (2026-11-18, default 1; multi-process sharded frames): fold / unfold on the rank's GPU 0 -- the halo slabs go device to
    # device by ppermute (shard.*.post_dev / pre_dev) and only the OWNED block is moved to the host, channel by channel (the host numpy
    # fold of the halo-extended 5-channel field was 6 s of a 32 s C = 512 forward in the 25-rank layer, 2026-11-14). Same values.
    _FOLD_DEV = SHARD and DI.NPROC > 1 and ENV.get("LH_FOLD_DEV", "1") == "1"

    def _fold_dev(a):
        a = a if _on0(a) else jax.device_put(jnp.asarray(a), dev0)
        if a.ndim == 3:
            return jax.device_put(onp.asarray(frame.post_dev(a)), cpu)
        out = None                                         # channel by channel: one extended channel of device scratch, not all of them
        for i in range(a.shape[0]):
            o = onp.asarray(frame.post_dev(a[i]))
            if out is None:
                out = onp.empty((a.shape[0],) + o.shape, o.dtype)
            out[i] = o
        return jax.device_put(out, cpu)

    # LH_PAINT_LOCAL (2026-11-20): every tile's painted window is zero outside its core and its cotangent is read on the core only, so the
    # halo of the extended frame holds zeros (outputs) / is never read (cotangent): the fold is a CROP of the owned block and the unfold a
    # zero PAD -- no halo exchange, nothing crosses processes. Exactly the values of post / pre on such arrays.
    # ONLY when every core cell maps to its OWNED slot of the extended array: a window cell g sits at (g - o + H) mod N along an extended
    # axis, which is the owned slot g - o + H iff n + H <= N. One process on a whole axis (n = N) fails this -- its extended array aliases
    # onto itself and core cells land in "halo" slots (found by the first run of slurm/gate_tile_local.sbatch: the one-process reference
    # lost them, galaxy std 1.77 instead of 2.16) -- and keeps the regular fold / unfold, which are still exact there.
    _LOCAL_CROP = SHARD and PAINT_LOCAL and all(
        frame.oshape[a_] + frame.H <= shape[a_] for a_ in range(3) if frame.lshape[a_] != frame.oshape[a_])

    def _lsl(a, inner):
        nd = a.ndim
        return tuple(slice(None) if i < nd - 3 or frame.lshape[i - nd + 3] == frame.oshape[i - nd + 3] else
                     (slice(frame.H, frame.H + frame.oshape[i - nd + 3]) if inner else slice(None)) for i in range(nd))

    def _crop_local(a):
        o = a[_lsl(a, True)]
        return o if _gio(a) else jax.device_put(onp.asarray(o), cpu)

    def _pad_local(a):
        nd = a.ndim
        pw = [(0, 0) if i < nd - 3 or frame.lshape[i - nd + 3] == frame.oshape[i - nd + 3] else (frame.H, frame.H) for i in range(nd)]
        if _gio(a):
            return jnp.pad(a, pw)
        return jax.device_put(onp.pad(onp.asarray(a), pw), cpu)

    def fold(a, painted=False):
        # painted=True: a PAINTED output (g, m). Only those are zero outside the owned block under local painting; the noise gradient and
        # the IC-field cotangents carry real halo contributions and always take the true fold (the first version cropped them too: the
        # 8-rank noise gradient was off by 18%, gate job 61722946).
        if painted and _LOCAL_CROP:
            return _crop_local(a)
        if SHARD and _post_d is not None and _gio(a):
            return _post_d(a)
        if _FOLD_DEV and isinstance(a, jax.Array):
            return _fold_dev(a)
        return _fold0(a)
    # device modes: noise the caller already holds on GPU 0 stays there (the IC cuts its windows on GPU 0 anyway,
    # LH_IC_EPSDEV): no host round trip, and no second 2 GiB copy on GPU 0 at 2 x 2 x 1 Gpc/h
    _epsdev = ENV.get("LH_IC_EPSDEV", "auto")
    _eps_gpu = DEVC and (_epsdev == "1" or (_epsdev == "auto" and N * 4 <= 6e9))
    _on0 = lambda a: isinstance(a, jax.Array) and a.devices() == {dev0}
    # LH_OUT_GPU=1 (set by the driver's LA_DRIVER_DEV=gpu, one process): arrays handed over on GPU 0 are framed / folded there
    # (2026-11-18: any number of processes -- several: the frame's device halo exchange, shard.*.pre_dev / post_dev, not jitted as a
    # whole because it calls the exchange's pmap)
    _gio = lambda a: ENV.get("LH_OUT_GPU") == "1" and _on0(a)
    _pre_d = (jax.jit(frame.pre_dev) if DI.NPROC == 1 else frame.pre_dev) if SHARD else None
    _post_d = (jax.jit(frame.post_dev) if DI.NPROC == 1 else frame.post_dev) if SHARD else None

    def unfold(a):
        if hasattr(a, "window") and hasattr(a, "block"):    # block-owned on-demand noise (hyppm/ic/block_noise.py): nothing to move
            if SHARD and not hasattr(a, "make_grad"):       # a sharded rank sees it through its halo-extended frame (sec 21.4)
                from hyppm.ic.block_noise import LocalView
                return LocalView(a, frame)
            return a
        if SHARD:
            if _pre_d is not None and _gio(a):
                return _pre_d(a)
            if _FOLD_DEV:                                  # the halo by device ppermute; the extended array handed back on the host as before
                return jax.device_put(frame.pre_dev(jax.device_put(jnp.asarray(a), dev0)), cpu)
            return jax.device_put(frame.pre(onp.asarray(a)), cpu)   # explicitly the host: never the (GPU) default device
        return a if (_eps_gpu and _on0(a)) else toH(a)
    last = {}

    def last_dL():
        """the last forward's delta_L (own_dL of its chunk cores), assembled on first use."""
        if last.get("dL") is None and last.get("dL_pairs") is not None:
            last["dL"], last["dL_pairs"] = own_dL(last["dL_pairs"]), None
        return last.get("dL")

    def own_dL(pairs):
        """delta_L on the cells this rank owns (sharded: its x-slab; else the global box, summed over ranks),
        assembled from the chunk cores of the IC windows -- the diagnostics' copy, no extra IC synthesis."""
        out = onp.zeros(frame.oshape if SHARD else shape, onp.float32)
        for grp, DLw in pairs:
            if DLw.shape[-1] == C:                          # already the cores (device mode's forward)
                DLc = onp.asarray(DLw)
            else:
                DLc = onp.asarray(core_p(DLw)) if DEVC else onp.asarray(DLw)[:, B:B + C, B:B + C, B:B + C]
            for i, c in enumerate(grp):
                x = c[0] * C - (frame.x0 if SHARD else 0)
                y = c[1] * C - (frame.y0 if SHARD else 0)
                z = c[2] * C - (getattr(frame, "z0", 0) if SHARD else 0)        # BlockFrame may shard z too
                out[x:x + C, y:y + C, z:z + C] = DLc[i]
        return out if SHARD else DI.allreduce(out)

    def _icm():
        """the chunked FFT-free IC model, built on first use (also by an IC-adjoint-only caller: the role split, sec 20.6)"""
        if "m" not in icf:
            from hyppm.ic import fftfree_ic_chunked as FIC
            icf["m"] = FIC.make(C, B, frame, chunks, DX, mk_io=make_io, sh=sh, to0=to0, toH=toH,
                                round_robin=not SHARD, G=LC["G"])
        return icf["m"]

    def ic_groups(eps):
        """(per LOCAL group (P1 (4, L^3, 3), P2, DLw (4, L, L, L)), cache for the adjoint)."""
        if IC_MODE == "fftfree":
            assert plane, "the chunked FFT-free ICs are wired for the periodic plane only (so far)"
            _icm()
            if DEVC:
                return icf["m"]["forward"](eps, keep_windows=DEVFULL, device=True)
            outs, icc = icf["m"]["forward"](eps, keep_windows=not RECOMP)
            return ([(tp(p1), tp(p2), dl) for dl, p1, p2 in outs] if outs is not None else None), icc
        dL, p1, p2 = (toH(v) for v in ics_j(to0(eps)))
        return (None if RECOMP else [(parts(p1, fl), parts(p2, fl), ext(dL, fl)) for fl in fl_L]), (dL, p1, p2)

    def _cp_lr(icc):
        """the displacement potential on the F = 4 coarse grid that the long range reads: with the IC's BAO level one level finer than
        that grid (256 per Gpc/h) it is a separate field (fftfree_ic_chunked: cache["cp_lr"]); otherwise the coarse level's cp."""
        v = icc.get("cp_lr") if isinstance(icc, dict) else None
        return v if v is not None else icc["cp"]

    def ic_window(eps, i, icc):
        """local group i's IC windows, regenerated (LH_RECOMPUTE)."""
        if IC_MODE == "fftfree" and DEVC:
            return icf["m"]["group_windows_dev"](eps, i, icc)
        if IC_MODE == "fftfree":
            dl, p1, p2 = icf["m"]["group_windows"](eps, i, icc)
            return tp(p1), tp(p2), dl
        dL, p1, p2 = icc
        return parts(p1, fl_L[i]), parts(p2, fl_L[i]), ext(dL, fl_L[i])

    # LH_TRACER=heft: the FoG parameters enter the chunk functions as a broadcast ARGUMENT read from the module-level
    # HEFT_FOG at call time -- change LH.HEFT_FOG[:] between calls without a recompile
    fogarg = (lambda: (jnp.asarray(HEFT_FOG, DT),)) if HEFT else (lambda: ())

    def pw_of(PHI, i, pw):
        """chunk group i's coarse potential windows: its own local solves (LH_LR=lptbc) or a cut of the global one."""
        return PHI[1][i] if LPTBC else sh(ext_pw(PHI, pw))

    def forward(eps, keep=False, channels=False, cvec=None, pgd_alpha=None, ic=None):
        """cvec (S3, HELD coefficients): return the COMBINED galaxy field sum_i cvec_i G_i, painted combined in each chunk
        (one output field instead of NCHAN on the GPU and the host; exact by linearity); channels is then ignored.
        pgd_alpha (2026-11-02): the PGD amplitude, a free parameter (default PGD_ALPHA0; ignored when the run has PGD off)."""
        comb = cvec is not None and LC["fwd_c"] is not None
        pga = jnp.asarray(PGD_ALPHA0 if pgd_alpha is None else pgd_alpha, DT)
        PF.reset()
        eps = unfold(eps)                                  # sharded: the halo-extended noise
        PF.mark("f.unfold", eps)
        # ic (2026-11-16, "run with/without ICs"): the result of ic_stage(eps), computed ONCE by the caller -- the IC synthesis is then
        # not part of this call (time / differentiate the N-body + painting on their own; pair with grad_through(ic_adjoint=False))
        Wg, icc = ic_groups(eps) if ic is None else ic
        PF.mark("f.ic_coarse", icc)
        win = (lambda i: Wg[i]) if Wg is not None else (lambda i: ic_window(eps, i, icc))
        _lrf = LRF if LPTBC else None
        acc = to0(jnp.zeros((NP,) + (tuple(_lrf["frame"].lshape) if _lrf else cshape), DT))
        # LH_FWD_ICW_CACHE_GIB=<GiB per GPU> (opt-in, 2026-11-26; forward-only lean runs with regenerated IC windows): the windows made for
        # the 2LPT long-range deposits are KEPT on the GPUs for the tile pass instead of being made a second time (in lean mode every
        # group's windows were generated twice: ~0.38 s of a C = 256 group's ~1.4 s pass). As many groups as fit the budget are kept (the
        # rest regenerate); the same arrays, so the output is unchanged.
        _icwc, _icw_budget = {}, float(ENV.get("LH_FWD_ICW_CACHE_GIB", 0) or 0) * 2 ** 30
        _icw_on = _icw_budget > 0 and FWD_LEAN and not keep and Wg is None and plane
        _icw_used = 0.0
        if plane:                                           # the source windows ARE the chunk windows
            for i, flc in enumerate(_lrf["lpc"] if _lrf else lpc_L):
                if ZLP is not None and not ZLP[i]:
                    continue
                P1, P2, _ = win(i)
                PF.mark("f.icwin", P1, P2)
                acc = plc_lc(acc, to0(LP["fwd"](pin_p(sh(P1)), pin_p(sh(P2)), LP["q"], LP["own"])), flc)
                PF.mark("f.lp", acc)
                if _icw_on and ZACT[i]:
                    _b = sum(float(onp.prod(x.shape)) * onp.dtype(x.dtype).itemsize for x in (P1, P2, _)) / NDEV
                    if _icw_used + _b <= _icw_budget:
                        _icwc[i] = (P1, P2, _)
                        _icw_used += _b
                del P1, P2, _                             # 2026-11-04: not alive while the chunk loop re-uploads the next windows
        else:
            _, p1g, p2g = icc
            for fl, flc in zip(lp_L, lpc_L):
                acc = plc_lc(acc, to0(LP["fwd"](sh(parts_t(p1g, fl)), sh(parts_t(p2g, fl)), LP["q"], LP["own"])), flc)
        if LPTBC:                                            # per chunk, no global solve: (source sum, its potential windows)
            # the deposits are DENSITY (mean ~1); the global solve subtracts the box mean (solve_periodic), so the local
            # source is the contrast: one SCALAR per epoch, a reduction -- not a global solve
            if _lrf:
                acc = _lrf["sync"](acc)
            else:
                acc = ar_dev(acc)
                if ENV.get("LH_ZOOM_MEANDBG", "0") == "1":
                    print(f"[zoom-dbg] 2LPT source box mean per epoch (first / mid / last): "
                          f"{onp.asarray(jnp.mean(acc, axis=(1, 2, 3)))[[0, NP // 2, -1]]}", flush=True)
                acc = acc - (1.0 if ZRING is not None else jnp.mean(acc, axis=(1, 2, 3), keepdims=True))
            if ENV.get("LH_LR_SRCTEST", "") == "":
                PHI = (acc, [LOC(sh(ext_sw(acc, sw)), sh(ext_cb(_cp_lr(icc), cb)), sh(ext_cb(icc["c2"], cb)))
                             for sw, cb in zip(_lrf["sw"] if _lrf else sw_grp, cb_grp)])
            else:
                # EXPERIMENT, forward only (2026-11-18, "is a halo exchange needed?"; DIFFPM_DESIGN.md section 11): LH_LR_SRCTEST=d:fill.
                # Each chunk keeps the assembled 2LPT source only within d coarse cells of its own potential window (d < 0: inside
                # it) and fills the rest of its Dirichlet window with `fill`: zero | lin (D lap phi_1 of the coarse IC field, smoothed
                # like the source) -- what a tile could build with NO data from its neighbours.
                assert not _lrf, "LH_LR_SRCTEST is an experiment on the global source array (LH_LR_FRAME=0)"
                _d, _fill = ENV["LH_LR_SRCTEST"].split(":")
                _d = int(_d)
                _lo, _hi = off_s - LBC.J - _d, off_s - LBC.J + nwin_ + _d
                _i = onp.arange(n_s)
                _m1 = ((_i >= _lo) & (_i < _hi)).astype(onp.float32)
                _mk = jnp.asarray(_m1[:, None, None] * _m1[None, :, None] * _m1[None, None, :], DT)
                _hc = FC * DX

                def _lap4(v):
                    out = 0.0
                    for ax in range(3):
                        n_ = v.shape[ax] - 4
                        sl = lambda o: tuple(slice(o, o + n_) if a == ax else slice(2, v.shape[a] - 2) for a in range(3))
                        out = out + (-v[sl(0)] + 16.0 * v[sl(1)] - 30.0 * v[sl(2)] + 16.0 * v[sl(3)] - v[sl(4)]) / (12.0 * _hc * _hc)
                    return out

                def _src(sw, cb):
                    r_ = ext_sw(acc, sw)                                    # (chunks, NP, n_s^3)
                    if _fill == "zero":
                        return r_ * _mk
                    cpw = ext_cb(_cp_lr(icc), cb)                           # (chunks, (WT + 2 HB)^3)
                    ph = jax.vmap(lambda c_: LBC.sep_conv_valid(LBC.sep_conv_valid(-c_, pt_taps), g_taps))(cpw)
                    dl = jax.vmap(_lap4)(ph)[:, LBC.J:-LBC.J, LBC.J:-LBC.J, LBC.J:-LBC.J]      # lap phi_1 on the n_s^3 interior
                    lin = DE_[None, :, 0, None, None, None] * dl[:, None]
                    if ENV.get("LH_LR_SRCTEST_PRINT", "1") == "1":
                        a_, b_ = onp.asarray(r_, onp.float64), onp.asarray(lin, onp.float64)
                        for kk in (0, NP // 2, NP - 1):
                            print(f"[lr-srctest] epoch {kk}: true source rms {a_[:, kk].std():.4f}, linear rms {b_[:, kk].std():.4f}, corr "
                                  f"{onp.corrcoef(a_[:, kk].ravel(), b_[:, kk].ravel())[0, 1]:+.4f}; kept fraction {float(_mk.mean()):.3f}", flush=True)
                    return r_ * _mk + lin * (1.0 - _mk)
                PHI = (acc, [LOC(sh(_src(sw, cb)), sh(ext_cb(_cp_lr(icc), cb)), sh(ext_cb(icc["c2"], cb)))
                             for sw, cb in zip(sw_grp, cb_grp)])
            PF.mark("f.solve", PHI[1])
            if ENV.get("LH_LR_DEBUG", "0") == "1":
                assert not _lrf, "LH_LR_DEBUG compares with a global solve of the global source array (LH_LR_FRAME=0)"
                # diagnostic: each group's local windows against the GLOBAL solve, and the LPT boundary values against
                # the global potential on the window shell, at the first, middle and last epoch
                PHg = solve_all(acc)
                for i_, (pw, sw, cb) in enumerate(zip(pw_grp, sw_grp, cb_grp)):
                    gl = onp.asarray(ext_pw(PHg, pw))[0]                      # (NP, nwin^3), device 0 of the group
                    lo = onp.asarray(PHI[1][i_])[0]
                    full_g = onp.asarray(ext_cb(PHg, cb))[0][:, HB:-HB, HB:-HB, HB:-HB]   # (NP, WT^3) global on the window
                    cpw_, c2w_ = (onp.asarray(ext_cb(icc[k_], cb))[0] for k_ in ("cp", "c2"))
                    for kk in (0, NP // 2, NP - 1):
                        bc = onp.asarray(LBC.bc_potential(jnp.asarray(cpw_), jnp.asarray(c2w_), DE_[kk, 0], DE_[kk, 1],
                                                          FC * DX, pt_taps, g_taps))
                        sh_m = onp.ones(bc.shape, bool); sh_m[LBC.J:-LBC.J, LBC.J:-LBC.J, LBC.J:-LBC.J] = False
                        gk = full_g[kk] - full_g[kk][sh_m].mean(); bk = bc - bc[sh_m].mean()
                        e_bc = onp.sqrt(((bk - gk)[sh_m] ** 2).mean() / (gk[sh_m] ** 2).mean())
                        cbc = (bk[sh_m] * gk[sh_m]).sum() / onp.sqrt((bk[sh_m] ** 2).sum() * (gk[sh_m] ** 2).sum())
                        gw = gl[kk] - gl[kk].mean(); lw = lo[kk] - lo[kk].mean()
                        e_w = onp.sqrt(((lw - gw) ** 2).mean() / (gw ** 2).mean())
                        print(f"[lr-debug] group {i_} epoch {kk}: shell BC rel rms err {e_bc:.3e} (corr {cbc:+.4f}, rms ratio "
                              f"{onp.sqrt((bk[sh_m] ** 2).mean() / (gk[sh_m] ** 2).mean()):.4f}); window potential rel rms err "
                              f"{e_w:.3e} (rms ratio {onp.sqrt((lw ** 2).mean() / (gw ** 2).mean()):.4f})", flush=True)
                    if i_ >= 1:
                        break
                del PHg
        else:
            PHI = solve_all(ar_dev(acc))
            PF.mark("f.solve", PHI)
        del acc
        # Forward-only lean run (2026-11-24, live-array probe of a C = 512 tile on a 40 GiB card): the long-range source SUM stayed alive on
        # GPU 0 inside PHI through the whole tile loop (4.0 GiB at 2048^3; only the backward reads it), and every group's potential windows
        # until the end. Dropped here / after their group's N-body.
        _lean_phi = FWD_LEAN and LPTBC and not keep
        if _lean_phi:
            PHI = (None, PHI[1])
        # LH_PLC_DEV=1 (2026-10-15): accumulate the output fields on GPU 0 and move them to the host ONCE, instead of moving
        # every chunk window (6 x 576^3 at C = 512) to the host and adding there; needs the rank's output fields on GPU 0
        accH = to0 if (PLC_DEV_C if comb else PLC_DEV) else toH
        _alias = FWD_LEAN and NOTRACER                      # one accumulator: the tracer field is the matter field
        g = None if _alias else accH(jnp.zeros(((NCHAN,) if NCHAN and not comb else ()) + lshape, DT))
        cva = jnp.asarray(cvec, DT) if comb else None
        # LH_FWD_LEAN: the accumulator is created ON THE HOST (jnp.zeros makes it on the default GPU first: 62.5 GiB at 2560^3)
        m = jax.device_put(onp.zeros(lshape, onp.dtype(DT)), cpu) if (FWD_LEAN and accH is toH) else accH(jnp.zeros(lshape, DT))
        cache, nmiss, dls = [], 0, []
        # LH_FWD_ASYNC (default on in the lean no-tracer forward, 2026-11-24): the painted windows' device -> host transfer and the host
        # overlap-add run BEHIND the next groups' GPU work -- transfers on a small thread pool, the overlap-add on ONE thread in group
        # order (the same sums in the same order as the inline path; gate results/gate_fwd_async_assembly.json: equal at the forward's run-to-run floor). Profile of the R = 5 Gpc/h onion's warm IC-free
        # pass: f.plc_xfer + f.plc were 36% (512 tier) .. 49% (256 tier) of it, the GPUs idle meanwhile. At most _ASYNC_Q groups' outputs
        # are in flight (4 windows each on their devices).
        _async = _alias and accH is toH and ENV.get("LH_FWD_ASYNC", "1") == "1"
        if _async:
            from concurrent.futures import ThreadPoolExecutor
            _exA, _exB = ThreadPoolExecutor(int(ENV.get("LH_FWD_ASYNC_XFER", 3))), ThreadPoolExecutor(1)
            _ASYNC_Q, _futs, _mbox, _nm = int(ENV.get("LH_FWD_ASYNC_Q", 4)), [], [m], []
            del m

            def _asm(fa, i_):
                _mbox[0] = plc_out(_mbox[0], fa.result(), i_)
        for i, (fl, pw, ob) in enumerate(zip(fl_L, pw_L, OBS_L)):
            if not ZACT[i]:                                 # LH_ZOOM: outside the zoom, no N-body (its ICs fed the long range above)
                if keep:
                    cache.append(None)
                continue
            P1, P2, DLw = _icwc.pop(i) if i in _icwc else win(i)
            PF.mark("f.icwin", P1, P2, DLw)
            if i == 0 and ENV.get("LH_FWD_MEMDBG", "0") == "1":     # what is alive on each device before the first tile group's N-body
                _by = {}
                for a_ in jax.live_arrays():
                    for d_ in a_.devices():
                        _by.setdefault(str(d_), []).append((a_.nbytes / len(a_.devices()) / 2 ** 30, tuple(a_.shape), str(a_.dtype)))
                for d_, v_ in sorted(_by.items()):
                    v_.sort(reverse=True)
                    print(f"[memdbg] {d_}: {sum(x[0] for x in v_):.2f} GiB live in {len(v_)} arrays; largest: " + ", ".join(f"{x[0]:.2f} {x[1]}" for x in v_[:8]), flush=True)
                try:
                    print("[memdbg] allocator: " + "; ".join(f"{d_.id}: in use {(d_.memory_stats() or {}).get('bytes_in_use', 0) / 2 ** 30:.2f}" for d_ in jax.local_devices()), flush=True)
                except Exception:
                    pass
            if not FWD_LEAN:
                dls.append((grp_L[i], core_p(DLw) if DEVC else DLw))
            if DEVC and not FWD_LEAN:                                        # the diagnostics' delta_L cores: to the host behind the chunk work
                dls[-1][1].copy_to_host_async()
            out = (LC["fwd_c"](sh(P1), sh(P2), sh(DLw), pw_of(PHI, i, pw), *QO, sh(ob), key, cva, pga) if comb else
                   (LC["fwd"] if (keep or LC.get("fwd_nc") is None) else LC["fwd_nc"])(sh(P1), sh(P2), sh(DLw), pw_of(PHI, i, pw), *QO, sh(ob), key, *fogarg(), pga))
            PF.mark("f.lc", out)
            if _lean_phi:
                PHI[1][i] = None
            if _async:
                # the transfer thread takes the whole group output: its device buffers are then released THERE (on the platform allocator a
                # free behind a running transfer blocked the main thread ~0.1 s per group: f.misc)
                _futs.append(_exB.submit(_asm, _exA.submit(lambda o_: accH(o_[1]), out), i))
                while len(_futs) > _ASYNC_Q:
                    _futs.pop(0).result()
                PF.mark("f.plc_async")
            else:
                o0, o1 = (None if _alias else accH(out[0])), accH(out[1])
                PF.mark("f.plc_xfer", o1)
                if not _alias:
                    g = plc_out(g, o0, i, gal=_gal_out)
                m = plc_out(m, o1, i)
                del o0, o1
                PF.mark("f.plc", m)
            if _async:                                      # read at the end: a small device -> host read here queues behind the
                _nm.append(out[9])                          # window transfers on the same device (0.1 s per group measured)
            else:
                nmiss += int(onp.asarray(out[9]).sum())
            if keep and (DEVC or not RECOMP):
                _c = tuple(out[2:9]) + ((out[10],) if LC["convf"] else ())  # x, pi, xl, pl, Dl, tt, bb (+ convf's B_k)
                # LH_LCCACHE_PARK (2026-11-04 memory audit item 4): in a device mode, park this cache in PINNED host memory between
                # the forward and the backward instead of holding it on the GPU (C = 512 at 2x: ~11 GiB; ~6 GiB/s down, ~25 back up).
                # auto = on at MF = 2 (where the device memory binds), 1 / 0 force.
                assert DEVC or not LC.get("ppc"), "LH_PP_CACHE needs a device-resident mode (LH_DEVCACHE full / lite)"
                cache.append((tuple(_slot_map(FICP._pin, v) for v in _c) if LCPARK else _c) if DEVC else park(_c))
                del _c
            del out
            PF.mark("f.misc")
        if _async:
            for f_ in _futs:
                f_.result()
            _exA.shutdown(); _exB.shutdown()
            m = _mbox.pop()
            nmiss += sum(int(onp.asarray(v).sum()) for v in _nm)
            del _nm
            PF.mark("f.plc_drain", m)
        nmiss = int(DI.allreduce_scalar(nmiss))
        if _ar > 0:
            last["nmiss"] = nmiss
            if nmiss and DI.RANK == 0:
                print(f"[fwd] LH_ACTIVE_R: {nmiss} particles (far tiles) never crossed the light shell", flush=True)
        else:
            assert nmiss == 0, f"{nmiss} particles never crossed the light shell"
        if _alias:
            m = fold(toH(m), True)
            last["dL"], last["dL_pairs"] = None, []
            return (m, m, (PHI, cache, Wg, icc, [eps] if LCPARK else eps)) if keep else (m, m)
        if (ENV.get("LH_OUT_GPU") == "1" or _FOLD_DEV) and accH is to0:
            g, m = fold(g, True), fold(m, True)   # 2026-10-24: the driver's arithmetic is on GPU 0 (LA_DRIVER_DEV=gpu): no host round trip
        else:
            g, m = fold(toH(g), True), fold(toH(m), True)
        PF.mark("f.fold", g, m)
        if DI.NPROC == 1:                                   # assembled only when asked for (last_dL): no collective to keep in step
            last["dL"], last["dL_pairs"] = None, [(g_, onp.asarray(d_)) for g_, d_ in dls]
        else:
            last["dL"], last["dL_pairs"] = own_dL(dls), None
        del dls
        PF.mark("f.own_dL")
        if NCHAN and not channels and not comb:
            # the reference coefficients (galaxy channels 1, matter 0): the old single field exactly
            g = sum(float(c_) * g[i_] for i_, c_ in enumerate(TRACER_C0) if c_ != 0.0)
        if not host_mode and not FWD_LEAN:
            g, m = to0(g), to0(m)
        # the noise frame in a mutable box, so grad_through can park it on the host while the chunk backwards run (LCPARK)
        return (g, m, (PHI, cache, Wg, icc, [eps] if LCPARK else eps)) if keep else (g, m)

    def ic_stage(eps):
        """the IC stage alone: -> (per-group windows or None, coarse cache), to pass as forward(..., ic=) any number of times."""
        return ic_groups(unfold(eps))

    def grad_through(eps, gct_global, cache, cvec=None, pgd_alpha=None, ic_adjoint=True):
        cv = jnp.asarray(TRACER_C0 if cvec is None else cvec, DT) if NCHAN else jnp.zeros(1, DT)
        pga = jnp.asarray(PGD_ALPHA0 if pgd_alpha is None else pgd_alpha, DT)
        PHI, cc, Wg, icc, eps = cache                      # eps: the (halo-extended) noise of the forward
        _rt = ENV.get("LH_BWD_SPLIT_RT")            # call-time override of the split backward (diagnostics)
        SPLITB = SPLITB0 if _rt is None else (_rt == "1" and LCPARK)
        cc = list(cc)                                       # the loop frees entries: keep the caller's cache intact (diagnostics re-run)
        epsbox = eps if isinstance(eps, list) else None
        if epsbox is not None:
            eps = epsbox[0]
        # (memory audit, 2026-11-04) with the IC windows parked on the host the chunk backwards never read the noise: park it too
        # (C = 512: 1.96 GiB on the GPU) until the IC adjoint needs it
        _eps_parked = (LCPARK and epsbox is not None and isinstance(icc, dict) and icc.get("park") is not None and Wg is None
                       and isinstance(eps, jax.Array) and getattr(eps.sharding, "memory_kind", "device") == "device")
        if ENV.get("LH_MEMDBG") == "1" and DI.RANK == 0:
            print(f"[grad] noise parking: box {epsbox is not None}, LCPARK {LCPARK}, park {isinstance(icc, dict) and icc.get('park') is not None}, "
                  f"Wg {Wg is None}, eps {type(eps).__name__} {getattr(getattr(eps, 'sharding', None), 'memory_kind', None)} "
                  f"{getattr(eps, 'shape', None)} -> {_eps_parked}", flush=True)
        if _eps_parked:
            epsbox[0] = FICP._pin(eps)
            eps = None
        win = (lambda i: Wg[i]) if Wg is not None else (lambda i: ic_window(eps, i, icc))
        PF.reset()
        # LH_OUT_GPU (2026-10-24, the GPU driver): a cotangent handed over on GPU 0 stays there and the windows are cut on GPU 0
        # (device copies of the window indices), instead of a host copy and a CPU-backend gather
        # LH_CT_GPU (2026-11-28, default 1): the same for ANY caller -- a cotangent already on GPU 0 is cut there; what the caller gets back
        # is unchanged (LH_OUT_GPU still decides that). The host copy + CPU-backend window cut was 0.54 s of GPU idle before the reverse scan of
        # a C = 512 tile (nsys, DIFFPM_DESIGN.md 21.2); a host (numpy / CPU) cotangent takes the old path.
        _g0 = ((ENV.get("LH_OUT_GPU") == "1" or ENV.get("LH_CT_GPU", "1") == "1") and (SHARD or DI.NPROC == 1)
               and _on0(gct_global))
        if _LOCAL_CROP:
            gct_global = _pad_local(gct_global)                             # local painting: the halo is never read -- zeros, no exchange
        elif _g0:
            gct_global = unfold(gct_global) if SHARD else gct_global         # framed on GPU 0
        else:
            gct_global = unfold(gct_global) if SHARD else toH(gct_global)   # the window cuts below run on the host
        PF.mark("b.unfold", gct_global)
        if LPTBC:
            acc_f = PHI[0]
            _lrf = LRF
            gacc_l = to0(jnp.zeros((NP,) + (tuple(_lrf["frame"].lshape) if _lrf else cshape), DT))
            gcpx, gc2x = to0(jnp.zeros(cshape, DT)), to0(jnp.zeros(cshape, DT))
        else:
            gPHI = to0(jnp.zeros((NP,) + cshape, DT))
        gW = []
        # (memory audit, 2026-11-04) the IC cache's slab-frame fields used ONLY by the IC adjoint (glo, g2: 2 x 0.98 GiB at C = 512) are
        # parked in pinned host memory while the chunk backwards run, and brought back for the IC adjoint (with LH_LCCACHE_PARK)
        _icpark = {}
        if LCPARK and isinstance(icc, dict):
            for _k in ("glo", "g2"):
                if isinstance(icc.get(_k), jax.Array) and getattr(icc[_k].sharding, "memory_kind", "device") == "device":
                    _icpark[_k] = True
                    icc[_k] = FICP._pin(icc[_k])
        gfog_acc = onp.zeros(2)
        gpgd_acc = onp.zeros(onp.shape(PGD_ALPHA0))        # d U / d alpha (PGD; a vector for the bank), summed over chunks (and ranks below)
        for i, (fl, pw, ob) in enumerate(zip(fl_L, pw_L, OBS_L)):
            P1, P2, DLw = win(i)
            PF.mark("b.icwin", P1, P2, DLw)
            if not ZACT[i]:                                 # LH_ZOOM: no chunk backward; zero cotangents of this group's windows
                z1, z2, zd = jnp.zeros_like(sh(P1)), jnp.zeros_like(sh(P2)), jnp.zeros_like(sh(DLw))
                del P1, P2, DLw
                gW.append([unparts_p(z1), unparts_p(z2), zd] if DEVC else [toH(unparts(toH(z1))), toH(unparts(toH(z2))), toH(zd)])
                del z1, z2, zd
                continue
            if RECOMP and not DEVC:                         # regenerate this group's lightcone cache
                _o = LC["fwd"](sh(P1), sh(P2), sh(DLw), pw_of(PHI, i, pw), *QO, sh(ob), key, *fogarg(), pga)
                st = tuple(_o[2:9]) + ((_o[10],) if LC["convf"] else ())
                del _o
            elif SPLITB:
                st = None                                   # the split backward unparks its pieces one call at a time
            else:
                st = tuple(_slot_map((lambda a: sh(FICP._unpin(a, sh))) if LCPARK else sh, v) for v in cc[i])
                cc[i] = None                                # frees the GPU-resident cache as the adjoint goes
            # convf: the chunk backward takes the forward's B_k in the potential-window slot (its gradient wrt the windows is
            # the B_k cotangent itself)
            if SPLITB:
                gx = sh(ext_g(gct_global, fl_dev(i, flg_L[i]) if _g0 else flg_L[i]))
                up = lambda j: _slot_map((lambda a: sh(FICP._unpin(a, sh))) if LCPARK else sh, cc[i][j])
                xl_, pl_, Dl_ = up(2), up(3), up(4)
                o1 = LC["bwd_split"]["paint"](sh(P1), sh(P2), sh(DLw), xl_, pl_, Dl_, gx, *QO, sh(ob), key, cv,
                                              fogarg()[0] if HEFT else jnp.zeros(2, DT), pga)
                del xl_, pl_, Dl_, P1, P2, DLw
                gx = None
                gxl_, gpl_, gDl_, gdL, gp1h_, gfog_, gpga_, p1g_, p2g_ = o1
                del o1
                FLb = up(7) if LC["convf"] else pw_of(PHI, i, pw)
                o2 = LC["bwd_split"]["nbody"](FLb, up(0), up(1), up(5), up(6), gxl_, gpl_, gDl_, sh(ob), p1g_, p2g_, pga)
                del FLb, gxl_, gpl_, gDl_, p1g_, p2g_
                cc[i] = None
                xb0_, pib0_, gFL_, ga_, gb_, gpgl_ = o2
                gpga_ = gpga_ + gpgl_                       # in-loop PGD: dU/dg from the reverse scan
                del o2
                PF.mark("b.split_pn", xb0_, pib0_, gFL_)    # LH_PROF only: without it the paint + nbody calls are charged to icw.dev
                P1, P2, _w = win(i)                         # the windows again (parked: a re-upload)
                del _w
                gp1, gp2, gpw = LC["bwd_split"]["end"](sh(P1), sh(P2), QO[0], xb0_, pib0_, gFL_, ga_, gb_, gp1h_)
                del P1, P2, xb0_, pib0_, gFL_, ga_, gb_
                outb = (gp1, gp2, gdL, gpw) + ((gfog_,) if HEFT else ()) + (gpga_,)
                del gp1, gp2
            else:
                FLb, st = (st[7], st[:7]) if LC["convf"] else (pw_of(PHI, i, pw), st)
                PF.mark("b.lc_fwd", st)
                gx = sh(ext_g(gct_global, fl_dev(i, flg_L[i]) if _g0 else flg_L[i]))
                PF.mark("b.ext", gx)
                _bw = LC["bwd_dw"] if (Wg is None and ENV.get("LH_BWD_DONATE", "1") == "1") else LC["bwd"]
                outb = _bw(sh(P1), sh(P2), sh(DLw), FLb, *st, gx, *QO, sh(ob), key, cv, *fogarg(), pga)
                del P1, P2, DLw
            gp1, gp2, gdL, gpw = outb[:4]
            if HEFT:                                        # d U / d (f_s, sigma_1), summed over chunks (and ranks below)
                gfog_acc = gfog_acc + onp.asarray(outb[4], onp.float64).sum(0)
            gpgd_acc = gpgd_acc + onp.asarray(outb[-1], onp.float64).reshape((-1,) + onp.shape(PGD_ALPHA0)).sum(0)
            del outb
            PF.mark("b.lc_bwd", gp1, gp2, gdL, gpw)
            del st, gx
            # window form straight away (the IC adjoint's layout): one copy per group, not three
            gW.append([unparts_p(gp1), unparts_p(gp2), gdL] if DEVC else [toH(unparts(toH(gp1))), toH(unparts(toH(gp2))), toH(gdL)])
            if LPTBC:
                _swi = _lrf["sw"][i] if _lrf else sw_grp[i]
                g_r, g_a, g_b = LOC_B(sh(ext_sw(acc_f, _swi)), sh(ext_cb(_cp_lr(icc), cb_grp[i])),
                                      sh(ext_cb(icc["c2"], cb_grp[i])), gpw)
                gacc_l = plc_sw(gacc_l, to0(g_r), _swi)
                gcpx = plc_cb(gcpx, to0(g_a), cb_grp[i])
                gc2x = plc_cb(gc2x, to0(g_b), cb_grp[i])
                del g_r, g_a, g_b
            else:
                gPHI = plc_pw(gPHI, to0(gpw), pw)
            PF.mark("b.toH", gW[-1], gacc_l if LPTBC else gPHI)
            del gp1, gp2, gdL, gpw
        if LPTBC:                                            # the local solves' adjoints were applied per group above
            if _lrf:
                gacc = _lrf["sync"](gacc_l)                 # fold, mean removed, halo refilled: the forward's symmetric map
            else:
                gacc = ar_dev(gacc_l)
                if ZRING is None:
                    gacc = gacc - jnp.mean(gacc, axis=(1, 2, 3), keepdims=True)      # adjoint of the mean subtraction (LH_ZOOM_RING: a constant)
            ic_extra = dict(cp=ar_dev(gcpx), c2=ar_dev(gc2x))
            if ENV.get("LH_LR_DEBUG_NOBC", "0") == "1":     # diagnostic only: drop the boundary's IC-coarse path
                ic_extra = None
            del gacc_l, gcpx, gc2x
        else:
            gacc = solve_all(ar_dev(gPHI))                  # symmetric solve: its own adjoint
            ic_extra = None
            del gPHI
        PF.mark("b.solve", gacc)
        extra1 = extra2 = None
        if plane:
            for i, flc in enumerate(LRF["lpc"] if (LPTBC and LRF) else lpc_L):
                if ZLP is not None and not ZLP[i]:
                    continue
                P1, P2, _ = win(i)
                PF.mark("b.icwin", P1, P2)
                a1, a2 = LP["bwd"](pin_p(sh(P1)), pin_p(sh(P2)), sh(ext_lc(gacc, flc)), LP["q"], LP["own"])
                PF.mark("b.lp", a1, a2)
                if DEVC:
                    gW[i][0], gW[i][1] = add_p(gW[i][0], emb_p(a1)), add_p(gW[i][1], emb_p(a2))
                else:
                    gW[i][0] = gW[i][0] + toH(unparts(toH(a1)))
                    gW[i][1] = gW[i][1] + toH(unparts(toH(a2)))
                PF.mark("b.lp_add", gW[i][0], gW[i][1])
        else:
            _, p1g, p2g = icc
            extra1 = toH(jnp.zeros((3,) + lshape, DT))
            extra2 = toH(jnp.zeros((3,) + lshape, DT))
            for fl, flc in zip(lp_L, lpc_L):
                a1, a2 = LP["bwd"](sh(parts_t(p1g, fl)), sh(parts_t(p2g, fl)), sh(ext_lc(gacc, flc)), LP["q"], LP["own"])
                extra1 = plc_t(extra1, unparts_t(toH(a1)), fl)
                extra2 = plc_t(extra2, unparts_t(toH(a2)), fl)
        if HEFT:                                            # d U / d (f_s, sigma_1) of THIS cotangent (all ranks)
            last["g_fog"] = onp.asarray(DI.allreduce(gfog_acc)) if DI.NPROC > 1 else gfog_acc
        _gp = onp.asarray(DI.allreduce(gpgd_acc)) if DI.NPROC > 1 else gpgd_acc
        last["g_pgd"] = _gp.copy() if onp.ndim(PGD_ALPHA0) else float(onp.asarray(_gp).reshape(-1)[0])   # d U / d alpha (vector for the bank; 0 when PGD is off)
        if not ic_adjoint:
            # without the IC stage: the cotangents of the IC WINDOWS, per group (psi_1, psi_2, delta_L), and of the coarse IC fields the
            # long range read; the forward's windows are left alive (the caller reuses its ic_stage result)
            return dict(windows=gW, coarse=ic_extra)
        if IC_MODE == "fftfree":
            gouts = [(gd, g1, g2) for g1, g2, gd in gW]
            del gW
            if Wg is not None:                              # the forward's IC windows are dead from here on (the IC adjoint
                for i_ in range(len(Wg)):                   # needs only the noise and the coarse caches): free them on the
                    Wg[i_] = None                           # GPUs (full device mode: 5 GiB per GPU at C = 512) before it runs
            for _k in _icpark:
                icc[_k] = FICP._unpin(icc[_k], sh)
            if _eps_parked:
                eps = FICP._unpin(epsbox[0], sh)
                epsbox[0] = eps
            ge = icf["m"]["adjoint"](eps, gouts, icc, device=DEVC, extra=ic_extra)     # consumes gouts in place
            if hasattr(ge, "add_window"):                  # block-owned noise: the gradient stays owned per block (BlockGrad, sec 21.1)
                if SHARD:                                   # sharded: every rank's partial blocks summed onto the owned boxes (sec 21.4)
                    assert DI.NPROC == 1 or DI.MPI_ON, "block-owned noise on several processes needs LH_TRANSPORT=mpi (the owner reduction)"
                    ge = ge.owned(frame, DI.NPROC, DI.COMM if DI.MPI_ON else None)
                    PF.mark("b.fold", ge)
                return ge
            PF.mark("b.ic_adjoint", ge)
            ge = fold(ge)
            PF.mark("b.fold", ge)
            return ge
        gp1g = toH(jnp.zeros((3,) + lshape, DT)) if extra1 is None else extra1
        gp2g = toH(jnp.zeros((3,) + lshape, DT)) if extra2 is None else extra2
        gdLg = toH(jnp.zeros(lshape, DT))
        for (g1, g2, gd), fl in zip(gW, fl_L):
            # gW's psi cotangents are ALREADY in field layout (4, 3, L, L, L) -- unparted when collected above. A second
            # unparts reinterpreted them as (L, L, L, 3) and scrambled the components: the LH_IC=fft gradient failed its FD
            # check (adjoint -4.3e3 vs FD +1.3e4, 2026-10-19); the FFT-free branch passes them on as they are.
            gp1g = plc(gp1g, g1, fl)
            gp2g = plc(gp2g, g2, fl)
            gdLg = plc(gdLg, gd, fl)
        gdLg, gp1g, gp2g = fold(gdLg), fold(gp1g), fold(gp2g)
        return toH(ics_vjp(to0(eps), to0(gdLg), to0(gp1g), to0(gp2g)))

    def ics_global(e):
        """(delta_L global, None, None) for diagnostics; FFT-free: assembled from the chunk cores."""
        if IC_MODE != "fftfree":
            return tuple(toH(v) for v in ics_j(to0(e)))
        e = unfold(e)
        Wg, icc = ic_groups(e)
        return own_dL([(grp, Wg[gi][2] if Wg is not None else ic_window(e, gi, icc)[2]) for gi, grp in enumerate(grp_L)]), None, None

    return dict(lc=LC, G=G, T=T, forward=forward, grad_through=grad_through, ic_stage=ic_stage, combine=LC["fwd_c"] is not None, last=last, shape=shape, r=r_glob, obs=obs_g, pgd=LC["pgd"],
                frame=frame, chunks=chunks, last_dL=last_dL,
                ics=ics_global, slab=slab, active=active, ic_groups=ic_groups,
                # the IC stage's adjoint on its own (2026-11-27: the IC / N-body role split, DIFFPM_DESIGN.md 20.6): gW = grad_through(...,
                # ic_adjoint=False)["windows"] in the layout grad_through produced it (raw=True: as grad_through's own IC branch passes it on),
                # extra = its ["coarse"] cotangents of the coarse IC fields the long range read (dropping them loses the long range's IC path)
                ic_adjoint=lambda e, gW, icc, device=False, extra=None, raw=False: _icm()["adjoint"](
                    e, ([(gd, g1, g2) for g1, g2, gd in gW] if raw else
                        [(gd, (unparts_p if device else unparts)(g1), (unparts_p if device else unparts)(g2)) for g1, g2, gd in gW]),
                    icc, device=device, extra=extra),
                devc=DEVC, L=L)


def check(C, B):
    Mdl = build(C, B)
    shape = Mdl["shape"]
    eps = jax.random.normal(jax.random.PRNGKey(0), shape, DT)
    tgt = jax.random.normal(jax.random.PRNGKey(1), shape, DT)
    loss = lambda e: float(jnp.sum(Mdl["forward"](e)[0] * tgt))
    t0 = time.time()
    g, m, cache = Mdl["forward"](eps, keep=True)
    t1 = time.time()
    ge = Mdl["grad_through"](eps, tgt, cache)
    t2 = time.time()
    print(f"forward {t1 - t0:.1f}s  gradient {t2 - t1:.1f}s (with compile); galaxy mean {float(g.mean()):.4f} "
          f"std {float(g.std()):.4f}; lightcone mass {float(m.sum()):.6e} expected {onp.prod(shape):.6e}", flush=True)
    v = jax.random.normal(jax.random.PRNGKey(2), shape, DT)
    an = float(jnp.vdot(ge, v))
    for h in tuple(float(x) for x in ENV.get("LH_CHECK_H", "3e-2,1e-2,3e-3").split(",")):
        fd = (loss(eps + h * v) - loss(eps - h * v)) / (2 * h)
        print(f"C {C} B {B} NCH {NCH} N_P {NP}: directional FD (h={h}) {fd:.6e}  adjoint {an:.6e}  "
              f"rel {abs(fd - an) / abs(fd):.2e}", flush=True)


def smoke(C, B):
    Mdl = build(C, B)
    shape = Mdl["shape"]
    e = jax.random.normal(jax.random.PRNGKey(0), shape, DT)
    for rep in range(2):
        t1 = time.time()
        g, m, cache = Mdl["forward"](e, keep=True)
        t2 = time.time()
        ge = Mdl["grad_through"](e, jnp.ones_like(g) / g.size, cache)
        jax.block_until_ready(ge)
        print(f"rep {rep}: forward {t2 - t1:.1f}s  gradient {time.time() - t2:.1f}s  finite {bool(jnp.all(jnp.isfinite(ge)))}",
              flush=True)
        del cache
    peaks = [(d.memory_stats() or {}).get("peak_bytes_in_use", 0) / 2 ** 30 for d in jax.local_devices()[:NDEV]]
    print(f"peak GiB per GPU {['%.1f' % p for p in peaks]}", flush=True)


if __name__ == "__main__" and sys.argv[1] in ("check", "smoke"):
    {"check": check, "smoke": smoke}[sys.argv[1]](int(sys.argv[2]), int(sys.argv[3]))


# ============================================================================= HMC
RUNS = M.RUNS


def radial_profile(g, r, edges):
    idx = onp.clip(onp.digitize(r, edges) - 1, 0, len(edges) - 2)
    s = onp.bincount(idx.ravel(), onp.asarray(g, dtype=onp.float64).ravel(), len(edges) - 1)
    c = onp.bincount(idx.ravel(), None, len(edges) - 1)
    return s / onp.maximum(c, 1), idx


LH_MASS = ENV.get("LH_MASS", "sandwich" if PAD or PADZ else "diag")   # sandwich | diag
# PCG counts: with the probe-measured mass the residual is 1.5e-4 at n = 10, 1.5e-6 at n = 20, 1.5e-7 at n = 50
# (C = 64 super-box); the velocity residual sets the energy error quadratically (PHASE_RESULTS sec 31)
CG_V, CG_K = int(ENV.get("LH_CG_V", 20)), int(ENV.get("LH_CG_K", 50))
BLOCK_EVERY = int(ENV.get("LH_BLOCK_EVERY", 2 if PAD or PADZ else 0))  # every k-th iteration: unobserved block
BLOCK_NLEAP = int(ENV.get("LH_BLOCK_NLEAP", 10))
BLOCK_EPS0 = float(ENV.get("LH_BLOCK_EPS0", 0.02))


def tukey(n, alpha=0.25):
    x = (onp.arange(n) + 0.5) / n
    w = onp.ones(n)
    e = alpha / 2
    lo, hi = x < e, x > 1 - e
    w[lo] = 0.5 * (1 - onp.cos(onp.pi * x[lo] / e))
    w[hi] = 0.5 * (1 - onp.cos(onp.pi * (1 - x[hi]) / e))
    return w


def run(C, B, n_iter, n_leap, eps_step, n_scale, tag, seed=0):
    from hyppm.inference import ms_blur as MB
    Mdl = build(C, B, seed)
    if ENV.get("LH_HOST", "1") == "1":
        # everything above the model (likelihood FFTs, noise weights, data, optimizer/sampler vectors,
        # diagnostics) on the CPU backend: GPU 0 must keep ~20 GiB free for its chunk's adjoint
        jax.config.update("jax_default_device", jax.local_devices(backend="cpu")[0])
    if not MAIN:                                     # multi-node: ranks > 0 compute in lockstep, write nothing
        sys.stdout = open(os.devnull, "w")
    shape, K = Mdl["shape"], onp.asarray(Mdl["G"]["K"], onp.float32)
    N = int(onp.prod(shape))
    KX, KY, KZ = Mdl["G"]["kvb"]
    wH = onp.full(K.shape, 2.0, onp.float32)
    wH[..., 0] = 1.0
    if shape[2] % 2 == 0:
        wH[..., -1] = 1.0
    wHj = jnp.asarray(wH, DT)
    if ENV.get("LH_FFT_GPU", "0") == "1":
        # the run-level FFTs on GPU 0, transiently (the model's chunk work is not running then): at
        # 2048^2 x 512 a CPU FFT costs ~a minute and an iteration needs ~8 of them
        _d0, _cpu = jax.local_devices()[0], jax.local_devices(backend="cpu")[0]
        rf = lambda x: jax.device_put(jnp.fft.rfftn(jax.device_put(x, _d0)), _cpu)
        irf = lambda X: jax.device_put(jnp.fft.irfftn(jax.device_put(X, _d0), s=shape).astype(DT), _cpu)
    else:
        rf = jnp.fft.rfftn
        irf = lambda X: jnp.fft.irfftn(X, s=shape).astype(DT)
    r = Mdl["r"]
    R_obs = float(ENV.get("LH_ROBS", 0)) or 0.5 * NCH * C * DX
    mask = (r <= R_obs) & Mdl["slab"]
    f_obs = float(mask.mean())
    Wj = jnp.asarray(mask, DT)
    act = Mdl["active"]
    t0 = time.time()
    out_dir = RUNS / f"lightcone_hmc_mosaic_{tag}" / ("" if MAIN else f"rank{DI.RANK}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- calibration draws (data-independent): the lightcone's expected abundance gbar(r) over the
    # ACTIVE region, then the whitened response R_h(k) through the window (noise, start and mass)
    n_cal = int(ENV.get("LH_NCAL", 3))
    edges = onp.linspace(0.0, r[act].max() * 1.0001, 81)
    cal = []
    prof = 0.0
    for i in range(n_cal):
        e = jax.random.normal(jax.random.PRNGKey(4242 + i), shape, DT)
        g = onp.asarray(Mdl["forward"](e)[0])
        p_, _ = radial_profile(g[act], r[act], edges)
        prof = prof + p_ / n_cal
        cal.append((g, onp.asarray(rf(e))))
    idx = onp.clip(onp.digitize(r, edges) - 1, 0, len(edges) - 2)
    floor = 0.05 * float(prof[edges[1:] <= R_obs].max())
    sig2 = (onp.maximum(prof[idx], floor) / (M.N_BAR * DX ** 3)).astype(onp.float32)
    winv = jnp.asarray(onp.where(mask, 1.0 / onp.sqrt(sig2), 0.0), DT)
    del idx
    print(f"[lc] R_obs {R_obs:.0f} Mpc/h (f_obs {f_obs:.4f}); gbar(r) at r = 0.1/0.5/0.9 R_obs: "
          + " ".join(f"{float(onp.interp(fr * R_obs, 0.5 * (edges[1:] + edges[:-1]), prof)):.3f}" for fr in (0.1, 0.5, 0.9))
          + f"  ({time.time() - t0:.0f}s)", flush=True)

    # ---- truth, mock, ABSOLUTE checks (CLAUDE.md READ FIRST)
    eps_true = jax.random.normal(jax.random.PRNGKey(seed), shape, DT)
    g_true, m_true = Mdl["forward"](eps_true)
    dL_true = Mdl["ics"](eps_true)[0]
    pk = M.gf.load_pk()
    x8 = K * 8.0
    W8 = onp.where(x8 > 1e-8, 3 * (onp.sin(x8) - x8 * onp.cos(x8)) / onp.where(x8 > 1e-8, x8, 1) ** 3, 1.0)
    Pk = onp.where(K > 0, pk(onp.where(K > 0, K, 1.0)), 0.0).astype(onp.float32)
    s8_exp = float(onp.sqrt((wH * Pk * W8 ** 2).sum() / (N * DX ** 3)))
    s8 = float(onp.sqrt((wH * onp.abs(onp.asarray(rf(dL_true))) ** 2 * W8 ** 2).sum()) / N)
    dm = onp.asarray(m_true)[mask] - 1.0
    skew = float(((dm - dm.mean()) ** 3).mean() / dm.std() ** 3)
    print(f"[calib] truth sigma_8 {s8:.4f} (expected {s8_exp:.4f}); lightcone matter in the observed region: "
          f"sigma {dm.std():.3f} skew {skew:+.2f} max {dm.max():.0f}", flush=True)
    assert 0.9 < s8 / s8_exp < 1.1 and skew > 1.0, "miscalibrated or linear mock"
    noise = onp.random.default_rng(12345).standard_normal(size=shape, dtype=onp.float32) * onp.sqrt(sig2)
    del sig2
    d = jnp.asarray(onp.asarray(g_true) + noise, DT)
    del noise
    Dh = rf(winv * d)                                             # whitened data
    d_host = onp.asarray(d)                                       # raw data, for the movie panels
    del d
    g_true, m_true, dL_true = onp.asarray(g_true), onp.asarray(m_true), onp.asarray(dL_true)   # host

    # ---- whitened response per |k| shell (window absorbed): the Wiener CR start and the Fisher
    n_bins = 30
    kb = onp.geomspace(K[K > 0].min() * 0.999, K.max() * 1.001, n_bins + 1)
    ki = onp.clip(onp.digitize(K, kb) - 1, 0, n_bins - 1).astype(onp.int16)
    num = onp.zeros(n_bins); den = onp.zeros(n_bins)
    hh = []
    for g, eh in cal:
        gh = onp.asarray(rf(winv * jnp.asarray(g)))
        hh.append((gh, eh))
        num += onp.bincount(ki.ravel(), (wH * (gh * eh.conj()).real).ravel(), n_bins)
        den += onp.bincount(ki.ravel(), (wH * abs(eh) ** 2).ravel(), n_bins)
    Rk = num / onp.maximum(den, 1e-30)
    res = onp.zeros(n_bins); cnt = onp.zeros(n_bins)
    for gh, eh in hh:
        res += onp.bincount(ki.ravel(), (wH * abs(gh - Rk[ki] * eh) ** 2).ravel(), n_bins)
        cnt += onp.bincount(ki.ravel(), wH.ravel(), n_bins)
    Nres = res / onp.maximum(cnt, 1)
    del cal, hh
    Rg, Ng = Rk.astype(onp.float32)[ki], (Nres + N * f_obs).astype(onp.float32)[ki]
    den_g = N * Rg ** 2 + Ng
    wf_mean = onp.where(K > 0, (N * Rg / den_g) * onp.asarray(Dh), 0.0).astype(onp.complex64)
    wf_var = onp.where(K > 0, Ng / den_g, 1.0).astype(onp.float32)
    xi = onp.asarray(rf(jax.random.normal(jax.random.PRNGKey(4242 + 99), shape, DT)))
    e = irf(jnp.asarray((wf_mean + onp.sqrt(wf_var) * xi).astype(onp.complex64)))
    del wf_mean, wf_var, xi, den_g, Ng
    # F_obs: per-mode curvature of a footprint-localized probe (the calibrated response is the TRUE
    # one attenuated by f_obs); its k-diagonal average over the whole prior domain is f_obs F_obs
    F_obs = jnp.asarray(onp.where(K > 0, Rg ** 2 / f_obs ** 2, 0.0), DT)
    del Rg
    print("[lc] whitened response R_h(k) " + " ".join(f"{v:.2e}" for v in Rk[::5]) + " | footprint Fisher "
          + " ".join(f"{v:.2e}" for v in (Rk ** 2 / f_obs ** 2)[::5]) + f" | S/N {' '.join(f'{v:.2f}' for v in (N * Rk ** 2 / (Nres + N * f_obs))[::5])}",
          flush=True)

    # ---- multiscale taper (user defaults: Gaussian kernel, taper-matched mass)
    kernel = ENV.get("CH_KERNEL", "gauss")
    if ENV.get("LH_MODE", "hmc") == "anneal" and kernel == "gauss":
        # computed on the fly from |k| (six stored k-grids are 26 GB at 2048^2 x 512)
        class _LazyTapers:
            def __len__(self):
                return M.MSL.L_LEVELS

            def __getitem__(self, l):
                return onp.ones(K.shape, onp.float32) if l == 0 else MB.gauss_taper(K, 2 ** l * DX / onp.sqrt(12.0)).astype(onp.float32)
        W2 = _LazyTapers()
    else:
        W2 = [onp.asarray(a, onp.float32) for a in MB.level_tapers(kernel, (KX, KY, KZ), DX)]   # host: 6 k-grids
    sched = M.MSL.WeightSchedule(n_scale=n_scale)
    n_final = float(sched.n[-1])
    weights = lambda na: (onp.eye(M.MSL.L_LEVELS)[0] if na >= n_final else M.MSL.check_weights(sched(na)))
    taper = lambda w: jnp.asarray(sum(float(w[l]) * W2[l] for l in range(M.MSL.L_LEVELS) if float(w[l]) != 0.0), DT)
    _FT = {}
    FT_ = lambda: _FT.setdefault("v", MB.load_fisher_taper(onp.asarray(K)))        # lazily: 7 float64 k-grids
    # LH_FISHER=probe (default): this model's own level Fishers by Gauss-Newton shell probes at the start
    # (probe_fisher.py; whole-box probes through the whitening, so the window is included: the box-mean
    # curvature is f_obs F_obs). "calib": the old 3-draw response estimate x the RES=128 file ratio --
    # noisy, and the ratio does not transfer (it stalled the super-box chain and blew up the 2 Gpc anneal).
    probeF = None
    if ENV.get("LH_FISHER", "probe") == "probe" and ENV.get("LH_MODE", "hmc") != "anneal":
        from hyppm.lightcone import probe_fisher as PF
        fpath = out_dir / "probe_fisher.json"
        if fpath.exists():
            dd = json.load(open(fpath))
            cenF, FLv = onp.asarray(dd["centers"]), onp.asarray(dd["F"])
        else:
            Kh = onp.asarray(K)
            edgesF = [float(Kh[Kh > 0].min()) * 0.999, 0.025, 0.058, 0.133, 0.305, 0.701, float(Kh.max()) * 1.001]
            cenF, FLv = PF.level_fisher(lambda x: Mdl["forward"](x)[0], e, winv, W2, wH, Kh, edgesF, shape,
                                        log=lambda m_: print(m_, flush=True))
            json.dump(dict(centers=cenF.tolist(), F=FLv.tolist()), open(fpath, "w"))
        probeF = lambda w: jnp.asarray(PF.fisher_grid(cenF, FLv, onp.asarray(K), w), DT)
    ratio = lambda w: jnp.asarray(onp.clip(MB.fisher_of(FT_(), kernel, w) / onp.maximum(FT_()["exact"], 1e-12), 0.0, 1.0), DT)
    kmul = lambda v, a: irf(rf(v) * a)

    def make_mass(w):
        """(draw, velocity, kinetic) for the full update. diag: M(k) = 1 + f_obs F_obs(k) ratio.
        sandwich (PHASE_RESULTS sec 31): M = I + T W T, T = sqrt(F_obs ratio); exact draws, M^-1 by PCG
        with P^-1 = W (1 + F)^-1 W + (1 - W) and FIXED iteration counts (odd, deterministic velocity)."""
        Fw = probeF(w) / f_obs if probeF is not None else F_obs * ratio(w)   # footprint curvature
        if LH_MASS == "diag":
            Mk = 1.0 + f_obs * Fw
            draw = jax.jit(lambda k_: irf(jnp.sqrt(Mk) * rf(jax.random.normal(k_, shape, DT))))
            vel = jax.jit(lambda p: irf(rf(p) / Mk))
            return draw, vel, jax.jit(lambda p: 0.5 * jnp.sum(p * vel(p), dtype=jnp.float64)), None
        Th, Di = jnp.sqrt(Fw), 1.0 / (1.0 + Fw)
        apply_M = lambda v: v + kmul(Wj * kmul(v, Th), Th)
        Pinv = lambda r_: Wj * kmul(Wj * r_, Di) + (1.0 - Wj) * r_

        def pcg(b, n_it):
            z = Pinv(b)

            def body(i, c):
                x, r_, q, rz = c
                Mq = apply_M(q)
                dn = jnp.sum(q * Mq)
                al = jnp.where(dn > 0, rz / dn, 0.0)
                x, r_ = x + al * q, r_ - al * Mq
                z = Pinv(r_)
                rz2 = jnp.sum(r_ * z)
                return x, r_, z + jnp.where(rz > 0, rz2 / rz, 0.0) * q, rz2
            return jax.lax.fori_loop(0, n_it, body, (jnp.zeros_like(b), b, z, jnp.sum(b * z)))[0]

        def draw(k_):
            k1, k2 = jax.random.split(k_)
            return jax.random.normal(k1, shape, DT) + kmul(Wj * jax.random.normal(k2, shape, DT), Th)
        return (jax.jit(draw), jax.jit(lambda p: pcg(p, CG_V)), jax.jit(lambda p: 0.5 * jnp.sum(p * pcg(p, CG_K), dtype=jnp.float64)),
                (apply_M, pcg))

    def validate(ops):
        apply_M, pcg = ops
        u, v = (jax.random.normal(jax.random.PRNGKey(k_), shape, DT) for k_ in (1, 2))
        sym = abs(float(jnp.sum(u * apply_M(v)) - jnp.sum(apply_M(u) * v))) / abs(float(jnp.sum(u * apply_M(v))))
        p = draw(jax.random.PRNGKey(3))
        resid = {n_: float(jnp.linalg.norm(apply_M(jax.jit(lambda b: pcg(b, n_))(p)) - p) / jnp.linalg.norm(p))
                 for n_ in sorted({2, 5, 10, 20, 50, CG_V, CG_K})}
        chi2 = 2 * float(kinetic(p)) / N
        tv = time.time()
        jax.block_until_ready(velocity(p))
        tv = time.time() - tv
        print(f"[mass] sandwich: symmetry {sym:.1e}; PCG residual " + ", ".join(f"n={k_}: {v_:.1e}" for k_, v_ in resid.items())
              + f"; 2K/N {chi2:.4f} (expect 1 +- {onp.sqrt(2 / N):.4f}); velocity solve {tv:.2f}s", flush=True)

    def lik_and_ct(g, W):
        def lik(gg):
            rr = rf(winv * gg) - Dh
            return 0.5 / N * jnp.sum(wHj * W * jnp.abs(rr) ** 2, dtype=jnp.float64)
        return jax.value_and_grad(lik)(g)

    # U ~ 1e7: its reductions accumulate in float64, or dH is quantised at ~1 nat (float32 ulp at 1.4e7)
    def U_and_grad(e, W):
        g, m, cache = Mdl["forward"](e, keep=True)
        lk, gct = lik_and_ct(g, W)
        ge = Mdl["grad_through"](e, gct.astype(DT), cache)
        return float(0.5 * jnp.sum(e * e, dtype=jnp.float64) + lk), e + ge, g, m

    # ---- diagnostics: shells over the whole prior domain AND over the active region (Tukey-apodised
    # crop, CLAUDE.md: never an un-apodised crop), each for the state and the running mean
    Kj = jnp.asarray(K, DT)
    b_true = rf(dL_true)
    def shells(a, b, Kg, wg):
        out = []
        for lo, hi in zip(M.K_EDGES[:-1], M.K_EDGES[1:]):
            mk = ((Kg >= lo) & (Kg < hi)).astype(DT) * wg
            Pa, Pb, X = jnp.sum(mk * jnp.abs(a) ** 2), jnp.sum(mk * jnp.abs(b) ** 2), jnp.sum(mk * (a * jnp.conj(b)).real)
            out.append((float(X / jnp.sqrt(Pa * Pb)), float(jnp.sqrt(Pa / Pb))) if Pb > 0 and Pa > 0 else (0.0, 0.0))
        return out

    if ENV.get("LH_MODE", "hmc") == "anneal":
        return anneal(locals())
    ax_ = [onp.nonzero(act.any(axis=tuple(j for j in range(3) if j != a)))[0] for a in range(3)]
    sl = tuple(slice(int(a[0]), int(a[-1]) + 1) for a in ax_)
    cshape = tuple(s_.stop - s_.start for s_ in sl)
    tk = jnp.asarray(tukey(cshape[0])[:, None, None] * tukey(cshape[1])[None, :, None] * tukey(cshape[2])[None, None, :], DT)
    ck = M.kgrid(cshape, DX)
    Kc = jnp.asarray(onp.sqrt(ck[0] ** 2 + ck[1] ** 2 + ck[2] ** 2), DT)
    wHc = onp.full(Kc.shape, 2.0); wHc[..., 0] = 1.0
    if cshape[2] % 2 == 0:
        wHc[..., -1] = 1.0
    wHc = jnp.asarray(wHc, DT)
    crop = lambda f: jnp.fft.rfftn(f[sl] * tk)
    c_true = crop(dL_true)

    # ---- region x k-band posterior summary (PHASE_RESULTS sec 32's flexibility test): band-passed first and
    # second moments of eps, then per band of distance from the observed region, std/prior and r(mean, truth)
    from scipy.ndimage import distance_transform_edt
    dist = distance_transform_edt(~mask) * DX
    REG = [("obs", dist == 0), ("0-50", (dist > 0) & (dist <= 50)), ("50-100", (dist > 50) & (dist <= 100)),
           ("100-200", (dist > 100) & (dist <= 200)), (">200", dist > 200)]
    REG = [(n_, jnp.asarray(m_)) for n_, m_ in REG if m_.any()]
    del dist
    BANDS = [((Kj >= lo) & (Kj < hi)).astype(DT) for lo, hi in zip(M.K_EDGES[:-1], M.K_EDGES[1:])]
    var_prior = [float(jnp.sum(wHj * bm)) / N for bm in BANDS]
    t_band = [irf(rf(eps_true) * bm) for bm in BANDS]
    mom = dict(n=0, m1=None, m2=None)

    def accumulate(e):
        eh = rf(e)
        eb = jnp.stack([irf(eh * bm) for bm in BANDS])
        mom["m1"] = eb if mom["m1"] is None else mom["m1"] + eb
        mom["m2"] = eb * eb if mom["m2"] is None else mom["m2"] + eb * eb
        mom["n"] += 1

    def region_report():
        n_ = mom["n"]
        rows = {}
        for b, (lo, hi) in enumerate(zip(M.K_EDGES[:-1], M.K_EDGES[1:])):
            mb = mom["m1"][b] / n_
            vb = mom["m2"][b] / n_ - mb * mb
            for name, rm in REG:
                cnt = jnp.sum(rm)
                std = float(jnp.sqrt(jnp.sum(rm * vb) / cnt / var_prior[b]))
                X = jnp.sum(rm * mb * t_band[b]); Pm = jnp.sum(rm * mb * mb); Pt = jnp.sum(rm * t_band[b] ** 2)
                rows[f"{lo:.3f}-{hi:.3f}|{name}"] = dict(std_over_prior=std, r_mean_truth=float(X / jnp.sqrt(Pm * Pt + 1e-30)),
                                                          rms_mean_over_truth=float(jnp.sqrt(Pm / Pt)))
        return dict(n=n_, rows=rows)

    if ENV.get("LH_FISHER", "probe") == "fd":
        # the anneal's working preconditioner as the HMC mass: M = 1 + F_fd(k) T_w(k) (a box mean: / f_obs for
        # the sandwich's footprint curvature). make_mass reads probeF at call time.
        Fk_fd = fd_fisher(U_and_grad, e, K, irf, taper(onp.eye(len(W2))[0]), out_dir, t0)
        probeF = lambda w: Fk_fd * taper(w)
    rng = onp.random.default_rng(1000 + seed)
    n_acc, n_bacc = 0, 0
    w = weights(0)
    W = taper(w)
    draw, velocity, kinetic, ops = make_mass(w)
    if ops is not None:
        validate(ops)
    u, gU, g, m = U_and_grad(e, W)
    hist = []
    da = M.DualAveraging(eps_step)
    dab = M.DualAveraging(BLOCK_EPS0)
    eps_acc_max, eps_acc_max_b = eps_step, BLOCK_EPS0     # exploration caps: <= 2x the largest accepted step
    Uj = jnp.asarray(1.0 - mask, DT)                         # the unobserved cells (block update)
    w_restart, exact_from, frozen, recent = w, None, False, []
    mean_dL, mean_e, mean_e2, n_mean = None, None, None, 0
    W_ADAPT = M.W_ADAPT
    dL0 = Mdl["ics"](e)[0]
    print(f"[lc] start: U {u:.1f}  box r {' '.join(f'{t[0]:+.2f}' for t in shells(rf(dL0), b_true, Kj, wHj))}"
          f"  active r {' '.join(f'{t[0]:+.2f}' for t in shells(crop(dL0), c_true, Kc, wHc))} ({time.time() - t0:.0f}s)", flush=True)
    for it in range(1, n_iter + 1):
        block = BLOCK_EVERY > 0 and it % BLOCK_EVERY == 0
        if block:
            # HMC restricted to the unobserved cells: identity mass there (prior-level curvature), own step
            step = min(dab.eps_bar if frozen else dab.eps, 2.0 * eps_acc_max_b)
            p = Uj * jnp.asarray(rng.normal(size=shape), DT)
            vel = lambda p: Uj * p
            kin = lambda p: 0.5 * float(jnp.sum(Uj * p * p, dtype=jnp.float64))
            nl, force = BLOCK_NLEAP, (lambda gg: Uj * gg)
        else:
            step = min(da.eps_bar if frozen else da.eps, 2.0 * eps_acc_max)
            p = draw(jax.random.PRNGKey(int(rng.integers(2 ** 31))))
            vel = velocity
            kin = lambda p: float(kinetic(p))
            nl, force = n_leap, (lambda gg: gg)
        H0 = u + kin(p)
        e1, p1 = e, p - 0.5 * step * force(gU)
        for j in range(nl):
            e1 = e1 + step * vel(p1)
            u1, g1U, g1, m1 = U_and_grad(e1, W)
            if j < nl - 1:
                p1 = p1 - step * force(g1U)
        p1 = p1 - 0.5 * step * force(g1U)
        dH = u1 + kin(p1) - H0
        acc = bool(onp.isfinite(dH) and onp.log(rng.uniform()) < -dH)
        if acc:
            e, u, gU, g, m = e1, u1, g1U, g1, m1
            if block:
                n_bacc += 1
                eps_acc_max_b = max(eps_acc_max_b, step)
            else:
                n_acc += 1
                eps_acc_max = max(eps_acc_max, step)
        alpha = float(min(1.0, onp.exp(-dH))) if onp.isfinite(dH) else 0.0
        if block:
            if not frozen:
                dab.update(alpha)
        else:
            recent = (recent + [acc])[-25:]
            if not frozen:
                da.update(alpha)
                if exact_from is not None and it - exact_from >= W_ADAPT:
                    frozen = True
                    print(f"  steps frozen at {da.eps_bar:.4f} (full) / {dab.eps_bar:.4f} (block) after {W_ADAPT} "
                          f"exact-target iterations", flush=True)
            elif len(recent) == 25 and sum(recent) < 0.25 * 25:
                frozen = False
                da.restart(da.eps_bar, explore=2.0)
                exact_from = it
            w_new = weights(n_acc)
            if not onp.allclose(w_new, w):
                switch = (w_new[0] == 1.0 and w[0] != 1.0)
                if switch or float(onp.abs(w_new - w_restart).max()) > 0.2:
                    da.restart(da.eps_bar if da.t > 0 else da.eps, explore=2.0)
                    w_restart, frozen = w_new, False
                if switch:
                    exact_from = it
                    mean_dL, mean_e, mean_e2, n_mean = None, None, None, 0     # the posterior mean starts at the exact target
                    mom.update(n=0, m1=None, m2=None)
                w, W = w_new, taper(w_new)
                draw, velocity, kinetic, _ = make_mass(w)
                u, gU, g, m = U_and_grad(e, W)
        dL = Mdl["ics"](e)[0]
        mean_dL = dL if mean_dL is None else mean_dL + dL
        mean_e = e if mean_e is None else mean_e + e
        mean_e2 = e * e if mean_e2 is None else mean_e2 + e * e
        n_mean += 1
        accumulate(e)
        shb, sha = shells(rf(dL), b_true, Kj, wHj), shells(crop(dL), c_true, Kc, wHc)
        shm = shells(crop(mean_dL / n_mean), c_true, Kc, wHc)
        hist.append(dict(it=it, block=block, acc=acc, dH=float(dH), U=u, eps=step, n_acc=n_acc, n_bacc=n_bacc,
                         w=[float(v) for v in w], r_box=[t[0] for t in shb], A_box=[t[1] for t in shb],
                         r_act=[t[0] for t in sha], A_act=[t[1] for t in sha],
                         r_mean=[t[0] for t in shm], A_mean=[t[1] for t in shm], n_mean=n_mean,
                         exact=exact_from is not None, t=time.time() - t0))
        print(f"it {it}{'b' if block else ' '} acc {int(acc)} dH {float(dH):+.2f} U {u:.1f} eps {step:.4f}{'*' if frozen else ''} "
              f"n_acc {n_acc}/{n_bacc} | active r {' '.join(f'{t[0]:+.2f}' for t in sha)} | mean({n_mean}) sqrt(rA) "
              f"{' '.join(f'{onp.sqrt(max(t[0], 0) * t[1]):.2f}' for t in shm)} ({time.time() - t0:.0f}s)", flush=True)
        json.dump(hist, open(out_dir / "history.json", "w"))
        onp.save(out_dir / "state.npy", onp.asarray(e))
        if it % 10 == 0 or it == n_iter:
            rep_ = region_report()
            json.dump(rep_, open(out_dir / "regions.json", "w"), indent=1)
            print("  [regions] std/prior | r(mean,truth), bands low->high k: " + "; ".join(
                f"{nm}: " + " ".join(f"{rep_['rows'][f'{lo:.3f}-{hi:.3f}|{nm}']['std_over_prior']:.2f}|"
                                     f"{rep_['rows'][f'{lo:.3f}-{hi:.3f}|{nm}']['r_mean_truth']:+.2f}"
                                     for lo, hi in zip(M.K_EDGES[:-1], M.K_EDGES[1:])) for nm, _ in REG), flush=True)
            onp.savez(out_dir / "moments.npz", n=n_mean, mean_e=onp.asarray(mean_e / n_mean),
                      mean_e2=onp.asarray(mean_e2 / n_mean), mean_dL=onp.asarray(mean_dL / n_mean),
                      eps_true=onp.asarray(eps_true), mask=mask, r=r.astype(onp.float32), active=act)


def fd_fisher(U_and_grad, e, K, irf, W_exact, out_dir, t0):
    """Shell Fisher of the EXACT likelihood at e: unit random-phase probes per |k| shell, central
    differences of the likelihood gradient (the sec 27 recipe; cached as fisher_start.json). This is the
    full Hessian -- far from the optimum the nonlinear tracer's second-order term cancels most of the
    Gauss-Newton curvature (GN / this = 250 at k 0.025-0.058, 6e3 above k = 0.7 at the 2 Gpc Wiener start),
    and it is the curvature the working anneal preconditioner is built on. Returns F(k) on the rfft grid."""
    ip = lambda a, b: float(jnp.sum(a * b, dtype=jnp.float64))
    edges = [float(K[K > 0].min()) * 0.999, 0.025, 0.058, 0.133, 0.305, 0.701, float(K.max()) * 1.001]
    fpath = (out_dir if MAIN else out_dir.parent) / "fisher_start.json"      # every rank reads rank 0's cache
    if fpath.exists():
        fis = json.load(open(fpath))
    else:
        prng = onp.random.default_rng(42)
        fis = []
        h = float(ENV.get("LA_FISHER_H", 1e-2))
        for lo, hi in zip(edges[:-1], edges[1:]):
            mk = onp.asarray((K >= lo) & (K < hi))
            if not mk.any():                            # a shell with no modes (small boxes): 0/0 probe = NaN
                continue
            ph = onp.where(mk, onp.exp(2j * onp.pi * prng.random(K.shape)), 0.0)
            v = irf(jnp.asarray(ph))
            v = v / jnp.sqrt(ip(v, v))
            gp = U_and_grad(e + h * v, W_exact)[1] - (e + h * v)          # likelihood gradient only
            gm = U_and_grad(e - h * v, W_exact)[1] - (e - h * v)
            F = ip(v, gp - gm) / (2 * h)
            fis.append(dict(k_lo=lo, k_hi=hi, F=F))
            print(f"  [fisher] k [{lo:.4f}, {hi:.4f}): F = {F:.4e}  ({time.time() - t0:.0f}s)", flush=True)
        if MAIN:
            json.dump(fis, open(fpath, "w"), indent=1)
    cen = onp.array([onp.sqrt(f["k_lo"] * f["k_hi"]) for f in fis])
    Fv = onp.maximum(onp.array([f["F"] for f in fis]), 1e-8)
    Kc = onp.clip(K, cen[0], cen[-1])
    return jnp.asarray(onp.where(K > 0, onp.exp(onp.interp(onp.log(Kc), onp.log(cen), onp.log(Fv))), 0.0), DT)


def anneal(ctx):
    """MAP by the sec 27 recipe: preconditioned L-BFGS (two-loop, Armijo from lr0 = 1 in preconditioned
    units, history carried across stops) from the Wiener CR start, the multiscale Gaussian taper walked
    from coarse to exact in N_STOPS stops over RAMP_FRAC of the iterations. Preconditioner: the shell-wise
    likelihood Fisher measured with Rademacher probes AT THE START (truth-free), M = 1 + F(k) x taper ratio.
    Env: LA_ITERS (90), LA_STOPS (12), LA_RAMP (0.6), LA_MHIST (6), LA_RESUME (state .npy), LA_IT0."""
    c = ctx
    shape, N, K, wHj, rf, irf = c["shape"], c["N"], c["K"], c["wHj"], c["rf"], c["irf"]
    U_and_grad, weights, taper, ratio, t0 = c["U_and_grad"], c["weights"], c["taper"], c["ratio"], c["t0"]
    out_dir, tag = c["out_dir"], c["tag"]
    n_it = int(ENV.get("LA_ITERS", 90))
    n_stops = int(ENV.get("LA_STOPS", 12))
    ramp = float(ENV.get("LA_RAMP", 0.6))
    m_hist = int(ENV.get("LA_MHIST", 6))
    n_final = float(c["sched"].n[-1])
    stop_of = lambda it: min(n_stops, int(n_stops * it / max(1, ramp * n_it)))
    w_of = lambda st: weights(n_final * st / n_stops)
    ip = lambda a, b: float(jnp.sum(a * b, dtype=jnp.float64))
    e = c["e"]
    it0 = int(ENV.get("LA_IT0", 0))
    if ENV.get("LA_RESUME"):
        e = jnp.asarray(onp.load(ENV["LA_RESUME"]), DT)
        print(f"[anneal] resumed from {ENV['LA_RESUME']} at iteration {it0}", flush=True)

    if ENV.get("LA_SMOKE", "0") == "1":        # infrastructure smoke test: timing / memory only
        Fk = jnp.zeros(K.shape, DT)
        json.dump([], open(out_dir / "fisher_start.json", "w")) if MAIN and not (out_dir / "fisher_start.json").exists() else None
    else:
        Fk = fd_fisher(U_and_grad, e, K, irf, taper(onp.eye(len(c["W2"]))[0]), out_dir, t0)
    fis = json.load(open((out_dir if MAIN else out_dir.parent) / "fisher_start.json")) if MAIN else []
    # the taper factor of the preconditioner. "taper" (default here): M = 1 + F(k) T_w(k) -- the tapered
    # likelihood keeps a mode's LINEAR information in proportion to T_w, and on a Gpc lightcone the large
    # scales are linearly constrained (probe F = 734 at k < 0.025). "file": the RES=128 box's measured
    # F_T/F_exact (fisher_taper.json), which is ~5e-4 at EVERY k at the coarsest stop because in a 250 Mpc/h
    # box the large scales' information is nonlinear, from the small scales the taper removes -- carried
    # here it under-masses k < 0.05 by ~10^3 (first step: A = 7.9 in the lowest shell, r = 0.01).
    if ENV.get("LA_PRECOND", "taper") == "file":
        precond = lambda w: 1.0 + Fk * ratio(w)
    else:
        precond = lambda w: 1.0 + Fk * taper(w)

    # ---- six-panel movie frames (anneal_six_panel_render.py format): slabs through the observer plane (x-y,
    # radial LOS), 5 cells thick, downsampled 2x; IC / lightcone matter / model, data and truth galaxies
    # smoothed with the display taper x the current likelihood taper
    from hyppm.inference.heft_p3_1_map_improve import smoothstep_taper
    mdir = M.RUNS / f"ms_msl_movie_{tag}" / ("" if MAIN else f"rank{DI.RANK}")
    mdir.mkdir(parents=True, exist_ok=True)
    iz = shape[2] // 2
    def slab(a):
        a = onp.asarray(a, onp.float32)[:, :, iz - 2:iz + 3].mean(-1)
        return a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2).mean((1, 3))
    disp = jnp.asarray(smoothstep_taper(K, 0.6, 6.0), DT)
    six = dict(ic=[], dm=[], gsm=[], dsm=[], tsm=[])
    six_meta = []
    d_hat, t_hat = rf(jnp.asarray(c["d_host"])), rf(jnp.asarray(c["g_true"]))

    def snap(it, x, g, m, w, st, sh_, write):
        filt = disp * jnp.sqrt(taper(w))
        six["ic"].append(slab(c["Mdl"]["ics"](x)[0]))
        six["dm"].append(slab(m))
        six["gsm"].append(slab(irf(rf(g) * filt)))
        six["dsm"].append(slab(irf(d_hat * filt)))
        six["tsm"].append(slab(irf(t_hat * filt)))
        six_meta.append({"it": int(it), "s": 8.0, "k_max": 0.6, "cos": [t_[0] for t_ in sh_],
                         "headline": f"lightcone MAP anneal, 2x2x0.5 Gpc/h, FFT-free ICs   iteration {it}  (stop {st}/{n_stops})",
                         "kernel_text": ("likelihood: exact, every mode to Nyquist" if w[0] == 1.0 else
                                         r"multiscale likelihood;  weights $w_0\ldots w_5$ = " + " ".join(f"{v:.3f}" for v in w))})
        if write:
            onp.savez_compressed(mdir / "frames.npz", six_truth_ic=slab(c["dL_true"]), six_truth_dm=slab(c["m_true"]),
                                 **{f"six_{k}{i}": a for k in six for i, a in enumerate(six[k])})
            (mdir / "meta.json").write_text(json.dumps(
                {"boxsize": shape[0] * DX, "extent": [shape[0] * DX, shape[1] * DX], "dx": 2 * DX,
                 "slab": "x-y through the observer, radial LOS", "ylabel": r"$y \quad [h^{-1}\,\mathrm{Mpc}]$",
                 "k_edges": M.K_EDGES.tolist(), "param": "eps", "run_label": "lightcone MAP anneal, FFT-free ICs",
                 "meta": six_meta}))

    st = stop_of(it0)
    w = w_of(st)
    W, Mk = taper(w), precond(w)
    u, gU, g, m = U_and_grad(e, W)
    S, Y, RHO = [], [], []
    hist = []
    b_true = rf(c["dL_true"])
    Kj = c["Kj"]
    shells = lambda x: c["shells"](rf(c["Mdl"]["ics"](x)[0]), b_true, Kj, wHj)
    sh0 = shells(e)
    snap(it0 - 1, e, g, m, w, st, sh0, True)
    print(f"[anneal] start: stop {st}/{n_stops} U {u:.1f} r {' '.join(f'{t[0]:+.2f}' for t in sh0)} "
          f"({time.time() - t0:.0f}s)", flush=True)
    for it in range(it0, n_it):
        t_it = time.time()
        st_new = stop_of(it)
        if st_new != st:                                    # next stop: new objective, re-anchor (history kept)
            st, w = st_new, w_of(st_new)
            W, Mk = taper(w), precond(w)
            u, gU, g, m = U_and_grad(e, W)
        q = gU
        al = []
        for s_v, y_v, r_v in zip(reversed(S), reversed(Y), reversed(RHO)):
            a_ = r_v * ip(s_v, q); q = q - a_ * y_v; al.append(a_)
        z = irf(rf(q) / Mk)
        if Y:
            den = ip(Y[-1], irf(rf(Y[-1]) / Mk))
            gam = ip(S[-1], Y[-1]) / den if den > 0 else 1.0
            if gam > 0:
                z = z * gam
        for (s_v, y_v, r_v), a_ in zip(zip(S, Y, RHO), reversed(al)):
            b_ = r_v * ip(y_v, z); z = z + s_v * (a_ - b_)
        slope = -ip(gU, z)
        if slope >= 0:
            S, Y, RHO = [], [], []
            z = irf(rf(gU) / Mk); slope = -ip(gU, z)
        lr, ok = 1.0, False
        for _ in range(8):                                  # Armijo; the trial evaluates value AND gradient
            x_new = e - lr * z
            u_new, g_new, g1, m1 = U_and_grad(x_new, W)
            if onp.isfinite(u_new) and u_new <= u + 1e-4 * lr * slope:
                ok = True
                break
            lr *= 0.5
        if not ok:
            print(f"  it {it}: line search failed; history reset", flush=True)
            S, Y, RHO = [], [], []
            continue
        sv, yv = x_new - e, g_new - gU
        sy = ip(sv, yv)
        if sy > 1e-12 * onp.sqrt(max(ip(sv, sv) * ip(yv, yv), 1e-300)):
            S.append(sv); Y.append(yv); RHO.append(1.0 / sy)
            if len(S) > m_hist:
                S.pop(0); Y.pop(0); RHO.pop(0)
        e, u, gU, g, m = x_new, u_new, g_new, g1, m1
        sh_ = shells(e)
        hist.append(dict(it=it, stop=st, w=[float(v) for v in w], U=u, lr=lr, r=[t[0] for t in sh_], A=[t[1] for t in sh_],
                         t=time.time() - t0, t_it=time.time() - t_it))
        print(f"it {it} stop {st}/{n_stops} U {u:.1f} lr {lr:.3g} |hist| {len(S)} r {' '.join(f'{t[0]:+.2f}' for t in sh_)} "
              f"A {' '.join(f'{t[1]:.2f}' for t in sh_)} ({time.time() - t_it:.0f}s, total {time.time() - t0:.0f}s)", flush=True)
        json.dump(dict(fisher=fis, history=hist), open(out_dir / "anneal.json", "w"))
        snap(it, e, g, m, w, st, sh_, it % 5 == 0 or it == n_it - 1)
        onp.save(out_dir / "anneal_state.npy", onp.asarray(e))
        if it % 10 == 0 or it == n_it - 1:
            onp.save(out_dir / "anneal_dL.npy", onp.asarray(c["Mdl"]["ics"](e)[0]).astype(onp.float32))
            onp.save(out_dir / "anneal_g.npy", onp.asarray(g).astype(onp.float32))


if __name__ == "__main__" and sys.argv[1] == "run":
    _rd = RUNS / f"lightcone_hmc_mosaic_{sys.argv[8]}"
    pin_run(_rd / "pm_order.json", _rd.exists() and any(_rd.iterdir()), write=MAIN)
    run(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6]),
        float(sys.argv[7]), sys.argv[8])
