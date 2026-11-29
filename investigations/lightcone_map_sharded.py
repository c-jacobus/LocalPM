"""Slab-sharded lightcone MAP anneal: the validated LH_MODE=anneal recipe with NO replicated global field.

Each rank owns an x-slab of whole chunk columns (shard.SlabFrame) and evolves only those chunks; the model
(lightcone_hmc_mosaic.build(frame=...)) takes and returns owned slabs, with the halo exchange for its windows
and the fold-back of its deposits done inside. FFT-free chunked ICs (fftfree_ic_chunked.py): the only global
arrays are the L0 coarse grids, replicated and summed across ranks. Above the model every global-field
quantity is an owned x-slab or a k_y-slab of the spectrum (shard.DistFFT); sums are cross-rank reductions.
Noise (truth, calibration draws, Wiener CR) is BLOCK-KEYED -- one PRNG key per chunk core -- so the mock
and the start do not depend on the number of ranks.

Recipe -- ALL DEFAULTS; LIGHTCONE_MAP_RUNBOOK.md (repo root) records why each piece is there:
* LA_SCHED=tblur: PHASE_RESULTS sec 60's loop -- factor-6 smoothstep band, k_max k_cap/8 -> k_cap in 25 stops over
  LA_RAMP = 60%, cap and band 0.4 for the lightcone (sec 61); L-BFGS, Armijo from lr0 = 1, forward-only trials.
* LA_PRIOR=cr: prior 0.5 |x - xi|^2 centred on a DRAW (a zero-centred prior pulls unconstrained modes to zero);
  LA_XI_RESAMPLE=stop + LA_PCN_RHO=0.9 + LA_XI_KICK=fisher: the centre takes a pCN step every stop and the
  iterate is kicked by (xi' - xi) / (1 + F_k) inside the footprint, by the full offset outside.
* Mass 1 + F(k) from FD shell Fisher of the final objective at the window-aware Wiener CR start, refreshed at
  30% / 60% (LA_MASS_REFRESH), start shells above the refresh's range kept.
* LH_NBAR_MAP: a survey n_bar(x) (make_desi_nbar.py); LA_MODE=hmc: the HMC (run_hmc).
* Resumes by itself from the tag; stops before the Slurm end time (mass-refresh cost budgeted).

    python lightcone_map_sharded.py C B TAG        (env: LH_NCH, LH_NZ, LA_ITERS, LH_NBAR_MAP, LH_DIST=1, ...)
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp

os.environ["LH_IC"] = "fftfree"
os.environ.setdefault("LH_RECOMPUTE", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# 2026-10-22 (user: "periodic sub boxes are absolutely not acceptable"): the inference driver's tile is OPEN by default -- an
# 8-cell 2LPT ghost layer around the evolved window (chunk_hmc_mosaic.make_chunk G; gated vs the seamless truth in
# GRAVITY_SPLIT_RESULTS "The open tile BUILT"). CH_GHOST=0 restores the periodic local box; a run keeps the tile it started with
# (pm_order.json "ghost"). Must precede the import below (chunk_hmc_mosaic reads CH_GHOST at import).
# 2026-11-17 (user: "set ghost default to 16 at 512 and 8 at 256, same physical width in both"): the default is 31.25 Mpc/h in cells of
# this run's spacing with an 8-cell floor (16 / 8 / 8 at 512 / 256 / 128 per Gpc/h), was 8 cells. A stamped run keeps its own width (pin_run).
if "CH_GHOST" not in os.environ:
    _dx0 = float(os.environ.get("CH_DX", 1000.0 / 512))
    os.environ["CH_GHOST"], os.environ["CH_GHOST_DEFAULTED"] = str(max(8, int(4 * -(-31.25 // (4 * _dx0))))), "1"      # floor: 8 cells (128 per Gpc/h)
from hyppm.lightcone import lightcone_hmc_mosaic as LH
from hyppm.lightcone import prof as PF  # noqa: E402  (initialises jax.distributed if LH_DIST=1)
from hyppm.lightcone import dist as DI  # noqa: E402
from hyppm.lightcone import shard as SH  # noqa: E402
from hyppm.ic import fftfree_ic_chunked as FIC  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

M, DT, DX = LH.M, LH.DT, LH.DX
MAIN = DI.RANK == 0
K_EDGES = M.K_EDGES
TAPER_W = 6.0
from hyppm.inference.heft_p3_1_map_improve import smoothstep_taper  # noqa: E402
from hyppm.inference.ladder_schedule import kmax_for_ngrid  # noqa: E402
R_LEV = [2 ** l * DX / onp.sqrt(12.0) for l in range(6)]      # the Gaussian multiscale levels (ms_blur)
SCHED = os.environ.get("LA_SCHED", "tblur")                  # tblur: PHASE_RESULTS sec 60's loop; msl: the old
LS_FWD = os.environ.get("LA_LS", "fwd") == "fwd"             # forward-only line-search trials (LA_LS=grad: the old)


def log(*a):
    if MAIN:
        print(*a, flush=True)


def ar(x):
    """sum over ranks (scalar or array)."""
    x = onp.asarray(x, onp.float64)
    return DI.allreduce(x) if DI.NPROC > 1 else x


def armax(v):
    a = onp.zeros(DI.NPROC)
    a[DI.RANK] = v
    return float(ar(a).max())


def resolve_buffer(Barg, stamp, legacy):
    """The chunk's evolved buffer, PINNED per run (2026-11-14, user: "move to buffer=16"): a run keeps the buffer it was made with.
    Barg: an int (explicit), or "auto[:X]" -- new run -> 16 (the gated production minimum, CODE_AUDIT_2026-11-02.md addendum 2026-11-14),
    pre-existing unstamped run -> X (the value its launcher always passed). A stamped run uses its stamp; an explicit contradicting int is refused."""
    cur = json.load(open(stamp)) if stamp.exists() else {}
    auto = str(Barg).startswith("auto")
    if "buffer" in cur:
        B = int(cur["buffer"])
        if not auto and int(Barg) != B:
            raise SystemExit(f"buffer {Barg} given but {stamp.parent} was made with buffer {B} (stamped); use a new tag")
        return B, "stamped in this run"
    if auto:
        if legacy:
            assert ":" in str(Barg), f"{stamp.parent} predates the buffer stamp: give auto:<its old buffer> or the explicit value"
            return int(str(Barg).split(":")[1]), "run made before the buffer stamp -> its launcher's old value"
        return 16, "new run -> the production default 16"
    return int(Barg), "explicit"


def main(C, B, tag, seed=0):
    t0 = time.time()
    P, rank = DI.NPROC, DI.RANK
    # AUTO-RESUME (4-hour chunks): a run whose tag already has a saved state continues from it, whatever the
    # launching script does -- every rank reads rank 0's iteration counter, so the ranks cannot disagree
    _sd = M.RUNS / f"lightcone_map_sharded_{tag}" / "state"
    if not os.environ.get("LA_RESUME") and os.environ.get("LA_AUTORESUME", "1") == "1" and (_sd / "it_r0.json").exists():
        os.environ["LA_RESUME"] = str(_sd)
        os.environ["LA_IT0"] = str(json.load(open(_sd / "it_r0.json"))["it"])
    # N-body mass assignment: a run directory keeps the order it was started with (CIC since 2026-10-08; a directory
    # with saved state but no stamp predates the switches and keeps its old dynamics) -- lightcone_hmc_mosaic.pin_run
    _rd = M.RUNS / f"lightcone_map_sharded_{tag}"
    LH.pin_run(_rd / "pm_order.json", (_sd / "it_r0.json").exists() or (_rd / "hmc" / "hmc_state.json").exists()
                   or any(_rd.glob("setup_r*.npz")), write=DI.RANK == 0)
    _legacy = (_sd / "it_r0.json").exists() or (_rd / "hmc" / "hmc_state.json").exists() or any(_rd.glob("setup_r*.npz"))
    B, _why_b = resolve_buffer(B, _rd / "pm_order.json", _legacy)
    if DI.RANK == 0:
        if (_rd / "pm_order.json").exists():
            (_rd / "pm_order.json").write_text(json.dumps(dict(json.load(open(_rd / "pm_order.json")), buffer=B)))
        print(f"[pm] chunk buffer B = {B} -- {_why_b}", flush=True)
    NCH, NZA = LH.NCH, LH.NZA
    shape = (NCH * C, NCH * C, NZA * C)
    assert NCH % P == 0, "each rank owns whole chunk columns in x"
    nx, x0 = shape[0] // P, rank * (shape[0] // P)
    H = FIC.e1_for(B, LH.M.GHOST) + FIC.HF           # the IC windows' halo (grows with the open tile's ghost layer)
    frame = SH.SlabFrame(shape, x0, nx, H)
    Mdl = LH.build(C, B, seed, frame=frame)
    Mdl["G"]["K"] = Mdl["G"]["kvb"] = None    # light_global's GLOBAL k-grid: unused by this driver, not divided by the rank count
    # per-iteration time split (2026-11-18, multi-node production work): model forward / gradient calls timed at the dict entry, the
    # remainder of an iteration is the driver's own arithmetic (likelihood, L-BFGS, FFTs, diagnostics); logged as [map-time]
    MT_ = dict(fwd=0.0, nf=0, grad=0.0, ng=0)

    def _timed(fn, key):
        def w(*a, **k):
            _t = time.time()
            r = fn(*a, **k)
            jax.block_until_ready(r)
            MT_[key] += time.time() - _t
            MT_["n" + key[0]] += 1
            return r
        return w
    Mdl["forward"] = _timed(Mdl["forward"], "fwd")
    Mdl["grad_through"] = _timed(Mdl["grad_through"], "grad")
    # LA_DRIVER_DEV (2026-10-24): where the driver's own field arithmetic runs (likelihood, Gram matrix, leapfrog / mass
    # application, diagnostics). "cpu" (default; the 40 GB-era choice: keep GPU 0 free for its chunk's adjoint) = the CPU backend, every
    # FFT a host -> GPU -> host round trip; "gpu" (one process only) = GPU 0, the forward's output fields moved there once per call.
    # Measured reason (2026-10-24, HMC on 2 x 2 x 1 of C = 256): ~5 s of a 22.7 s gradient was this CPU / round-trip arithmetic.
    # (2026-11-18: also with several processes -- DistFFT keeps its input / output on each rank's GPU 0, the model folds its outputs on the
    # device by the frame's halo exchange and hands them over there)
    DRV_GPU = os.environ.get("LA_DRIVER_DEV", "cpu") == "gpu"
    if DRV_GPU:
        os.environ.setdefault("LH_OUT_GPU", "1")          # the forward's fields stay on GPU 0 when they are accumulated there (LH_PLC_DEV)
    if not DRV_GPU:
        jax.config.update("jax_default_device", jax.local_devices(backend="cpu")[0])
    FFT = SH.DistFFT(shape, nx, keep_gpu=DRV_GPU)
    _d0 = jax.local_devices()[0]
    on_drv = (lambda a: jax.device_put(a, _d0)) if DRV_GPU else (lambda a: a)

    class HStore:
        """the channels' whitened spectra rf(winv G_i), made on demand on the driver device; the first ones kept up to LA_H_GPU_GB,
        the rest recomputed when asked again (a transfer + one FFT) -- a list for profile_c (len, [i])."""
        def __init__(self, G):
            self.G, self.n = G, int(G.shape[0])
            per = float(onp.prod(shape)) * 8 / 2 ** 30 / 2
            self.keep = max(0, int(float(os.environ.get("LA_H_GPU_GB", 8)) // max(per, 1e-9)))
            self.c = {}

        def __len__(self):
            return self.n

        def __getitem__(self, i):
            if i in self.c:
                return self.c[i]
            h = jnp.asarray(rf(winvj * on_drv(self.G[i])))
            if len(self.c) < self.keep:
                self.c[i] = h
            return h

    def memprobe(tag):
        """LA_MEMPROBE=1: GPU 0's bytes in use and its largest live arrays (metadata only)."""
        if os.environ.get("LA_MEMPROBE") != "1":
            return
        st = _d0.memory_stats() or {}
        big = sorted(((a.nbytes, tuple(a.shape), str(a.dtype)) for a in jax.live_arrays() if _d0 in a.devices()), reverse=True)[:12]
        log(f"[memprobe] {tag}: GPU 0 in use {st.get('bytes_in_use', 0) / 2 ** 30:.2f} GiB (peak {st.get('peak_bytes_in_use', 0) / 2 ** 30:.2f}, "
            f"limit {st.get('bytes_limit', 0) / 2 ** 30:.2f}); largest: " + ", ".join(f"{s_} {b / 2 ** 30:.2f}" for b, s_, _ in big))
    rf, irf = FFT.rf, FFT.irf
    K, wH = FFT.kgrid(DX)
    wHj = jnp.asarray(wH)
    wH = onp.asarray(wHj)              # one buffer: the numpy view of the CPU array (memory audit item 8)
    HMC_MODE = os.environ.get("LA_MODE", "map") == "hmc"
    N = float(onp.prod(shape))
    # LA_STOCH_MAP=1 (opt-in, default OFF -- every existing run unchanged; SNAPSHOT_HALO_MAP.md "Round 2"): the MAP's
    # likelihood carries a MODEL-ERROR variance, per mode var_k = noise (1 + s(k)), s(k) the LA_STOCH_NOISE table
    # (P_stoch_over_noise per shell). The HMC's 7.16 term lives in U_joint only; with the tracer coefficients HELD the
    # MAP needs just the weight W / (1 + s) (the log-determinant is a constant). Also enters the Wiener start's noise.
    STOCH_MAP = None
    if os.environ.get("LA_STOCH_MAP", "0") == "1":
        _rows = json.load(open(os.environ["LA_STOCH_NOISE"]))["rows"]
        _kc = onp.array([onp.sqrt(r_["k_lo"] * r_["k_hi"]) for r_ in _rows])
        # s may be NEGATIVE: a sub-Poisson tracer's true residual is below the Poisson noise model (floor: var >= 0.1 noise)
        _sv = onp.array([max(float(r_["P_stoch_over_noise"]), -0.9) for r_ in _rows])
        STOCH_MAP = dict(kc=_kc, s=_sv)
        STOCH_MAP["inv"] = jnp.asarray(onp.where(K > 0, 1.0 / (1.0 + onp.interp(onp.log(onp.clip(K, _kc[0], _kc[-1])),
                                                                                 onp.log(_kc), _sv)), 1.0), DT)
    out_dir = M.RUNS / f"lightcone_map_sharded_{tag}"
    if MAIN:
        out_dir.mkdir(parents=True, exist_ok=True)
    log(f"[shard] {P} rank(s); box {shape} = {onp.asarray(shape) * DX} Mpc/h; rank 0 owns x [{x0}, {x0 + nx}) "
        f"+ halo {H}; {len(Mdl['chunks'])} chunks per rank; spectrum k_y-slab {FFT.ny}")

    # ---- owned-slab geometry: distance from the observer, the observed sphere
    obs = Mdl["obs"]
    xs = ((x0 + onp.arange(nx) + 0.5) * DX - obs[0]).astype(onp.float32)
    ys = ((onp.arange(shape[1]) + 0.5) * DX - obs[1]).astype(onp.float32)
    zs = ((onp.arange(shape[2]) + 0.5) * DX - obs[2]).astype(onp.float32)
    r = onp.sqrt(xs[:, None, None] ** 2 + ys[None, :, None] ** 2 + zs[None, None, :] ** 2)
    R_obs = float(os.environ.get("LH_ROBS", 0)) or 0.5 * NCH * C * DX
    mask = r <= R_obs
    # LH_NBAR_MAP: a survey selection -- the expected galaxy number density n_bar(x) [(h/Mpc)^3] on the GLOBAL cell
    # grid (a .npy of `shape`, observer at the box's own observer cell). The mask is n_bar > 0; the noise is
    # gbar(r) / (n_bar(x) dx^3) voxel by voxel (ATLAS's N^-1 = alpha N_ran: the footprint enters ONLY through N^-1).
    NBAR = None
    if os.environ.get("LH_NBAR_MAP"):
        NBAR = onp.load(os.environ["LH_NBAR_MAP"], mmap_mode="r")[x0:x0 + nx].astype(onp.float32)
        assert NBAR.shape == (nx,) + shape[1:], (NBAR.shape, shape)
        mask = NBAR > 0
    f_obs = float(ar(mask.sum())) / N
    # LH_DATA: REAL galaxy data -- 1 + delta_g on the same global grid (make_desi_bgs_data.py: N_g / lambda on the
    # footprint, 0 off it), with LH_NBAR_MAP = lambda / (kappa dx^3) as its noise. The data enter in the model's own
    # units, d(x) = gbar(r) (1 + delta_g), gbar(r) the model's expected abundance profile (the calibration draws).
    # There is no truth: the mock pipeline still runs on a PRIOR DRAW (the model's own absolute calibration checks
    # and the code paths that need a reference), but every 'truth' diagnostic is then against that draw.
    DATA, MOCK_RES, DCHK = None, None, None
    if os.environ.get("LH_DATA"):
        assert NBAR is not None, "LH_DATA needs LH_NBAR_MAP (its noise and footprint)"
        DATA = onp.load(os.environ["LH_DATA"], mmap_mode="r")[x0:x0 + nx].astype(onp.float32)
        assert DATA.shape == (nx,) + shape[1:], (DATA.shape, shape)

    def smooth_mask(m, R=25.0):
        """the footprint indicator smoothed over R Mpc/h: a Gaussian on the halo-extended owned slab (the halo,
        105 cells = 205 Mpc/h, covers the kernel's 4 sigma), cropped back -- exact across ranks."""
        from scipy.ndimage import gaussian_filter
        assert 4 * R / DX <= frame.H, "smoothing reach beyond the halo"
        ext = frame.pre(m.astype(onp.float32))
        sm = gaussian_filter(ext, R / DX, mode="wrap")[frame.H:frame.H + nx]
        return onp.clip(sm, 0.0, 1.0).astype(onp.float32)

    # ---- block-keyed noise on the owned slab: one key per chunk core, independent of the decomposition
    def noise(s):
        base = jax.random.PRNGKey(s)
        out = onp.empty((nx,) + shape[1:], onp.float32)
        for cx in range(x0 // C, (x0 + nx) // C):
            for cy in range(shape[1] // C):
                for cz in range(shape[2] // C):
                    k_ = jax.random.fold_in(base, (cx * 4096 + cy) * 64 + cz)
                    out[cx * C - x0:(cx + 1) * C - x0, cy * C:(cy + 1) * C, cz * C:(cz + 1) * C] = \
                        onp.asarray(jax.random.normal(k_, (C, C, C), DT))
        return out
    fwd = lambda e: Mdl["forward"](jnp.asarray(e))

    # ---- the one-time setup (calibration, truth + mock, absolute checks, response, Wiener start) is cached
    # per rank; a resumed run (LA_RESUME) loads it instead of redoing ~4 forwards and a dozen global FFTs
    setup_f = out_dir / f"setup_r{rank}.npz"
    CACHE = None
    # an HMC chunk resuming its chain (hmc/hmc_state.json) is a resume too: before 2026-10-08 only the MAP's
    # state/it_r0.json triggered the cache, so every 4-hour HMC chunk redid the setup (~10 min on the DESI slab)
    _resumed = os.environ.get("LA_RESUME") or (HMC_MODE and (out_dir / "hmc" / "hmc_state.json").exists())
    if _resumed and os.environ.get("LA_SETUP_CACHE", "1") == "1" and setup_f.exists():
        CACHE = dict(onp.load(setup_f))
        winv, Dh, d_hat, b_true = CACHE["winv"], CACHE["Dh"], jnp.asarray(CACHE["d_hat"]), CACHE["b_true"]
        kb, e, g_true, dL_true = CACHE["kb"], None, None, None
        m_slab = CACHE["m_slab"] if "m_slab" in CACHE and CACHE["m_slab"].size else None   # size 0: none (real data)
        assert "xwf_hat" in CACHE or SCHED != "tblur", "setup cache predates the tblur loop: rerun with LA_SETUP_CACHE=0"
        xwf_hat, sg = CACHE.get("xwf_hat"), CACHE.get("sg")
        # the absolute calibration rule still applies to a cached mock: sigma_8 of the cached truth spectrum
        x8 = K * 8.0
        W8 = onp.where(x8 > 1e-8, 3 * (onp.sin(x8) - x8 * onp.cos(x8)) / onp.where(x8 > 1e-8, x8, 1) ** 3, 1.0).astype(onp.float32)
        pk = M.gf.load_pk()
        Pk = onp.where(K > 0, pk(onp.where(K > 0, K, 1.0)), 0.0).astype(onp.float32)
        s8_exp = float(onp.sqrt(ar((wH * Pk * W8 ** 2).sum()) / (N * DX ** 3)))
        s8 = float(onp.sqrt(ar((wH * onp.abs(b_true) ** 2 * W8 ** 2).sum())) / N)
        del x8, W8, Pk
        log(f"[calib] (cached setup) truth sigma_8 {s8:.4f} (expected {s8_exp:.4f}); evolved matter skew "
            f"{float(CACHE['skew']):+.2f} max {float(CACHE['dmax']):.0f}  ({time.time() - t0:.0f}s)")
        assert 0.9 < s8 / s8_exp < 1.1 and float(CACHE["skew"]) > 1.0, "miscalibrated or linear mock (cached)"
        if DATA is not None:
            log("[data] absolute check sqrt(P_data / P_mock) per shell (measured at setup, cached): "
                + (" ".join(f"{v:.2f}" for v in CACHE["data_check"]) if "data_check" in CACHE else "not in this cache"))
    else:
        # ---- calibration draws: the lightcone's expected abundance gbar(r) (data-independent)
        n_cal = int(os.environ.get("LH_NCAL", 3))
        edges = onp.linspace(0.0, armax(r.max()) * 1.0001, 81)
        idx = onp.clip(onp.digitize(r, edges) - 1, 0, len(edges) - 2).astype(onp.int16)
        s_ = onp.zeros(80); c_ = ar(onp.bincount(idx.ravel(), None, 80))
        cal_g = []
        for i in range(n_cal):
            g = onp.asarray(fwd(noise(4242 + i))[0])
            s_ = s_ + ar(onp.bincount(idx.ravel(), g.ravel(), 80))
            cal_g.append(g)
        prof = s_ / onp.maximum(c_, 1) / n_cal
        if os.environ.get("LA_GBAR_FLAT", "0") == "1":
            # opt-in (default OFF; SNAPSHOT_HALO_MAP.md): a SNAPSHOT has a uniform expected abundance -- replace the
            # lightcone's radial gbar(r) (in small shells it is 3 draws' cosmic variance: measured 0.38 vs 0.80) by
            # the footprint average of the calibration draws
            _m = mask.astype(onp.float64)
            _gm = float(ar(sum(float((g_ * _m).sum()) for g_ in cal_g))) / max(float(ar(_m.sum())) * n_cal, 1.0)
            prof = onp.full_like(prof, _gm)
        if os.environ.get("LA_GBAR_FIX"):
            # 7.25: an EXPLICIT abundance normalisation (default off). The data are scaled and whitened by gbar, and the
            # linear tracer coefficients are fit relative to it: holding coefficients fitted elsewhere (a bias scan) is
            # exact only at THAT run's gbar -- a gbar recomputed from the held coefficients' own draws rescales them.
            prof = onp.full_like(prof, float(os.environ["LA_GBAR_FIX"]))
        floor = 0.05 * float(prof[edges[1:] <= R_obs].max())
        if NBAR is None:
            sig2 = (onp.maximum(prof[idx], floor) / (M.N_BAR * DX ** 3)).astype(onp.float32)
        else:
            sig2 = (onp.maximum(prof[idx], floor) / (onp.maximum(NBAR, 1e-12) * DX ** 3)).astype(onp.float32)
        winv = onp.where(mask, 1.0 / onp.sqrt(sig2), 0.0).astype(onp.float32)
        # LH_NBAR_GEN (2026-10-19, DESI_BGSANY_2x2x1_MAP.md sec 11): a SECOND n_bar map used only to GENERATE the mock's noise.
        # Under an over-dispersion floor on LH_NBAR_MAP (the likelihood's noise) a twin drawn from the floored map carries
        # 2x the real data's whitened scatter (measured: std 1.04 vs 0.47) and over-fits noise the data do not have; the
        # faithful twin draws its noise at the raw (Poisson-level) n_eff and is whitened by the floored map, as the data are.
        sig2_gen = sig2
        if os.environ.get("LH_NBAR_GEN"):
            _ng = onp.load(os.environ["LH_NBAR_GEN"], mmap_mode="r")[x0:x0 + nx].astype(onp.float32)
            assert _ng.shape == (nx,) + shape[1:], (_ng.shape, shape)
            assert bool(((_ng > 0) == mask).all()), "LH_NBAR_GEN must have the footprint of LH_NBAR_MAP"
            sig2_gen = (onp.maximum(prof[idx], floor) / (onp.maximum(_ng, 1e-12) * DX ** 3)).astype(onp.float32)
            log(f"[lc] mock noise GENERATED from {os.environ['LH_NBAR_GEN']} (likelihood noise from LH_NBAR_MAP): median "
                f"generation / likelihood noise variance in the footprint {float(onp.median((sig2_gen / sig2)[mask])):.3f}")
            del _ng
        del idx
        log(f"[lc] R_obs {R_obs:.0f} Mpc/h (f_obs {f_obs:.4f}); gbar(r) at 0.1/0.5/0.9 R_obs: "
            + " ".join(f"{float(onp.interp(fr * R_obs, 0.5 * (edges[1:] + edges[:-1]), prof)):.3f}" for fr in (0.1, 0.5, 0.9))
            + f"  ({time.time() - t0:.0f}s)")

        # ---- truth, mock, ABSOLUTE checks (CLAUDE.md READ FIRST)
        eps_true = noise(seed)
        g_true, m_true = (onp.asarray(v) for v in fwd(eps_true))
        del eps_true                                       # dead from here (memory audit item 5)
        dL_true = onp.asarray(Mdl["last_dL"]())
        pk = M.gf.load_pk()
        x8 = K * 8.0
        W8 = onp.where(x8 > 1e-8, 3 * (onp.sin(x8) - x8 * onp.cos(x8)) / onp.where(x8 > 1e-8, x8, 1) ** 3, 1.0).astype(onp.float32)
        Pk = onp.where(K > 0, pk(onp.where(K > 0, K, 1.0)), 0.0).astype(onp.float32)
        s8_exp = float(onp.sqrt(ar((wH * Pk * W8 ** 2).sum()) / (N * DX ** 3)))
        b_true = rf(dL_true)
        s8 = float(onp.sqrt(ar((wH * onp.abs(onp.asarray(b_true)) ** 2 * W8 ** 2).sum())) / N)
        del x8, W8, Pk
        if os.environ.get("LA_DIAG") == "truth":
            # REALISTIC_HALO_MODEL.md: the truth galaxy / matter fields of THIS tracer configuration on the block-keyed
            # truth noise (identical ICs across tracer configurations), for old-vs-new comparisons; then exit
            onp.savez(out_dir / f"truth_fields_r{rank}.npz", g=g_true.astype(onp.float32), m=m_true.astype(onp.float32),
                      dL=dL_true.astype(onp.float32), mask=mask, x0=x0, shape=onp.asarray(shape), obs=onp.asarray(obs))
            log(f"[diag] truth fields saved to {out_dir / f'truth_fields_r{rank}.npz'}  ({time.time() - t0:.0f}s)")
            return
        dm = m_true[mask] - 1.0
        n_m = float(ar(dm.size)); mu = float(ar(dm.sum())) / n_m
        var = float(ar(((dm - mu) ** 2).sum())) / n_m
        skew = float(ar(((dm - mu) ** 3).sum())) / n_m / var ** 1.5
        dmax = armax(dm.max())
        log(f"[calib] truth sigma_8 {s8:.4f} (expected {s8_exp:.4f}); lightcone matter in the observed region: "
            f"sigma {onp.sqrt(var):.3f} skew {skew:+.2f} max {dmax:.0f}")
        assert 0.9 < s8 / s8_exp < 1.1 and skew > 1.0, "miscalibrated or linear mock"
        del dm
        iz0 = shape[2] // 2
        m_slab = onp.array(m_true[:, :, iz0 - 2:iz0 + 3])          # the movie's true-matter panel (mid-z slab)
        del m_true
        nz_ = noise(12345)                                     # block-keyed: the data do not depend on the rank count
        if os.environ.get("LH_NOISE_CIC", "0") == "1":
            # LH_NOISE_CIC=1 (2026-10-19, DESI_BGSANY_2x2x1_MAP.md sec 13): the data's shot noise is CIC-DEPOSITED Poisson --
            # galaxies at continuous positions, each spread by the triangle kernel -- so its per-cell variance is (2/3)^3 = 0.30
            # of the nominal 1/(n dx^3) and its alias-summed power is prod_i (2 + cos k_i dx) / 3 (Jing 2005: C2 = 1 - 2/3
            # sin^2(k dx / 2) per axis; exact for positions uniform within cells). UNIT white noise filtered by the square root
            # of that spectrum has that covariance; it is scaled by sqrt(sig2_gen(x)) AFTERWARDS -- filtering the scaled field
            # leaks the enormous Gaussian values of sparse cells (n_eff -> 1e-12 outside the footprint, lambda ~ 1e-5 at its
            # edge) into their dense neighbours (measured: whitened std 1568 instead of 0.544). Without the filter the twin's
            # noise is white at the full Poisson variance: 3.4x the data's per-cell scatter, 1.05-1.2x its power in the band.
            NX_, NY_, NZ_ = shape
            _c = lambda kk: onp.sqrt((2.0 + onp.cos(kk * DX)) / 3.0).astype(onp.float32)
            _hx = _c(2 * onp.pi * onp.fft.fftfreq(NX_, DX))
            _hy = _c(2 * onp.pi * onp.fft.fftfreq(NY_, DX))[FFT.y0:FFT.y0 + FFT.ny]
            _hz = _c(2 * onp.pi * onp.fft.rfftfreq(NZ_, DX))
            nz_ = onp.asarray(irf(onp.asarray(rf(nz_)) * (_hx[:, None, None] * _hy[None, :, None] * _hz[None, None, :])))
            del _hx, _hy, _hz
        log(f"[lc] mock noise: unit-noise std in the footprint {float(onp.std(nz_[mask])):.3f} "
            f"(1.000 white, 0.544 CIC-deposited; LH_NOISE_CIC={os.environ.get('LH_NOISE_CIC', '0')})")
        nz_ = (nz_ * onp.sqrt(sig2_gen)).astype(onp.float32)
        d = g_true + nz_
        del nz_
        if DATA is not None:
            gbar_x = onp.where(mask, NBAR * DX ** 3 / onp.maximum(winv, 1e-30) ** 2, 0.0).astype(onp.float32)
            MOCK_RES = ((d - gbar_x) * mask).astype(onp.float32)     # the model's own mock, for the absolute check
            d = onp.where(mask, gbar_x * DATA, 0.0).astype(onp.float32)
            log(f"[data] REAL DATA from {os.environ['LH_DATA']}: 'truth' diagnostics below are against a PRIOR DRAW")
        del sig2, sig2_gen
        Dh = rf(winv * d)
        d_hat = jnp.asarray(rf(d))                             # the raw data's spectrum (movie panel)
        del d

        # ---- whitened response per |k| shell (window absorbed) -> the Wiener CR start
        n_bins = 30
        kmin = -armax(-float(K[K > 0].min())) if (K > 0).any() else 1e-3
        kb = onp.geomspace(kmin * 0.999, armax(K.max()) * 1.001, n_bins + 1)
        ki = onp.clip(onp.digitize(K, kb) - 1, 0, n_bins - 1).astype(onp.int16)
        num = onp.zeros(n_bins); den = onp.zeros(n_bins)
        cal_h = []
        for i, g in enumerate(cal_g):
            gh, eh = onp.asarray(rf(winv * g)), onp.asarray(rf(noise(4242 + i)))
            num += ar(onp.bincount(ki.ravel(), (wH * (gh * eh.conj()).real).ravel(), n_bins))
            den += ar(onp.bincount(ki.ravel(), (wH * abs(eh) ** 2).ravel(), n_bins))
            cal_h.append(gh)
        del cal_g
        Rk = num / onp.maximum(den, 1e-30)
        res = onp.zeros(n_bins); cnt = ar(onp.bincount(ki.ravel(), wH.ravel(), n_bins)) * len(cal_h)
        for i, gh in enumerate(cal_h):
            eh = onp.asarray(rf(noise(4242 + i)))
            res += ar(onp.bincount(ki.ravel(), (wH * abs(gh - Rk.astype(onp.float32)[ki] * eh) ** 2).ravel(), n_bins))
        del cal_h
        Nres = res / onp.maximum(cnt, 1)
        _s_kb = (onp.interp(onp.log(onp.sqrt(kb[1:] * kb[:-1]).clip(STOCH_MAP["kc"][0], STOCH_MAP["kc"][-1])),
                            onp.log(STOCH_MAP["kc"]), STOCH_MAP["s"]) if STOCH_MAP is not None else 0.0)
        Rg, Ng = Rk.astype(onp.float32)[ki], (Nres + N * f_obs * (1.0 + _s_kb)).astype(onp.float32)[ki]
        den_g = N * Rg ** 2 + Ng
        xi = onp.asarray(rf(noise(4242 + 99)))
        Dhn = onp.asarray(Dh)
        e = onp.asarray(irf(jnp.asarray(onp.where(K > 0, (N * Rg / den_g) * Dhn + onp.sqrt(Ng / den_g) * xi, 0.0).astype(onp.complex64))))
        # the Wiener mean and the constrained-realisation scale sqrt(g): the held modes of the tblur loop
        xwf_hat = onp.where(K > 0, (N * Rg / den_g) * Dhn, 0.0).astype(onp.complex64)
        sg = onp.where(K > 0, onp.sqrt(Ng / den_g), 0.0).astype(onp.float32)
        del Rg, Ng, den_g, xi, Dhn, ki
        log("[lc] whitened response R_h(k) " + " ".join(f"{v:.2e}" for v in Rk[::5])
            + f" | S/N {' '.join(f'{v:.2f}' for v in (N * Rk ** 2 / (Nres + N * f_obs))[::5])}  ({time.time() - t0:.0f}s)")

    # ---- likelihood (exact form: 0.5/N sum wH T |FFT(w g) - D|^2) and its analytic gradient in g
    Dhj = jnp.asarray(Dh)
    winvj = jnp.asarray(winv)
    winv = onp.asarray(winvj)          # one buffer (memory audit item 8)
    ipf = lambda a, b: float(ar(float(jnp.sum(jnp.asarray(a) * jnp.asarray(b), dtype=jnp.float64))))

    # ---- TRACER NUISANCES (REALISTIC_HALO_MODEL.md S2; LH_TRACER_BASIS / LH_TRACER_MATTER, default off). The model
    # returns channel fields G_i; the galaxy field is g = sum_i c_i G_i with c PROFILED at every evaluation: the
    # likelihood is quadratic in c, so c* solves (A + P) c = b + P c0 with A_ij = <H_i, H_j>_W, b_i = <H_i, D>_W
    # (H_i = F[winv G_i]), a Gaussian prior P = 1/LA_TRACER_PRIOR^2 about the reference c0 (galaxy hats 1, matter 0)
    # and c >= 0 (active set). By the envelope theorem the IC gradient of the profiled objective is the gradient at
    # fixed c*, so the adjoint is the old one with the level cotangents scaled by s_l = sum_j c_j B_j(l).
    # ---- PGD alpha (2026-11-02, user: "wire alpha into the profiled parameters"): the amplitude of the model's PGD displacement
    # (hyppm.gravity.pgd; LH_PGD, pinned per run) is a PROFILED scalar nuisance with a Gaussian prior N(alpha0, LA_PGD_PRIOR_SD):
    # U += 0.5 ((alpha - alpha0) / sd)^2, and after every accepted step alpha moves by one damped secant-Newton step on
    # dU/dalpha = the adjoint's last["g_pgd"] (the same cotangent as the IC gradient; no extra forward) + the prior's term,
    # curvature = the secant of the last two gradients (floored at the prior's 1/sd^2), |step| <= LA_PGD_STEP x alpha, alpha in
    # [0, LA_PGD_MAX]. The value is a runtime argument of the model (LH.PGD_ALPHA0, read at call time: no recompile), saved with
    # the state (state/pgd_alpha.json), resumed with it, logged per iteration (hist pgd_alpha / pgd_g). LA_PGD_PROFILE=0 holds it;
    # LA_PGD_START overrides the start. HMC holds it (sampling alpha is a later step). Prior-arbitrage check mandatory when it is
    # fitted (documentation/P3M_VS_PGD_2026-11-02.md sec 3).
    # 2026-11-06 (user: "port the gains to the mosaic and lightcone"): with LH_PGD_KIND=bank the amplitude is the GAIN VECTOR of the in-loop
    # k-shaped bank (lightcone_hmc_mosaic PGD_BANK; P3M_VS_PGD_2026-11-02.md sec 8). It is profiled under its CALIBRATED Gaussian prior
    # N(mu, C) read from LA_PGD_PRIOR = "<json>:<key>" (default results/pgdband_gain_prior.json:matter; galaxy_heft_potential for
    # potential-width HEFT -- the gains must be calibrated on the tracer they serve, sec 7.3): U += 0.5 (g - mu)' C^-1 (g - mu); one damped
    # Newton step per accepted step on dU/dg = last["g_pgd"] (vector) + C^-1 (g - mu), curvature C^-1 + a positive per-gain secant, each
    # component capped at LA_PGD_STEP x max(|g_j|, sd_j). No bounds (galaxy gains may be negative). The scalar kinds are unchanged.
    VEC = bool(Mdl.get("pgd", False)) and onp.ndim(getattr(LH, "PGD_ALPHA0", 0.0)) > 0
    if VEC:
        _pf, _pk = (os.environ.get("LA_PGD_PRIOR", str(Path(__file__).resolve().parents[1] / "results" / "pgdband_gain_prior.json") + ":matter").rsplit(":", 1))
        _pj = json.load(open(_pf))[_pk]
        _mu, _Cm = onp.asarray(_pj["mean"], onp.float64), onp.asarray(_pj["marg_cov"], onp.float64)
        assert _mu.shape == onp.shape(LH.PGD_ALPHA0), f"LA_PGD_PRIOR {_pf}:{_pk} has {len(_mu)} gains, the model's bank {onp.shape(LH.PGD_ALPHA0)}"
        PGD = dict(on=True, vec=True, profile=os.environ.get("LA_PGD_PROFILE", "1") == "1", alpha0=_mu, Pi=onp.linalg.inv(_Cm),
                   sdv=onp.sqrt(onp.diag(_Cm)), step_max=float(os.environ.get("LA_PGD_STEP", 0.3)), alpha=_mu.copy(), a_prev=None, g_prev=None,
                   g=onp.zeros_like(_mu), n_upd=0, prior_src=f"{_pf}:{_pk}")
    else:
        PGD = dict(on=bool(Mdl.get("pgd", False)), vec=False, profile=os.environ.get("LA_PGD_PROFILE", "1") == "1",
                   alpha0=float(getattr(LH, "PGD_ALPHA0", 0.0)), sd=float(os.environ.get("LA_PGD_PRIOR_SD", 0.03)),
                   amax=float(os.environ.get("LA_PGD_MAX", 0.15)), step_max=float(os.environ.get("LA_PGD_STEP", 0.3)),
                   alpha=float(getattr(LH, "PGD_ALPHA0", 0.0)), a_prev=None, g_prev=None, g=0.0, n_upd=0)
    pfmt = lambda v: (" ".join(f"{x:+.4f}" for x in onp.ravel(v)) if onp.ndim(v) else f"{float(v):.5f}")

    def pgd_prior():
        if not (PGD["on"] and PGD["profile"]):
            return 0.0
        if PGD["vec"]:
            d_ = PGD["alpha"] - PGD["alpha0"]
            return 0.5 * float(d_ @ PGD["Pi"] @ d_)
        return 0.5 * ((PGD["alpha"] - PGD["alpha0"]) / PGD["sd"]) ** 2

    def pgd_prior_grad(a_):
        if not PGD["profile"]:
            return 0.0 * onp.asarray(a_)
        return PGD["Pi"] @ (onp.asarray(a_) - PGD["alpha0"]) if PGD["vec"] else (a_ - PGD["alpha0"]) / PGD["sd"] ** 2

    def pgd_set(a, why=""):
        PGD["alpha"] = onp.asarray(a, onp.float64).copy() if PGD["vec"] else float(a)
        LH.PGD_ALPHA0 = PGD["alpha"].copy() if PGD["vec"] else float(a)     # the model reads it at call time
        if why:
            log(f"[pgd] {'gains' if PGD['vec'] else 'alpha'} = {pfmt(PGD['alpha'])} ({why})")

    def pgd_update(g_lik):
        """one damped secant-Newton step of alpha (or of the gain vector) on dU/dalpha; returns the step taken (None if held)."""
        if not (PGD["on"] and PGD["profile"]):
            return None
        if PGD["vec"]:
            a = PGD["alpha"].copy(); gl = onp.asarray(g_lik, onp.float64)
            H = PGD["Pi"].copy()
            if PGD["a_prev"] is not None:
                da_ = a - PGD["a_prev"]; ok_ = onp.abs(da_) > 1e-7
                sec = onp.where(ok_, (gl - PGD["g_prev"]) / onp.where(ok_, da_, 1.0), 0.0)
                H = H + onp.diag(onp.where(onp.isfinite(sec) & (sec > 0), sec, 0.0))
            step = -onp.linalg.solve(H, gl + PGD["Pi"] @ (a - PGD["alpha0"]))
            cap = PGD["step_max"] * onp.maximum(onp.abs(a), PGD["sdv"])
            step = onp.clip(step, -cap, cap)
            PGD["a_prev"], PGD["g_prev"], PGD["g"] = a, gl, gl
            pgd_set(a + step); PGD["n_upd"] += 1
            return float(onp.max(onp.abs(step) / onp.maximum(onp.abs(a), PGD["sdv"])))
        a = PGD["alpha"]
        g_tot = g_lik + (a - PGD["alpha0"]) / PGD["sd"] ** 2
        H = 1.0 / PGD["sd"] ** 2
        if PGD["a_prev"] is not None and abs(a - PGD["a_prev"]) > 1e-6:
            sec = (g_lik - PGD["g_prev"]) / (a - PGD["a_prev"])
            if onp.isfinite(sec) and sec > 0:
                H += sec
        da = -g_tot / H
        cap = PGD["step_max"] * max(a, 0.25 * max(PGD["alpha0"], 1e-3))
        da = float(onp.clip(da, -cap, cap))
        PGD["a_prev"], PGD["g_prev"], PGD["g"] = a, float(g_lik), float(g_lik)
        pgd_set(float(onp.clip(a + da, 0.0, PGD["amax"])))
        PGD["n_upd"] += 1
        return PGD["alpha"] - a

    def pgd_save(sd_):
        if PGD["vec"]:
            (sd_ / "pgd_alpha.json").write_text(json.dumps(dict(gains=PGD["alpha"].tolist(), g=onp.asarray(PGD["g"]).tolist(), n_upd=PGD["n_upd"],
                                                                 mu=PGD["alpha0"].tolist(), prior=PGD["prior_src"])))
            return
        (sd_ / "pgd_alpha.json").write_text(json.dumps(dict(alpha=PGD["alpha"], g=PGD["g"], n_upd=PGD["n_upd"], alpha0=PGD["alpha0"], sd=PGD["sd"])))

    TRC = dict(on=LH.NCHAN > 0, c=onp.asarray(LH.TRACER_C0, onp.float64),
               sig=float(os.environ.get("LA_TRACER_PRIOR", 0.5)), fixed=os.environ.get("LA_TRACER_FIXED", "0") == "1",
               # LA_TRACER_FROM: profile only from this fraction of the schedule on (default 0.6 = the end of the band
               # ramp); before it c = c0. MEASURED REASON (lcmap_1gpc_split, REALISTIC_HALO_MODEL.md 7.5): profiled from
               # the start, the modes above the band are held at a prior draw, the collapse channels decorrelate from
               # the data, the profile moves their weight onto O_1, and the IC gradient through them -- scaled by c --
               # weakens, so the small scales are never repaired (self-consistent mock: c -> 0 0 0 0 1.3 0.3 0.68
               # against c0 = 0.7 0.7 0.7 0.3 0.3 0.3 0 by k_max 0.23)
               frm=float(os.environ.get("LA_TRACER_FROM", 0.6)), frozen=False)
    if TRC["on"]:
        log(f"[tracer] {LH.NCHAN} channels ({LH.TRACER_NB} mass hats over levels {LH.M.LEVELS[0]}-{LH.M.LEVELS[-1]}"
            f"{' x (central, satellite: Gauss-Hermite FoG, alpha ' + str(LH.FOG_ALPHA) + ')' if LH.TRACER_SPLIT else ''}"
            f"{', + O_1 matter' if LH.TRACER_MAT else ''}); c0 {' '.join(f'{v:.2f}' for v in LH.TRACER_C0)}; coefficients "
            + ("FIXED at c0" if TRC["fixed"] else
               f"profiled, prior sd {os.environ.get('LA_TRACER_PRIOR_SD') or TRC['sig']} about c0, "
               + ("signed" if os.environ.get("LA_TRACER_NONNEG", "1") == "0" else "c >= 0")))

    def profile_c(H, W):
        if TRC["fixed"] and os.environ.get("LA_TRACER_C_HOLD"):     # 7.17: held coefficients -- skip the Gram matrix
            return onp.asarray([float(v) for v in os.environ["LA_TRACER_C_HOLD"].split(",")], onp.float64), 0.0
        n_ = len(H)
        A_, b_ = onp.zeros((n_, n_)), onp.zeros(n_)
        for i in range(n_):
            b_[i] = float(ar(float(jnp.sum(wHj * W * (H[i] * jnp.conj(Dhj)).real, dtype=jnp.float64)))) / N
            for j in range(i, n_):
                A_[i, j] = A_[j, i] = float(ar(float(jnp.sum(wHj * W * (H[i] * jnp.conj(H[j])).real, dtype=jnp.float64)))) / N
        c0 = onp.asarray(LH.TRACER_C0, onp.float64)
        if TRC["fixed"] or TRC["frozen"]:
            if os.environ.get("LA_TRACER_C_HOLD"):           # 7.15: a CALIBRATED coefficient vector, held
                return onp.asarray([float(v) for v in os.environ["LA_TRACER_C_HOLD"].split(",")], onp.float64), 0.0
            return c0, 0.0
        # LA_TRACER_PRIOR_SD (comma list, one per channel; 7.24): per-coefficient prior widths about c0 instead of the one
        # LA_TRACER_PRIOR; LA_TRACER_NONNEG=0 drops c >= 0 (HEFT's bias coefficients are signed). Defaults unchanged.
        _sd = os.environ.get("LA_TRACER_PRIOR_SD")
        Pm = (onp.diag(1.0 / onp.asarray([float(v) for v in _sd.split(",")]) ** 2) if _sd else onp.eye(n_) / TRC["sig"] ** 2)
        Q_, r_ = A_ + Pm, b_ + Pm @ c0
        # HEFT O_1 coefficient HELD at its reference (user 2026-10-28, SAMPLING_RESULTS 9.29: "make the first term = 1 the global
        # project default"; a free constant trades against the un-centred delta^2 / s^2 and opened an Omega_m - amplitude - bias
        # direction in the joint chains). Channels mode: channel 0 at c0[0] (= 1 by the LH_HEFT_C0 convention); split mode: both
        # O_1 channels (0 central, 5 satellite) at their c0 split, so a_1 + b_1 = c_1. LA_HEFT_FIX_C1=0: profile every coefficient.
        held = onp.zeros(n_, bool)
        if LH.HEFT and os.environ.get("LA_HEFT_FIX_C1", "1") == "1" and LH.HEFT_MODE in ("channels", "split"):
            held[[0] if LH.HEFT_MODE == "channels" else [0, 5]] = True
        c0_full = c0
        if held.any():                                          # condition on the held values: r_f - Q_fh c_h over the free set
            fr = ~held
            r_ = r_[fr] - Q_[onp.ix_(fr, held)] @ c0[held]
            Q_, Pm, c0, n_ = Q_[onp.ix_(fr, fr)], Pm[onp.ix_(fr, fr)], c0[fr], int(fr.sum())
        if os.environ.get("LA_TRACER_NONNEG", "1") == "0":
            c = onp.linalg.solve(Q_, r_)
            pen = 0.5 * float((c - c0) @ Pm @ (c - c0))
            if held.any():
                full = c0_full.copy(); full[~held] = c
                c = full
            return c, pen
        free = onp.ones(n_, bool)
        for _ in range(n_):                                     # active set for c >= 0 (n_ <= ~6)
            c = onp.zeros(n_)
            c[free] = onp.linalg.solve(Q_[onp.ix_(free, free)], r_[free])
            if (c >= 0).all():
                break
            free[onp.argmin(onp.where(free, c, onp.inf))] = False
        c = onp.maximum(c, 0.0)
        pen = 0.5 * float((c - c0) @ Pm @ (c - c0))
        if held.any():                                          # re-insert the held coefficients
            full = c0_full.copy(); full[~held] = c
            c = full
        return c, pen

    def U_only(x, W):
        """the objective alone (one forward); the state lets grad_of finish the gradient without a re-run."""
        x = jnp.asarray(x, DT)                                   # never let a float64 probe recompile the model
        if TRC["on"] and TRC["fixed"] and os.environ.get("LA_TRACER_C_HOLD"):
            # HELD coefficients (7.17): the channels' Gram matrix is never needed, so ONE global FFT of the combined field
            # instead of one per channel -- equal to the per-channel sum by linearity (float32 roundoff). Measured reason
            # (2026-10-16, BGS_ANY 2 x 2 x 1 hod run, 21 channels at 1024 x 1024 x 512): the 21 FFTs were most of a 325 s
            # objective evaluation.
            c, pc = profile_c(None, W)
            TRC["c"] = c
            if Mdl.get("combine") and os.environ.get("LA_COMBINE", "1") == "1":
                # 2026-10-16: S3 paints the combined field in each chunk (LH forward(cvec=)): one output field instead of
                # NCHAN = 21 on the GPU and the host (exact by linearity; LA_COMBINE=0 = the channel route)
                g, m_, cache = Mdl["forward"](x, keep=True, cvec=c)
                g = on_drv(g)
            else:
                G, m_, cache = Mdl["forward"](x, keep=True, channels=True)
                g = sum(float(c[i]) * on_drv(G[i]) for i in range(len(c)))     # one channel at a time on the driver device
                del G
            Rr = jnp.asarray(rf(winvj * g)) - Dhj
        elif TRC["on"]:
            G, m_, cache = Mdl["forward"](x, keep=True, channels=True)
            if DRV_GPU:
                # memory-aware (2026-10-27): the channel stack stays where the model left it (the host at production size); each
                # channel crosses to GPU 0 when its spectrum is needed, and the spectra stay on GPU 0 only within LA_H_GPU_GB
                # (the 5 x 2 GiB stack of a 2 x 2 x 1 Gpc/h plane ran GPU 0 out of memory, job 60225074). The residual comes from
                # the combined field (one more FFT): sum_i c_i H_i by linearity.
                H = HStore(G)
                c, pc = profile_c(H, W)
                TRC["c"] = c
                g = None
                for i in range(len(c)):
                    if float(c[i]) != 0.0:
                        gi = float(c[i]) * on_drv(G[i])
                        g = gi if g is None else g + gi
                g = jnp.zeros(shape, DT) if g is None else g
                Rr = jnp.asarray(rf(winvj * g)) - Dhj
                del G, H
            else:
                H = [jnp.asarray(rf(winvj * G[i])) for i in range(G.shape[0])]
                c, pc = profile_c(H, W)
                TRC["c"] = c
                g = sum(float(c[i]) * G[i] for i in range(len(c)))
                Rr = sum(float(c[i]) * H[i] for i in range(len(c))) - Dhj
                del G, H
        else:
            g, m_, cache = Mdl["forward"](x, keep=True)
            g = on_drv(g)
            Rr, c, pc = jnp.asarray(rf(winvj * g)) - Dhj, None, 0.0
        Wl = W * STOCH_MAP["inv"] if STOCH_MAP is not None else W
        lk = 0.5 / N * float(ar(float(jnp.sum(wHj * Wl * jnp.abs(Rr) ** 2, dtype=jnp.float64)))) + pc + pgd_prior()
        xj = jnp.asarray(x) - PR["xi"] if PR["xi"] is not None else jnp.asarray(x)
        return 0.5 * float(ar(float(jnp.sum(xj * xj, dtype=jnp.float64)))) + lk, (g, m_, cache, Rr, c)

    def grad_of(x, W, st):
        g, m_, cache, Rr, c = st
        Wl = W * STOCH_MAP["inv"] if STOCH_MAP is not None else W
        gct = winvj * jnp.asarray(irf(Wl * Rr))                  # d lik / d g (the rfft adjoint identity)
        ge = Mdl["grad_through"](jnp.asarray(x), gct, cache, **({} if c is None else dict(cvec=c.astype(onp.float32))))
        ge = on_drv(ge)                                          # LA_DRIVER_DEV=gpu: the model hands it back on the host
        return (jnp.asarray(x) - PR["xi"] if PR["xi"] is not None else jnp.asarray(x)) + jnp.asarray(ge), g, m_

    # ---- SAMPLED TRACER COEFFICIENTS (REALISTIC_HALO_MODEL.md 7.10; LA_TRACER_SAMPLE=1, the HMC). Profiling the
    # coefficients at a point estimate of the ICs lets them absorb reconstruction error (7.8: the low-mass weight moves
    # into the FoG-smeared satellite channel). In the sampler they are HMC coordinates theta with a PRIOR instead:
    #   per mass hat j: a_j = log(central + satellite) ~ N(log t0_j, LA_TP_AMP), phi_j = logit(satellite fraction)
    #   ~ N(logit f_j, LA_TP_FSAT) with f_j rising with halo mass (LA_TP_FSAT_LO -> LA_TP_FSAT_HI over the hats: satellites
    #   live in massive haloes -- both Abacus samples, 7.7, have f_sat 0.04-0.15 in the lowest hat); O_1: c_m ~ N(0, LA_TP_MAT).
    # and their own DENSE Fisher mass M_theta = J^T A J + diag(1/sd^2) (A = the channel Gram matrix of the likelihood,
    # J = dc/dtheta), measured during warm-up and frozen after it: they are constrained by ~10^7 modes, the phases by F ~ 1
    # each, so one leapfrog step size serves both only with that mass. The posterior, not the mass, does the penalising.
    TS = dict(on=TRC["on"] and os.environ.get("LA_TRACER_SAMPLE", "0") == "1")
    if TS["on"]:
        _nb, _spl, _mat = LH.TRACER_NB, LH.TRACER_SPLIT, LH.TRACER_MAT
        _c0 = onp.asarray(LH.TRACER_C0, onp.float64)
        _t0 = _c0[:_nb] + (_c0[_nb:2 * _nb] if _spl else 0.0)
        _amp, _fsw, _matw = (float(os.environ.get(k_, v_)) for k_, v_ in (("LA_TP_AMP", 0.7), ("LA_TP_FSAT", 1.0), ("LA_TP_MAT", 0.3)))
        _f = onp.linspace(float(os.environ.get("LA_TP_FSAT_LO", 0.10)), float(os.environ.get("LA_TP_FSAT_HI", 0.60)), _nb)
        TS["mu"] = onp.concatenate([onp.log(_t0)] + ([onp.log(_f / (1 - _f))] if _spl else []) + ([[0.0]] if _mat else []))
        TS["sd"] = onp.concatenate([onp.full(_nb, _amp)] + ([onp.full(_nb, _fsw)] if _spl else []) + ([[_matw]] if _mat else []))
        log(f"[tracer] coefficients SAMPLED: prior mu {' '.join(f'{v:.2f}' for v in TS['mu'])} sd {' '.join(f'{v:.2f}' for v in TS['sd'])}")

        def c_of(th):
            """theta -> (c, J = dc/dtheta)."""
            th = onp.asarray(th, onp.float64)
            nth, nc = len(th), len(_c0)
            J = onp.zeros((nc, nth))
            e = onp.exp(th[:_nb])
            if _spl:
                sg = 1.0 / (1.0 + onp.exp(-th[_nb:2 * _nb]))
                cen, sat = e * (1 - sg), e * sg
                c = onp.concatenate([cen, sat])
                for j in range(_nb):
                    J[j, j], J[_nb + j, j] = cen[j], sat[j]
                    J[j, _nb + j], J[_nb + j, _nb + j] = -e[j] * sg[j] * (1 - sg[j]), e[j] * sg[j] * (1 - sg[j])
            else:
                c = e.copy()
                J[onp.arange(_nb), onp.arange(_nb)] = e
            if _mat:
                c = onp.concatenate([c, th[-1:]])
                J[-1, -1] = 1.0
            return c, J

        # ---- LA_TRACER_PARAM=frac (7.13, the default): the physical constraints the 7.12 chain violated, by construction.
        #   galaxy SHARES per channel group from a softmax over (hat_1 .. hat_NB, O_1): every share >= 0, O_1 included
        #   (a population of field galaxies cannot be negative; Abacus true-IC fits give +0.22 / +0.53);
        #   satellite fractions RISING with halo mass: f_1 = s(phi_1), f_j = f_{j-1} + (1 - f_{j-1}) s(phi_j) (any HOD
        #   has N_sat / N_cen rising with M, and smoothing by the ~0.4-dex level-to-mass mixing preserves monotonicity);
        #   the TOTAL mean galaxy density fixed to the reference model's (the data's mean is an exact number): c_i =
        #   Ntot n_i / gch_i with gch_i the channel's mean in the footprint, measured once (ts_normalise) and frozen.
        # theta = (logit share hat_1 .. hat_NB relative to O_1, phi_1 .. phi_NB): 2 NB parameters.
        TS["param"] = os.environ.get("LA_TRACER_PARAM", "frac")
        if TS["param"] == "frac":
            assert _spl and _mat, "LA_TRACER_PARAM=frac needs LH_TRACER_SPLIT=1 and LH_TRACER_MATTER=1"
            _w_hat = float(os.environ.get("LA_TP_SHARE_HAT", 0.30))       # prior centre: share per hat
            _w_mat = float(os.environ.get("LA_TP_SHARE_MAT", 0.10))       # prior centre: O_1 share
            _f = onp.linspace(float(os.environ.get("LA_TP_FSAT_LO", 0.10)), float(os.environ.get("LA_TP_FSAT_HI", 0.60)), _nb)
            _inc = onp.concatenate([[_f[0]], (_f[1:] - _f[:-1]) / (1 - _f[:-1])])
            TS["mu"] = onp.concatenate([onp.full(_nb, onp.log(_w_hat / _w_mat)), onp.log(_inc / (1 - _inc))])
            TS["sd"] = onp.concatenate([onp.full(_nb, float(os.environ.get("LA_TP_SHARE_SD", 1.0))),
                                        onp.full(_nb, float(os.environ.get("LA_TP_FSAT", 1.0)))])
            TS["gch"], TS["Ntot"] = None, None
            sgm = lambda v: 1.0 / (1.0 + onp.exp(-v))

            def shares_of(th):
                th = onp.asarray(th, onp.float64)
                z = onp.concatenate([th[:_nb], [0.0]])
                W = onp.exp(z - z.max()); W = W / W.sum()
                f = onp.zeros(_nb)
                for j in range(_nb):
                    f[j] = sgm(th[_nb + j]) if j == 0 else f[j - 1] + (1 - f[j - 1]) * sgm(th[_nb + j])
                return onp.concatenate([W[:_nb] * (1 - f), W[:_nb] * f, W[-1:]]), W, f

            def c_frac(th):
                return TS["Ntot"] * shares_of(th)[0] / TS["gch"]

            def c_of(th):          # noqa: F811 -- the frac parametrisation replaces the amp one
                th = onp.asarray(th, onp.float64)
                c = c_frac(th)
                J = onp.zeros((len(c), len(th)))
                for i in range(len(th)):         # central differences in float64 (7 x 6, pure numpy: exact enough)
                    d = onp.zeros_like(th); d[i] = 1e-6
                    J[:, i] = (c_frac(th + d) - c_frac(th - d)) / 2e-6
                return c, J

            def ts_normalise(x_):
                """channel means in the footprint at x_ (once): the frozen normalisers of the fixed total density."""
                G_ = Mdl["forward"](jnp.asarray(x_, DT), channels=True)[0]
                nm_ = float(ar(float(onp.asarray(mask).sum())))
                TS["gch"] = onp.array([float(ar(float(onp.asarray(G_[i])[mask].sum(dtype=onp.float64)))) / nm_
                                       for i in range(G_.shape[0])])
                TS["Ntot"] = float(onp.asarray(_c0) @ TS["gch"])
                n0 = _c0 * TS["gch"] / TS["Ntot"]
                # prior CENTRE of the hat shares: the REFERENCE model's own shares (halo abundance falls steeply with mass,
                # so equal shares per hat are unphysical: they put c ~ 7 on the high-mass channel, 7.13), shifted by
                # LA_TP_SHARE_OFFSET in logit (a mock test must not centre the prior on its own truth)
                if os.environ.get("LA_TP_SHARE_FROM_REF", "1") == "1":
                    W0 = n0[:_nb] + n0[_nb:2 * _nb]
                    off = onp.asarray([float(v) for v in os.environ.get("LA_TP_SHARE_OFFSET", "0.4,-0.4,0.4").split(",")][:_nb])
                    TS["mu"][:_nb] = onp.log(W0 / n0[-1]) + off
                    log(f"[tracer] share prior centred on the reference shares + offset {off.tolist()}: mu "
                        + " ".join(f"{v:.2f}" for v in TS["mu"]))
                log(f"[tracer] frac normalisation: channel means {' '.join(f'{v:.4f}' for v in TS['gch'])}; total {TS['Ntot']:.4f}; "
                    f"TRUTH/reference shares {' '.join(f'{v:.3f}' for v in n0)}")
                return n0
        # ---- LA_TRACER_PARAM=hod (7.14): many hats (e.g. one per ladder level) driven by a FEW parameters describing the
        # distribution over halo mass, not per-bin values -- so no hat can trade weight with its neighbours:
        #   occupation shape relative to the reference model: W_l ~ R_l exp(a1 x_l + a2 x_l^2), x_l in [-1, 1] over the hats
        #   satellite fraction a rising logistic: f_l = s(b0 + e^beta x_l)   (slope >= 0 by construction)
        #   O_1 share: W_m ~ R_m e^{l_m}   (>= 0);  shares normalised, total mean density fixed (as frac)
        # theta = (a1, a2, b0, beta, l_m); theta = (0, 0, b0_ref, ., 0) is the reference shape.
        if TS["param"] == "hod":
            assert _spl and _mat, "LA_TRACER_PARAM=hod needs LH_TRACER_SPLIT=1 and LH_TRACER_MATTER=1"
            _xl = onp.linspace(-1.0, 1.0, _nb)
            _f0 = float(os.environ.get("LA_TP_F0", 0.15))
            TS["mu"] = onp.array([float(os.environ.get("LA_TP_A1", 0.5)), float(os.environ.get("LA_TP_A2", 0.0)),
                                  onp.log(_f0 / (1 - _f0)), onp.log(float(os.environ.get("LA_TP_FSLOPE", 2.0))),
                                  float(os.environ.get("LA_TP_LM", -0.5))])
            TS["sd"] = onp.array([float(v) for v in os.environ.get("LA_TP_HOD_SD", "1,1,1,1,1").split(",")])
            if os.environ.get("LA_TP_HOD_MU"):                  # 7.15: prior centred on the CALIBRATED theta
                TS["mu"] = onp.array([float(v) for v in os.environ["LA_TP_HOD_MU"].split(",")])
            TS["gch"], TS["Ntot"], TS["R"] = None, None, None
            sgm = lambda v: 1.0 / (1.0 + onp.exp(-v))

            def hod_shares(th):
                a1, a2, b0, be, lm = (float(v) for v in th)
                u = onp.concatenate([TS["R"][:_nb] * onp.exp(a1 * _xl + a2 * _xl ** 2), [TS["R"][-1] * onp.exp(lm)]])
                W = u / u.sum()
                f = sgm(b0 + onp.exp(be) * _xl)
                return onp.concatenate([W[:_nb] * (1 - f), W[:_nb] * f, W[-1:]]), W, f

            def c_hod(th):
                return TS["Ntot"] * hod_shares(th)[0] / TS["gch"]

            def c_of(th):          # noqa: F811
                th = onp.asarray(th, onp.float64)
                c = c_hod(th)
                J = onp.zeros((len(c), len(th)))
                for i in range(len(th)):
                    d = onp.zeros_like(th); d[i] = 1e-6
                    J[:, i] = (c_hod(th + d) - c_hod(th - d)) / 2e-6
                return c, J

            def ts_normalise(x_):          # noqa: F811
                G_ = Mdl["forward"](jnp.asarray(x_, DT), channels=True)[0]
                nm_ = float(ar(float(onp.asarray(mask).sum())))
                TS["gch"] = onp.array([float(ar(float(onp.asarray(G_[i])[mask].sum(dtype=onp.float64)))) / nm_
                                       for i in range(G_.shape[0])])
                TS["Ntot"] = float(onp.asarray(_c0) @ TS["gch"])
                n0 = _c0 * TS["gch"] / TS["Ntot"]
                TS["R"] = onp.concatenate([n0[:_nb] + n0[_nb:2 * _nb], n0[-1:]])     # reference shares (shape origin)
                log(f"[tracer] hod normalisation: total {TS['Ntot']:.4f}; reference hat shares "
                    + " ".join(f"{v:.3f}" for v in TS["R"][:_nb]) + f"; O_1 share {TS['R'][-1]:.3f}")
                return n0
        log(f"[tracer] parametrisation {TS['param']}; prior mu {' '.join(f'{v:.2f}' for v in TS['mu'])} "
            f"sd {' '.join(f'{v:.2f}' for v in TS['sd'])}")

    def stoch_setup():
        """7.16: load s(k) (LA_STOCH_NOISE json from LA_DIAG=stoch) onto this K grid; A_coll of the reference c."""
        if not os.environ.get("LA_STOCH_NOISE") or TS.get("gch") is None or TS.get("stoch_s") is not None:
            return
        rows_ = [r_ for r_ in json.load(open(os.environ["LA_STOCH_NOISE"]))["rows"] if r_["k_hi"] <= 0.61]
        kc_ = onp.array([onp.sqrt(r_["k_lo"] * r_["k_hi"]) for r_ in rows_])
        sv_ = onp.array([r_["P_stoch_over_noise"] for r_ in rows_])
        Kc = onp.clip(K, kc_[0], kc_[-1])
        TS["stoch_s"] = jnp.asarray(onp.where(K > 0, onp.interp(onp.log(Kc), onp.log(kc_), sv_), 0.0), DT)
        cref = (onp.asarray([float(v) for v in os.environ["LA_TRACER_C_HOLD"].split(",")]) if os.environ.get("LA_TRACER_C_HOLD")
                else onp.asarray(LH.TRACER_C0, onp.float64))
        TS["stoch_A0"] = float(cref[:LH.NGAL] @ TS["gch"][:LH.NGAL])
        log(f"[tracer] stochastic noise term ON: s(k) {' '.join(f'{v:.3f}' for v in sv_)} at k {' '.join(f'{v:.3f}' for v in kc_)}; "
            f"A_coll(c_ref) {TS['stoch_A0']:.4f}")

    def U_joint(x, th, W, want_A=False):
        stoch_setup()
        """U(x, theta) with the coefficients c(theta): prior on x + likelihood + prior on theta; also d lik / d c."""
        x = jnp.asarray(x, DT)
        G, m_, cache = Mdl["forward"](x, keep=True, channels=True)
        H = [jnp.asarray(rf(winvj * G[i])) for i in range(G.shape[0])]
        c, J = c_of(th)
        g = sum(float(c[i]) * G[i] for i in range(len(c)))
        Rr = sum(float(c[i]) * H[i] for i in range(len(c))) - Dhj
        gc = onp.array([float(ar(float(jnp.sum(wHj * W * (jnp.conj(Rr) * H[i]).real, dtype=jnp.float64)))) / N
                        for i in range(len(c))])
        A_ = None
        if want_A:
            A_ = onp.zeros((len(c), len(c)))
            for i in range(len(c)):
                for j in range(i, len(c)):
                    A_[i, j] = A_[j, i] = float(ar(float(jnp.sum(wHj * W * (H[i] * jnp.conj(H[j])).real, dtype=jnp.float64)))) / N
        TRC["c"] = c
        # LA_STOCH_NOISE (7.16): the stochastic power that unconstrained small-scale phases inject into the tracer field
        # (measured by LA_DIAG=stoch, in units of the noise per mode) enters the likelihood variance, scaled with the
        # squared collapse amplitude: var_k = noise (1 + lam s(k)), lam = (A_coll(c) / A_coll(c_ref))^2. Diagonal in k (the
        # footprint makes the true covariance non-diagonal; this carries the dominant effect). Both the quadratic and the
        # log-determinant terms, with their theta gradients through lam; the phase cotangent uses W / (1 + lam s).
        Weff, dLdlam_c = W, None
        if TS.get("stoch_s") is not None:
            ng_ = LH.NGAL
            Acoll = float(onp.asarray(c[:ng_]) @ TS["gch"][:ng_])
            lam = (Acoll / TS["stoch_A0"]) ** 2
            den = 1.0 + lam * TS["stoch_s"]
            Weff = W / den
            gc = onp.array([float(ar(float(jnp.sum(wHj * Weff * (jnp.conj(Rr) * H[i]).real, dtype=jnp.float64)))) / N
                            for i in range(len(c))])
            dLdlam = float(ar(float(jnp.sum(wHj * W * TS["stoch_s"] / den * (-0.5 / N * jnp.abs(Rr) ** 2 / den + 0.5 * f_obs),
                                            dtype=jnp.float64))))
            dlam_dc = onp.zeros(len(c))
            dlam_dc[:ng_] = 2.0 * lam / max(Acoll, 1e-30) * TS["gch"][:ng_]
            dLdlam_c = dLdlam * dlam_dc
        del G, H
        lk = 0.5 / N * float(ar(float(jnp.sum(wHj * Weff * jnp.abs(Rr) ** 2, dtype=jnp.float64))))
        if TS.get("stoch_s") is not None:
            lk += 0.5 * f_obs * float(ar(float(jnp.sum(wHj * W * jnp.log(den), dtype=jnp.float64))))
        sd_ = TS.get("sd_eff", TS["sd"])               # 7.14: the warm-up prior width (tight -> nominal)
        dth = (onp.asarray(th) - TS["mu"]) / sd_
        xj = jnp.asarray(x) - PR["xi"] if PR["xi"] is not None else jnp.asarray(x)
        u = 0.5 * float(ar(float(jnp.sum(xj * xj, dtype=jnp.float64)))) + lk + 0.5 * float(dth @ dth)
        gth = J.T @ (gc + (dLdlam_c if dLdlam_c is not None else 0.0)) + dth / sd_
        return u, (g, m_, cache, Rr, c, gth, J, A_, Weff)

    def grad_joint(x, W, st):
        g, m_, cache, Rr, c, gth, J, A_, Weff = st
        gct = winvj * jnp.asarray(irf(Weff * Rr))
        ge = Mdl["grad_through"](jnp.asarray(x), gct, cache, cvec=c.astype(onp.float32))
        return (jnp.asarray(x) - PR["xi"] if PR["xi"] is not None else jnp.asarray(x)) + jnp.asarray(ge), gth, g, m_

    # ---- the Gaussian prior on the white-noise coordinate. LA_PRIOR=zero: 0.5 |x|^2 -- every free mode the data
    # do not hold is pulled to ZERO (measured on the first tblur runs: outside the footprint the iterate carried
    # 0-12% of the prior power at k < 0.4, inside it 13% at 0.25-0.40 -- next to full-power held draws above 0.4).
    # LA_PRIOR=cr: 0.5 |x - xi|^2 with xi ONE fixed prior draw -- the optimisation form of a constrained
    # realisation (Hoffman-Ribak): where the likelihood says nothing the minimiser is xi itself (full prior power,
    # structure that varies freely with the draw), and ANY departure from the draw costs prior -- a phase rotation
    # too, which the zero-centred prior lets through free (sec 54's peak planting). The band anneal then acts on
    # the likelihood alone. The Hessian is unchanged (1 + F); the posterior-mean estimate is x - g xi.
    PRIOR = os.environ.get("LA_PRIOR", "cr")
    FREEZE = os.environ.get("LA_FREEZE", "slide" if PRIOR == "zero" else "none")
    assert PRIOR in ("zero", "cr") and FREEZE in ("slide", "none")
    # The unobserved / unconstrained modes must VARY FREELY -- neither zero nor frozen at the first guess (user,
    # 2026-09-30). LA_XI_RESAMPLE=stop (default): the prior's centre is REDRAWN at every schedule stop,
    # xi <- rho xi + sqrt(1 - rho^2) xi' (LA_PCN_RHO, 0 = fresh, as sec 60's held modes), and the iterate is moved
    # by g (xi_new - xi_old): a mode the data do not constrain (g ~ 1) jumps to the new draw, a constrained one
    # (g ~ 0) stays where the likelihood holds it. Deterministic in the stop index (block-keyed), so resumable.
    PR = {"xi": None, "n": 0}
    # the footprint weight for the prior-centre shift: 1 inside R_obs - 25 Mpc/h, cos^2 to 0 at R_obs + 25 Mpc/h
    _e0, _e1 = R_obs - 25.0, R_obs + 25.0
    W_FP = onp.where(r < _e0, 1.0, onp.where(r < _e1, onp.cos(0.5 * onp.pi * (r - _e0) / (_e1 - _e0)) ** 2, 0.0)).astype(onp.float32)
    if NBAR is not None:
        W_FP = smooth_mask(mask, 25.0)
    XI_RESAMPLE = os.environ.get("LA_XI_RESAMPLE", "stop") == "stop"
    PCN_RHO = float(os.environ.get("LA_PCN_RHO", 0.9))      # 0.9: a ~0.44 sigma pCN offset per stop, not a redraw
    XI_KICK = os.environ.get("LA_XI_KICK", "fisher")          # fisher: g_k = 1/(1+F_k) | band: redraw above the band
    # LA_FISHER_LOCAL=1 (opt-in, default OFF -- every existing run unchanged; SNAPSHOT_HALO_MAP.md): the shell probes of
    # the start Fisher and of the mass refresh are windowed by W_FP, so F_k (mass, and the kicks' g_k = 1/(1+F_k)) is
    # the in-footprint curvature, not the box average diluted by the footprint fraction (2026-10-05: ~8x at f = 1/8)
    FISHER_LOCAL = os.environ.get("LA_FISHER_LOCAL", "0") == "1"
    if PRIOR == "cr":
        _xi = noise(4242 + 99)                                   # the Wiener start's own draw (block-keyed)
        PR["xi"] = jnp.asarray(_xi)
        PR["xin"] = onp.asarray(PR["xi"])                      # one buffer, two views (memory audit item 8)
        g2xi = (sg ** 2 * onp.asarray(rf(_xi))).astype(onp.complex64)      # g xi: the draw's unconstrained part
        del _xi

    def xi_step(km=None, fresh_key=None):
        """advance the prior centre one stop; returns the iterate's real-space shift. fresh_key: an INDEPENDENT new
        centre noise(fresh_key) (rho = 0), for LA_BRANCH."""
        nonlocal g2xi
        if fresh_key is None:
            PR["n"] += 1
            new = (PCN_RHO * PR["xin"] + onp.sqrt(1.0 - PCN_RHO ** 2) * noise(7000 + PR["n"])).astype(onp.float32)
        else:
            new = noise(fresh_key).astype(onp.float32)
        g2new = (sg ** 2 * onp.asarray(rf(new))).astype(onp.complex64)
        # WINDOW-AWARE shift (sec 61.5's LA_HELD_WINDOW, for the prior centre): the Fourier-diagonal g is the
        # super-box AVERAGE -- small at low k because the footprint constrains those shells -- so a k-diagonal shift
        # moves the unobserved region by only g of the new draw and the old and new draws partly cancel (measured:
        # realisation A outside 0.50-0.70 at k < 0.13 after 30 its, against 1.0 with a fixed draw). Blend in real
        # space: the full new draw outside the footprint, g (xi_new - xi_old) inside, a cos^2 edge between.
        d_out = new - PR["xin"]
        if km is None:
            d_in = onp.asarray(irf(jnp.asarray((g2new - g2xi).astype(onp.complex64))))
        elif XI_KICK == "fisher":
            # MODE-WISE kick (user, 2026-09-30): the iterate moves by g_k (xi_new - xi_old) with g_k = 1 / (1 + F_k) the
            # posterior-variance fraction from the MEASURED (refreshed) likelihood Fisher -- constrained modes barely
            # move, unconstrained ones follow the offset -- in place of the Wiener filter's window-diluted g, whose
            # too-large in-footprint shift knocked the fit down at every stop (peaks planted, lcmap_nch2_cr_rsd)
            d_in = onp.asarray(irf(jnp.asarray((onp.asarray(rf(d_out)) / onp.asarray(MK["v"])).astype(onp.complex64))))
        else:
            # INSIDE the footprint only the modes the likelihood does not see at this stop (above the band) jump to
            # the new draw; the in-band ones are NOT shifted -- their prior centre moves and they relax toward it
            # only as far as the data allow. Shifting them by the box-averaged g knocked the fit down at every stop
            # and the optimiser rebuilt it with planted peaks (IC excess kurtosis 0.05 -> +42 once the band passed
            # k ~ 0.3, power 1.1-1.4x at 0.06-0.25; run lcmap_nch2_cr_rsd).
            hp = (1.0 - smoothstep_taper(K, km, TAPER_W)).astype(onp.float32)
            d_in = onp.asarray(irf(jnp.asarray((hp * onp.asarray(rf(d_out))).astype(onp.complex64))))
        shift_real = (W_FP * d_in + (1.0 - W_FP) * d_out).astype(onp.float32)
        PR["xi"], g2xi = jnp.asarray(new), g2new
        PR["xin"] = onp.asarray(PR["xi"])
        return shift_real

    def U_and_grad(x, W):
        u, st = U_only(x, W)
        gU, g, m_ = grad_of(x, W, st)
        return u, gU, g, m_

    taper = lambda w: jnp.asarray(sum(float(w[l]) * (1.0 if l == 0 else onp.exp(-(K * R_LEV[l]) ** 2))
                                      for l in range(6) if float(w[l]) != 0.0), DT)

    if os.environ.get("LA_CHECK", "0") == "1":
        # gate: the full objective's gradient (model adjoint + analytic likelihood gradient through the
        # distributed FFT) against a central finite difference along a block-keyed direction
        W1 = taper(onp.eye(6)[0])
        u0, g0, _, _ = U_and_grad(e, W1)
        v = noise(777)
        an = ipf(g0, v)
        for h in (1e-2, 3e-3):
            fd = (U_and_grad(e + h * v, W1)[0] - U_and_grad(e - h * v, W1)[0]) / (2 * h)
            log(f"[check] {P} rank(s): U0 {u0:.8e}; directional FD (h={h}) {fd:.8e}  adjoint {an:.8e}  rel {abs(fd - an) / abs(fd):.2e}")
        if getattr(LH, "HEFT", False):
            # REALISTIC_HALO_MODEL.md 7.23: the adjoint's d U / d (f_s, sigma_1) (Mdl["last"]["g_fog"], same cotangent as
            # the IC gradient) against central differences of U in the FoG parameters (LH.HEFT_FOG, a runtime argument)
            U_and_grad(e, W1)
            gf = onp.asarray(Mdl["last"]["g_fog"], onp.float64).copy()
            base = LH.HEFT_FOG.copy()
            _fpot = bool(getattr(LH, "FOG_POT", False))      # potential-width FoG (2026-11-09 default): HEFT_FOG = [unused, alpha]
            for k_, nm_ in (((1, "alpha (potential FoG)"),) if _fpot else ((0, "f_s"), (1, "sigma_1"))):
                if LH.HEFT_MODE == "split" and k_ == 0:
                    continue                                 # split: f_s lives in the linear coefficients
                for h in (1e-2, 3e-3):
                    hh = h * max(abs(float(base[k_])), 1.0) if k_ == 1 else h
                    LH.HEFT_FOG[k_] = base[k_] + hh; up = U_only(e, W1)[0]
                    LH.HEFT_FOG[k_] = base[k_] - hh; um = U_only(e, W1)[0]
                    LH.HEFT_FOG[:] = base
                    fd = (up - um) / (2 * hh)
                    log(f"[check-fog] {nm_} = {float(base[k_]):.4f} (mode {LH.HEFT_MODE}): FD (h={hh:.1e}) {fd:.8e}  adjoint "
                        f"{gf[k_]:.8e}  rel {abs(fd - gf[k_]) / max(abs(fd), 1e-30):.2e}")
        if PGD["on"] and PGD["vec"]:
            # the bank: every gain's adjoint d U / d g_j (+ the prior) against central differences of U (which includes the prior)
            a0_ = PGD["alpha"].copy(); U_and_grad(e, W1); ga = onp.asarray(Mdl["last"]["g_pgd"], onp.float64) + pgd_prior_grad(a0_)
            for j_ in range(len(a0_)):
                h = 1e-2
                ep_ = onp.zeros_like(a0_); ep_[j_] = h
                pgd_set(a0_ + ep_); up = U_only(e, W1)[0]
                pgd_set(a0_ - ep_); um = U_only(e, W1)[0]
                fd = (up - um) / (2 * h)
                log(f"[check-pgd] gain {j_} = {a0_[j_]:+.4f}: FD (h={h:.0e}) {fd:.8e}  adjoint + prior {ga[j_]:.8e}  rel {abs(fd - ga[j_]) / max(abs(fd), 1e-30):.2e}")
            pgd_set(a0_)
        elif PGD["on"]:
            # the adjoint's d U / d alpha (Mdl["last"]["g_pgd"], same cotangent as the IC gradient) + the prior's term against
            # central differences of U (which includes the prior) in alpha, at the current alpha and off it
            for a_ in (PGD["alpha"], PGD["alpha"] + 0.5 * PGD["alpha0"]):
                pgd_set(a_)
                U_and_grad(e, W1)
                ga = float(Mdl["last"]["g_pgd"]) + (a_ - PGD["alpha0"]) / PGD["sd"] ** 2 * (1.0 if PGD["profile"] else 0.0)
                for h in (2e-3, 1e-3):
                    pgd_set(a_ + h); up = U_only(e, W1)[0]
                    pgd_set(a_ - h); um = U_only(e, W1)[0]
                    pgd_set(a_)
                    fd = (up - um) / (2 * h)
                    log(f"[check-pgd] alpha = {a_:.4f}: FD (h={h:.0e}) {fd:.8e}  adjoint + prior {ga:.8e}  rel {abs(fd - ga) / max(abs(fd), 1e-30):.2e}")
            pgd_set(PGD["alpha"])
        if TS["on"]:
            if TS.get("param") in ("frac", "hod"):
                ts_normalise(e)
            # the JOINT (x, theta) gradient: theta off the prior mean so every Jacobian term is exercised
            th0 = TS["mu"] + 0.3 * TS["sd"] * onp.cos(onp.arange(len(TS["mu"])) + 1.0)
            uj, stj = U_joint(e, th0, W1)
            gxj, gthj, _, _ = grad_joint(e, W1, stj)
            an = ipf(gxj, v)
            for h in (1e-2, 3e-3):
                fd = (U_joint(e + h * v, th0, W1)[0] - U_joint(e - h * v, th0, W1)[0]) / (2 * h)
                log(f"[check-joint] x direction (h={h}): FD {fd:.8e} adjoint {an:.8e} rel {abs(fd - an) / abs(fd):.2e}")
            for i in range(len(th0)):
                h = 1e-3
                dt = onp.zeros_like(th0); dt[i] = h
                fd = (U_joint(e, th0 + dt, W1)[0] - U_joint(e, th0 - dt, W1)[0]) / (2 * h)
                log(f"[check-joint] theta[{i}]: FD {fd:.6e} analytic {gthj[i]:.6e} rel {abs(fd - gthj[i]) / max(abs(fd), 1e-12):.2e}")
        return

    # ---- finite-difference shell Fisher of the exact likelihood at the start (cached on rank 0's disk)
    fedges = [kb[0], 0.025, 0.058, 0.133, 0.305, 0.701, kb[-1]]
    fpath = out_dir / "fisher_start.json"

    def probe_phase(prng, mk):
        """where(mk, exp(2 pi i U), 0) as complex64 for U = prng.random(K.shape): the SAME draws and the same complex128
        arithmetic as one full-size call, slab by slab along axis 0 (no full float64 + complex128 temporaries; memory
        audit item 7). The stream is consumed in C order exactly as by prng.random(K.shape)."""
        out = onp.zeros(K.shape, onp.complex64)
        step = max(1, K.shape[0] // 16)
        for i in range(0, K.shape[0], step):
            u_ = prng.random((min(step, K.shape[0] - i),) + K.shape[1:])
            out[i:i + step] = onp.where(mk[i:i + step], onp.exp(2j * onp.pi * u_), 0.0).astype(onp.complex64)
        return out
    W1 = taper(onp.eye(6)[0])
    if os.environ.get("LA_SMOKE", "0") == "1" or HMC_MODE:
        # HMC uses its own level Fishers (run_hmc): the MAP start Fisher (7 gradients) is not computed there, and the
        # placeholder is never written to fisher_start.json (memory audit item 4)
        fis = [dict(k_lo=lo, k_hi=hi, F=1e-8) for lo, hi in zip(fedges[:-1], fedges[1:])]
    elif fpath.exists():
        fis = json.load(open(fpath))
    else:
        prng = onp.random.default_rng(42 + 17 * rank)
        fis, g0_f = [], None
        h = float(os.environ.get("LA_FISHER_H", 1e-2))
        for lo, hi in zip(fedges[:-1], fedges[1:]):
            mk = (K >= lo) & (K < hi)
            if ar(mk.sum()) == 0:
                continue
            v = jnp.asarray(irf(jnp.asarray(probe_phase(prng, mk))))
            if FISHER_LOCAL:                                   # opt-in (default off): probe INSIDE the footprint
                v = jnp.asarray(onp.asarray(v) * W_FP)
            v = (v / float(onp.sqrt(ipf(v, v)))).astype(DT)     # a numpy float64 scalar would promote the model to f64
            if g0_f is None:
                g0_f = U_and_grad(e, W1)[1] - jnp.asarray(e)       # one-sided differences: 7 gradients, not 12
            gp = U_and_grad(e + h * v, W1)[1] - (e + h * v)
            fis.append(dict(k_lo=float(lo), k_hi=float(hi), F=ipf(v, gp - g0_f) / h))
            log(f"  [fisher] k [{lo:.4f}, {hi:.4f}): F = {fis[-1]['F']:.4e}  ({time.time() - t0:.0f}s)")
        if MAIN:
            json.dump(fis, open(fpath, "w"), indent=1)
    # ROBUST (sec 60.5): a shell whose estimate is <= 0 (the Wiener start is locally non-convex at low density) is
    # DROPPED and interpolated from its positive neighbours -- clipping it sets mass ~ 1 exactly where the curvature
    # is large (measured: F = -62 in the lowest shell of the DESI-footprint slab's start)
    # ... except ABOVE the last positive shell, where a non-positive estimate is noise around ~0 curvature (the
    # data say nothing there): it is kept at ~0, never interpolated up from the shell below
    _last = max(i for i, f_ in enumerate(fis) if f_["F"] > 0)
    _pos = [f_ if i <= _last else dict(f_, F=1e-6) for i, f_ in enumerate(fis) if f_["F"] > 0 or i > _last]
    cen = onp.array([onp.sqrt(f_["k_lo"] * f_["k_hi"]) for f_ in _pos])
    Fv = onp.array([f_["F"] for f_ in _pos])
    if len(_pos) < len(fis):
        log(f"[fisher] dropped {len(fis) - len(_pos)} non-positive shell(s); interpolated from the positive ones")
    Fk = jnp.asarray(onp.where(K > 0, onp.exp(onp.interp(onp.log(onp.clip(K, cen[0], cen[-1])), onp.log(cen), onp.log(Fv))), 0.0), DT)
    precond = lambda w: 1.0 + Fk * taper(w)

    # ---- the anneal
    n_it = int(os.environ.get("LA_ITERS", 90)); n_stops = int(os.environ.get("LA_STOPS", 12))
    ramp = float(os.environ.get("LA_RAMP", 0.6)); m_hist = int(os.environ.get("LA_MHIST", 6))
    sched = M.MSL.WeightSchedule(n_scale=0.005)
    n_final = float(sched.n[-1])
    w_of = lambda st: onp.eye(6)[0] if st >= n_stops else M.MSL.check_weights(sched(n_final * st / n_stops))
    stop_of = lambda it: min(n_stops, int(n_stops * it / max(1, ramp * n_it)))
    b_true = jnp.asarray(b_true)
    kbin = jnp.asarray(onp.clip(onp.digitize(K, K_EDGES) - 1, -1, len(K_EDGES) - 2).astype(onp.int8))   # shell index

    # observed-region, narrow-shell r / A (sec 60's headline): whole-box shells average the observed sphere with
    # the unobserved corners. Both fields get the SAME radial apodisation (leakage is common-mode).
    NE = onp.array([0.0251, 0.0578, 0.0933, 0.1327, 0.18, 0.25, 0.3049, 0.40, 0.50, 0.60, 0.7014])
    Wd = onp.where(r < 0.9 * R_obs, 1.0, onp.where(r < R_obs, onp.cos(0.5 * onp.pi * (r - 0.9 * R_obs) / (0.1 * R_obs)) ** 2, 0.0)).astype(onp.float32)
    if NBAR is not None:
        Wd = (smooth_mask(mask, 25.0) * mask).astype(onp.float32)      # the footprint, apodised inward
    if dL_true is None:
        dL_true = onp.asarray(irf(b_true))
    bo_true = jnp.asarray(rf(dL_true * Wd))
    if DATA is not None:
        # fit quality without a truth: the model galaxy field against the DATA in the footprint, narrow shells
        gbar_x = onp.where(mask, NBAR * DX ** 3 / onp.maximum(onp.asarray(winv), 1e-30) ** 2, 0.0).astype(onp.float32)
        Dres_hat = jnp.asarray(rf(Wd * (onp.asarray(irf(d_hat)) - gbar_x)))
    nbin = jnp.asarray(onp.clip(onp.digitize(K, NE) - 1, -1, len(NE) - 2).astype(onp.int8))

    def data_shells(gf, ref=None):
        """per narrow shell: r and sqrt(P_g / P_data) of (field - gbar) against the data, footprint-apodised."""
        a = jnp.asarray(rf(Wd * (onp.asarray(gf) - gbar_x)))
        b = Dres_hat if ref is None else jnp.asarray(rf(Wd * ref))
        out = []
        for i in range(len(NE) - 1):
            mk = jnp.where(nbin == i, wHj, 0.0)
            Pa, Pb, X = (float(ar(float(jnp.sum(v, dtype=jnp.float64)))) for v in
                         (mk * jnp.abs(a) ** 2, mk * jnp.abs(b) ** 2, mk * (a * jnp.conj(b)).real))
            out.append((X / onp.sqrt(Pa * Pb), onp.sqrt(Pa / Pb)) if Pa > 0 and Pb > 0 else (0.0, 0.0))
        return out

    def data_diag(gf):
        if DATA is None:
            return {}
        dd = data_shells(gf)
        log("    data r " + " ".join(f"{t_[0]:+.2f}" for t_ in dd) + " | A " + " ".join(f"{t_[1]:.2f}" for t_ in dd)
            + "   (model galaxies vs DESI data, footprint)")
        return dict(data_r=[float(t_[0]) for t_ in dd], data_A=[float(t_[1]) for t_ in dd])

    def obs_shells(dL):
        a = jnp.asarray(rf(onp.asarray(dL) * Wd))
        out = []
        for i in range(len(NE) - 1):
            mk = jnp.where(nbin == i, wHj, 0.0)
            Pa, Pb, X = (float(ar(float(jnp.sum(v, dtype=jnp.float64)))) for v in
                         (mk * jnp.abs(a) ** 2, mk * jnp.abs(bo_true) ** 2, mk * (a * jnp.conj(bo_true)).real))
            out.append((X / onp.sqrt(Pa * Pb), onp.sqrt(Pa / Pb)) if Pa > 0 and Pb > 0 else (0.0, 0.0))
        return out

    def shells(dL):
        a = jnp.asarray(rf(dL))
        out = []
        for i in range(len(K_EDGES) - 1):
            mk = jnp.where(kbin == i, wHj, 0.0)
            Pa, Pb, X = (float(ar(float(jnp.sum(v, dtype=jnp.float64)))) for v in
                         (mk * jnp.abs(a) ** 2, mk * jnp.abs(b_true) ** 2, mk * (a * jnp.conj(b_true)).real))
            out.append((X / onp.sqrt(Pa * Pb), onp.sqrt(Pa / Pb)) if Pa > 0 and Pb > 0 else (0.0, 0.0))
        return out

    # six-panel frames (anneal_six_panel_render.py): mid-z slab of the observer plane, gathered on rank 0
    from hyppm.inference.heft_p3_1_map_improve import smoothstep_taper
    # LA_SNAP_ONLY=<name> (2026-11-02): no iterations -- one forward at the saved state and the start frame alone, written
    # to ms_msl_movie_<tag>_<name>/ (the run's own movie and state untouched); with LA_FRAME_DS=1 the delta_L and matter
    # slabs come at the native cell instead of the movie's 2 x 2 average (plot_bgsany_four_panel_zoom.py)
    SNAP_ONLY = os.environ.get("LA_SNAP_ONLY", "")
    FRAME_DS = int(os.environ.get("LA_FRAME_DS", 2))
    mdir = M.RUNS / (f"ms_msl_movie_{tag}_{SNAP_ONLY}" if SNAP_ONLY else f"ms_msl_movie_{tag}")
    if MAIN:
        mdir.mkdir(parents=True, exist_ok=True)
    iz = shape[2] // 2
    disp = jnp.asarray(smoothstep_taper(K, 0.6, 6.0), DT)
    t_hat = jnp.asarray(CACHE["t_hat"] if CACHE is not None else rf(g_true))
    six, six_meta = dict(ic=[], dm=[], gsm=[], dsm=[], tsm=[]), []
    hist0 = []
    if os.environ.get("LA_RESUME") and MAIN and (mdir / "frames.npz").exists() and not SNAP_ONLY:
        # a resumed run continues the movie and the history instead of restarting them
        _it0 = int(os.environ.get("LA_IT0", 0))
        _z, _m = onp.load(mdir / "frames.npz"), json.load(open(mdir / "meta.json"))["meta"]
        _keep = [i for i, m_ in enumerate(_m) if m_["it"] < _it0]
        for k_ in six:
            six[k_] = [_z[f"six_{k_}{i}"] for i in _keep]
        six_meta = [_m[i] for i in _keep]
        for f_ in sorted(mdir.glob("pending_*.json")):
            m_p = json.loads(f_.read_text())
            if six_meta and six_meta[-1]["it"] < m_p["it"] < _it0:
                zp = onp.load(str(f_)[:-5] + ".npz")
                for k_ in six:
                    six[k_].append(zp[k_])
                six_meta.append(m_p)
        if (out_dir / "anneal.json").exists():
            hist0 = [h_ for h_ in json.load(open(out_dir / "anneal.json"))["history"] if h_["it"] < _it0]
        log(f"[anneal] resume: kept {len(six_meta)} movie frames and {len(hist0)} history records")

    def gslab(a, ds=None):                                 # global mid-z slab, 5 cells thick, ds x downsampled
        ds = FRAME_DS if ds is None else ds
        loc = onp.asarray(a, onp.float32)[:, :, iz - 2:iz + 3].mean(-1)
        g2 = onp.zeros((shape[0], shape[1]), onp.float32)
        g2[x0:x0 + nx] = loc
        g2 = ar(g2).astype(onp.float32)
        return g2.reshape(shape[0] // ds, ds, shape[1] // ds, ds).mean((1, 3))

    def snap(it, x, g, m_, w, st, sh_, write):
        filt = None if GAL_NATIVE else (jnp.asarray(smoothstep_taper(K, st, TAPER_W), DT) if SCHED == "tblur"
                                        else disp * jnp.sqrt(taper(w)))       # only the blurred panels use it
        six["ic"].append(gslab(RB["dLx"] if (SCHED == "tblur" and PRIOR == "cr") else RB["dL"] if SCHED == "tblur" else Mdl["last_dL"]()))
        six["dm"].append(gslab(m_))
        if GAL_NATIVE:
            # the redshift-space galaxy field itself at the native cell, unblurred: the radial RSD and the FoG
            # (1.4-4.5 Mpc/h per level) point at the observer; the likelihood band would smear them away
            six["gsm"].append(gslab(g, 1))
            six["dsm"].append(GALN["d"])
            six["tsm"].append(GALN["t"])
        else:
            six["gsm"].append(gslab(irf(jnp.asarray(rf(g)) * filt)))
            six["dsm"].append(gslab(irf(d_hat * filt)))
            six["tsm"].append(gslab(irf(t_hat * filt)))
        six_meta.append({"it": int(it), "s": 8.0, "k_max": float(st) if SCHED == "tblur" else 0.6,
                         "cos": [float(t_[0]) for t_ in sh_],
                         "headline": f"lightcone MAP, {shape[0] * DX / 1000:.0f}x{shape[1] * DX / 1000:.0f}x{shape[2] * DX / 1000:g} "
                                     f"Gpc/h, {P} node(s), FFT-free ICs   iteration {it}  (stop {st}/{n_stops})",
                         "kernel_text": ("likelihood: exact, every mode to Nyquist" if w[0] == 1.0 else
                                         r"multiscale likelihood;  weights $w_0\ldots w_5$ = " + " ".join(f"{v:.3f}" for v in w))})
        if MAIN and not write:
            # between consolidated writes: this frame alone, so a chunk that stops here loses no frames
            onp.savez(mdir / f"pending_{int(it):05d}.npz", **{k: six[k][-1] for k in six})
            (mdir / f"pending_{int(it):05d}.json").write_text(json.dumps(six_meta[-1]))
        if write and MAIN:
            onp.savez_compressed(mdir / "frames.tmp.npz", six_truth_ic=six_truth_ic, six_truth_dm=six_truth_dm,
                                 **{f"six_{k}{i}": a for k in six for i, a in enumerate(six[k])})
            os.replace(mdir / "frames.tmp.npz", mdir / "frames.npz")
            for f_ in list(mdir.glob("pending_*")):
                f_.unlink()
            (mdir / "meta.json").write_text(json.dumps(
                {"boxsize": shape[0] * DX, "extent": [shape[0] * DX, shape[1] * DX], "dx": FRAME_DS * DX,
                 "slab": "x-y through the observer, radial LOS", "ylabel": r"$y \quad [h^{-1}\,\mathrm{Mpc}]$",
                 "k_edges": K_EDGES.tolist(), "param": "eps", "run_label": "sharded lightcone MAP, FFT-free ICs",
                 "meta": six_meta}))
    if DATA is not None and MOCK_RES is not None:
        # ABSOLUTE check (CLAUDE.md READ FIRST, for real data): the data's band power against the model's own mock
        # (prior draw + the same noise model) in the same footprint. Low k: (b_data / b_model)^2 of the tracer;
        # high k (noise-dominated): ~1 if the kappa-Poisson noise model is right. Neither is a ratio of the fit.
        cm = data_shells(gbar_x + MOCK_RES)
        DCHK = onp.asarray([1.0 / max(t_[1], 1e-30) for t_ in cm], onp.float64)
        log("[data] absolute check sqrt(P_data / P_mock) per shell: " + " ".join(f"{1.0 / max(t_[1], 1e-30):.2f}" for t_ in cm)
            + "  (shells " + " ".join(f"{v:.3f}" for v in NE) + ")")
        MOCK_RES = None
    six_truth_ic = CACHE["six_truth_ic"] if CACHE is not None else gslab(dL_true)
    if DATA is not None:
        six_truth_ic = onp.zeros_like(six_truth_ic)          # no truth: blank target IC / DM panels, data galaxies
        m_slab = None
    GAL_NATIVE = os.environ.get("LA_FRAME_GAL", "native") == "native"
    GALN = dict(d=gslab(irf(d_hat), 1), t=gslab(irf(t_hat), 1)) if GAL_NATIVE else {}
    six_truth_dm = gslab(onp.pad(m_slab, ((0, 0), (0, 0), (iz - 2, 0)))) if m_slab is not None else onp.zeros_like(six_truth_ic)
    if CACHE is None and os.environ.get("LA_SETUP_CACHE", "1") == "1":
        onp.savez(setup_f, winv=winv, Dh=onp.asarray(Dh), d_hat=onp.asarray(d_hat), b_true=onp.asarray(b_true),
                  t_hat=onp.asarray(t_hat), six_truth_ic=six_truth_ic, kb=kb, skew=skew, dmax=dmax, m_slab=(m_slab if m_slab is not None else onp.zeros(0, onp.float32)),
                  xwf_hat=xwf_hat, sg=sg, **({} if DCHK is None else dict(data_check=DCHK)))
        log(f"[setup] cached to {setup_f}  ({time.time() - t0:.0f}s)")
    del g_true, CACHE

    it0 = int(os.environ.get("LA_IT0", 0))
    if it0 >= n_it:
        log(f"[anneal] already complete ({it0} of {n_it} iterations)")
        return
    RB = {}
    if SCHED == "tblur":
        # PHASE_RESULTS sec 60 (lightcone_anneal_collapse.py): the band filter W = smoothstep(k_max, width 6)^2
        # walked k_cap/8 -> k_cap (k_Nyq/4) in 25 stops over 60% of the budget, then k_cap -> LA_KFINAL in
        # 24; a SLIDING, RESAMPLED FREEZE: modes above k_pin = min(k_max, LA_KPIN_CAP) held at a constrained
        # realisation x_WF + sqrt(g) xi with fresh xi at every stop; the mass is the start Fisher of the final
        # objective; reported: the Rao-Blackwellised estimate (held modes -> the Wiener mean)
        # sec 61: in the lightcone at n_bar = 3e-4 the freeze cap AND the band stop at 0.4 (freeing the weak
        # 0.5-0.6 modes lets the fit plant peaks; a band past the freeze scale makes fitted modes compensate for
        # the held draw). The periodic box at 3e-3 used cap 0.6 / band 1.2 -- set the cap from the density.
        K_FINAL, K_CAPPIN = float(os.environ.get("LA_KFINAL", 0.4)), float(os.environ.get("LA_KPIN_CAP", 0.4))
        k_cap = float(kmax_for_ngrid(shape[0], shape[0] * DX))
        N_ST, N_BAND = 25, 24

        def key_of(it):
            it = min(it, n_sched - 1)                       # iterations past the schedule stay at the final band
            u_ = it / max(n_sched - 1.0, 1.0)
            if u_ <= ramp:
                v_ = min(it / max(ramp * n_sched, 1.0), 1.0)
                q_ = onp.round(v_ * (N_ST - 1)) / (N_ST - 1)
                return k_cap * (1.0 + 7.0 * float(q_)) / 8.0
            v_ = (u_ - ramp) / (1.0 - ramp)
            j_ = int(onp.round(v_ * (N_BAND - 1)))
            return k_cap + (K_FINAL - k_cap) * (j_ / (N_BAND - 1.0))
        W_of = lambda km: jnp.asarray(smoothstep_taper(K, km, TAPER_W) ** 2, DT)
        pin_of = (lambda km: K > min(km, K_CAPPIN)) if FREEZE == "slide" else (lambda km: None)
        MK = {"v": 1.0 + Fk}
        M_of = lambda km: MK["v"]
        n_held = [it0 + 100 if it0 else 0]                  # a resumed run does not replay the first stops' draws
        n_sched = int(os.environ.get("LA_SCHED_ITERS", n_it))

        # ---- robust mass refresh (PHASE_RESULTS sec 60.5): the Wiener start sits in a non-convex region at low
        # density, so the start-measured shell Fisher is far too small in the mid shells and the loop gains
        # amplitude without phase once the band opens past ~0.35. Re-measure the FD shell Fisher of the FINAL
        # objective at the CURRENT iterate at LA_MASS_REFRESH fractions of the schedule; a shell whose estimate is
        # <= 0 keeps its previous positive value (never mass 1).
        REFRESH = sorted(float(v) for v in os.environ.get("LA_MASS_REFRESH", "0.3,0.6").split(",") if v)
        r_edges = onp.geomspace(float(kb[0]), 0.7, 13)
        r_cen = onp.sqrt(r_edges[:-1] * r_edges[1:])
        PREV = dict(zip(r_cen.tolist(), onp.exp(onp.interp(onp.log(onp.clip(r_cen, cen[0], cen[-1])), onp.log(cen), onp.log(Fv))).tolist()))

        def measure_mass(x_at, label):
            prng = onp.random.default_rng(4242)
            h = float(os.environ.get("LA_FISHER_H", 1e-2))
            cc_, ff_ = [], []
            xj = jnp.asarray(x_at)
            g0 = U_and_grad(xj, W1)[1] - xj                        # one-sided differences: 13 gradients, not 24
            for lo, hi, kc_ in zip(r_edges[:-1], r_edges[1:], r_cen.tolist()):
                mk = (K >= lo) & (K < hi) & (K <= K_CAPPIN)
                ph = probe_phase(prng, mk)                          # drawn for every shell: a fixed stream
                if ar(mk.sum()) == 0:
                    continue
                v = jnp.asarray(irf(jnp.asarray(ph)))
                if FISHER_LOCAL:                               # opt-in (default off): probe INSIDE the footprint
                    v = jnp.asarray(onp.asarray(v) * W_FP)
                v = (v / float(onp.sqrt(ipf(v, v)))).astype(DT)     # a numpy float64 scalar would promote the model to f64
                gp = U_and_grad(xj + h * v, W1)[1] - (xj + h * v)
                F = ipf(v, gp - g0) / h
                old = PREV[kc_]
                if F > 0:
                    PREV[kc_] = F
                cc_.append(kc_); ff_.append(PREV[kc_])
                log(f"  [mass] k [{lo:.4f}, {hi:.4f}): F at {label} = {F:10.4g}  (previous {old:10.4g}) -> {PREV[kc_]:10.4g}  ({time.time() - t0:.0f}s)")
            # ABOVE the refreshed range (probes stop at the cap) fall back to the start Fisher's own shells. A plain
            # log-log interpolation clamps F at the last refreshed value for every higher k -- F = 2.6 where the truth
            # is 0.5 (0.3-0.7) and 0.002 (above 0.7): mass 3.6 on every small-scale mode, which starved them and,
            # with the pCN kicks, left the small-scale iterate lagging its moving prior centre (kurtosis spikes to +23
            # right after the first refresh, lcmap_nch2_pcn)
            hi = [(c_, f_) for c_, f_ in zip(cen.tolist(), Fv.tolist()) if c_ > max(cc_)]
            cc_, ff_ = list(cc_) + [c_ for c_, _ in hi], list(ff_) + [f_ for _, f_ in hi]
            if MAIN:
                json.dump(dict(label=label, centers=cc_, F=ff_), open(out_dir / "mass_refresh.json", "w"))
            return mass_from(cc_, ff_)

        def mass_from(cc_, ff_):
            cc_, ff_ = onp.asarray(cc_), onp.maximum(onp.asarray(ff_), 1e-8)
            return 1.0 + jnp.asarray(onp.where(K > 0, onp.exp(onp.interp(onp.log(onp.clip(K, cc_[0], cc_[-1])), onp.log(cc_), onp.log(ff_))), 0.0), DT)

        def fresh_held():
            if PRIOR == "cr":
                return xwf_hat + g2xi                     # the run's one draw: held modes are not resampled
            n_held[0] += 1
            return xwf_hat + sg * onp.asarray(rf(noise(9000 + n_held[0])))

        def proj(q, pin_):
            if pin_ is None:
                return q
            return jnp.asarray(irf(jnp.asarray(onp.where(pin_, 0.0, onp.asarray(rf(q))).astype(onp.complex64))))

        def set_held(x, pin_, held_):
            return onp.asarray(irf(jnp.asarray(onp.where(pin_, held_, onp.asarray(rf(x))).astype(onp.complex64))))

        def rb_update(x, pin_):
            RB["dLx"] = onp.asarray(Mdl["last_dL"]())     # the REALISATION's own delta_L (the last forward's; a fresh
                                                          # array every forward, so a reference, not a copy: item 8)
            if PRIOR == "cr":
                x_rb = onp.asarray(irf(jnp.asarray((onp.asarray(rf(x)) - g2xi).astype(onp.complex64))))   # mean = x - g xi
            else:
                x_rb = set_held(x, pin_, xwf_hat)
            RB["dL"] = onp.asarray(Mdl["ics"](jnp.asarray(x_rb))[0])
            return RB["dL"]
        if os.environ.get("LA_RESUME") and (out_dir / "mass_refresh.json").exists():
            _mr = json.load(open(out_dir / "mass_refresh.json"))       # a resumed run reuses the last refreshed mass
            MK["v"] = mass_from(_mr["centers"], _mr["F"])
            PREV.update(dict(zip(_mr["centers"], _mr["F"])))
            # keep every refresh whose trigger iteration (the first it with it/(n-1) >= f) is AFTER the one already
            # measured -- `f > it0/(n-1)` dropped the refresh due exactly at the resume iteration (lcmap_desi_bgs_real)
            _done = int(str(_mr.get("label", "it -1")).split()[-1])
            REFRESH = [f_ for f_ in REFRESH if int(onp.ceil(f_ * max(n_sched - 1.0, 1.0) - 1e-9)) > _done]
            log(f"[anneal] mass: reusing the refresh measured at {_mr['label']}; remaining refreshes {REFRESH}")
        log(f"[anneal] tblur: k_max {k_cap / 8:.3f} -> {k_cap:.3f} (25 stops, {ramp:.0%}) -> {K_FINAL} (24 stops); "
            f"freeze cap {K_CAPPIN}; mass 1 + F_start")
    else:
        key_of = stop_of
        W_of = lambda st_: taper(w_of(st_))
        M_of = lambda st_: precond(w_of(st_))
        pin_of = lambda st_: None
        proj = lambda q, pin_: q
        rb_update = lambda x, pin_: Mdl["last_dL"]()
    # a resumed run starts at the PREVIOUS iteration's stop, so a stop change at it0 is replayed exactly as the
    # uninterrupted run made it (prior-centre step and all)
    st = key_of(it0 - 1 if (os.environ.get("LA_RESUME") and it0 > 0) else it0); w = w_of(st) if SCHED != "tblur" else onp.eye(6)[0]
    W, Mk, pin = W_of(st), M_of(st), pin_of(st)
    if os.environ.get("LA_RESUME"):
        _itj = Path(os.environ["LA_RESUME"]) / "it_r0.json"
        _par = json.load(open(_itj)).get("p") if _itj.exists() else None
        e = onp.load(Path(os.environ["LA_RESUME"]) / (f"state_r{rank}.npy" if _par is None else f"state_r{rank}_p{_par}.npy"))
        log(f"[anneal] resumed at iteration {it0}")
        if SCHED == "tblur" and PRIOR == "cr" and XI_RESAMPLE:
            n_st = sum(1 for i_ in range(1, it0) if key_of(i_) != key_of(i_ - 1))
            for _ in range(n_st):
                xi_step()                                # the centre only: the saved iterate already carries the shifts
            log(f"[anneal] prior centre replayed to stop {PR['n']}")
            if os.environ.get("LA_BRANCH"):
                # LA_BRANCH=b (opt-in, default OFF; SNAPSHOT_HALO_MAP.md "Round 2"): another realisation from a converged
                # endpoint -- an INDEPENDENT prior centre xi' = noise(50000 + b), the iterate moved by the Fisher kick
                # (1 + F_k)^-1 (xi' - xi) inside the footprint and the full offset outside (exact for a linear model:
                # x*(xi') - x*(xi)), then settled at the final band with the centre held (run past LA_SCHED_ITERS).
                # The mean over branches estimates the posterior mean (E_xi x*(xi) = the Wiener mean, linear case).
                e = (onp.asarray(e) + xi_step(st, fresh_key=50000 + int(os.environ["LA_BRANCH"]))).astype(onp.float32)
                log(f"[anneal] BRANCH {os.environ['LA_BRANCH']}: fresh prior centre noise({50000 + int(os.environ['LA_BRANCH'])}), "
                    f"Fisher kick applied at k_max {st:.3f}")
        if pin is not None and PRIOR != "cr":
            e = set_held(e, pin, fresh_held())
    elif SCHED == "tblur" and PRIOR == "cr":
        # the constrained realisation inside the footprint, the draw itself outside (the box-averaged g would leave
        # the unobserved region at 0.53-0.69 of the prior amplitude at k < 0.1 -- measured, lcmap_nch2_pcn start)
        e = onp.asarray(irf(jnp.asarray((xwf_hat + g2xi).astype(onp.complex64))))
        e = (W_FP * e + (1.0 - W_FP) * PR["xin"]).astype(onp.float32)
    elif pin is not None:
        # free modes at the Wiener mean, held ones at a constrained draw (sec 60's start)
        e = onp.asarray(irf(jnp.asarray(onp.where(pin, fresh_held(), xwf_hat).astype(onp.complex64))))
    if os.environ.get("LA_DIAG", "0") == "1":
        # REALISTIC_HALO_MODEL.md S1: one forward at the current (resumed) iterate; the fitted galaxy field, the data,
        # the model's own noiseless prior-draw galaxy field and the noise weights go to disk for the CPU diagnostics
        # (residual chi^2 by band, radial-shell bias, 3D quadrupole: investigations/lc_tracer_diagnostics.py)
        g_fit = onp.asarray(fwd(e)[0])
        onp.savez(out_dir / f"diag_r{rank}.npz", g_fit=g_fit, d=onp.asarray(irf(d_hat)), g_mock=onp.asarray(irf(t_hat)),
                  winv=onp.asarray(winv), it=it0, x0=x0, shape=onp.asarray(shape), obs=onp.asarray(obs))
        log(f"[diag] forward at iteration {it0} saved to {out_dir / f'diag_r{rank}.npz'}  ({time.time() - t0:.0f}s)")
        return
    if os.environ.get("LA_TRACER_THETA_HOLD") and TS["on"] and TS.get("param") == "hod" and not os.environ.get("LA_DIAG"):
        # 7.17: hold a CALIBRATED hod theta (e.g. the Abacus BGS-like fit, tracer_calib_abacus_bgs.json) -- converted to
        # this geometry's coefficients through the channel means at the start state (theta is relative to the reference
        # shares, so it carries across geometries; c does not)
        if os.environ.get("LA_TRACER_C_HOLD") is None:
            ts_normalise(e)
            th_h = onp.array([float(v) for v in os.environ["LA_TRACER_THETA_HOLD"].split(",")])
            c_h = c_of(th_h)[0]
            os.environ["LA_TRACER_C_HOLD"] = ",".join(f"{v:.6f}" for v in c_h)
            log(f"[tracer] holding calibrated theta {' '.join(f'{v:+.4f}' for v in th_h)} -> c "
                + " ".join(f"{v:.3f}" for v in c_h))
    if os.environ.get("LA_DIAG") == "calib" and TS["on"] and TS.get("param") == "hod":
        # 7.15: CALIBRATE theta at the TRUE ICs of THIS realisation (run with another LA_SEED than the test mock: the
        # analogue of fitting the tracer on a simulation with known ICs). With the ICs fixed the channels are fixed,
        # the likelihood is quadratic in c, and theta is fit through the hod map c(theta) by L-BFGS on 5 numbers.
        from scipy.optimize import minimize
        xt_ = onp.load(os.environ["LA_DIAG_X"]).astype(onp.float32) if os.environ.get("LA_DIAG_X") else noise(seed)
        n0_ = ts_normalise(xt_)
        G_ = Mdl["forward"](jnp.asarray(xt_, DT), channels=True)[0]
        H_ = [jnp.asarray(rf(winvj * G_[i])) for i in range(G_.shape[0])]
        # LA_CALIB_KMAX: the likelihood band of the fit ("none" = exact, all modes; else the anneal's smoothstep band at
        # that k_max). 7.15: at a MAP endpoint only the modes up to the anneal's k_max are fit -- above it the phases are a
        # held constrained realisation -- so theta is fit ONLY in the band the phases actually describe.
        from hyppm.inference.heft_p3_1_map_improve import smoothstep_taper as _sst
        res_all = {}
        for km_s in os.environ.get("LA_CALIB_KMAX", "none").split(","):
            W_ = taper(onp.eye(6)[0]) if km_s == "none" else jnp.asarray(_sst(K, float(km_s), TAPER_W) ** 2, DT)
            n_ = len(H_)
            A_ = onp.zeros((n_, n_)); b_ = onp.zeros(n_)
            for i in range(n_):
                b_[i] = float(ar(float(jnp.sum(wHj * W_ * (H_[i] * jnp.conj(Dhj)).real, dtype=jnp.float64)))) / N
                for j in range(i, n_):
                    A_[i, j] = A_[j, i] = float(ar(float(jnp.sum(wHj * W_ * (H_[i] * jnp.conj(H_[j])).real, dtype=jnp.float64)))) / N

            def fobj(th_):
                c_, J_ = c_of(th_)
                r_ = A_ @ c_ - b_
                return 0.5 * c_ @ A_ @ c_ - b_ @ c_, J_.T @ r_
            best = None
            for st_ in (TS["mu"], onp.zeros(5), onp.array([0.0, 0.0, -1.0, 0.0, 0.0])):
                res_ = minimize(fobj, st_, jac=True, method="L-BFGS-B")
                if best is None or res_.fun < best.fun:
                    best = res_
            thc, (cc, _) = best.x, c_of(best.x)
            res_all[km_s] = dict(theta=thc.tolist(), c=cc.tolist(), fun=float(best.fun))
            log(f"[calib] seed {seed} k_max {km_s:>5s}: theta {' '.join(f'{v:+.4f}' for v in thc)}  "
                f"(f_sat lo/hi {1/(1+onp.exp(-(thc[2]-onp.exp(thc[3])))):.3f}/{1/(1+onp.exp(-(thc[2]+onp.exp(thc[3])))):.3f}, "
                f"O_1 {cc[-1]:.3f}; fun {best.fun:.4e})")
        log(f"[calib] c_cal {','.join(f'{v:.5f}' for v in cc)}")
        if MAIN:
            (Path(__file__).resolve().parents[1] / "results" / f"tracer_calib_{tag}.json").write_text(json.dumps(
                dict(seed=seed, theta_cal=thc.tolist(), c_cal=cc.tolist(), by_kmax=res_all, c0=[float(v) for v in LH.TRACER_C0],
                     gch=TS["gch"].tolist(), Ntot=TS["Ntot"], R=TS["R"].tolist()), indent=1))
        return
    if os.environ.get("LA_DIAG") == "biasscan":
        # REALISTIC_HALO_MODEL.md 7.23: the HEFT + FoG bias terms inferred at FIXED (true) ICs as a function of the
        # likelihood cutoff k_max (the production band W = smoothstep(k_max, LA_TAPER_W)^2, times the LA_STOCH_MAP weight
        # when on). LH_HEFT_MODE=split: per sigma_1 ONE forward gives the central C_n and satellite S_n channels; the
        # galaxy field sum_n c_n [(1 - f_s) C_n + f_s S_n] is linear in c at fixed (f_s, sigma_1), so c is profiled
        # exactly for every f_s on a fine grid from the 10 x 10 Gram matrix; sigma_1 on a grid (one forward each), refined
        # by a parabola and checked with the ADJOINT d U / d sigma_1 at the optimum. Errors: c from the profiled Fisher
        # (f_s, sigma_1 fixed); f_s, sigma_1 from the profile curvature (Delta chi^2 = 1).
        assert getattr(LH, "HEFT", False) and LH.HEFT_MODE == "split", "biasscan needs LH_TRACER=heft LH_HEFT_MODE=split"
        from hyppm.inference.heft_p3_1_map_improve import smoothstep_taper as _sst
        xt_ = jnp.asarray(onp.load(os.environ["LA_DIAG_X"]).astype(onp.float32), DT)
        kms = [float(v) for v in os.environ.get("LA_SCAN_KMAX", "0.05,0.075,0.1,0.15,0.2,0.25,0.3,0.4,0.5,0.6").split(",")]
        sigs = [float(v) for v in os.environ.get("LA_SCAN_SIG", "0.5,1,2,3,4,6,8,11").split(",")]
        fgrid = onp.linspace(0.0, 0.95, 96)
        # LA_SCAN_WEIGHT: "band" (default) -- the production smoothstep band at k_max; "gauss" (7.26) -- the multiscale
        # likelihood's Gaussian coarse-graining W = exp(-(k R)^2) = exp(-k^2 / k_sigma^2), k_sigma = 1/R (field smoothed by
        # exp(-k^2 R^2 / 2)); the LA_SCAN_KMAX list is then read as k_sigma
        _wt = os.environ.get("LA_SCAN_WEIGHT", "band")
        if _wt == "gauss":
            Wl_ = (lambda ks: jnp.asarray(onp.exp(-(K / ks) ** 2), DT) * (STOCH_MAP["inv"] if STOCH_MAP is not None else 1.0))
        else:
            Wl_ = (lambda km: jnp.asarray(_sst(K, km, TAPER_W) ** 2, DT) * (STOCH_MAP["inv"] if STOCH_MAP is not None else 1.0))
        Wks = {km: Wl_(km) for km in kms}
        if _wt == "shell":
            # REALISTIC_HALO_MODEL 7.45: DIFFERENTIAL fits -- each listed value is the UPPER edge of an independent k shell
            # [previous value, value) (the first from LA_SCAN_SHELL_LO, default 0.01), a hard window: the coefficients
            # per shell are b(k) itself, not the cumulative band's compromise
            _lo = [float(os.environ.get("LA_SCAN_SHELL_LO", 0.01))] + kms[:-1]
            Wks = {km: jnp.asarray(((K >= lo_) & (K < km)).astype(onp.float64), DT) * (STOCH_MAP["inv"] if STOCH_MAP is not None else 1.0)
                   for lo_, km in zip(_lo, kms)}
        gram = {}                                            # sigma -> k_max -> (A14, b14, dd)
        # 7.24: four EXTRA Eulerian channels for the counterterm variant -- k^2 and k^4 times the O_delta central and
        # satellite channels (linear, so they cost no forward); the Gram matrix carries all 14
        Kp = {2: jnp.asarray(K ** 2, DT), 4: jnp.asarray(K ** 4, DT)}
        t_ = time.time()
        for sg in sigs:
            LH.HEFT_FOG[1] = sg
            G_ = Mdl["forward"](xt_, channels=True)[0]
            H_ = [jnp.asarray(rf(winvj * G_[i])) for i in range(G_.shape[0])]
            del G_
            if os.environ.get("LA_SCAN_TK"):
                # REALISTIC_HALO_MODEL 7.44: a matter-level transfer correction of the FORWARD MODEL, T(|k|) from
                # heft_tk_measure.py (sqrt(P_Abacus / P_model), window-corrected), applied to every model channel before the
                # fit -- does the bias running come from the dynamics' power deficit? Default off: production unchanged.
                _tk = onp.load(os.environ["LA_SCAN_TK"])
                _Tg = jnp.asarray(onp.interp(onp.asarray(K), _tk[0], _tk[1]), DT)
                H_ = [h * _Tg for h in H_]
            H_ = H_ + [H_[1] * Kp[2], H_[6] * Kp[2], H_[1] * Kp[4], H_[6] * Kp[4]]
            gram[sg] = {}
            for km in kms:
                W_ = Wks[km]
                ip = lambda a, b: float(ar(float(jnp.sum(wHj * W_ * (a * jnp.conj(b)).real, dtype=jnp.float64)))) / N
                n14 = len(H_)
                A_ = onp.array([[ip(H_[i], H_[j]) if j >= i else 0.0 for j in range(n14)] for i in range(n14)])
                A_ = A_ + onp.triu(A_, 1).T
                gram[sg][km] = (A_, onp.array([ip(H_[i], Dhj) for i in range(n14)]), ip(Dhj, Dhj))
            del H_
            log(f"[biasscan] sigma_1 {sg:5.2f}: forward + Gram ({time.time() - t_:.0f}s)")
        # variants (one set of forwards): plain = the 5 HEFT terms; prior = + Gaussian priors N(0, sd) on c_delta2, c_s2,
        # c_lap (LA_SCAN_PRIOR_SD, Mpc^2 for c_lap); ct = + k^2, k^4 counterterms on the O_delta channel
        psd = [float(v) for v in os.environ.get("LA_SCAN_PRIOR_SD", "1,1,5").split(",")]
        # LA_SCAN_C1FIX=v (REALISTIC_HALO_MODEL 7.50, user 2026-10-23: "the first term held constant at 1, as is more typical
        # in the literature"): c_1 (the O_1 / "1" operator) HELD at v, the other terms profiled. The literature convention
        # delta_g = (O_1 - 1) + b_delta delta + b_d2 (d^2 - <d^2>) + ... needs the data normalised to mean 1 (LA_GBAR_FIX=1) and
        # the mean-subtracted basis (LH_HEFT_ORTHO=heft_meansub_constants), so only O_1 carries the mean.
        C1FIX = float(os.environ["LA_SCAN_C1FIX"]) if os.environ.get("LA_SCAN_C1FIX") else None

        def prof(A_, b_, dd, f, variant="plain"):
            ne = 2 if variant == "ct" else 0
            T_ = onp.zeros((14, 5 + ne))
            T_[:5, :5] = (1 - f) * onp.eye(5); T_[5:10, :5] = f * onp.eye(5)
            if ne:
                T_[10, 5], T_[11, 5], T_[12, 6], T_[13, 6] = 1 - f, f, 1 - f, f
            A5, b5 = T_.T @ A_ @ T_, T_.T @ b_
            if variant == "prior":
                A5 = A5 + onp.diag([0, 0, 1 / psd[0] ** 2, 1 / psd[1] ** 2, 1 / psd[2] ** 2])
            if C1FIX is not None:
                cr = onp.linalg.solve(A5[1:, 1:], b5[1:] - A5[1:, 0] * C1FIX)
                c = onp.concatenate([[C1FIX], cr])
                return 0.5 * (dd - 2 * b5 @ c + c @ A5 @ c), c, A5     # the full quadratic at the constrained optimum
            c = onp.linalg.solve(A5, b5)
            return 0.5 * (dd - b5 @ c), c, A5             # = min_c [lik + prior]
        res_ = dict(kmax=kms, sigmas=sigs, names=["O_1", "O_delta", "O_delta2", "O_s2", "O_lap"], rows=[],
                    ortho=LH.HEFT_ORTHO, prior_sd=psd, variants={}, weight=_wt, c1_fixed=C1FIX,
                    scale_name="k_sigma" if _wt == "gauss" else "k_max")
        for variant in ("plain", "prior", "ct"):
            rows_v = []
            for km in kms:
                Lsf = onp.array([[prof(*gram[sg][km], f, variant)[0] for f in fgrid] for sg in sigs])
                i, j = onp.unravel_index(onp.argmin(Lsf), Lsf.shape)
                prof_s = Lsf.min(1)
                if 0 < i < len(sigs) - 1:
                    x3, y3 = onp.array(sigs[i - 1:i + 2]), prof_s[i - 1:i + 2]
                    cf = onp.polyfit(x3, y3, 2)
                    s_best = float(onp.clip(-cf[1] / (2 * cf[0]), x3[0], x3[2])) if cf[0] > 0 else float(sigs[i])
                    s_err = float(1.0 / onp.sqrt(2 * cf[0])) if cf[0] > 0 else float("nan")
                else:
                    s_best, s_err = float(sigs[i]), float("nan")
                f_best = float(fgrid[j])
                pf = Lsf[i]
                ok = pf <= pf.min() + 0.5
                f_lo, f_hi = float(fgrid[ok].min()), float(fgrid[ok].max())
                L0, c_, A5 = prof(*gram[sigs[i]][km], f_best, variant)
                c_err = (onp.concatenate([[0.0], onp.sqrt(onp.diag(onp.linalg.inv(A5[1:, 1:])))]) if C1FIX is not None
                         else onp.sqrt(onp.diag(onp.linalg.inv(A5))))
                L_nofog = Lsf[:, 0].min()
                row = dict(kmax=km, c=c_[:5].tolist(), c_err=c_err[:5].tolist(), extra=c_[5:].tolist(),
                           extra_err=c_err[5:].tolist(), f_s=f_best, f_s_68=[f_lo, f_hi], sigma_1=s_best,
                           sigma_1_err=s_err, sigma_grid_best=float(sigs[i]), lik=float(L0),
                           dchi2_vs_nofog=float(2 * (L_nofog - L0)), profile_sigma=prof_s.tolist())
                rows_v.append(row)
                log(f"[biasscan] {variant:5s} k_max {km:.3f}: c " + " ".join(f"{v:+.4f}+-{e_:.4f}" for v, e_ in zip(c_[:5], c_err[:5]))
                    + (f" | ct {' '.join(f'{v:+.3e}' for v in c_[5:])}" if len(c_) > 5 else "")
                    + f" | f_s {f_best:.2f} [{f_lo:.2f},{f_hi:.2f}] sigma_1 {s_best:.2f} +- {s_err:.2f} | 2 dlik vs no FoG {row['dchi2_vs_nofog']:.1f}")
            res_["variants"][variant] = rows_v
        res_["rows"] = res_["variants"]["plain"]
        # the ADJOINT at the optimum of the widest band: d U / d sigma_1 should vanish (stationarity) -- grid-parabola vs
        # gradient consistency, the in-situ validation of the FoG adjoint on the production forward
        km = kms[-1]; rw = res_["rows"][-1]
        if rw["f_s"] > 0:
            LH.HEFT_FOG[1] = rw["sigma_1"]
            cs_ = onp.concatenate([onp.asarray(rw["c"]) * (1 - rw["f_s"]), onp.asarray(rw["c"]) * rw["f_s"]])
            os.environ["LA_TRACER_C_HOLD"] = ",".join(f"{v:.8f}" for v in cs_)
            TRC["fixed"] = True
            _, gU_, _, _ = U_and_grad(xt_, Wks[km])
            res_["adjoint_dU_dsigma_at_opt"] = float(Mdl["last"]["g_fog"][1])
            log(f"[biasscan] adjoint d U / d sigma_1 at the k_max {km} optimum (sigma_1 {rw['sigma_1']:.2f}): "
                f"{res_['adjoint_dU_dsigma_at_opt']:+.4e}")
        if MAIN:
            (Path(__file__).resolve().parents[1] / "results" / f"heft_biasscan_{tag}.json").write_text(json.dumps(res_, indent=1))
        return
    if os.environ.get("LA_DIAG_X"):                       # profile at a given state (e.g. a MAP endpoint) instead of the start
        e = onp.load(os.environ["LA_DIAG_X"]).astype(onp.float32)
    if os.environ.get("LA_DIAG") == "stoch" and TRC["on"]:
        # 7.15: the STOCHASTIC power that unconstrained small-scale phases inject into the band-limited tracer field.
        # Keep the given state's modes up to LA_STOCH_KS, redraw everything above from the prior (LA_STOCH_N times),
        # forward each with the held coefficients, and measure the across-draw scatter per k shell in units of the
        # data's noise (whitened by winv: pure noise gives 1 per mode on the footprint) -- the term a likelihood must
        # carry if theta is to be sampled together with phases the data do not constrain.
        ks_ = float(os.environ.get("LA_STOCH_KS", 0.4)); nd_ = int(os.environ.get("LA_STOCH_N", 4))
        cc_ = (onp.asarray([float(v) for v in os.environ["LA_TRACER_C_HOLD"].split(",")]) if os.environ.get("LA_TRACER_C_HOLD")
               else onp.asarray(LH.TRACER_C0, onp.float64))
        xh_ = onp.asarray(rf(e))
        hs_ = []
        for d_ in range(nd_):
            xn_ = onp.asarray(rf(noise(9100 + d_)))
            xd_ = onp.asarray(irf(jnp.asarray(onp.where(K <= ks_, xh_, xn_).astype(onp.complex64))))
            G_ = Mdl["forward"](jnp.asarray(xd_, DT), channels=True)[0]
            g_ = sum(float(cc_[i]) * onp.asarray(G_[i]) for i in range(len(cc_)))
            hs_.append(onp.asarray(rf(onp.asarray(winv) * g_)))
            del G_
            log(f"[stoch] draw {d_ + 1}/{nd_} done  ({time.time() - t0:.0f}s)")
        hm_ = sum(hs_) / nd_
        n_obs_ = float(ar(float(mask.sum())))
        nbin_ = onp.clip(onp.digitize(K, NE) - 1, -1, len(NE) - 2)
        wfull_ = onp.asarray(wH)
        rows = []
        for i in range(len(NE) - 1):
            mk_ = (nbin_ == i)
            nm_ = float(ar((wfull_ * mk_).sum()))
            if nm_ == 0:
                continue
            v_ = sum(float(ar((wfull_ * mk_ * onp.abs(h - hm_) ** 2).sum())) for h in hs_) / (nd_ - 1)
            Pst = v_ / nm_ / n_obs_
            Pd = float(ar((wfull_ * mk_ * onp.abs(onp.asarray(Dh)) ** 2).sum())) / nm_ / n_obs_
            Pm = float(ar((wfull_ * mk_ * onp.abs(hm_) ** 2).sum())) / nm_ / n_obs_
            rows.append(dict(k_lo=float(NE[i]), k_hi=float(NE[i + 1]), P_stoch_over_noise=Pst, P_data_over_noise=Pd, P_mean_over_noise=Pm))
            log(f"[stoch] k {NE[i]:.3f}-{NE[i + 1]:.3f}: P_stoch / noise {Pst:8.3f}   P_data / noise {Pd:8.3f}   P_mean-model / noise {Pm:8.3f}")
        if MAIN:
            (Path(__file__).resolve().parents[1] / "results" / f"tracer_stoch_{tag}.json").write_text(json.dumps(dict(k_s=ks_, n=nd_, rows=rows), indent=1))
        return
    if os.environ.get("LA_DIAG") == "profile" and TRC["on"]:
        # 7.14 decisive test: are the tracer coefficients biased by the MODEL or by UNCONVERGED PHASES? Unconstrained
        # least-squares c (no prior, no positivity) at the TRUE ICs and at the start (constrained realisation), under the
        # exact likelihood and under each multiscale level alone. On a self-consistent mock, c at the true ICs must be c0.
        xs_ = {"truth": noise(seed), ("given state" if os.environ.get("LA_DIAG_X") else "start (CR)"): e}
        c0_ = onp.asarray(LH.TRACER_C0, onp.float64)
        log("[profile] c0 (truth) " + " ".join(f"{v:.3f}" for v in c0_))
        for nm_, xv in xs_.items():
            G_ = Mdl["forward"](jnp.asarray(xv, DT), channels=True)[0]
            H_ = [jnp.asarray(rf(winvj * G_[i])) for i in range(G_.shape[0])]
            for lv_ in range(6):
                W_ = taper(onp.eye(6)[lv_])
                n_ = len(H_)
                A_ = onp.zeros((n_, n_)); b_ = onp.zeros(n_)
                for i in range(n_):
                    b_[i] = float(ar(float(jnp.sum(wHj * W_ * (H_[i] * jnp.conj(Dhj)).real, dtype=jnp.float64))))
                    for j in range(i, n_):
                        A_[i, j] = A_[j, i] = float(ar(float(jnp.sum(wHj * W_ * (H_[i] * jnp.conj(H_[j])).real, dtype=jnp.float64))))
                c_ = onp.linalg.lstsq(A_, b_, rcond=1e-10)[0]
                nb_ = LH.TRACER_NB
                tot_, fs_ = c_[:nb_] + c_[nb_:2 * nb_], c_[nb_:2 * nb_] / onp.where(c_[:nb_] + c_[nb_:2 * nb_] != 0, c_[:nb_] + c_[nb_:2 * nb_], 1)
                log(f"[profile] {nm_:11s} level {lv_} ({'exact' if lv_ == 0 else f'R={R_LEV[lv_]:.1f}'}): O_1 {c_[-1]:+.3f} | "
                    f"hat totals {' '.join(f'{v:.2f}' for v in tot_)} | f_sat {' '.join(f'{v:.2f}' for v in fs_)}")
            del G_, H_
        return
    ipj = ipf
    tracer_frozen = lambda it_: TRC["on"] and not TRC["fixed"] and SCHED == "tblur" and \
        it_ / max(n_sched - 1.0, 1.0) < TRC["frm"]
    TRC["frozen"] = tracer_frozen(it0)
    if STOCH_MAP is not None:
        log("[stoch-map] model-error variance ON: s(k) " + " ".join(f"{v:.3f}" for v in STOCH_MAP["s"]) + " at k "
            + " ".join(f"{v:.3f}" for v in STOCH_MAP["kc"]))
    if TRC["on"]:
        log(f"[tracer] coefficients {'held at c0' if TRC['frozen'] else 'profiled'} at iteration {it0}"
            + (f"; profiled from {TRC['frm']:.0%} of the schedule" if not TRC["fixed"] else ""))
    if not HMC_MODE and SNAP_ONLY:                         # the frame needs the forward only (no adjoint: ~1/3 of an iteration)
        u, (g, m_, _cache, _Rr, _c) = U_only(e, W)
        del _cache, _Rr
        gU = None
    elif not HMC_MODE:                                     # HMC starts from its own state (run_hmc): no MAP gradient here
        u, gU, g, m_ = U_and_grad(e, W)
        gU = proj(gU, pin)
    # the REALISATION (the field the forward actually evolves): its own r / A in the observed region, its power
    # against the truth's OUTSIDE the footprint, and the excess kurtosis of its delta_L inside (peak planting)
    Wo = onp.where(r > 1.08 * R_obs, 1.0, 0.0).astype(onp.float32)
    if NBAR is not None:
        Wo = (smooth_mask(mask, 25.0) < 0.02).astype(onp.float32)     # well outside the footprint
    bout_true = jnp.asarray(rf(dL_true * Wo)) if float(ar(Wo.sum())) > 0 else None
    n_in = float(ar(mask.sum()))

    def real_diag():
        if "dLx" not in RB:
            return {}
        dx_ = RB["dLx"]
        ox = obs_shells(dx_)
        out = dict(real_r=[float(t_[0]) for t_ in ox], real_A=[float(t_[1]) for t_ in ox])
        v = dx_[mask]
        mu_ = float(ar(v.sum(dtype=onp.float64))) / n_in
        m2 = float(ar(((v - mu_) ** 2).sum(dtype=onp.float64))) / n_in
        m4 = float(ar(((v - mu_) ** 4).sum(dtype=onp.float64))) / n_in
        out["real_kurt"] = m4 / m2 ** 2 - 3.0
        msg = "    real r " + " ".join(f"{t_[0]:+.2f}" for t_ in ox) + " | A " + " ".join(f"{t_[1]:.2f}" for t_ in ox) \
            + f" | kurt {out['real_kurt']:+.2f}"
        if bout_true is not None:
            a_ = jnp.asarray(rf(dx_ * Wo))
            Ao = []
            for i in range(len(NE) - 1):
                mk = jnp.where(nbin == i, wHj, 0.0)
                Pa, Pb = (float(ar(float(jnp.sum(v_, dtype=jnp.float64)))) for v_ in (mk * jnp.abs(a_) ** 2, mk * jnp.abs(bout_true) ** 2))
                Ao.append(float(onp.sqrt(Pa / Pb)) if Pb > 0 else 0.0)
            out["real_A_outside"] = Ao
            msg += " | A outside " + " ".join(f"{v_:.2f}" for v_ in Ao)
        log(msg)
        return out

    S, Y, RHO, hist = [], [], [], hist0
    T_REF = {}                                   # measured mass-refresh time (the wall-clock guard)
    # chunked runs: stop cleanly before the allocation ends (LA_END_TIME / Slurm's end time, epoch seconds)
    END_T = os.environ.get("LA_END_TIME") or os.environ.get("SLURM_JOB_END_TIME")
    END_T = float(END_T) if END_T else None
    SAVE_EVERY = int(os.environ.get("LA_SAVE_EVERY", 1))
    t_max = 0.0
    # diagnostics (RB estimate, shells, movie frame) every STRIDE iterations: they cost an IC synthesis and
    # several global FFTs, ~15% of a large run's iteration
    STRIDE = int(os.environ.get("LA_STRIDE", 1 if len(Mdl["chunks"]) * P <= 4 else 3))
    if not HMC_MODE:                                       # the MAP's start diagnostics (HMC reports its own)
        sh0 = shells(rb_update(e, pin))
        ob0 = obs_shells(RB["dL"]) if SCHED == "tblur" else obs_shells(Mdl["last_dL"]())
        log("    obs r " + " ".join(f"{t_[0]:+.2f}" for t_ in ob0) + " | A " + " ".join(f"{t_[1]:.2f}" for t_ in ob0)
            + "   (observed region, shells " + " ".join(f"{v:.3f}" for v in NE) + ")")
        real_diag()
        data_diag(g)
        if not six_meta:                                   # a resumed run already has this frame
            snap(it0 - 1, e, g, m_, w, st, sh0, True)
        log(f"[anneal] start: stop {st if SCHED != 'tblur' else f'k_max {st:.3f}'} U {u:.1f} r {' '.join(f'{t_[0]:+.2f}' for t_ in sh0)} ({time.time() - t0:.0f}s)")
        if SNAP_ONLY:
            log(f"[anneal] LA_SNAP_ONLY={SNAP_ONLY}: frame of iteration {it0 - 1} written to {mdir} (slab ds {FRAME_DS}); "
                f"no iterations, state untouched ({time.time() - t0:.0f}s)")
            return
    pre_apply = lambda q: jnp.asarray(irf(jnp.asarray(rf(q)) / Mk))

    # ================================================================ HMC (LA_MODE=hmc) ================================
    # Sampling the TRUE posterior (prior 0.5 |x|^2: a sampler lets unconstrained modes wander by itself -- no centre
    # redraws) with the user's defaults (MULTISCALE_RESULTS sec 8, cXMgm): start at the Wiener constrained
    # realisation (window-aware), a Gaussian multiscale likelihood warm-up on Doeser+24's Table D1 schedule in
    # ACCEPTED trajectories, and the taper-matched mass M_w(k) = 1 + sum_l w_l F_l(k) -- F_l the Gauss-Newton level
    # Fishers probe-measured on THIS model at the start (probe_fisher.py's estimator; linear in the taper). Leapfrog,
    # step size by dual averaging over the warm-up then frozen. Reports the realisation and the running mean.
    def run_hmc():
        PR["xi"] = None
        L_leap = int(os.environ.get("LA_HMC_L", 20))
        n_traj = int(os.environ.get("LA_HMC_N", 200))
        n_adapt = int(os.environ.get("LA_HMC_ADAPT", 40))
        target = float(os.environ.get("LA_HMC_TARGET", 0.8))
        msl = M.MSL.WeightSchedule(n_scale=float(os.environ.get("LA_MSL_NSCALE", 0.02)))     # cXMgm: Table D1, 50
        n_warm = float(msl.n[-1])
        e0w = onp.eye(6)[0]
        w_at = lambda n_acc: e0w if n_acc >= n_warm else M.MSL.check_weights(msl(n_acc))
        tl = [onp.ones(K.shape, onp.float32) if l == 0 else onp.exp(-(K * R_LEV[l]) ** 2).astype(onp.float32)
              for l in range(6)]
        hdir = out_dir / "hmc"
        if MAIN:
            hdir.mkdir(exist_ok=True)
        # ---- start: the Wiener constrained realisation inside the footprint, a prior draw outside
        xi0 = noise(4242 + 99)
        x = onp.asarray(irf(jnp.asarray((xwf_hat + sg * onp.asarray(rf(xi0))).astype(onp.complex64))))
        x = (W_FP * x + (1.0 - W_FP) * xi0).astype(onp.float32)
        if os.environ.get("LA_HMC_START"):                # 7.15: start from a MAP endpoint (phases fit with theta held)
            x = onp.load(os.environ["LA_HMC_START"]).astype(onp.float32)
            log(f"[hmc] start state from {os.environ['LA_HMC_START']}")
        # ---- level Fishers (Gauss-Newton shell probes at the start, cached)
        lf = hdir / "level_fisher.json"
        if lf.exists():
            LF = json.load(open(lf))
        else:
            prng = onp.random.default_rng(42)
            ed = onp.geomspace(float(kb[0]), float(kb[-1]), 13)
            hh, LF = 1e-2, dict(centers=[], F=[])
            for lo, hi in zip(ed[:-1], ed[1:]):
                mk = (K >= lo) & (K < hi)
                ph = probe_phase(prng, mk)
                if ar(mk.sum()) == 0:
                    continue
                v = jnp.asarray(irf(jnp.asarray(ph)))
                v = (v / float(onp.sqrt(ipf(v, v)))).astype(DT)
                gp = Mdl["forward"](jnp.asarray(x) + hh * v)[0]
                gm = Mdl["forward"](jnp.asarray(x) - hh * v)[0]
                pw = onp.asarray(jnp.abs(jnp.asarray(rf(winvj * (gp - gm) / (2 * hh)))) ** 2) * wH / N
                LF["centers"].append(float(onp.sqrt(lo * hi)))
                LF["F"].append([float(ar((pw * t_).sum())) for t_ in tl])
                log(f"  [level-fisher] k [{lo:.4f}, {hi:.4f}): F_l = " + " ".join(f"{v_:.3e}" for v_ in LF["F"][-1])
                    + f"  ({time.time() - t0:.0f}s)")
            if MAIN:
                json.dump(LF, open(lf, "w"))
        lc, LFa = onp.log(onp.asarray(LF["centers"])), onp.maximum(onp.asarray(LF["F"]), 1e-10)    # (S, 6)
        Kc = onp.log(onp.clip(K, float(onp.exp(lc[0])), float(onp.exp(lc[-1]))))   # Python floats: stays float32 (item 7)

        def mass_of(w):
            Fw = onp.maximum((LFa * onp.asarray(w)[None, :]).sum(1), 1e-10)
            return jnp.asarray(onp.where(K > 0, 1.0 + onp.exp(onp.interp(Kc, lc, onp.log(Fw))), 1.0), DT)
        vel = lambda p, Mw: jnp.asarray(irf(jnp.asarray(rf(p)) / Mw))

        def stiff_probe(x, th, Wt, Mw, MT_, m_cur, S_):
            """LA_DIAG=stiff (2026-10-08): what limits the leapfrog step at the chain's CURRENT target (saved state, its
            multiscale weights, its mass, theta). Read-only: nothing of the chain is written. In the mass-whitened
            coordinates u (x = M^-1/2 u; theta = L^-T u_theta, M_theta = L L^T) the leapfrog is stable for
            eps < 2 / sqrt(lambda_max) of A = M^-1/2 H M^-1/2, and a mass that matched the curvature would give A ~ 1.
            H v by central differences of the gradient (2 gradients per product, step LA_STIFF_H in u).
              1. Lanczos (LA_STIFF_NL products, full reorthogonalisation): the top Ritz values and the top vector's
                 anatomy -- k shells, footprint share, localisation, share in the densest cells, theta share.
              2. Rayleigh quotients u.A.u of random-phase probes confined to a k shell AND to the footprint / its
                 outside (phases only): the per-shell curvature-to-mass ratio, inside vs outside.
            Writes results/stiff_probe_{tag}.json after every step (a wall-clock kill keeps what was measured)."""
            # LA_STIFF_H: the FD step along a UNIT whitened direction spread over N cells (per cell ~ h / sqrt(N));
            # 0.05 was roundoff-dominated on a 2 x 2 x 1 test (Ritz +-14 pairs), 2-8 gave the same anatomy
            hS = float(os.environ.get("LA_STIFF_H", 4.0))
            NL = int(os.environ.get("LA_STIFF_NL", 10))
            joint = MT_ is not None and os.environ.get("LA_STIFF_JOINT", "1") == "1"
            Lc = onp.linalg.cholesky(MT_["M"]) if joint else None
            nth = len(th) if joint else 0
            sqM = jnp.sqrt(Mw)
            Mh = lambda a: onp.asarray(irf(jnp.asarray(rf(jnp.asarray(a))) / sqM), onp.float32)
            xj = jnp.asarray(x)
            outp = Path(__file__).resolve().parents[1] / "results" / f"stiff_probe_{tag}.json"
            R = dict(tag=tag, t=S_["t"], n_acc=S_["n_acc"], w=[float(v) for v in w_at(S_["n_acc"])], h=hS, joint=joint,
                     eps_now=float(onp.exp(S_["log_eps"])), f_obs=f_obs, pm_order=M.PM_ORDER)

            def save():
                if MAIN:
                    outp.with_suffix(".tmp").write_text(json.dumps(R, indent=1))
                    os.replace(outp.with_suffix(".tmp"), outp)

            def op(ux, ut, with_th=True):
                t_ = time.time()
                dx = Mh(ux)
                dt = onp.linalg.solve(Lc.T, ut) if (joint and with_th) else None
                thp = (th + hS * dt) if dt is not None else th
                thm = (th - hS * dt) if dt is not None else th
                gp = UG(xj + hS * jnp.asarray(dx), thp if TS["on"] else None, Wt)
                gm = UG(xj - hS * jnp.asarray(dx), thm if TS["on"] else None, Wt)
                ox = Mh((onp.asarray(gp[1]) - onp.asarray(gm[1])) / (2 * hS))
                ot = onp.linalg.solve(Lc, (onp.asarray(gp[2]) - onp.asarray(gm[2])) / (2 * hS)) if dt is not None else None
                log(f"  [stiff] H.v ({time.time() - t_:.0f}s; U+ {gp[0]:.2f} U- {gm[0]:.2f})")
                return ox, ot

            dot = lambda a, b: ipf(a[0], b[0]) + (float(a[1] @ b[1]) if a[1] is not None else 0.0)
            def unit(seed):
                v_ = (noise(seed), onp.random.default_rng(seed).standard_normal(nth) if joint else None)
                n_ = onp.sqrt(dot(v_, v_))
                return (v_[0] / n_, v_[1] / n_ if joint else None)

            def U_at(vx_, vt_, s_):                               # U at x + s M^-1/2 v (theta likewise)
                dt_ = onp.linalg.solve(Lc.T, vt_) if (joint and vt_ is not None) else None
                return float(UG(xj + s_ * jnp.asarray(Mh(vx_)), (th + s_ * dt_) if dt_ is not None else th, Wt)[0])
            # ---- 0. how far is the FD Hessian from symmetric? (the model's gradient is not EXACTLY grad U: reversible
            # adjoint, lightcone-crossing selection, CIC kinks). A Lanczos on a non-symmetric operator gives +- Ritz pairs.
            q = unit(777001)
            u2 = unit(777002)
            Aq0, Au2 = op(*q), op(*u2)
            R["symmetry"] = dict(u2_A_u1=dot(u2, Aq0), u1_A_u2=dot(q, Au2), u1_A_u1=dot(q, Aq0), u2_A_u2=dot(u2, Au2))
            R["symmetry"]["rel_asym"] = abs(R["symmetry"]["u2_A_u1"] - R["symmetry"]["u1_A_u2"]) / onp.sqrt(
                abs(R["symmetry"]["u1_A_u1"] * R["symmetry"]["u2_A_u2"]))
            log(f"  [stiff] symmetry: u2.A.u1 {R['symmetry']['u2_A_u1']:.4g} vs u1.A.u2 {R['symmetry']['u1_A_u2']:.4g} "
                f"(rel {R['symmetry']['rel_asym']:.3g}); u1.A.u1 {R['symmetry']['u1_A_u1']:.4g}")
            save()
            # ---- 1. Lanczos on A
            Q, al, be = [], [], []
            for j in range(NL):
                w_ = Aq0 if j == 0 else op(*q)
                a_ = dot(q, w_)
                Q.append(q)
                wx, wt = w_[0].astype(onp.float64), (w_[1].copy() if joint else None)
                for _ in range(2):                                # full reorthogonalisation, twice
                    for qq in Q:
                        c_ = ipf(qq[0], wx) + (float(qq[1] @ wt) if joint else 0.0)
                        wx = wx - c_ * qq[0]
                        if joint:
                            wt = wt - c_ * qq[1]
                b_ = onp.sqrt(ipf(wx, wx) + (float(wt @ wt) if joint else 0.0))
                al.append(a_)
                Tm = onp.diag(al) + onp.diag(be, 1) + onp.diag(be, -1)
                ev, Y = onp.linalg.eigh(Tm)
                R["lanczos"] = dict(alpha=al, beta=be + [float(b_)], ritz=ev[::-1].tolist(),
                                    resid_top=float(abs(b_ * Y[-1, -1])), eps_max_top=float(2.0 / onp.sqrt(max(ev[-1], 1e-30))))
                log(f"  [stiff] Lanczos {j + 1}/{NL}: Ritz top " + " ".join(f"{v:.3g}" for v in ev[::-1][:4])
                    + f" | residual {R['lanczos']['resid_top']:.2g} | eps_max {R['lanczos']['eps_max_top']:.4f}")
                save()
                be.append(float(b_))
                q = (wx.astype(onp.float32) / b_, wt / b_ if joint else None)
            # anatomy of the top Ritz vector
            y = Y[:, -1]
            vx = sum(y[i] * Q[i][0].astype(onp.float64) for i in range(len(Q))).astype(onp.float32)
            vt = sum(y[i] * Q[i][1] for i in range(len(Q))) if joint else None
            del Q
            dxv = Mh(vx)                                          # the physical (eps-space) direction
            ek = onp.geomspace(float(K[K > 0].min()) * 0.999, float(K.max()) * 1.001, 13)
            pu = onp.abs(onp.asarray(rf(jnp.asarray(vx)))) ** 2 * wH
            tot = float(ar(pu.sum()))
            kfr = [float(ar(pu[(K >= lo) & (K < hi)].sum())) / tot for lo, hi in zip(ek[:-1], ek[1:])]
            d2 = dxv.astype(onp.float64) ** 2
            sd2 = float(ar(d2.sum()))
            mth = onp.asarray(m_cur, onp.float32)
            dens_cut = float(onp.quantile(mth[mask], 0.99)) if mask.any() else float("inf")
            R["top"] = dict(
                lam=float(ev[-1]), theta_share=float(vt @ vt) if joint else 0.0,
                k_edges=ek.tolist(), k_frac_whitened=kfr,
                footprint_share=float(ar(d2[mask].sum())) / sd2,
                participation=sd2 ** 2 / (N * float(ar((d2 ** 2).sum()))),
                densest1pct_share=float(ar(d2[mask & (mth > dens_cut)].sum())) / sd2,
                theta_vec=(onp.linalg.solve(Lc.T, vt).tolist() if joint else None))
            log(f"  [stiff] top: lambda {ev[-1]:.3g}, theta share {R['top']['theta_share']:.3f}, footprint share "
                f"{R['top']['footprint_share']:.3f} (f_obs {f_obs:.3f}), participation {R['top']['participation']:.2e}, "
                f"densest-1% share {R['top']['densest1pct_share']:.3f}; k fractions "
                + " ".join(f"{v:.2f}" for v in kfr))
            # the top direction's curvature from ENERGIES only (symmetric by construction; what sets dH): second
            # differences of U at +-h and +-2h (curvature vs h shows any non-quadratic behaviour)
            nv = onp.sqrt(ipf(vx, vx) + (float(vt @ vt) if joint else 0.0))
            vx_, vt_ = vx / nv, (vt / nv if joint else None)
            U0 = U_at(vx_, vt_, 0.0)
            R["top"]["lam_from_U"] = {}
            for s_ in (hS, 2 * hS):
                up, um = U_at(vx_, vt_, s_), U_at(vx_, vt_, -s_)
                R["top"]["lam_from_U"][str(s_)] = (up - 2 * U0 + um) / s_ ** 2
                log(f"  [stiff] top direction from U: h {s_:g}: U+ - U0 {up - U0:+.4g}, U- - U0 {um - U0:+.4g} -> "
                    f"lambda {R['top']['lam_from_U'][str(s_)]:.4g}")
            save()
            if os.environ.get("LA_STIFF_SAVE_VEC", "1") == "1":
                onp.save(out_dir / f"stiff_top_r{rank}.npy", dxv)
            save()
            # ---- 2. per shell x region curvature / mass (phases only)
            if os.environ.get("LA_STIFF_SHELLS", "1") == "1":
                se = [float(K[K > 0].min()) * 0.999, 0.025, 0.058, 0.133, 0.305, 0.4, float(K.max()) * 1.001]
                prng = onp.random.default_rng(4321)
                R["shells"] = []
                for lo, hi in zip(se[:-1], se[1:]):
                    ph = probe_phase(prng, (K >= lo) & (K < hi))
                    base = onp.asarray(irf(jnp.asarray(ph)), onp.float32)
                    for reg, wreg in (("footprint", mask), ("outside", ~mask)):
                        if float(ar(wreg.sum())) == 0:
                            continue
                        u_ = onp.where(wreg, base, 0.0).astype(onp.float32)
                        u_ = u_ / onp.sqrt(ipf(u_, u_))
                        Au = op(u_, None, with_th=False)[0]
                        R["shells"].append(dict(k_lo=lo, k_hi=hi, region=reg, rayleigh=ipf(u_, Au)))
                        log(f"  [stiff] shell [{lo:.3f}, {hi:.3f}) {reg}: u.A.u = {R['shells'][-1]['rayleigh']:.3g}")
                        save()
            log(f"[stiff] written {outp}")
            return R
        # ---- resume
        st_f = hdir / "hmc_state.json"
        S_ = dict(t=0, n_acc=0, log_eps=float(onp.log(float(os.environ.get("LA_HMC_EPS0", 0.01)))), hbar=0.0,
                  log_eps_bar=0.0, mu=None, hist=[])
        if st_f.exists():
            S_ = json.load(open(st_f))
            x = onp.load(hdir / f"x_r{rank}.npy")
            log(f"[hmc] resumed at trajectory {S_['t']} ({S_['n_acc']} accepted)")
        if S_["mu"] is None:
            S_["mu"] = float(onp.log(10.0) + S_["log_eps"])
        mean_dL, n_mean = None, 0
        w_cur = w_at(S_["n_acc"])
        # LA_HMC_KMAX (7.15): the likelihood band of the HMC. A reconstruction describes the data only up to the k_max its
        # phases are fit to; beyond, the phases are prior-dominated and the tracer parameters fit to them are biased (the
        # profile at the MAP endpoint: exact likelihood -> f_sat 0.92 everywhere, O_1 0.79; band 0.4 -> the occupation
        # shape recovered). The multiscale warm-up weights multiply the band.
        _bandW = (jnp.asarray(smoothstep_taper(K, float(os.environ["LA_HMC_KMAX"]), TAPER_W) ** 2, DT)
                  if os.environ.get("LA_HMC_KMAX") else 1.0)
        tap = lambda w_: taper(w_) * _bandW
        Wt, Mw = tap(w_cur), mass_of(w_cur)
        # ---- the sampled tracer coefficients (TS): theta starts at the prior mean (or its saved value); joint U / grad
        if TS["on"] and TS.get("param") in ("frac", "hod"):
            if S_.get("tracer_param", {}).get("gch") is not None:          # resumed: the frozen normalisers
                TS["gch"], TS["Ntot"] = onp.asarray(S_["tracer_param"]["gch"]), float(S_["tracer_param"]["Ntot"])
                if S_["tracer_param"].get("R") is not None:
                    TS["R"] = onp.asarray(S_["tracer_param"]["R"])
            else:
                n0 = ts_normalise(x)
                S_["tracer_param"] = dict(param=TS["param"], mu=TS["mu"].tolist(), sd=TS["sd"].tolist(), gch=TS["gch"].tolist(),
                                          R=(TS["R"].tolist() if TS.get("R") is not None else None),
                                          Ntot=TS["Ntot"], c0=[float(v) for v in LH.TRACER_C0], truth_shares=n0.tolist(),
                                          nb=LH.TRACER_NB)
            TS["mu"] = onp.asarray(S_["tracer_param"]["mu"]) if "mu" in S_.get("tracer_param", {}) else TS["mu"]
            S_["tracer_param"]["mu"] = TS["mu"].tolist()
        _th0 = onp.array([float(v) for v in os.environ["LA_TRACER_THETA0"].split(",")]) if os.environ.get("LA_TRACER_THETA0") else None
        th = onp.asarray(S_.get("theta", (_th0 if _th0 is not None else TS["mu"]) if TS["on"] else []), onp.float64)

        def UG(x_, th_, W_, want_A=False):
            if not TS["on"]:
                u_, g_, gg_, mm_ = U_and_grad(x_, W_)
                return u_, g_, None, gg_, mm_, None
            u_, st_ = U_joint(x_, th_, W_, want_A=want_A)
            gx_, gth_, gg_, mm_ = grad_joint(x_, W_, st_)
            M_ = None
            if want_A:
                TS["A"] = st_[7]                               # the channel Gram matrix (likelihood Fisher in c)
                M_ = st_[6].T @ st_[7] @ st_[6] + onp.diag(1.0 / TS.get("sd_eff", TS["sd"]) ** 2)
            return u_, gx_, gth_, gg_, mm_, M_
        memprobe("before the first HMC gradient")
        u, gU, gT, g_cur, m_cur, Mt = UG(x, th, Wt, want_A=TS["on"])
        memprobe("after the first HMC gradient")
        if TS["on"]:
            MT = dict(M=Mt if S_.get("M_theta") is None else onp.asarray(S_["M_theta"]))
            log(f"[hmc] theta mass (Fisher + prior) diagonal " + " ".join(f"{v:.3g}" for v in onp.diag(MT["M"])))
        RB["dLx"] = onp.asarray(Mdl["last_dL"]())
        log(f"[hmc] start: L {L_leap}, {n_traj} trajectories, warm-up to {n_warm:.0f} accepts, eps {onp.exp(S_['log_eps']):.4f}, "
            f"U {u:.1f}  ({time.time() - t0:.0f}s)")
        if os.environ.get("LA_DIAG") == "stiff":
            return stiff_probe(x, th, Wt, Mw, MT if TS["on"] else None, m_cur, S_)
        rngu = onp.random.default_rng(777 + S_["t"])
        for t in range(S_["t"], n_traj):
            t_it = time.time()
            w_new = w_at(S_["n_acc"])
            if not onp.allclose(w_new, w_cur):
                w_cur, Wt, Mw = w_new, tap(w_new), mass_of(w_new)
                adapt_M = TS["on"] and t < n_adapt          # the theta mass follows the taper during warm-up only
                u, gU, gT, g_cur, m_cur, Mt = UG(x, th, Wt, want_A=adapt_M)
                if adapt_M:
                    MT["M"] = Mt
            # cap the dual-averaging iterate: on the DESI slab dH goes from -2..-15 at eps 0.04 to +60..+82 at
            # 0.068-0.075, so uncapped DA burned every other 27-min trajectory on a rejection (chunks 59154165/67)
            eps = min(float(onp.exp(S_["log_eps"])), float(os.environ.get("LA_HMC_EPS_MAX", 0.05)))
            p = jnp.asarray(irf(jnp.asarray(onp.sqrt(onp.asarray(Mw)) * onp.asarray(rf(noise(20000 + t))))))
            K0 = 0.5 * ipf(p, vel(p, Mw))
            # LA_TRACER_SAMPLE_FROM (default: the end of the warm-up, n_warm accepted trajectories): theta is HELD at its
            # current value until then. MEASURED REASON (hmc_joint_500, REALISTIC_HALO_MODEL.md 7.11): with its Fisher mass
            # theta equilibrates in a few trajectories to p(theta | current phases); from the constrained-realisation
            # start the small-scale phases are not yet data-consistent, so that conditional is the profile's -- collapse
            # channels to ~0, O_1 to 0.65 (2 prior sigma) within 15 trajectories -- and with the collapse coefficients at 0
            # the phases lose the gradient that would repair them. The phases relax first; theta moves after.
            released = TS["on"] and S_["n_acc"] >= float(os.environ.get("LA_TRACER_SAMPLE_FROM", n_warm))
            samp_th = released
            # LA_TRACER_WARM=slow (7.14): theta is SAMPLED during the warm-up too, under a prior whose width grows from
            # LA_TRACER_WARM_SD0 x nominal to nominal by LA_TRACER_WARM_FULL x n_warm accepts. Measured reason (7.13): a
            # theta HELD at a wrong value through the warm-up locks the phases to that model and theta then walks away
            # from the truth. Each trajectory is an exact MH step under its own (fixed within the trajectory) target;
            # when the width changes, the current state's energy and theta gradient are corrected analytically.
            if TS["on"] and os.environ.get("LA_TRACER_WARM", "hold") == "slow" and not released:
                f0_, full_ = float(os.environ.get("LA_TRACER_WARM_SD0", 0.1)), float(os.environ.get("LA_TRACER_WARM_FULL", 0.6))
                if os.environ.get("LA_TRACER_WARM_BY", "w0") == "w0":
                    # 7.14 (measured on hmc_joint_500d): widen with the multiscale weight on the FINEST level, w0 -- the
                    # central/satellite split and O_1 vs collapse are identified only at the small scales the coarse
                    # levels average away, so theta is freed only as those scales enter the likelihood. Widening by
                    # accept count released theta while w0 = 0 and it walked to O_1 0.6 / f_sat,hi 0.87 by trajectory 40.
                    sc_ = f0_ + (1.0 - f0_) * float(w_cur[0])
                else:
                    sc_ = f0_ + (1.0 - f0_) * min(1.0, S_["n_acc"] / max(full_ * n_warm, 1.0))
                sd_new = TS["sd"] * sc_
                sd_old = TS.get("sd_eff", TS["sd"])
                if not onp.allclose(sd_new, sd_old):
                    d_ = th - TS["mu"]
                    u = u + 0.5 * float(((d_ / sd_new) ** 2).sum() - ((d_ / sd_old) ** 2).sum())
                    gT = gT + d_ / sd_new ** 2 - d_ / sd_old ** 2
                    TS["sd_eff"] = sd_new
                if TS.get("A") is not None:
                    J_ = c_of(th)[1]
                    MT["M"] = J_.T @ TS["A"] @ J_ + onp.diag(1.0 / TS["sd_eff"] ** 2 if "sd_eff" in TS else 1.0 / TS["sd"] ** 2)
                _Bw = int(os.environ.get("LA_TRACER_BLOCK", 0))
                samp_th = (t % (_Bw + 1) == _Bw) if _Bw > 0 else True
            if released and S_.get("theta_released") is None:
                # the release: the theta mass was last measured under a warm-up taper; the exact likelihood is far more
                # informative, so measure the Fisher block ONCE here, at the relaxed phases, and freeze it
                TS["sd_eff"] = TS["sd"]                         # nominal prior width from here on
                u, gU, gT, g_cur, m_cur, Mt = UG(x, th, Wt, want_A=True)
                MT["M"], S_["theta_released"] = Mt, t
                log(f"[hmc] theta RELEASED at trajectory {t} ({S_['n_acc']} accepted); mass re-measured, diagonal "
                    + " ".join(f"{v:.3g}" for v in onp.diag(Mt)))
            # LA_TRACER_BLOCK = B (7.13): after the release, B PHASE-ONLY trajectories (theta fixed: they sample
            # p(phases | theta)) for every joint one -- Metropolis-within-Gibbs, the same joint target. Measured reason: theta
            # re-equilibrates every trajectory while the phases move in the third decimal over 20 (7.12).
            _B = int(os.environ.get("LA_TRACER_BLOCK", 0))
            if released and _B > 0:
                samp_th = (t - int(S_["theta_released"])) % (_B + 1) == _B
            if samp_th:                                   # theta momentum ~ N(0, M_theta), kinetic p^T M^-1 p / 2
                Lc = onp.linalg.cholesky(MT["M"])
                pT = Lc @ onp.random.default_rng(31337 + t).standard_normal(len(th))
                K0 += 0.5 * float(pT @ onp.linalg.solve(MT["M"], pT))
                thn, pTn = th.copy(), pT - 0.5 * eps * gT
            xn, pn, gn = jnp.asarray(x), p - 0.5 * eps * gU, gU
            TT = dict(pre=time.time() - t_it, ug=0.0, leap_rest=0.0)   # 2026-10-24: per-trajectory time budget ([hmc-time])
            if PF.ON:
                PF.clear()
            for l in range(L_leap):
                _t = time.time()
                xn = xn + eps * vel(pn, Mw)
                if samp_th:
                    thn = thn + eps * onp.linalg.solve(MT["M"], pTn)
                _t1 = time.time()
                un, gn, gTn, gx, mx, _ = UG(xn, (thn if samp_th else th) if TS["on"] else None, Wt)
                TT["ug"] += time.time() - _t1
                TT["leap_rest"] += _t1 - _t
                pn = pn - (eps if l < L_leap - 1 else 0.5 * eps) * gn
                if samp_th:
                    pTn = pTn - (eps if l < L_leap - 1 else 0.5 * eps) * gTn
            K1 = 0.5 * ipf(pn, vel(pn, Mw))
            if samp_th:
                K1 += 0.5 * float(pTn @ onp.linalg.solve(MT["M"], pTn))
            dH = (un + K1) - (u + K0)
            a = float(onp.exp(min(0.0, -dH))) if onp.isfinite(dH) else 0.0
            acc = rngu.random() < a
            if acc:
                x, u, gU, g_cur, m_cur = onp.asarray(xn), un, gn, gx, mx
                if samp_th:
                    th, gT = thn, gTn
                elif TS["on"]:
                    gT = gTn
                RB["dLx"] = onp.asarray(Mdl["last_dL"]())
                S_["n_acc"] += 1
            if t < n_adapt:                              # dual averaging (Hoffman & Gelman 2014)
                m_ = t + 1
                S_["hbar"] = (1 - 1 / (m_ + 10)) * S_["hbar"] + (target - a) / (m_ + 10)
                S_["log_eps"] = S_["mu"] - onp.sqrt(m_) / 0.05 * S_["hbar"]
                eta = m_ ** -0.75
                S_["log_eps_bar"] = eta * S_["log_eps"] + (1 - eta) * S_["log_eps_bar"]
            elif t == n_adapt:
                S_["log_eps"] = S_["log_eps_bar"]
            if S_["n_acc"] >= n_warm:                    # the running mean, over the exact-likelihood samples
                mean_dL = RB["dLx"].astype(onp.float64) if mean_dL is None else mean_dL + RB["dLx"]
                n_mean += 1
            _t = time.time()
            sh_ = shells(RB["dLx"])
            ox = real_diag()
            TT["diag"] = time.time() - _t
            rec = dict(t=t, acc=bool(acc), a=a, dH=float(dH), eps=eps, n_acc=S_["n_acc"], U=u, w=[float(v) for v in w_cur],
                       t_traj=time.time() - t_it, **ox)
            if TS["on"]:
                rec.update(theta=th.tolist(), tracer_c=c_of(th)[0].tolist())
                S_["theta"], S_["M_theta"] = th.tolist(), MT["M"].tolist()
            if mean_dL is not None:
                om = obs_shells((mean_dL / n_mean).astype(onp.float32))     # a float32 FFT (item 7)
                rec.update(mean_sqrt_rA=[float(onp.sqrt(max(r_ * A_, 0.0))) for r_, A_ in om],
                           mean_r_minus_A=[float(abs(r_ - A_)) for r_, A_ in om], n_mean=n_mean)
            S_["hist"].append(rec)
            log(f"traj {t} a {a:.2f} {'A' if acc else '-'} dH {dH:+.3g} eps {eps:.4f} n_acc {S_['n_acc']} w0 {w_cur[0]:.3f} "
                f"U {u:.1f} ({time.time() - t_it:.0f}s, total {time.time() - t0:.0f}s)"
                + (" | c " + " ".join(f"{v:.3f}" for v in rec["tracer_c"]) if TS["on"] else "")
                + (f" | mean sqrt(rA) " + " ".join(f"{v:.2f}" for v in rec['mean_sqrt_rA'][:7]) if mean_dL is not None else ""))
            _t = time.time()
            snap(t, x, g_cur, m_cur, w_cur, 0.6, sh_, t % 5 == 0 or t == n_traj - 1)
            TT["snap"] = time.time() - _t
            _t = time.time()
            S_["t"] = t + 1
            onp.save(hdir / f"x_r{rank}.tmp.npy", onp.asarray(x))
            os.replace(hdir / f"x_r{rank}.tmp.npy", hdir / f"x_r{rank}.npy")
            ar(onp.ones(1))
            if MAIN:
                (hdir / "hmc_state.tmp.json").write_text(json.dumps(S_))
                os.replace(hdir / "hmc_state.tmp.json", st_f)
            TT["save"] = time.time() - _t
            log(f"[hmc-time] traj {t}: {L_leap} gradients {TT['ug']:.1f} s ({TT['ug'] / L_leap:.1f} each), leapfrog arithmetic "
                f"{TT['leap_rest']:.1f}, before the leapfrog {TT['pre']:.1f}, diagnostics {TT['diag']:.1f}, snapshot {TT['snap']:.1f}, "
                f"state save {TT['save']:.1f}; total {time.time() - t_it:.1f} s"
                + (" | model sections " + " ".join(f"{k} {v:.1f}" for k, v in sorted(PF.acc.items(), key=lambda kv: -kv[1]) if v > 0.5)
                   if PF.ON else ""))
            if END_T is not None and time.time() + 2.5 * rec["t_traj"] + 180 > END_T:
                log(f"[hmc] stopping for the wall clock after trajectory {t}")
                break

    if PGD["on"]:
        _pa = out_dir / "state" / "pgd_alpha.json"
        if os.environ.get("LA_RESUME"):
            _pa = Path(os.environ["LA_RESUME"]) / "pgd_alpha.json"
        if os.environ.get("LA_PGD_START"):
            _st = [float(v) for v in os.environ["LA_PGD_START"].split(",")]
            pgd_set(onp.asarray(_st) if PGD["vec"] else _st[0], "LA_PGD_START")
        elif _pa.exists() and it0 > 0:
            _pj = json.load(open(_pa))
            PGD["n_upd"] = int(_pj.get("n_upd", 0))
            pgd_set(onp.asarray(_pj["gains"]) if PGD["vec"] else float(_pj["alpha"]), f"resumed from {_pa}")
        else:
            pgd_set(PGD["alpha0"], "the prior mean" if PGD["vec"] else "the model default alpha0")
        if PGD["vec"]:
            log(f"[pgd] bank gains {'PROFILED' if PGD['profile'] else 'HELD'} under the calibrated prior {PGD['prior_src']}: mean {pfmt(PGD['alpha0'])}, "
                f"sd {pfmt(PGD['sdv'])}; step cap {PGD['step_max']} x max(|g|, sd)" + ("; HMC: held at this value" if os.environ.get("LA_MODE", "map") == "hmc" else ""))
        else:
            log(f"[pgd] alpha {'PROFILED' if PGD['profile'] else 'HELD'} (prior N({PGD['alpha0']}, {PGD['sd']}), bounds [0, {PGD['amax']}], "
                f"step cap {PGD['step_max']} x alpha)" + ("; HMC: held at this value" if os.environ.get("LA_MODE", "map") == "hmc" else ""))
    if os.environ.get("LA_MODE", "map") == "hmc":
        return run_hmc()
    for it in range(it0, n_it):
        t_it = time.time()
        MT_.update(fwd=0.0, nf=0, grad=0.0, ng=0)
        if PF.ON:
            PF.clear()
        if SCHED == "tblur" and REFRESH and it / max(n_sched - 1.0, 1.0) >= REFRESH[0]:
            while REFRESH and it / max(n_sched - 1.0, 1.0) >= REFRESH[0]:
                REFRESH.pop(0)
            _t_ref = time.time()
            MK["v"] = measure_mass(e, f"it {it}")
            T_REF["last"] = T_REF["this"] = time.time() - _t_ref
            Mk = MK["v"]
            S, Y, RHO = [], [], []
            u, gU, g, m_ = U_and_grad(e, W)
            gU = proj(gU, pin)
        if TRC["on"] and tracer_frozen(it) != TRC["frozen"]:
            TRC["frozen"] = tracer_frozen(it)                # the objective changes: re-evaluate, reset the history
            log(f"[tracer] iteration {it}: coefficients now {'held at c0' if TRC['frozen'] else 'PROFILED'}")
            S, Y, RHO = [], [], []
            u, gU, g, m_ = U_and_grad(e, W)
            gU = proj(gU, pin)
        if key_of(it) != st:
            pin_old = pin
            st = key_of(it); W, Mk, pin = W_of(st), M_of(st), pin_of(st)
            if SCHED != "tblur":
                w = w_of(st)
            elif PRIOR != "cr":
                e = set_held(e, pin_old, fresh_held())    # released modes start at their fresh draw
            elif XI_RESAMPLE:
                e = (onp.asarray(e) + xi_step(st)).astype(onp.float32)
            u, gU, g, m_ = U_and_grad(e, W)
            gU = proj(gU, pin)
        q = gU
        al = []
        for s_v, y_v, r_v in zip(reversed(S), reversed(Y), reversed(RHO)):
            a_ = r_v * ipj(s_v, q); q = q - a_ * y_v; al.append(a_)
        z = pre_apply(q)
        if Y:
            dn = ipj(Y[-1], pre_apply(Y[-1]))
            gam = ipj(S[-1], Y[-1]) / dn if dn > 0 else 1.0
            z = z * gam if gam > 0 else z
        for (s_v, y_v, r_v), a_ in zip(zip(S, Y, RHO), reversed(al)):
            b_ = r_v * ipj(y_v, z); z = z + s_v * (a_ - b_)
        z = proj(z, pin)
        slope = -ipj(gU, z)
        if slope >= 0:
            S, Y, RHO = [], [], []
            z = proj(pre_apply(gU), pin); slope = -ipj(gU, z)
        lr, ok = 1.0, False
        for _ in range(8):
            x_new = jnp.asarray(e) - lr * z
            if LS_FWD:
                # trial steps cost a forward only; the adjoint runs once, on the accepted step
                u_new, st_new = U_only(x_new, W)
            else:
                u_new, g_new, g1, m1 = U_and_grad(x_new, W)
            if onp.isfinite(u_new) and u_new <= u + 1e-4 * lr * slope:
                ok = True
                if LS_FWD:
                    g_new, g1, m1 = grad_of(x_new, W, st_new)
                break
            if LS_FWD:
                del st_new
                # minimiser of the quadratic through (0, u), slope, (lr, u_new); kept in [0.1, 0.5] lr
                q = u_new - u - slope * lr
                lr = min(0.5 * lr, max(0.1 * lr, -slope * lr * lr / (2 * q))) if onp.isfinite(u_new) and q > 0 else 0.25 * lr
            else:
                lr *= 0.5
        st_new = None                                      # memory audit item 3: free the accepted forward's state now
        if not ok:
            log(f"  it {it}: line search failed; history reset")
            S, Y, RHO = [], [], []
            continue
        g_new = proj(g_new, pin)                           # the frozen modes carry no gradient
        sv, yv = x_new - jnp.asarray(e), g_new - gU
        sy = ipj(sv, yv)
        if sy > 1e-12 * onp.sqrt(max(ipj(sv, sv) * ipj(yv, yv), 1e-300)):
            S.append(sv); Y.append(yv); RHO.append(1.0 / sy)
            if len(S) > m_hist:
                S.pop(0); Y.pop(0); RHO.pop(0)
        e, u, gU, g, m_ = onp.asarray(x_new), u_new, g_new, g1, m1
        if PGD["on"] and PGD["profile"]:
            # the adjoint just ran at the accepted state: one secant-Newton step of alpha; a large move changes the objective
            # the L-BFGS pairs were collected under, so the history is reset (as for a tracer freeze change)
            _da = pgd_update(Mdl["last"]["g_pgd"] if PGD["vec"] else float(Mdl["last"]["g_pgd"]))
            if _da is not None and (_da > 0.2 if PGD["vec"] else abs(_da) > 0.2 * max(PGD["alpha"], 1e-3)):
                S, Y, RHO = [], [], []
        # the guard's per-iteration cost excludes a refresh done in this iteration (it is budgeted separately);
        # counting it made the next refresh look ~2.5 h long and stopped a chunk with 106 min left
        t_max = max(t_max, time.time() - t_it - (T_REF.pop("this", 0.0)))
        # a mass refresh at the start of the NEXT iteration costs ~len(r_edges) gradients on top of the iteration
        # (chunk 59116498 timed out inside one): budget it, so the chunk stops before rather than during it
        refresh_next = SCHED == "tblur" and bool(REFRESH) and (it + 1) / max(n_sched - 1.0, 1.0) >= REFRESH[0]
        t_refresh = (T_REF.get("last") or len(r_edges) * 0.6 * t_max) if refresh_next else 0.0
        stop_now = END_T is not None and time.time() + 2.5 * t_max + t_refresh + 180 > END_T
        diag = it % STRIDE == 0 or it == n_it - 1 or stop_now
        if diag:
            sh_ = shells(rb_update(e, pin))
            ob_ = obs_shells(RB["dL"]) if SCHED == "tblur" else obs_shells(Mdl["last_dL"]())
            log("    obs r " + " ".join(f"{t_[0]:+.2f}" for t_ in ob_) + " | A " + " ".join(f"{t_[1]:.2f}" for t_ in ob_))
            obx_ = real_diag()
            obx_.update(data_diag(g))
            hist.append(dict(it=it, stop=float(st), w=[float(v) for v in w], U=u, lr=lr, r=[float(t_[0]) for t_ in sh_],
                             A=[float(t_[1]) for t_ in sh_], t=time.time() - t0, t_it=time.time() - t_it,
                             obs_r=[float(t_[0]) for t_ in ob_], obs_A=[float(t_[1]) for t_ in ob_], obs_edges=NE.tolist(),
                             **obx_))
        else:
            hist.append(dict(it=it, stop=float(st), U=u, lr=lr, t=time.time() - t0, t_it=time.time() - t_it))
        if TRC["on"]:
            hist[-1]["tracer_c"] = [float(v) for v in TRC["c"]]
        if PGD["on"]:
            hist[-1]["pgd_alpha"], hist[-1]["pgd_g"] = ((PGD["alpha"].tolist(), onp.asarray(PGD["g"]).tolist()) if PGD["vec"] else (PGD["alpha"], PGD["g"]))
        log(f"it {it} {'stop ' + str(st) + '/' + str(n_stops) if SCHED != 'tblur' else f'k_max {st:.3f} k_pin {min(st, K_CAPPIN):.3f}'} U {u:.1f} lr {lr:.3g} |hist| {len(S)}"
            + (" c " + " ".join(f"{v:.3f}" for v in TRC["c"]) if TRC["on"] else "")
            + ((f" gains {pfmt(PGD['alpha'])}" if PGD["vec"] else f" alpha {PGD['alpha']:.4f} (g {PGD['g']:+.2e})") if PGD["on"] else "")
            + (f" r {' '.join(f'{t_[0]:+.2f}' for t_ in sh_)} A {' '.join(f'{t_[1]:.2f}' for t_ in sh_)}" if diag else "")
            + f" ({time.time() - t_it:.0f}s, total {time.time() - t0:.0f}s)")
        _ti = time.time() - t_it
        log(f"[map-time] it {it}: {MT_['nf']} forwards {MT_['fwd']:.1f} s, {MT_['ng']} gradients {MT_['grad']:.1f} s, driver "
            f"{_ti - MT_['fwd'] - MT_['grad']:.1f} s; total {_ti:.1f} s"
            + (" | model sections " + " ".join(f"{k} {v:.1f}" for k, v in sorted(PF.acc.items(), key=lambda kv: -kv[1]) if v > 0.3)
               if PF.ON else ""))
        if MAIN:
            json.dump(dict(fisher=fis, history=hist, shape=list(shape), ranks=P), open(out_dir / "anneal.json", "w"))
        if diag:
            snap(it, e, g, m_, w, st, sh_, it % (5 * STRIDE) == 0 or it == n_it - 1 or stop_now)
        if it % SAVE_EVERY == 0 or it == n_it - 1 or stop_now:
            sd = out_dir / "state"
            os.makedirs(sd, exist_ok=True)
            # two alternating generations per rank; rank 0 commits the counter only after EVERY rank has written
            # its slab (the allreduce is the barrier), so a kill at any moment leaves a consistent set
            par = (it + 1) % 2
            onp.save(sd / f"state_r{rank}_p{par}.npy", onp.asarray(e))
            ar(onp.ones(1))
            if MAIN:
                if PGD["on"]:
                    pgd_save(sd)
                (sd / "it_r0.tmp.json").write_text(json.dumps(dict(it=it + 1, p=par)))
                os.replace(sd / "it_r0.tmp.json", sd / "it_r0.json")
        if stop_now:
            log(f"[anneal] stopping for the wall clock after iteration {it} ({(END_T - time.time()) / 60:.0f} min left); "
                f"the next chunk resumes at {it + 1}")
            break


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2], sys.argv[3], seed=int(os.environ.get("LA_SEED", 0)))   # argv[2]: buffer, int or auto[:X]
