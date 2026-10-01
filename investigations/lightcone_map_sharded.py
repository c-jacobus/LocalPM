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
from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402  (initialises jax.distributed if LH_DIST=1)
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


def main(C, B, tag, seed=0):
    t0 = time.time()
    P, rank = DI.NPROC, DI.RANK
    # AUTO-RESUME (4-hour chunks): a run whose tag already has a saved state continues from it, whatever the
    # launching script does -- every rank reads rank 0's iteration counter, so the ranks cannot disagree
    _sd = M.RUNS / f"lightcone_map_sharded_{tag}" / "state"
    if not os.environ.get("LA_RESUME") and os.environ.get("LA_AUTORESUME", "1") == "1" and (_sd / "it_r0.json").exists():
        os.environ["LA_RESUME"] = str(_sd)
        os.environ["LA_IT0"] = str(json.load(open(_sd / "it_r0.json"))["it"])
    NCH, NZA = LH.NCH, LH.NZA
    shape = (NCH * C, NCH * C, NZA * C)
    assert NCH % P == 0, "each rank owns whole chunk columns in x"
    nx, x0 = shape[0] // P, rank * (shape[0] // P)
    H = FIC.E1 + FIC.HF
    frame = SH.SlabFrame(shape, x0, nx, H)
    Mdl = LH.build(C, B, seed, frame=frame)
    jax.config.update("jax_default_device", jax.local_devices(backend="cpu")[0])
    FFT = SH.DistFFT(shape, nx)
    rf, irf = FFT.rf, FFT.irf
    K, wH = FFT.kgrid(DX)
    Kj, wHj = jnp.asarray(K), jnp.asarray(wH)
    N = float(onp.prod(shape))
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
    DATA, MOCK_RES = None, None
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
    if os.environ.get("LA_RESUME") and os.environ.get("LA_SETUP_CACHE", "1") == "1" and setup_f.exists():
        CACHE = dict(onp.load(setup_f))
        winv, Dh, d_hat, b_true = CACHE["winv"], CACHE["Dh"], jnp.asarray(CACHE["d_hat"]), CACHE["b_true"]
        kb, e, g_true, dL_true = CACHE["kb"], None, None, None
        m_slab = CACHE["m_slab"] if "m_slab" in CACHE else None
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
        floor = 0.05 * float(prof[edges[1:] <= R_obs].max())
        if NBAR is None:
            sig2 = (onp.maximum(prof[idx], floor) / (M.N_BAR * DX ** 3)).astype(onp.float32)
        else:
            sig2 = (onp.maximum(prof[idx], floor) / (onp.maximum(NBAR, 1e-12) * DX ** 3)).astype(onp.float32)
        winv = onp.where(mask, 1.0 / onp.sqrt(sig2), 0.0).astype(onp.float32)
        del idx
        log(f"[lc] R_obs {R_obs:.0f} Mpc/h (f_obs {f_obs:.4f}); gbar(r) at 0.1/0.5/0.9 R_obs: "
            + " ".join(f"{float(onp.interp(fr * R_obs, 0.5 * (edges[1:] + edges[:-1]), prof)):.3f}" for fr in (0.1, 0.5, 0.9))
            + f"  ({time.time() - t0:.0f}s)")

        # ---- truth, mock, ABSOLUTE checks (CLAUDE.md READ FIRST)
        eps_true = noise(seed)
        g_true, m_true = (onp.asarray(v) for v in fwd(eps_true))
        dL_true = onp.asarray(Mdl["last_dL"]())
        pk = M.gf.load_pk()
        x8 = K * 8.0
        W8 = onp.where(x8 > 1e-8, 3 * (onp.sin(x8) - x8 * onp.cos(x8)) / onp.where(x8 > 1e-8, x8, 1) ** 3, 1.0).astype(onp.float32)
        Pk = onp.where(K > 0, pk(onp.where(K > 0, K, 1.0)), 0.0).astype(onp.float32)
        s8_exp = float(onp.sqrt(ar((wH * Pk * W8 ** 2).sum()) / (N * DX ** 3)))
        b_true = rf(dL_true)
        s8 = float(onp.sqrt(ar((wH * onp.abs(onp.asarray(b_true)) ** 2 * W8 ** 2).sum())) / N)
        del x8, W8, Pk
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
        d = g_true + noise(12345) * onp.sqrt(sig2)             # block-keyed: the data do not depend on the rank count
        if DATA is not None:
            gbar_x = onp.where(mask, NBAR * DX ** 3 / onp.maximum(winv, 1e-30) ** 2, 0.0).astype(onp.float32)
            MOCK_RES = ((d - gbar_x) * mask).astype(onp.float32)     # the model's own mock, for the absolute check
            d = onp.where(mask, gbar_x * DATA, 0.0).astype(onp.float32)
            log(f"[data] REAL DATA from {os.environ['LH_DATA']}: 'truth' diagnostics below are against a PRIOR DRAW")
        del sig2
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
        Rg, Ng = Rk.astype(onp.float32)[ki], (Nres + N * f_obs).astype(onp.float32)[ki]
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
    ipf = lambda a, b: float(ar(float(jnp.sum(jnp.asarray(a) * jnp.asarray(b), dtype=jnp.float64))))

    def U_only(x, W):
        """the objective alone (one forward); the state lets grad_of finish the gradient without a re-run."""
        x = jnp.asarray(x, DT)                                   # never let a float64 probe recompile the model
        g, m_, cache = Mdl["forward"](x, keep=True)
        Rr = jnp.asarray(rf(winvj * g)) - Dhj
        lk = 0.5 / N * float(ar(float(jnp.sum(wHj * W * jnp.abs(Rr) ** 2, dtype=jnp.float64))))
        xj = jnp.asarray(x) - PR["xi"] if PR["xi"] is not None else jnp.asarray(x)
        return 0.5 * float(ar(float(jnp.sum(xj * xj, dtype=jnp.float64)))) + lk, (g, m_, cache, Rr)

    def grad_of(x, W, st):
        g, m_, cache, Rr = st
        gct = winvj * jnp.asarray(irf(W * Rr))                   # d lik / d g (the rfft adjoint identity)
        ge = Mdl["grad_through"](jnp.asarray(x), gct, cache)
        return (jnp.asarray(x) - PR["xi"] if PR["xi"] is not None else jnp.asarray(x)) + jnp.asarray(ge), g, m_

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
    if PRIOR == "cr":
        _xi = noise(4242 + 99)                                   # the Wiener start's own draw (block-keyed)
        PR["xi"], PR["xin"] = jnp.asarray(_xi), _xi
        g2xi = (sg ** 2 * onp.asarray(rf(_xi))).astype(onp.complex64)      # g xi: the draw's unconstrained part
        del _xi

    def xi_step(km=None):
        """advance the prior centre one stop; returns the iterate's real-space shift."""
        nonlocal g2xi
        PR["n"] += 1
        new = (PCN_RHO * PR["xin"] + onp.sqrt(1.0 - PCN_RHO ** 2) * noise(7000 + PR["n"])).astype(onp.float32)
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
        PR["xi"], PR["xin"], g2xi = jnp.asarray(new), new, g2new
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
        return

    # ---- finite-difference shell Fisher of the exact likelihood at the start (cached on rank 0's disk)
    fedges = [kb[0], 0.025, 0.058, 0.133, 0.305, 0.701, kb[-1]]
    fpath = out_dir / "fisher_start.json"
    W1 = taper(onp.eye(6)[0])
    if os.environ.get("LA_SMOKE", "0") == "1":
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
            v = jnp.asarray(irf(jnp.asarray(onp.where(mk, onp.exp(2j * onp.pi * prng.random(K.shape)), 0.0).astype(onp.complex64))))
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
    mdir = M.RUNS / f"ms_msl_movie_{tag}"
    if MAIN:
        mdir.mkdir(parents=True, exist_ok=True)
    iz = shape[2] // 2
    disp = jnp.asarray(smoothstep_taper(K, 0.6, 6.0), DT)
    t_hat = jnp.asarray(CACHE["t_hat"] if CACHE is not None else rf(g_true))
    six, six_meta = dict(ic=[], dm=[], gsm=[], dsm=[], tsm=[]), []
    hist0 = []
    if os.environ.get("LA_RESUME") and MAIN and (mdir / "frames.npz").exists():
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

    def gslab(a, ds=2):                                    # global mid-z slab, 5 cells thick, ds x downsampled
        loc = onp.asarray(a, onp.float32)[:, :, iz - 2:iz + 3].mean(-1)
        g2 = onp.zeros((shape[0], shape[1]), onp.float32)
        g2[x0:x0 + nx] = loc
        g2 = ar(g2).astype(onp.float32)
        return g2.reshape(shape[0] // ds, ds, shape[1] // ds, ds).mean((1, 3))

    def snap(it, x, g, m_, w, st, sh_, write):
        filt = jnp.asarray(smoothstep_taper(K, st, TAPER_W), DT) if SCHED == "tblur" else disp * jnp.sqrt(taper(w))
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
                {"boxsize": shape[0] * DX, "extent": [shape[0] * DX, shape[1] * DX], "dx": 2 * DX,
                 "slab": "x-y through the observer, radial LOS", "ylabel": r"$y \quad [h^{-1}\,\mathrm{Mpc}]$",
                 "k_edges": K_EDGES.tolist(), "param": "eps", "run_label": "sharded lightcone MAP, FFT-free ICs",
                 "meta": six_meta}))
    if DATA is not None and MOCK_RES is not None:
        # ABSOLUTE check (CLAUDE.md READ FIRST, for real data): the data's band power against the model's own mock
        # (prior draw + the same noise model) in the same footprint. Low k: (b_data / b_model)^2 of the tracer;
        # high k (noise-dominated): ~1 if the kappa-Poisson noise model is right. Neither is a ratio of the fit.
        cm = data_shells(gbar_x + MOCK_RES)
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
                  t_hat=onp.asarray(t_hat), six_truth_ic=six_truth_ic, kb=kb, skew=skew, dmax=dmax, m_slab=m_slab,
                  xwf_hat=xwf_hat, sg=sg)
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
                ph = onp.exp(2j * onp.pi * prng.random(K.shape))     # drawn for every shell: a fixed stream
                if ar(mk.sum()) == 0:
                    continue
                v = jnp.asarray(irf(jnp.asarray(onp.where(mk, ph, 0.0).astype(onp.complex64))))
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
            RB["dLx"] = onp.array(Mdl["last_dL"]())       # the REALISATION's own delta_L (the last forward's)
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
            REFRESH = [f_ for f_ in REFRESH if f_ > it0 / max(n_sched - 1.0, 1.0)]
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
    ipj = ipf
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
    # chunked runs: stop cleanly before the allocation ends (LA_END_TIME / Slurm's end time, epoch seconds)
    END_T = os.environ.get("LA_END_TIME") or os.environ.get("SLURM_JOB_END_TIME")
    END_T = float(END_T) if END_T else None
    SAVE_EVERY = int(os.environ.get("LA_SAVE_EVERY", 1))
    t_max = 0.0
    # diagnostics (RB estimate, shells, movie frame) every STRIDE iterations: they cost an IC synthesis and
    # several global FFTs, ~15% of a large run's iteration
    STRIDE = int(os.environ.get("LA_STRIDE", 1 if len(Mdl["chunks"]) * P <= 4 else 3))
    sh0 = shells(rb_update(e, pin))
    ob0 = obs_shells(RB["dL"]) if SCHED == "tblur" else obs_shells(Mdl["last_dL"]())
    log("    obs r " + " ".join(f"{t_[0]:+.2f}" for t_ in ob0) + " | A " + " ".join(f"{t_[1]:.2f}" for t_ in ob0)
        + "   (observed region, shells " + " ".join(f"{v:.3f}" for v in NE) + ")")
    real_diag()
    data_diag(g)
    if not six_meta:                                       # a resumed run already has this frame
        snap(it0 - 1, e, g, m_, w, st, sh0, True)
    log(f"[anneal] start: stop {st if SCHED != 'tblur' else f'k_max {st:.3f}'} U {u:.1f} r {' '.join(f'{t_[0]:+.2f}' for t_ in sh0)} ({time.time() - t0:.0f}s)")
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
                ph = onp.exp(2j * onp.pi * prng.random(K.shape))
                if ar(mk.sum()) == 0:
                    continue
                v = jnp.asarray(irf(jnp.asarray(onp.where(mk, ph, 0.0).astype(onp.complex64))))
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
        Kc = onp.log(onp.clip(K, onp.exp(lc[0]), onp.exp(lc[-1])))

        def mass_of(w):
            Fw = onp.maximum((LFa * onp.asarray(w)[None, :]).sum(1), 1e-10)
            return jnp.asarray(onp.where(K > 0, 1.0 + onp.exp(onp.interp(Kc, lc, onp.log(Fw))), 1.0), DT)
        vel = lambda p, Mw: jnp.asarray(irf(jnp.asarray(rf(p)) / Mw))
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
        Wt, Mw = taper(w_cur), mass_of(w_cur)
        u, gU, g_cur, m_cur = U_and_grad(x, Wt)
        RB["dLx"] = onp.array(Mdl["last_dL"]())
        log(f"[hmc] start: L {L_leap}, {n_traj} trajectories, warm-up to {n_warm:.0f} accepts, eps {onp.exp(S_['log_eps']):.4f}, "
            f"U {u:.1f}  ({time.time() - t0:.0f}s)")
        rngu = onp.random.default_rng(777 + S_["t"])
        for t in range(S_["t"], n_traj):
            t_it = time.time()
            w_new = w_at(S_["n_acc"])
            if not onp.allclose(w_new, w_cur):
                w_cur, Wt, Mw = w_new, taper(w_new), mass_of(w_new)
                u, gU, g_cur, m_cur = U_and_grad(x, Wt)
            # cap the dual-averaging iterate: on the DESI slab dH goes from -2..-15 at eps 0.04 to +60..+82 at
            # 0.068-0.075, so uncapped DA burned every other 27-min trajectory on a rejection (chunks 59154165/67)
            eps = min(float(onp.exp(S_["log_eps"])), float(os.environ.get("LA_HMC_EPS_MAX", 0.05)))
            p = jnp.asarray(irf(jnp.asarray(onp.sqrt(onp.asarray(Mw)) * onp.asarray(rf(noise(20000 + t))))))
            K0 = 0.5 * ipf(p, vel(p, Mw))
            xn, pn, gn = jnp.asarray(x), p - 0.5 * eps * gU, gU
            for l in range(L_leap):
                xn = xn + eps * vel(pn, Mw)
                un, gn, gx, mx = U_and_grad(xn, Wt)
                pn = pn - (eps if l < L_leap - 1 else 0.5 * eps) * gn
            K1 = 0.5 * ipf(pn, vel(pn, Mw))
            dH = (un + K1) - (u + K0)
            a = float(onp.exp(min(0.0, -dH))) if onp.isfinite(dH) else 0.0
            acc = rngu.random() < a
            if acc:
                x, u, gU, g_cur, m_cur = onp.asarray(xn), un, gn, gx, mx
                RB["dLx"] = onp.array(Mdl["last_dL"]())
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
            sh_ = shells(RB["dLx"])
            ox = real_diag()
            rec = dict(t=t, acc=bool(acc), a=a, dH=float(dH), eps=eps, n_acc=S_["n_acc"], U=u, w=[float(v) for v in w_cur],
                       t_traj=time.time() - t_it, **ox)
            if mean_dL is not None:
                om = obs_shells(mean_dL / n_mean)
                rec.update(mean_sqrt_rA=[float(onp.sqrt(max(r_ * A_, 0.0))) for r_, A_ in om],
                           mean_r_minus_A=[float(abs(r_ - A_)) for r_, A_ in om], n_mean=n_mean)
            S_["hist"].append(rec)
            log(f"traj {t} a {a:.2f} {'A' if acc else '-'} dH {dH:+.3g} eps {eps:.4f} n_acc {S_['n_acc']} w0 {w_cur[0]:.3f} "
                f"U {u:.1f} ({time.time() - t_it:.0f}s, total {time.time() - t0:.0f}s)"
                + (f" | mean sqrt(rA) " + " ".join(f"{v:.2f}" for v in rec['mean_sqrt_rA'][:7]) if mean_dL is not None else ""))
            snap(t, x, g_cur, m_cur, w_cur, 0.6, sh_, t % 5 == 0 or t == n_traj - 1)
            S_["t"] = t + 1
            onp.save(hdir / f"x_r{rank}.tmp.npy", onp.asarray(x))
            os.replace(hdir / f"x_r{rank}.tmp.npy", hdir / f"x_r{rank}.npy")
            ar(onp.ones(1))
            if MAIN:
                (hdir / "hmc_state.tmp.json").write_text(json.dumps(S_))
                os.replace(hdir / "hmc_state.tmp.json", st_f)
            if END_T is not None and time.time() + 2.5 * rec["t_traj"] + 180 > END_T:
                log(f"[hmc] stopping for the wall clock after trajectory {t}")
                break

    if os.environ.get("LA_MODE", "map") == "hmc":
        return run_hmc()
    for it in range(it0, n_it):
        t_it = time.time()
        if SCHED == "tblur" and REFRESH and it / max(n_sched - 1.0, 1.0) >= REFRESH[0]:
            while REFRESH and it / max(n_sched - 1.0, 1.0) >= REFRESH[0]:
                REFRESH.pop(0)
            MK["v"] = measure_mass(e, f"it {it}")
            Mk = MK["v"]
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
        t_max = max(t_max, time.time() - t_it)
        # a mass refresh at the start of the NEXT iteration costs ~len(r_edges) gradients on top of the iteration
        # (chunk 59116498 timed out inside one): budget it, so the chunk stops before rather than during it
        refresh_next = SCHED == "tblur" and bool(REFRESH) and (it + 1) / max(n_sched - 1.0, 1.0) >= REFRESH[0]
        t_refresh = len(r_edges) * 0.6 * t_max if refresh_next else 0.0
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
        log(f"it {it} {'stop ' + str(st) + '/' + str(n_stops) if SCHED != 'tblur' else f'k_max {st:.3f} k_pin {min(st, K_CAPPIN):.3f}'} U {u:.1f} lr {lr:.3g} |hist| {len(S)}"
            + (f" r {' '.join(f'{t_[0]:+.2f}' for t_ in sh_)} A {' '.join(f'{t_[1]:.2f}' for t_ in sh_)}" if diag else "")
            + f" ({time.time() - t_it:.0f}s, total {time.time() - t0:.0f}s)")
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
                (sd / "it_r0.tmp.json").write_text(json.dumps(dict(it=it + 1, p=par)))
                os.replace(sd / "it_r0.tmp.json", sd / "it_r0.json")
        if stop_now:
            log(f"[anneal] stopping for the wall clock after iteration {it} ({(END_T - time.time()) / 60:.0f} min left); "
                f"the next chunk resumes at {it + 1}")
            break


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
