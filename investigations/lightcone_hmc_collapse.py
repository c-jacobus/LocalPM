"""EXPERIMENTAL: a NON-PERIODIC, lightcone-geometry HMC over initial phases, with the collapse
tracer and RSD, observer in the corner of a 1 Gpc/h box.

What is new here versus everything before it. Sec 58's chains sample a PERIODIC 250 Mpc/h box at a
single output epoch. The lightcone work evolves open chunks but only ever FORWARD. This puts the
three together: the forward model is `hyppm.chunked.run_chunk` (open boundary, buffer, 2LPT ghosts
from the super-box, particle-inflow BC), every particle is observed at the epoch its own comoving
distance from a CORNER observer crosses the shrinking shell, the tracer is the collapse ladder with
radial redshift-space displacement, and `jax.grad` of the resulting likelihood drives HMC.

Geometry (the pattern PHASE_RESULTS sec 32 established for a survey window, with a lightcone
instead of a static footprint):

    prior/ICs       periodic SUPER-BOX, 1000 Mpc/h, RES 512, dx = 1.953125
    observed        a 500 Mpc/h cube at the corner (256 cells), observer at (0,0,0)
    dynamics        ONE open chunk: that cube + a 50.8 Mpc/h buffer (res_local 308)

`dx` is NOT free: the collapse ladder's levels are PHYSICAL smoothing scales,
`sigma_l = 0.863 * 1.1696^(l+2)` Mpc/h, i.e. `2.2-9.1` Mpc/h for the active levels 4-13, and they
are calibrated at `dx = 1.953`. Coarsening the grid to buy speed would leave the low levels
unresolved (at `dx = 3.9` only levels 12-13 survive), so the box size, not the resolution, is what
gets reduced to make the chain affordable.

The lightcone selection is a per-particle gather over the step history: for particle `i`, find the
BullFrog step whose bracket contains the crossing of `|x_i(a)|` with `r_shell(a)`, and interpolate
linearly between those two snapshots. That is differentiable in the positions (the bracket index is
treated as constant, as in every selection this project already uses).

usage: python lightcone_hmc_collapse.py [N_ITER] [L_LEAP]
env: LH_RES_SUPER, LH_NC, LH_BUF, LH_NP, LH_NBAR, LH_MOVIE, LH_SEED, LH_EPS, LH_FORWARD_ONLY
"""
import json
import os
import sys
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm import chunked, hyperbolic
from hyppm.inference import heft_common as hc
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_map import rAcosdphi_by_kshell
from hyppm.tracer import halo_surrogate as hs
from hyppm.tracer import hs_collapse_anneal as A
from hyppm.ic.local_2lpt import fft_2lpt
from hyppm.paint import deposit_plain

BOX = float(os.environ.get("LH_BOX", 1000.0))
RES = int(os.environ.get("LH_RES_SUPER", 512))
NC = int(os.environ.get("LH_NC", 256))          # observed cube, cells
BUF = int(os.environ.get("LH_BUF", 26))         # buffer, cells (50.8 Mpc/h)
N_P = int(os.environ.get("LH_NP", 8))
N_BAR = float(os.environ.get("LH_NBAR", 3.0e-3))
SEED = int(os.environ.get("LH_SEED", 0))
A_INI, A_END = 1.0 / 100.0, 1.0
CS = 1.0
DX = BOX / RES
NL = NC + 2 * BUF
BOX_L = NL * DX
RES_GH = int(os.environ.get("LH_RES_GH", 128))  # decoupled (coarse) ghost mesh
GH_F = RES // RES_GH
OUT = "/pscratch/sd/c/cjacobus/hyppm_runs/lightcone_hmc"
LEVELS = list(range(4, 14))
DT32 = int(os.environ.get("LH_DTYPE", 64)) == 32


def comoving_shell(cosmo, a_grid):
    """r_shell(a): comoving distance light has travelled from the observer by scale factor a.
    `driver.conformal_time_increments` is this project's own conformal-time bookkeeping, and with
    c = 1 the comoving distance IS the elapsed conformal time, so the shell radius at a step
    boundary is the conformal time remaining between that boundary and a = 1."""
    from hyppm import driver
    d_eta = onp.asarray(driver.conformal_time_increments(cosmo, onp.asarray(a_grid)))
    # r at boundary n = sum of the increments from n to the end (distance still to be traversed)
    return onp.concatenate([onp.cumsum(d_eta[::-1])[::-1], [0.0]])


def build_problem(fwd_only=False):
    """Everything up to and including the start: forward model, mock, likelihood, Wiener start.

    Shared by this HMC runner and `lightcone_anneal_collapse.py`, so the two measure the SAME
    posterior from the SAME start rather than two copies that can drift apart. Returns None in
    forward-only mode, else a dict of the objects the samplers/optimisers need."""
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()

    cosmo = hc.build_cosmo()
    B, tau_l, masses, bvec, sig_los, gamma = A.load_collapse_config()
    lad = hs.build_ladder(DX, NL)
    s2x, x2s, log_prior, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    x_true = s2x(draw(onp.random.default_rng(SEED))).at[0, 0, 0].set(0.0)

    from hyppm import driver
    from hyppm.bullfrog import BullFrogSchedule
    sched = driver.bullfrog_schedule(cosmo, A_INI, A_END, N_P)
    # Option A + float32: today's cost work measured these at ~2.7x together, with the substep
    # budget set by e-folds at the OPEN chunk's own lowest Dirichlet mode rather than the full CFL.
    k_min = onp.sqrt(3.0) * onp.pi / ((NL + 1) * DX)
    TAU_A = float(2.0 * CS * k_min)
    _m_cfl, _deta = driver.subcycle_counts(cosmo, sched["all_a"], DX, CS)
    EF = float(os.environ.get("LH_EFOLDS", 3.5))
    _m_b = [min(int(mf), max(4, int(onp.ceil(EF / (TAU_A * float(dv) / 2.0)))))
            for mf, dv in zip(_m_cfl, _deta)]
    SCHED_A = BullFrogSchedule(
        alpha=tuple(float(v) for v in sched["alpha"]), beta=tuple(float(v) for v in sched["beta"]),
        ddrift1=tuple(float(v) for v in sched["ddrift1"]),
        ddrift2=tuple(float(v) for v in sched["ddrift2"]),
        m_n=tuple(_m_b), deta_n=tuple(float(v) for v in _deta),
        all_a=tuple(float(v) for v in sched["all_a"]),
        all_D=tuple(float(v) for v in sched["all_D"]))
    print(f"  substeps: {sum(_m_cfl)} (full CFL) -> {sum(_m_b)} ({EF} e-folds at the chunk's "
          f"own k_min)", flush=True)
    r_shell = comoving_shell(cosmo, sched["all_a"])
    growth_step = onp.array([float(a * cosmo.Dplusda(a)) for a in sched["all_a"]])
    print(f"  lightcone shells (Mpc/h, step boundaries): "
          + " ".join(f"{r:.0f}" for r in r_shell), flush=True)
    R_MAX = onp.sqrt(3.0) * NC * DX          # farthest corner of the observed cube
    K0 = int(max(0, onp.searchsorted(-r_shell, -R_MAX) - 1))   # first boundary the shell enters
    print(f"  lightcone spans r <= {R_MAX:.0f} Mpc/h; shell enters the box at boundary {K0} "
          f"of {N_P} -> keeping {N_P - K0 + 1} snapshots", flush=True)
    print(f"  observed cube {NC*DX:.0f} Mpc/h at the corner of a {BOX:.0f} Mpc/h super-box; "
          f"buffer {BUF*DX:.1f}; res_local {NL}; dx {DX:.4f}", flush=True)

    # ---- Lagrangian grids: local patch (corner-anchored) and the coarse ghost mesh
    q_full = onp.asarray(DiscoDJ(dim=3, res=RES, boxsize=BOX, cosmo=hc.QUIJOTE_COSMO_KWARGS,
                                 precision="double").q).reshape(RES, RES, RES, 3)
    lo = -BUF
    idx = (onp.arange(lo, lo + NL) % RES)
    # local frame: build the patch's Lagrangian grid directly, so a wrapped index set cannot
    # produce a discontinuous coordinate (the corner chunk wraps on three faces).
    ax = (onp.arange(NL) * DX).astype(onp.float64)
    DTY = jnp.float32 if DT32 else jnp.float64
    q_loc = jnp.asarray(onp.stack(onp.meshgrid(ax, ax, ax, indexing="ij"),
                                  axis=-1).reshape(-1, 3), dtype=DTY)
    q_gh = jnp.asarray(onp.asarray(DiscoDJ(dim=3, res=RES_GH, boxsize=BOX,
                                           cosmo=hc.QUIJOTE_COSMO_KWARGS,
                                           precision="double").q).reshape(-1, 3), dtype=DTY)
    ghost_idx = chunked.build_ghost_idx(lo, lo + NL, lo, lo + NL, lo, lo + NL, GH_F, RES_GH)

    sl = (slice(BUF, BUF + NC),) * 3
    q_core = onp.asarray(q_loc).reshape(NL, NL, NL, 3)[sl]          # local-frame core positions
    obs = onp.array([BUF * DX, BUF * DX, BUF * DX])                  # observer, local frame

    def forward(s_field, collect=False):
        """whitened field -> lightcone, redshift-space collapse galaxy field on the observed cube."""
        # `s_field` is ALREADY in whitened coordinates (`x_true = s2x(draw(...))`), so applying
        # `s2x` again here double-whitens and divides the universe by sqrt(P) twice -- the
        # amplitude-miscalibration failure mode this project's READ FIRST section is about. The
        # tell was a galaxy field with sigma = 0.0000: no level crosses the barrier.
        x_hat = s_field.at[0, 0, 0].set(0.0)

        # The super-box 2LPT (three RES^3 vector fields from global FFTs) is the BACKWARD memory
        # peak: un-checkpointed it asked for 64.7 GiB at RES=512. `jax.checkpoint` recomputes it in
        # the backward pass instead of storing every FFT intermediate -- the same store-vs-recompute
        # trade this project already relies on for the BullFrog step loop.
        @jax.checkpoint
        def _lpt(xh):
            dL = jnp.fft.irfftn(x2s(xh), s=(RES,) * 3)
            d_in = dL.astype(jnp.float32) if DT32 else dL
            ps1, ps2 = fft_2lpt(d_in, BOX)
            a1 = ps1.reshape(RES, RES, RES, 3)
            a2 = ps2.reshape(RES, RES, RES, 3)
            return (a1[onp.ix_(idx, idx, idx)].reshape(-1, 3),
                    a2[onp.ix_(idx, idx, idx)].reshape(-1, 3),
                    a1[::GH_F, ::GH_F, ::GH_F].reshape(-1, 3),
                    a2[::GH_F, ::GH_F, ::GH_F].reshape(-1, 3),
                    dL[onp.ix_(idx, idx, idx)])

        p1, p2, gh1, gh2, dl_loc_full = _lpt(x_hat)
        delta_L = None

        hx, hpi, _n, _b, _r = chunked.run_chunk(
            cosmo, q_loc, p1, p2, q_gh, gh1, gh2,
            NL, BOX_L, DX, RES_GH, BOX, DX * GH_F,
            lo, lo + NL, lo, lo + NL, lo, lo + NL,
            A_INI, A_END, N_P, cs=CS, shell_width=10,
            chunk_size_local=NL ** 2, n_chunks_ghost=1,
            apply_correction=True, warmstart_step0=500, warmstart_per_step=0,
            use_checkpoint=True, collect_history=True, collect_from=K0, ghost_idx=ghost_idx,
            schedule=SCHED_A, tau=TAU_A, dtype_num=int(os.environ.get("LH_DTYPE", 64)))

        # ---- lightcone selection: the step bracket whose crossing contains each particle
        d = jnp.linalg.norm(hx - jnp.asarray(obs)[None, None, :], axis=-1)   # (n_keep, N)
        r_keep = jnp.asarray(r_shell[K0:])
        n_keep = r_keep.shape[0] - 1
        rs = r_keep[:, None]
        # r_shell SHRINKS with a (light emitted early arrives now from far away), so a particle
        # at comoving distance `d` is observed at the first boundary where r_shell has fallen
        # BELOW d. `not_yet` counts the early boundaries where the shell is still outside it.
        not_yet = d <= rs
        j = jnp.clip(jnp.sum(not_yet, axis=0), 0, n_keep)   # first boundary at/after the crossing
        j0 = jnp.clip(j - 1, 0, n_keep)
        ar = jnp.arange(hx.shape[1])
        x1, x0_ = hx[j, ar], hx[j0, ar]
        p1_, p0_ = hpi[j, ar], hpi[j0, ar]
        d1, d0 = d[j, ar], d[j0, ar]
        r1, r0 = r_keep[j], r_keep[j0]
        den = (d1 - d0) - (r1 - r0)
        w = jnp.clip(jnp.where(jnp.abs(den) > 1e-12, ((r0 - d0) / den), 0.0), 0.0, 1.0)[:, None]
        x_lc = x0_ * (1 - w) + x1 * w
        pi_lc = p0_ * (1 - w) + p1_ * w
        g_keep = jnp.asarray(growth_step[K0:])
        gl = g_keep[j0] * (1 - w[:, 0]) + g_keep[j] * w[:, 0]

        # ---- RADIAL redshift-space displacement (a corner observer has no single LOS axis)
        rvec = x_lc - jnp.asarray(obs)[None, :]
        rhat = rvec / jnp.clip(jnp.linalg.norm(rvec, axis=-1, keepdims=True), 1e-6)
        pos_s = x_lc + jnp.sum(pi_lc * rhat, axis=-1, keepdims=True) * gl[:, None] * rhat

        # ---- collapse ladder weights from the LOCAL initial field (Lagrangian bias)
        dl_loc = dl_loc_full
        tot = hs.survival_totals(dl_loc, lad, B, tau_l)
        d_s = jnp.zeros((NL,) * 3, dtype=pos_s.dtype)
        for L, p_l, d_l in hs.first_crossing_iter(dl_loc, lad, B, tau_l, tot):
            if L.index not in LEVELS:
                continue
            wgt = p_l * hs.peak_weight(d_l, lad.dx_at(L.n_dec), mode="hessian", sharp=1.0)
            if L.n_dec:
                wgt = hs.prolong(wgt, L.n_dec) / (8.0 ** L.n_dec)
            d_s = d_s + bvec[f"C{L.index}"] * deposit_plain(
                pos_s, wgt.reshape(-1, 1).astype(pos_s.dtype), NL, BOX_L, worder=3)
        if collect:
            dm = deposit_plain(x_lc, jnp.ones((x_lc.shape[0], 1), dtype=x_lc.dtype),
                               NL, BOX_L, worder=3)
            return d_s[sl], dm[sl], jnp.asarray(dl_loc)[sl]
        return d_s[sl]

    # ---- ABSOLUTE calibration gate (the standing rule: never a ratio, never from the same mock)
    _dl = onp.asarray(jnp.fft.irfftn(x2s(x_true.at[0, 0, 0].set(0.0)), s=(RES,) * 3))
    print(f"  [calib] delta_L: std = {_dl.std():.4f}, skew = "
          f"{float(((_dl - _dl.mean()) ** 3).mean() / _dl.std() ** 3):+.3f} "
          f"(a LINEAR field: skew ~ 0, std ~ O(1) at this dx)", flush=True)
    assert 0.3 < _dl.std() < 30.0, f"delta_L std {_dl.std():.4f} is not a plausible linear field"

    # ---- mock
    print(f"  building the mock ... ({time.time()-t0:.0f}s)", flush=True)
    d_clean = forward(x_true)
    noise_var = 1.0 / (N_BAR * DX ** 3)
    # LH_NOISE=poisson: the galaxies are COUNTS, N ~ Poisson(n_bar dx^3 d), so a
    # cluster's count scatters as sqrt(N) rather than with the mean-density error bar every cell
    # gets under the default homoscedastic Gaussian mock (whose data the likelihood then matches
    # exactly -- an inverse crime that makes a cluster cell ~d times too informative).
    NOISE = os.environ.get("LH_NOISE", "gauss")
    if NOISE == "poisson":
        # the collapse tracer's field is a DENSITY in units of the mean (non-negative, mean ~1), not
        # a contrast: the expected count per cell is n_bar dx^3 * d, and the data are N / (n_bar dx^3)
        # in the same units, so model and data agree in expectation and the variance at mean
        # density equals the homoscedastic noise_var
        d_np = onp.asarray(d_clean)
        lam = N_BAR * DX ** 3 * d_np
        print(f"  [mock] Poisson: galaxy field is a density in units of the mean: min {d_np.min():.4g}, "
              f"mean {d_np.mean():.4f}; fraction of cells < 0 = {float(onp.mean(lam < 0)):.2e} "
              f"(clipped to 0); expected {float(lam.sum()):.0f} galaxies", flush=True)
        n_gal = onp.random.default_rng(12345).poisson(onp.clip(lam, 0.0, None))
        D_obs = jnp.asarray(n_gal / (N_BAR * DX ** 3), dtype=d_clean.dtype)
        print(f"  [mock] {int(n_gal.sum())} galaxies in the cube; std(D - d_clean) "
              f"{float(jnp.std(D_obs - d_clean)):.3f} vs mean-density sqrt(noise_var) "
              f"{onp.sqrt(noise_var):.3f}", flush=True)
    else:
        assert NOISE == "gauss", f"LH_NOISE={NOISE}"
        D_obs = d_clean + jnp.asarray(onp.random.default_rng(12345).normal(
            scale=onp.sqrt(noise_var), size=d_clean.shape))
    norm_ll = 1.0 / noise_var
    print(f"  mock: sigma(d_gal) = {float(jnp.std(d_clean)):.4f}, noise rms "
          f"{onp.sqrt(noise_var):.4f}, n_bar {N_BAR:.1e}  ({time.time()-t0:.0f}s)", flush=True)

    def U(s):
        r = forward(s) - D_obs
        return 0.5 * norm_ll * jnp.sum(r ** 2) - log_prior(s.at[0, 0, 0].set(0.0))

    if fwd_only:
        json.dump({"sigma_gal": float(jnp.std(d_clean)), "shells": r_shell.tolist(),
                   "wall_s": time.time() - t0}, open(f"{OUT}/forward_only.json", "w"), indent=1)
        onp.savez_compressed(f"{OUT}/forward_fields.npz",
                             **dict(zip(("gal", "dm", "ic"),
                                        [onp.asarray(v) for v in forward(x_true, collect=True)])))
        print(f"  forward-only done ({time.time()-t0:.0f}s)", flush=True)
        return

    vg = jax.jit(jax.value_and_grad(U))
    print(f"  compiling gradient ...", flush=True)
    # START. Neither of the two obvious choices measures convergence: a TRUTH start is trivially
    # self-fulfilling (it holds cos = 1 and says nothing), and a COLD prior draw only measures
    # exploration cost through a deep nonlinear model (sec 58). The production pipeline starts from
    # the WIENER FILTER of the data (sec 57), so that is the default here and the only start whose
    # convergence is informative.
    #
    # The filter is the sec-57 construction, reusing `heft_p3_1_wf_warmstart.calibrate_response`
    # unmodified: T(k) and N_eff(k) measured on INDEPENDENT prior draws (never the truth). One
    # wrinkle specific to this geometry -- the data live on the observed cube while the IC lives on
    # the super-box -- is handled by embedding the cube into the super-box grid and calibrating the
    # response THROUGH that embedding, so the window is absorbed into T(k) self-consistently.
    K_EDGES = onp.array([2 * onp.pi / BOX, 0.06, 0.14, 0.31, 0.70, onp.pi * RES / BOX])
    kv = onp.fft.fftfreq(RES, d=DX) * 2 * onp.pi
    kmag = onp.sqrt(sum(k ** 2 for k in onp.meshgrid(kv, kv, kv[:RES // 2 + 1], indexing="ij")))
    s_true_phys = x2s(x_true.at[0, 0, 0].set(0.0))

    def shells(sf):
        return rAcosdphi_by_kshell(x2s(sf.at[0, 0, 0].set(0.0)), s_true_phys, kmag, K_EDGES)

    # sec 58.8's estimator and convergence test, reported by DEFAULT -- because reporting the
    # per-state cos instead is what produced sec 59.3's retracted reading of this very chain.
    #   sqrt(r*A) = sqrt(<m x>/<x^2>) estimates r(posterior mean, truth) WITHOUT the chain-noise
    #     bias that inflates <m^2>, so it is meaningful at any number of samples;
    #   |r - A| -> 0 is the convergence test: the tower property forces r = A for the TRUE
    #     posterior mean, so a running mean that still has r != A has not converged.
    # Both are properties of the RUNNING MEAN. A single state's r must fall BELOW the mean's --
    # that is the theorem working, never evidence of a defect.
    def mean_diag(sbar):
        tb = shells(sbar)
        return ([float(onp.sqrt(max(x[3] * x[4], 0.0))) for x in tb],
                [float(abs(x[3] - x[4])) for x in tb])

    start_mode = os.environ.get("LH_START", "wf")
    wf_parts = {}
    if start_mode == "truth":
        s = jnp.asarray(x_true.at[0, 0, 0].set(0.0))
    elif start_mode == "prior":
        s = jnp.asarray(s2x(draw(onp.random.default_rng(7))).at[0, 0, 0].set(0.0))
    else:
        from hyppm.inference.heft_p3_1_wf_warmstart import calibrate_response, shell_to_grid
        from hyppm.inference.heft_prior import build_p_lin_grid
        t_wf = time.time()

        def fwd_padded(s_hat_phys):
            g = forward(s2x(s_hat_phys).at[0, 0, 0].set(0.0))
            return jnp.zeros((RES,) * 3, dtype=g.dtype).at[:NC, :NC, :NC].set(g)

        kv2 = onp.fft.fftfreq(RES, d=DX) * 2 * onp.pi
        kmag_f = onp.sqrt(sum(k ** 2 for k in onp.meshgrid(kv2, kv2, kv2[:RES // 2 + 1],
                                                           indexing="ij")))
        k_ed = onp.geomspace(2 * onp.pi / BOX * 0.999,
                             onp.sqrt(3) * onp.pi * RES / BOX * 1.001, 25)
        T_sh, N_sh = calibrate_response(fwd_padded, draw, onp.random.default_rng(4242),
                                        kmag_f, k_ed)
        T_g = shell_to_grid(T_sh, kmag_f, k_ed)
        p_lin, _w, _k = build_p_lin_grid(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
        S_g = onp.where(onp.isfinite(onp.asarray(p_lin)), onp.asarray(p_lin), 0.0) \
            * (RES ** 6 / BOX ** 3)
        # the data are noisy only inside the observed cube, so the padded field's noise power is
        # NC^3 * noise_var per mode, not RES^3 * noise_var
        N_g = shell_to_grid(N_sh, kmag_f, k_ed) + NC ** 3 * noise_var
        filt = onp.where(S_g > 0, T_g * S_g / (T_g ** 2 * S_g + N_g), 0.0)
        D_pad = jnp.fft.rfftn(jnp.zeros((RES,) * 3).at[:NC, :NC, :NC].set(D_obs))
        s = s2x(jnp.asarray(filt) * D_pad).at[0, 0, 0].set(0.0)
        g_wf = jnp.asarray(onp.where(S_g > 0, N_g / (T_g ** 2 * S_g + N_g), 1.0))
        wf_parts = dict(x_wf=s, g_wf=g_wf, T_g=T_g, N_g=N_g, S_g=S_g, T_sh=T_sh, k_ed=k_ed)
        if start_mode == "wfcr":
            # sec 57's CONSTRAINED REALISATION: the WF mean is amplitude-suppressed by
            # construction (it is a posterior MEAN), so a chain started on it begins with no power
            # in the modes the data do not constrain -- which is exactly the "empty outside the
            # footprint" the bare-WF chain never recovered from. Adding the filter's own posterior
            # noise, x = x_WF + sqrt(g) xi with g = N/(T^2 S + N), restores prior variance there by
            # the Wiener identity while leaving the constrained modes at the filter's estimate.
            xi = s2x(draw(onp.random.default_rng(3000 + SEED))).at[0, 0, 0].set(0.0)
            s = (s + jnp.sqrt(g_wf) * xi).at[0, 0, 0].set(0.0)
            print(f"    [WF] constrained realisation: g = {float(jnp.min(g_wf)):.3f}.."
                  f"{float(jnp.max(g_wf)):.3f}", flush=True)
        tb = shells(s)
        print(f"    [WF] Wiener start ({time.time()-t_wf:.0f}s): T(k) "
              + " ".join(f"{v:.3g}" for v in T_sh[::6]) + "  | cos "
              + " ".join(f"{x[5]:+.3f}" for x in tb) + "  | A "
              + " ".join(f"{x[4]:.2f}" for x in tb), flush=True)
    return dict(K_EDGES=K_EDGES, draw=draw, forward=forward, mean_diag=mean_diag, s=s, s2x=s2x,
                shells=shells, t0=t0, vg=vg, x2s=x2s, x_true=x_true, U=U, D_obs=D_obs,
                d_clean=d_clean, noise_var=noise_var, norm_ll=norm_ll, log_prior=log_prior,
                kmag=kmag, s_true_phys=s_true_phys, start_mode=start_mode, **wf_parts)


def main():
    n_iter = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    n_leap = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    movie = os.environ.get("LH_MOVIE", "")
    P = build_problem(os.environ.get("LH_FORWARD_ONLY", "") == "1")
    if P is None:
        return
    K_EDGES, draw, forward, mean_diag, s, s2x, shells, t0, vg, x2s, x_true = (
        P[k] for k in ("K_EDGES", "draw", "forward", "mean_diag", "s", "s2x", "shells", "t0",
                       "vg", "x2s", "x_true"))
    tg = time.time()
    u, g = vg(s); u = float(u); g.block_until_ready()
    print(f"  gradient OK: U = {u:.6e}  |grad| = {float(jnp.linalg.norm(g)):.4e}"
          f"   ({time.time()-tg:.0f}s for value+grad)", flush=True)

    # ---- HMC on the whitened super-box field. Mass 1 (the prior's own curvature): the likelihood
    # only touches the observed cube, so a k-diagonal Fisher mass measured on a periodic box is not
    # the right object here (sec 31's finding under a window), and the identity is the honest start.
    # KNOWN LIMITATION, measured in sec 59.3, not a guess: the identity mass STARVES this chain.
    # Stability is set by the stiffest direction (the constrained modes, curvature ~1e3), so
    # eps < 2/sqrt(F) ~ 3e-4 globally, and the weakly-constrained modes that need O(1) moves get
    # L*eps ~ 1.8e-3 against the ~1.6 they want -- ~900x short. Two chains from different
    # Wiener-family starts ended at A = 0.158 vs 1.005, which is start-dependence, i.e. not mixed.
    # The remedy is built and NOT yet wired here: sec 31.7's window-aware sandwich mass
    # (M = I + T W T, footprint-localised probes, PCG inverse). Until it is, read the numbers
    # below as start-contaminated: they bound convergence, they do not measure it.
    eps = float(os.environ.get("LH_EPS", 0.02))
    rng = onp.random.default_rng(1000 + SEED)
    u_cur, g_cur = vg(s)
    six = {"ic": [], "gal": [], "dm": []}
    fullbox = os.environ.get("LH_FULLBOX", "") == "1"
    fb = []
    meta = []
    acc_hist = []
    zc = NC // 2
    gal_t, dm_t, ic_t = [onp.asarray(v) for v in forward(x_true, collect=True)]
    s_start = s
    s_sum, n_mean = jnp.zeros_like(s), 0
    _sr0, _rma0 = mean_diag(s)
    print("  start   sqrt(rA) " + " ".join(f"{v:.3f}" for v in _sr0), flush=True)
    for it in range(n_iter):
        p = jnp.asarray(s2x(draw(rng)))
        H0 = float(u_cur) + 0.5 * float(jnp.sum(jnp.abs(p) ** 2))
        sp, gp_ = s, g_cur
        p = p - 0.5 * eps * jnp.conj(gp_)
        for l in range(n_leap):
            sp = sp + eps * p
            u_new, gp_ = vg(sp)
            p = p - (eps if l < n_leap - 1 else 0.5 * eps) * jnp.conj(gp_)
        H1 = float(u_new) + 0.5 * float(jnp.sum(jnp.abs(p) ** 2))
        dH = H1 - H0
        a = 0.0 if not onp.isfinite(dH) else float(onp.exp(min(0.0, -dH)))
        if onp.isfinite(dH) and rng.random() < a:
            s, u_cur, g_cur = sp, u_new, gp_
        acc_hist.append(a)
        # a rejected trajectory at this cost (~200 s) must not be paid for fifteen times while a
        # timid multiplier crawls down: shrink hard on a miss, ease up gently on a hit
        if it < max(8, n_iter // 3):
            if not onp.isfinite(dH) or a < 0.05:
                eps *= 0.35
            else:
                eps *= float(onp.exp(0.25 * (a - 0.7)))
        tbl = shells(s)
        s_sum, n_mean = s_sum + s, n_mean + 1
        sr_mean, rma_mean = mean_diag(s_sum / n_mean)
        sr_state, _ = mean_diag(s)
        # "has the chain moved at all", the question sec 59.3 had to ask after the fact
        move = float(jnp.linalg.norm(s - s_start) / jnp.linalg.norm(s_start))
        meta.append({"it": int(it), "s": 8.0, "k_max": 0.6, "acc": a, "dH": dH, "eps": eps,
                     "U": float(u_cur), "move": move,
                     "sqrtrA_mean": sr_mean, "sqrtrA_state": sr_state, "absrmA_mean": rma_mean,
                     "cos": [(0.0 if not onp.isfinite(x[5]) else float(x[5])) for x in tbl]})
        if fullbox:
            # the WHOLE parent volume, not just the observed cube: the likelihood only touches the
            # corner cube, so this shows directly which part the data hold and which is free to
            # drift (sec 32's window finding, in lightcone geometry).
            fb.append(onp.asarray(jnp.fft.irfftn(x2s(s.at[0, 0, 0].set(0.0)),
                                                 s=(RES,) * 3))[:, :, zc].astype(onp.float32))
        if movie:
            g_i, d_i, _ic = forward(s, collect=True)
            six["gal"].append(onp.asarray(g_i)[:, :, zc].astype(onp.float32))
            six["dm"].append(onp.asarray(d_i)[:, :, zc].astype(onp.float32))
            six["ic"].append(onp.asarray(jnp.fft.irfftn(x2s(s.at[0, 0, 0].set(0.0)),
                                                        s=(RES,) * 3))[:NC, :NC, zc + 0]
                             .astype(onp.float32))
        print(f"    it {it:3d}  acc {a:.2f}  dH {dH:+9.2f}  eps {eps:.4f}  U {float(u_cur):.6e}"
              f"  move {move:.3f}"
              f"   mean sqrt(rA) " + " ".join(f"{v:.3f}" for v in sr_mean)
              + f"  |r-A| {max(rma_mean):.3f}"
              + f"   cos " + " ".join(f"{x[5]:+.3f}" for x in tbl)
              + f"   ({time.time()-t0:.0f}s)", flush=True)
        onp.savez_compressed(f"{OUT}/chain_{SEED}{os.environ.get('LH_TAG','')}.npz", s_last=onp.asarray(s),
                             acc=onp.array(acc_hist), meta=json.dumps(meta))
    if movie:
        onp.savez_compressed(f"{OUT}/frames_{SEED}{os.environ.get('LH_TAG','')}.npz",
                             six_truth_ic=ic_t[:, :, zc].astype(onp.float32),
                             six_truth_dm=dm_t[:, :, zc].astype(onp.float32),
                             six_truth_gal=gal_t[:, :, zc].astype(onp.float32),
                             **{f"six_ic{i}": v for i, v in enumerate(six["ic"])},
                             **{f"six_dm{i}": v for i, v in enumerate(six["dm"])},
                             **{f"six_gsm{i}": v for i, v in enumerate(six["gal"])},
                             **{f"six_dsm{i}": gal_t[:, :, zc].astype(onp.float32)
                                for i in range(len(six["gal"]))},
                             **{f"six_tsm{i}": gal_t[:, :, zc].astype(onp.float32)
                                for i in range(len(six["gal"]))})
        json.dump({"boxsize": NC * DX, "dx": DX, "k_edges": K_EDGES.tolist(), "param": "x",
                   "run_label": r"lightcone HMC, open chunk + collapse + RSD (corner observer)",
                   "meta": meta}, open(f"{OUT}/meta_{SEED}{os.environ.get('LH_TAG','')}.json", "w"))
        print(f"  wrote {OUT}/frames_{SEED}.npz ({len(six['ic'])} frames)", flush=True)
    if fullbox:
        onp.savez_compressed(f"{OUT}/fullbox_{SEED}{os.environ.get('LH_TAG','')}.npz",
                             frames=onp.stack(fb), nc=NC, dx=DX, res=RES, box=BOX,
                             truth=onp.asarray(jnp.fft.irfftn(
                                 x2s(x_true.at[0, 0, 0].set(0.0)), s=(RES,) * 3))[:, :, zc]
                             .astype(onp.float32))
        print(f"  wrote fullbox frames ({len(fb)})", flush=True)
    print(f"  mean acceptance {onp.mean(acc_hist):.2f}   ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
