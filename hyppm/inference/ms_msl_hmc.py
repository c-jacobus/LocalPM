"""MULTISCALE_LIKELIHOOD.md Route A in an HMC: does the Doeser multiscale warm-up speed convergence?

Three chains share ONE random stream (momenta and accept uniforms) and ONE fixed step, i.e. they
are synchronously coupled (Heng & Jacob 2019), and differ only in start and warm-up target:

  Y      start = the truth; target = the EXACT posterior throughout.
  X_E    start = the Wiener filter of the data (the production start); target = the exact posterior.
  X_M    start = the same Wiener filter; target = Doeser's multiscale likelihood (A-avg, Table D1
         compressed by N_SCALE, rows indexed by ACCEPTED samples) until the schedule's last row,
         then the exact posterior.

In this self-consistent mock the truth is an exact draw from the exact posterior (x ~ prior,
d ~ p(d|x) => x | d ~ posterior), so Y is a STATIONARY chain from iteration 0. Under a common
kernel, E|X_t - Y_t|^2 >= W2(law(X_t), posterior)^2: the per-shell coupled distance of each
Wiener-start chain to Y is an upper bound on its Wasserstein distance from the posterior, measured
without a long reference chain. X_E and X_M use the same kernel as Y except during X_M's warm-up,
so the two curves differ only by what the multiscale warm-up did.

Target: the UNTAPERED posterior (every k to Nyquist, the real noise) -- the exact one, so the truth
is an exact draw of it. The sec 58.9 band-0.6 target is NOT used here: the truth is not an exact
draw of a tapered (noise-inflated) posterior.

Route A as a taper (MULTISCALE_RESULTS sec 3, gated to 3e-15): the A-avg mixture is the residual
tapered by W_eff(k) = sum_l w_l |W_l(k)|^2, |W_l| the 2^l-per-side box window. Mass convention of
the sec 58 chains: M = 1 + W F, F the shell Fisher (`fisher_narrow.json`, measured at the truth --
an oracle preconditioner common to ALL chains), W the current target's taper.

Conventions are `hs_pt_engine`'s (whitened complex rfft x, conj gradients, momentum
sqrt(M) * whitened prior draw, kinetic 0.5 sum |p|^2/M), with ONE change needed for coupling: the
accept uniform is drawn EVERY iteration (the engine skips it when dH is not finite, which would
de-align the streams of coupled chains).

usage:
  python ms_msl_hmc.py MODE SEED ARM START N_ITER L EPS N_SCALE TAG [STREAM]
    MODE   collapse | t2        (t2: the linear-Gaussian known-answer surrogate of sec 2)
    ARM    exact | msl | pilot  (pilot: exact target, step adapted every iteration, eps printed)
    START  truth | wf (the WF mean) | wfcr (the WF constrained realisation) | prior
    EPS    the fixed leapfrog step (pilot: the initial step)
    N_SCALE  Table D1's N column is multiplied by it (msl only; the last row at 2500 * N_SCALE)

MSL_MOVIE=name (collapse only): also write six-panel movie frames (initial field, dark matter,
galaxies; target row and chain row) at every iteration, in the `frames.npz` / `meta.json` format
`anneal_six_panel_render.py` reads (the one `hs_band_hmc.py` HB_MOVIE writes), to
$SCRATCH/hyppm_runs/ms_msl_movie_{name}/. Galaxies (data and chain) are shown through what the
likelihood currently compares -- sqrt(W_eff) of the multiscale mixture, 1 for the exact target --
times a fixed k = 0.6 display taper (the sec 58 HMC movies' band), so the multiscale movie's early
frames show the coarse fields its likelihood sees.
"""
from hyppm._optional import optional as _optional  # DISCO-DJ is optional: legacy paths only (hyppm/_optional.py)
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
get_fourier_grid = _optional('discodj.core.grids', 'get_fourier_grid')

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_prior import build_whitening_heft, build_p_lin_grid
from hyppm.inference.heft_p3_1_map import rAcosdphi_by_kshell
from hyppm.inference.heft_p3_1_map_improve import hermitian_weight
from hyppm.tracer import hs_multiscale_lik as MSL

RES, BOX, N_BAR = 128, 250.0, 3.0e-4
K_EDGES = onp.array([0.0251, 0.0578, 0.1327, 0.3049, 0.7014, 1.6085])
RUNS = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
OUTS = RUNS / "ms_msl_hmc"
OUTJ = Path(__file__).resolve().parents[2] / "results"


def build_collapse(seed, kmag, wH):
    from hyppm.tracer import hs_collapse_anneal as A
    from hyppm.tracer.hs_marginal_noise import FISHER
    from hyppm.inference.heft_p3_1_wf_warmstart import calibrate_response, shell_to_grid
    dx = BOX / RES
    cosmo = hc.build_cosmo()
    B, tau, masses, bvec, sig_los, gamma = A.load_collapse_config()
    assert A.BARRIER_KIND == "sc", A.BARRIER_KIND
    fwd = A.make_collapse_forward_at_s(cosmo, RES, BOX, hc.A_INI, 1.0, 8, B, tau, sig_los)
    s2x, x2s, log_prior, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    x_true = s2x(draw(onp.random.default_rng(seed))).at[0, 0, 0].set(0.0)
    noise_var = 1.0 / (N_BAR * dx ** 3)
    norm_ll = 1.0 / (RES ** 3 * noise_var)
    d_clean = fwd(x2s(x_true), bvec, None, 8.0)
    D = jnp.fft.rfftn(d_clean + jnp.asarray(onp.random.default_rng(12345).normal(
        scale=onp.sqrt(noise_var), size=d_clean.shape)))
    wHj = jnp.asarray(wH)

    def U(x, W):
        rk = jnp.fft.rfftn(fwd(x2s(x), bvec, None, 8.0)) - D
        rpow = wHj * jnp.abs(rk) ** 2
        return -log_prior(x) + 0.5 * norm_ll * jnp.sum(W * rpow), rpow
    vg = jax.jit(jax.value_and_grad(U, has_aux=True))
    pu = jax.jit(lambda x: -log_prior(x))

    def ev(x, W):
        (u, rpow), g = vg(x, W)
        return float(u), jnp.conj(g), rpow

    # the Wiener-filter start, rebuilt exactly as hs_collapse_anneal.py (HS_WF=1) builds it
    p_lin, _w, _k = build_p_lin_grid(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    k_edges_wf = onp.geomspace(2 * onp.pi / BOX * 0.999, onp.sqrt(3) * onp.pi * RES / BOX * 1.001, 31)
    T_sh, N_sh = calibrate_response(lambda sh: fwd(sh, bvec, None, 8.0), draw,
                                    onp.random.default_rng(4242), kmag, k_edges_wf)
    T_g = shell_to_grid(T_sh, kmag, k_edges_wf)
    N_g = shell_to_grid(N_sh, kmag, k_edges_wf) + RES ** 3 * noise_var
    S_g = onp.where(onp.isfinite(onp.asarray(p_lin)), onp.asarray(p_lin), 0.0) * (RES ** 6 / BOX ** 3)
    filt = onp.where(S_g > 0, T_g * S_g / (T_g ** 2 * S_g + N_g), 0.0)
    x_wf = s2x(jnp.asarray(filt) * D).at[0, 0, 0].set(0.0)
    # the Wiener CONSTRAINED REALISATION: the WF's own posterior draw, x_WF + sqrt(g) xi, g the WF
    # posterior/prior variance ratio (the object the production loop holds unfitted modes at)
    g_wf = onp.where(S_g > 0, N_g / (T_g ** 2 * S_g + N_g), 1.0)
    xi = s2x(draw(onp.random.default_rng(3000))).at[0, 0, 0].set(0.0)
    x_wfcr = (x_wf + jnp.sqrt(jnp.asarray(g_wf)) * xi).at[0, 0, 0].set(0.0)

    sh = json.load(open(RUNS / FISHER[seed] / "fisher_narrow.json"))["shells"]
    F = onp.zeros(kmag.shape)
    for r in sh:
        F[(kmag >= r["k_lo"]) & (kmag < r["k_hi"])] = max(r["F"], 0.0)
    fwd_fields = jax.jit(lambda x: fwd(x2s(x), bvec, None, 8.0, with_real=True, with_matter=True))
    return dict(ev=ev, pu=pu, s2x=s2x, x2s=x2s, draw=draw, x_true=x_true, x_wf=x_wf, F=F,
                x_wfcr=x_wfcr, norm_ll=norm_ll, analytic=None, fwd_fields=fwd_fields, D=D,
                d_clean=d_clean)


def build_t2(seed, kmag, wH):
    """The sec 2 surrogate (hs_t2_surrogate.py), same construction and seeds."""
    dx = BOX / RES
    s2x, x2s, log_prior, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    c = onp.asarray(x2s(jnp.ones(kmag.shape, dtype=jnp.complex128))).real
    a = 2.0 * onp.exp(-(kmag / 0.3) ** 2) * c
    sigma2 = 1.0 / (N_BAR * dx ** 3)
    norm_ll = 1.0 / (RES ** 3 * sigma2)
    rng = onp.random.default_rng(seed)
    x_true = s2x(draw(rng)).at[0, 0, 0].set(0.0)
    noise = jnp.fft.rfftn(jnp.asarray(rng.normal(scale=onp.sqrt(sigma2), size=(RES,) * 3)))
    D = jnp.asarray(a) * x_true + noise
    aj, wHj = jnp.asarray(a), jnp.asarray(wH)

    def U(x, W):
        r = aj * x - D
        rpow = wHj * jnp.abs(r) ** 2
        return 0.5 * jnp.sum(jnp.abs(x) ** 2) + 0.5 * norm_ll * jnp.sum(W * rpow), rpow
    vg = jax.jit(jax.value_and_grad(U, has_aux=True))
    pu = jax.jit(lambda x: 0.5 * jnp.sum(jnp.abs(x) ** 2))

    def ev(x, W):
        (u, rpow), g = vg(x, W)
        return float(u), jnp.conj(g), rpow
    lam = 1.0 + 2.0 * norm_ll * a ** 2                    # exact posterior precision, interior modes
    mean = 2.0 * norm_ll * a * onp.asarray(D) / lam
    x_wf = jnp.asarray(mean).at[0, 0, 0].set(0.0)       # for a linear model the WF IS the mean
    F = wH * norm_ll * a ** 2                           # so that 1 + F = lam on interior modes
    # constrained realisation: for a linear-Gaussian model an EXACT posterior draw (interior modes)
    xi = s2x(draw(onp.random.default_rng(3000))).at[0, 0, 0].set(0.0)
    x_wfcr = (x_wf + xi / jnp.sqrt(jnp.asarray(1.0 + F))).at[0, 0, 0].set(0.0)
    return dict(ev=ev, pu=pu, s2x=s2x, x2s=x2s, draw=draw, x_true=x_true, x_wf=x_wf, F=F,
                x_wfcr=x_wfcr, norm_ll=norm_ll, analytic=(lam, mean))


def main():
    mode, seed, arm, start = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    n_iter, n_leap, eps = int(sys.argv[5]), int(sys.argv[6]), float(sys.argv[7])
    n_scale, tag = float(sys.argv[8]), sys.argv[9]
    stream = int(sys.argv[10]) if len(sys.argv) > 10 else 1000 + seed
    assert arm in ("exact", "msl", "pilot") and start in ("truth", "wf", "wfcr", "prior")
    # project default (user, 2026-09-24): samplers start from the Wiener constrained realisation; cold
    # (prior) starts are not of interest and need an explicit override. "truth" is the stationary
    # reference chain of the coupling, not a sampler start.
    if start == "prior" and os.environ.get("MSL_ALLOW_COLD", "0") != "1":
        raise SystemExit("cold start disabled by default: use START=wfcr (or MSL_ALLOW_COLD=1)")
    dx = BOX / RES
    kv = get_fourier_grid((RES,) * 3, boxsize=BOX, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kvb = onp.broadcast_arrays(*kv)
    kmag = onp.sqrt(sum(k ** 2 for k in kvb))
    wH = onp.asarray(hermitian_weight((RES, RES, RES // 2 + 1)))
    t_setup = time.time()
    P = (build_collapse if mode == "collapse" else build_t2)(seed, kmag, wH)
    ev, pu, s2x, x2s, draw = P["ev"], P["pu"], P["s2x"], P["x2s"], P["draw"]
    norm_ll, F = P["norm_ll"], jnp.asarray(P["F"])
    x_true = P["x_true"]
    s_true = x2s(x_true)
    band = jnp.asarray(kmag > 0)

    # Route A as a taper: W_eff(w) = sum_l w_l |W_l|^2 (A-avg, exact identity).
    # MSL_KERNEL=gauss (ms_blur.py): |W_l|^2 -> exp(-k^2 R_l^2), R_l = 2^l dx / sqrt(12) (the box's
    # own k -> 0 curvature), level 0 kept exactly 1 -- isotropic, no zeros, no sidelobes.
    # MSL_SCHED: "d1" (Table D1, default) | "anneal:R0:N" (ONE Gaussian taper, R geometric from R0 to
    # R_1/2 over N accepts, then exact) | "cyclic:R0:N:C" (C such anneals of N/C accepts back to back).
    # MSL_MASS: "fixed" (1 + W F_old, the sec 7 convention) | "taper" (1 + F_W, F_W the likelihood
    # Fisher OF THE CURRENT TAPER, from ms_blur.py's fisher_taper.json -- linear in the taper).
    from hyppm.inference import ms_blur as MB
    kernel = os.environ.get("MSL_KERNEL", "gauss")
    sched_kind = os.environ.get("MSL_SCHED", "d1")
    mass_kind = os.environ.get("MSL_MASS", "fixed")
    W2 = [jnp.asarray(a) for a in MB.level_tapers(kernel, kvb, dx)]
    sched = MSL.WeightSchedule(n_scale=n_scale)
    n_final = float(sched.n[-1]) if sched_kind == "d1" else MB.sched_length(sched_kind)
    e0 = onp.eye(MSL.L_LEVELS)[0]

    def weights(n_acc):
        if arm != "msl" or n_acc >= n_final:
            return e0                                   # exact posterior (w_0 = 1, W_eff = 1)
        if sched_kind == "d1":
            return MSL.check_weights(sched(n_acc))      # G2 asserted at every change
        return MB.single_scale_weights(sched_kind, n_acc)   # a one-hot-in-R "weight": (R,) tuple

    def taper(w):
        if isinstance(w, tuple):                        # single Gaussian at scale R
            return jnp.asarray(MB.gauss_taper(kmag, w[0], w[1]))
        return sum(float(w[l]) * W2[l] for l in range(MSL.L_LEVELS))

    FT = MB.load_fisher_taper(kmag) if mass_kind == "taper" else None

    def mass(w, W):
        if FT is None:
            return 1.0 + W * F
        # the baseline Fisher rescaled by (F of this taper / F exact), both measured at the truth:
        # identical to the baselines' 1 + F once the target is exact, so only the warm-up differs
        ratio = MB.fisher_of(FT, kernel, w) / onp.maximum(FT["exact"], 1e-12)
        return 1.0 + F * jnp.asarray(onp.clip(ratio, 0.0, 1.0))

    if start == "truth":
        x = x_true
    elif start == "wf":
        x = P["x_wf"]
    elif start == "wfcr":
        x = P["x_wfcr"]
    else:
        x = s2x(draw(onp.random.default_rng(777))).at[0, 0, 0].set(0.0)
    rng = onp.random.default_rng(stream)
    n_acc = 0
    w = weights(0)
    W = taper(w)
    M = mass(w, W)
    u, g, rpow = ev(x, W)
    n_grad = 1
    print(f"  {mode} seed {seed} arm {arm} start {start} L {n_leap} eps {eps} n_scale {n_scale} "
          f"(last Table D1 row at {n_final:g} accepts) stream {stream}; setup "
          f"{time.time()-t_setup:.0f}s; U0 {u:.1f}", flush=True)

    OUTS.mkdir(parents=True, exist_ok=True)
    OUTJ.mkdir(parents=True, exist_ok=True)
    states = onp.lib.format.open_memmap(OUTS / f"{tag}_states.npy", mode="w+", dtype=onp.complex64,
                                        shape=(n_iter + 1,) + tuple(kmag.shape))
    states[0] = onp.asarray(x).astype(onp.complex64)
    lam_mean = P["analytic"]
    SH = [(kmag >= lo) & (kmag < hi) & (wH == 2) for lo, hi in zip(K_EDGES[:-1], K_EDGES[1:])]

    def kin(p):
        return 0.5 * float(jnp.sum(jnp.where(band, jnp.abs(p) ** 2 / M, 0.0)))

    def record(it, a, acc, dH):
        xs = x2s(x)
        tb = rAcosdphi_by_kshell(xs, s_true, kmag, K_EDGES)
        u_exact = float(pu(x)) + 0.5 * norm_ll * float(jnp.sum(rpow))
        rec = dict(it=it, a=a, acc=bool(acc), dH=dH, eps=eps, n_acc=n_acc, w=[float(v) for v in w],
                   U=u, U_exact=u_exact, n_grad=n_grad, t=time.time() - t0,
                   r=[float(t[3]) for t in tb], A=[float(t[4]) for t in tb])
        if lam_mean is not None:
            lam, mean = lam_mean
            xx = onp.asarray(x)
            # per-shell squared error to the analytic mean, in units of the posterior variance
            rec["z2"] = [float(onp.sum(onp.abs(xx[m] - mean[m]) ** 2) / onp.sum(2.0 / lam[m]))
                         for m in SH]
        return rec

    movie = os.environ.get("MSL_MOVIE", "") if mode == "collapse" else ""
    if movie:
        from hyppm.inference.heft_p3_1_map_improve import smoothstep_taper
        mdir = RUNS / f"ms_msl_movie_{movie}"
        mdir.mkdir(parents=True, exist_ok=True)
        Y0, Y1 = RES // 2 - 2, RES // 2 + 3

        def slabxz(a):
            return onp.asarray(a)[:, Y0:Y1, :].mean(axis=1).astype(onp.float32)
        disp = jnp.asarray(smoothstep_taper(kmag, 0.6, 6.0))
        kb = onp.geomspace(0.02, 1.6, 61)
        kbm = [(kmag >= lo) & (kmag < hi) for lo, hi in zip(kb[:-1], kb[1:])]
        _f3, _f3r, rho_true = P["fwd_fields"](x_true)
        Dd, dcl = P["D"], jnp.fft.rfftn(P["d_clean"])
        six = dict(ic=[], dm=[], gsm=[], dsm=[], tsm=[])
        six_meta = []
        what = ("exact likelihood" if arm == "exact" else
                "multiscale likelihood (Doeser+24, A-avg, Table D1)")
        where = {"prior": "a cold start (prior draw)", "wfcr": "the Wiener constrained realisation",
                 "wf": "the Wiener mean", "truth": "the truth"}[start]

        def snap(it):
            f3s, _r, rho = P["fwd_fields"](x)
            Wc = onp.asarray(taper(w))
            filt = disp * jnp.sqrt(jnp.asarray(Wc))
            six["ic"].append(slabxz(jnp.fft.irfftn(x2s(x), s=(RES,) * 3)))
            six["dm"].append(slabxz(rho))
            six["gsm"].append(slabxz(jnp.fft.irfftn(jnp.fft.rfftn(f3s) * filt, s=(RES,) * 3)))
            six["dsm"].append(slabxz(jnp.fft.irfftn(Dd * filt, s=(RES,) * 3)))
            six["tsm"].append(slabxz(jnp.fft.irfftn(dcl * filt, s=(RES,) * 3)))
            tb = rAcosdphi_by_kshell(x2s(x), s_true, kmag, K_EDGES)
            kh = next((0.5 * (kb[j] + kb[j + 1]) for j, mm in enumerate(kbm)
                       if mm.any() and Wc[mm].mean() < 0.5), None)
            if isinstance(w, tuple):
                ktxt = (rf"tempered likelihood: noise $\times$ 1/$\beta$, $\beta$ = {w[1]:.3g}" if w[0] <= 0 else
                        rf"blurred likelihood: residual taper $\exp(-k^2R^2)$, $R$ = {w[0]:.2f} $h^{{-1}}$Mpc")
            elif w[0] == 1.0:
                ktxt = (r"likelihood: exact, every mode to Nyquist" if arm == "exact" else
                        r"likelihood: exact since the warm-up ended (multiscale weights $w = (1,0,\ldots,0)$)")
            else:
                ktxt = ((f"multiscale likelihood, half weight at $k$ = {kh:.3f}" + r" $h\,{\rm Mpc}^{-1}$;  "
                         if kh else "multiscale likelihood;  ")
                        + r"weights $w_0\ldots w_5$ = " + " ".join(f"{v:.3f}" for v in w))
            six_meta.append({"it": int(max(it, 0)), "s": 8.0, "k_max": 0.6,
                             "cos": [(0.0 if not onp.isfinite(t[5]) else float(t[5])) for t in tb],
                             "headline": f"HMC from {where}, {what}   iteration {max(it + 1, 0)}"
                                         f"   ({n_acc} accepted)",
                             "kernel_text": ktxt})

        def dump():
            onp.savez_compressed(
                mdir / "frames.npz", six_truth_ic=slabxz(jnp.fft.irfftn(x2s(x_true), s=(RES,) * 3)),
                six_truth_dm=slabxz(rho_true),
                **{f"six_{k}{i}": a for k in six for i, a in enumerate(six[k])})
            (mdir / "meta.json").write_text(json.dumps(
                {"boxsize": BOX, "dx": dx, "k_edges": K_EDGES.tolist(), "param": "x",
                 "run_label": f"HMC, {what}", "arm": arm, "start": start, "stream": stream,
                 "eps": eps, "L_leap": n_leap, "n_scale": n_scale, "meta": six_meta}))

    def _same(a, b):
        return (isinstance(a, tuple) == isinstance(b, tuple)) and onp.array_equal(onp.asarray(a), onp.asarray(b))

    hist = []
    t0 = time.time()
    hist.append(record(-1, None, None, None))
    if movie:
        snap(-1)
    for it in range(n_iter):
        p = jnp.where(band, jnp.sqrt(M) * s2x(draw(rng)), 0.0)
        unif = float(rng.random())                     # ALWAYS drawn: coupled streams stay aligned
        H0 = u + kin(p)
        xp, gp = x, g
        p = p - 0.5 * eps * gp
        u_new, rp_new = onp.nan, None
        for l in range(n_leap):
            xp = xp + eps * jnp.where(band, p / M, 0.0)
            u_new, gp, rp_new = ev(xp, W)
            n_grad += 1
            if not onp.isfinite(u_new):
                break
            p = p - (eps if l < n_leap - 1 else 0.5 * eps) * gp
        dH = float(u_new + kin(p) - H0) if onp.isfinite(u_new) else onp.inf
        a = float(onp.exp(min(0.0, -dH))) if onp.isfinite(dH) else 0.0
        acc = onp.isfinite(dH) and unif < a
        if acc:
            x, u, g, rpow = xp, u_new, gp, rp_new
            n_acc += 1
        if arm == "pilot":
            eps *= 0.5 if not onp.isfinite(dH) else float(onp.exp(0.3 * (a - 0.75)))
        w_new = weights(n_acc)
        if not _same(w_new, w):                        # the target moved: re-derive u, g, M at x
            w = w_new
            W = taper(w)
            M = mass(w, W)
            u, g, rpow = ev(x, W)
            n_grad += 1
        states[it + 1] = onp.asarray(x).astype(onp.complex64)
        rec = record(it, a, acc, dH if onp.isfinite(dH) else None)
        hist.append(rec)
        msg = (f"    it {it:3d} a {a:.2f} {'A' if acc else '-'} eps {eps:.4f} n_acc {n_acc:3d} "
               f"w0 {(w[0] if not isinstance(w, tuple) else -w[0]):.3f} U_exact {rec['U_exact']:.1f} | r " +
               " ".join(f"{v:+.3f}" for v in rec["r"]) + " | A " +
               " ".join(f"{v:.2f}" for v in rec["A"]))
        if "z2" in rec:
            msg += " | z2 " + " ".join(f"{v:.2f}" for v in rec["z2"])
        print(msg + f" dH {dH:.3g}  ({rec['t']:.0f}s)", flush=True)
        if movie:
            snap(it)
            if it % 10 == 0 or it == n_iter - 1:
                dump()
        if it % 5 == 0 or it == n_iter - 1:
            states.flush()
            json.dump(dict(mode=mode, seed=seed, arm=arm, start=start, n_leap=n_leap,
                           n_scale=n_scale, n_final=n_final, stream=stream, K_EDGES=K_EDGES.tolist(),
                           hist=hist), open(OUTJ / f"msl_hmc_{tag}.json", "w"))
    print(f"  done ({time.time()-t0:.0f}s), final eps {eps:.5f}, accepts {n_acc}/{n_iter}", flush=True)


if __name__ == "__main__":
    main()
