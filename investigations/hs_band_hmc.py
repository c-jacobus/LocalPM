"""Sec 58, item 6 of the review: SAMPLE the released band instead of optimising it.

Secs 52-58 all report a POINT estimate. The ceiling `sqrt(F/(1+F))` of sec 58.2 is a statement about
a posterior MEAN, and sec 58.6 measures that in this model the posterior's mode is nowhere near its
mean (a descent from the truth along the diagonal model's own direction annihilates the field and
makes the fit WORSE). So the only way to learn what the data actually support is to sample.

HMC on the RELEASED band only (`kmag <= KMAX`), with the modes above it frozen at the endpoint's own
held draw -- the same conditional the anneal's last stop optimises, so the comparison is like for
like. Conventions are the runner's (`hs_collapse_anneal`): the objective is
`U = -log_prior + 0.5 norm_ll sum W |model - data|^2`, gradients are `conj(grad U)`, inner products
are `_ip`. The momentum is drawn as `sqrt(M) * (a whitened prior draw)` so that it is a valid rfft of
a REAL field with covariance `M` -- drawing Re/Im independently would not be (see `heft_prior.
draw_prior_s_hat`'s own docstring on exactly that trap). Mass `M = 1 + F(k)` from
`fisher_narrow.json`, the same shell Fisher the anneal preconditions with.

usage: python hs_band_hmc.py SEED CHAIN_SEED [N_ITER] [L_LEAP] [KMAX] [N_BURN]
       (writes RUN/band_hmc_{chain}.npz: running mean, per-iteration r(k), acceptance, dH)

env:
  HB_KSAMPLE  sample every mode up to this k, independently of the LIKELIHOOD band `KMAX`
              (default: KMAX -- the sec-58.7 conditional). Set it to the corner
              (1.61) to sample the modes above the band too: they have `F ~ 0.01`, so the
              posterior there is essentially the prior and HMC handles them at mass ~ 1. The
              freeze exists for the optimiser's benefit; a sampler does not need it, and without
              it the chain targets the FULL posterior rather than one conditioned on a draw.
  HB_MASS     `fisher` (default, `M = 1 + F(k)`) or `unit` (`M = 1`). Sec 58.6(b) found the
              diagonal `F` describes a bowl this posterior does not have, so the mass built from
              it may be mis-specified -- at `F = 169` those modes carry 170x the prior's mass and
              crawl. HMC is correct under either; the comparison localises where `F` misleads.
  HB_NBAR     tracer density for BOTH the mock and the likelihood (default 3e-4).
  HB_START    run directory to take the starting field from (default: this seed's own anneal).
  HB_START_NPZ  a band_hmc npz in this seed's run dir; start from its `x_last` (a state already
              past burn-in) rather than an anneal endpoint. Use it when the chain had to descend
              into the typical set, so the continuation's mean is stationary from iteration 0.
  HB_TAG      suffix for the output file name.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_map import _ip, rAcosdphi_by_kshell
from hyppm.inference.heft_p3_1_map_improve import hermitian_weight, smoothstep_taper
from hyppm.tracer import hs_collapse_anneal as A
from hyppm.tracer.hs_marginal_noise import FISHER

R = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
RES, BOX = 128, 250.0
K_EDGES = np.array([0.0251, 0.0578, 0.1327, 0.3049, 0.7014, 1.6085])


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    chain = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    n_iter = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    n_leap = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    kmax = float(sys.argv[5]) if len(sys.argv) > 5 else 0.6
    n_burn = int(sys.argv[6]) if len(sys.argv) > 6 else n_iter // 3
    k_sample = float(os.environ.get("HB_KSAMPLE", kmax))
    mass_kind = os.environ.get("HB_MASS", "fisher")
    n_bar = float(os.environ.get("HB_NBAR", 3.0e-4))
    tag = os.environ.get("HB_TAG", "")
    dx = BOX / RES
    cosmo = hc.build_cosmo()
    B, tau, masses, bvec, sig_los, gamma = A.load_collapse_config()
    fwd = A.make_collapse_forward_at_s(cosmo, RES, BOX, hc.A_INI, 1.0, 8, B, tau, sig_los)
    s2x, x2s, log_prior, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    x_true = s2x(draw(np.random.default_rng(seed))).at[0, 0, 0].set(0.0)
    s_true = x2s(x_true)
    kv = get_fourier_grid((RES,) * 3, boxsize=BOX, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = np.sqrt(sum(k ** 2 for k in np.broadcast_arrays(*kv)))
    wH = np.asarray(hermitian_weight((RES, RES, RES // 2 + 1)))
    noise_var = 1.0 / (n_bar * dx ** 3)
    norm_ll = 1.0 / (RES ** 3 * noise_var)
    Wl = jnp.asarray(smoothstep_taper(kmag, kmax, 6.0) ** 2 * wH)
    # the same MOCK misspecification the anneal supports (sec 59): data from a tracer the model
    # does not have. Must match the anneal's HS_MIS_* exactly or the chain fits a different mock
    # than it was warm-started against.
    mis = {k: float(os.environ.get(f"HB_MIS_{k}", "0")) for k in ("B", "TAU", "FOG", "TILT")}
    fwd_data, bias_data = fwd, bvec
    if any(mis.values()):
        B_d = {l: v * (1.0 + mis["B"]) for l, v in B.items()}
        tau_d = {l: v * (1.0 + mis["TAU"]) for l, v in tau.items()}
        sig_d = {l: v * (1.0 + mis["FOG"]) for l, v in sig_los.items()}
        fwd_data = A.make_collapse_forward_at_s(cosmo, RES, BOX, hc.A_INI, 1.0, 8,
                                                B_d, tau_d, sig_d)
        if mis["TILT"]:
            ks = sorted(bvec)
            bias_data = {k: bvec[k] * (1.0 + mis["TILT"] * (2.0 * i / max(len(ks) - 1, 1) - 1.0))
                         for i, k in enumerate(ks)}
        print(f"    [misspec] mock: B x{1+mis['B']:.3f} tau x{1+mis['TAU']:.3f} "
              f"FoG x{1+mis['FOG']:.3f} tilt {mis['TILT']:+.3f}; fit uses the nominal tracer",
              flush=True)
    d_clean = fwd_data(x2s(x_true), bias_data, None, 8.0)
    D = jnp.fft.rfftn(d_clean + jnp.asarray(np.random.default_rng(12345).normal(
        scale=np.sqrt(noise_var), size=d_clean.shape)))

    def U(xx):
        rk = jnp.fft.rfftn(fwd(x2s(xx), bvec, None, 8.0)) - D
        return 0.5 * norm_ll * jnp.sum(Wl * jnp.abs(rk) ** 2) - log_prior(xx)

    vg = jax.jit(jax.value_and_grad(U))
    Ujit = jax.jit(U)

    run = FISHER[seed]
    sh = json.load(open(R / run / "fisher_narrow.json"))["shells"]
    Farr = np.zeros(kmag.shape)
    for r in sh:
        Farr[(kmag >= r["k_lo"]) & (kmag < r["k_hi"])] = max(r["F"], 0.0)
    # the Fisher scales with the tracer density (F ~ n_bar), so a chain at another n_bar wants the
    # mass scaled to match -- HMC is correct either way, this only affects mixing.
    f_scale = float(os.environ.get("HB_MASS_SCALE", 1.0))
    M = jnp.asarray(1.0 + f_scale * Farr) if mass_kind == "fisher" else jnp.ones(kmag.shape)
    band = jnp.asarray((kmag <= k_sample) & (kmag > 0))  # the SAMPLED set (>= the likelihood band)
    # CONTINUE from another chain's last state (already past burn-in) instead of from an anneal
    # endpoint. At high tracer density the anneal lands further from the posterior's typical set,
    # and a mean accumulated during that descent is biased; a continuation gives a stationary one.
    start_npz = os.environ.get("HB_START_NPZ", "")
    if start_npz:
        start = start_npz
        x0 = jnp.asarray(np.load(R / FISHER[seed] / start_npz)["x_last"])
    else:
        start = os.environ.get("HB_START", run)
        x0 = jnp.asarray(np.load(R / start / "frames.npz")["x_final"])  # incl. its own held draw

    # --- six-panel movie frames, in the format `anneal_six_panel_render.py` already reads, so a
    # sampler's movie is directly comparable to the anneal's. Written to their OWN directory.
    movie = os.environ.get("HB_MOVIE", "")
    if movie:
        mdir = R / f"hs_hmc_movie_{movie}"
        mdir.mkdir(exist_ok=True)
        yc2 = RES // 2
        Y0, Y1 = yc2 - 2, yc2 + 3

        def slabxz(a):
            return np.asarray(a)[:, Y0:Y1, :].mean(axis=1).astype(np.float32)

        def smooth_by_kernel(field_hat, km):
            """What the likelihood compares: the field filtered by the taper at the band."""
            return jnp.fft.irfftn(field_hat * jnp.asarray(smoothstep_taper(kmag, km, 6.0)),
                                  s=(RES,) * 3)

        _, _, rho_true = fwd(x2s(x_true), bvec, None, 8.0, with_real=True, with_matter=True)
        six_truth_ic = slabxz(jnp.fft.irfftn(x2s(x_true), s=(RES,) * 3))
        six_truth_dm = slabxz(rho_true)
        six_dsm = slabxz(smooth_by_kernel(D, kmax))                       # the DATA, smoothed
        six_tsm = slabxz(smooth_by_kernel(jnp.fft.rfftn(d_clean), kmax))  # noiseless truth galaxy
        six = {"ic": [], "dm": [], "gsm": []}
        six_meta = []

        def snap(it, xx, tbl):
            f3s, _f3r, rho_s = jax.lax.stop_gradient(
                fwd(x2s(xx), bvec, None, 8.0, with_real=True, with_matter=True))
            six["ic"].append(slabxz(jnp.fft.irfftn(x2s(xx), s=(RES,) * 3)))
            six["dm"].append(slabxz(rho_s))
            six["gsm"].append(slabxz(smooth_by_kernel(jnp.fft.rfftn(f3s), kmax)))
            six_meta.append({"it": int(it), "s": 8.0, "k_max": float(kmax),
                             "cos": [(0.0 if not np.isfinite(t[5]) else float(t[5]))
                                     for t in tbl]})

    def kin(p):
        return 0.5 * float(jnp.sum(jnp.where(band, jnp.abs(p) ** 2 / M, 0.0)))

    def grad_band(xx):
        u, g = vg(xx)
        return float(u), jnp.where(band, jnp.conj(g), 0.0)

    rng = np.random.default_rng(1000 + chain)
    eps = 0.02
    x = x0
    u_cur, g_cur = grad_band(x)
    mean = np.zeros(x.shape, dtype=np.complex128)
    n_mean, acc_hist, dH_hist, r_hist = 0, [], [], []
    t0 = time.time()
    print(f"  seed {seed} chain {chain}{tag}: likelihood band k <= {kmax}, SAMPLING k <= "
          f"{k_sample}, mass {mass_kind}, n_bar {n_bar:.1e}, L = {n_leap}, burn-in {n_burn},"
          f" start {start}, U(start) = {u_cur:.1f}", flush=True)
    for it in range(n_iter):
        p = jnp.where(band, jnp.sqrt(M) * s2x(draw(rng)), 0.0)
        H0 = u_cur + kin(p)
        xp, gp = x, g_cur
        p = p - 0.5 * eps * gp
        for l in range(n_leap):
            xp = xp + eps * jnp.where(band, p / M, 0.0)
            u_new, gp = grad_band(xp)
            p = p - (eps if l < n_leap - 1 else 0.5 * eps) * gp
        H1 = u_new + kin(p)
        dH = H1 - H0
        a = 0.0 if not np.isfinite(dH) else float(np.exp(min(0.0, -dH)))
        if np.isfinite(dH) and rng.random() < a:
            x, u_cur, g_cur = xp, u_new, gp
        acc_hist.append(a)
        dH_hist.append(dH)
        if it < 15:                                  # short adaptation, then frozen
            eps *= 0.5 if not np.isfinite(dH) else float(np.exp(0.3 * (a - 0.7)))
        if it >= n_burn:                 # the chain starts AT the anneal's endpoint and climbs
            mean += np.asarray(x)         # into the typical set; that transient is not a sample
            n_mean += 1
        tbl = rAcosdphi_by_kshell(x2s(x), s_true, kmag, K_EDGES)
        tblm = rAcosdphi_by_kshell(x2s(jnp.asarray(mean / max(n_mean, 1))), s_true, kmag,
                                   K_EDGES) if n_mean else tbl
        # r and A of the posterior mean must COINCIDE shell by shell at convergence: the tower
        # property gives <m x> = <m^2>, hence r(m,x) = rms(m)/rms(x) = A. |r - A| is therefore a
        # convergence diagnostic that needs no reference, and sqrt(r*A) estimates the CONVERGED
        # mean's r from a finite chain (the cross term <m_hat x> is unbiased; the amplitude is not).
        r_hist.append([float(t[3]) for t in tbl] + [float(t[3]) for t in tblm]
                      + [float(t[4]) for t in tblm])
        if movie:
            snap(it, x, tbl)
        if it % 2 == 0 or it == n_iter - 1:
            print(f"    it {it:3d}  acc {a:.2f}  dH {dH:+9.2f}  eps {eps:.4f}  U {u_cur:.1f}"
                  f"   r(sample) " + " ".join(f"{t[3]:.3f}" for t in tbl)
                  + "   r(mean) " + " ".join(f"{t[3]:.3f}" for t in tblm)
                  + "   sqrt(rA) " + " ".join(f"{np.sqrt(max(t[3]*t[4],0)):.3f}" for t in tblm)
                  + "   |r-A| " + " ".join(f"{abs(t[3]-t[4]):.2f}" for t in tblm)
                  + f"   ({time.time()-t0:.0f}s)", flush=True)
    np.savez_compressed(R / run / f"band_hmc_{chain}{tag}.npz", mean=mean / max(n_mean, 1),
                        x_last=np.asarray(x), acc=np.array(acc_hist), dH=np.array(dH_hist),
                        r_hist=np.array(r_hist), eps=eps, kmax=kmax, n_leap=n_leap,
                        n_burn=n_burn, n_mean=n_mean, k_sample=k_sample, n_bar=n_bar,
                        mass_kind=mass_kind, start=start)
    print(f"  wrote {R / run / f'band_hmc_{chain}{tag}.npz'}  mean acc {np.mean(acc_hist):.2f}",
          flush=True)
    if movie:
        np.savez_compressed(
            mdir / "frames.npz", six_truth_ic=six_truth_ic, six_truth_dm=six_truth_dm,
            **{f"six_ic{i}": a for i, a in enumerate(six["ic"])},
            **{f"six_dm{i}": a for i, a in enumerate(six["dm"])},
            **{f"six_gsm{i}": a for i, a in enumerate(six["gsm"])},
            **{f"six_dsm{i}": six_dsm for i in range(len(six["ic"]))},
            **{f"six_tsm{i}": six_tsm for i in range(len(six["ic"]))})
        (mdir / "meta.json").write_text(json.dumps(
            {"boxsize": BOX, "dx": dx, "k_edges": K_EDGES.tolist(), "param": "x",
             "n_bar": n_bar, "k_sample": k_sample, "mass": mass_kind, "L_leap": n_leap,
             "start": start, "meta": six_meta}))
        print(f"  wrote {mdir}/frames.npz  ({len(six['ic'])} frames)", flush=True)


if __name__ == "__main__":
    main()
