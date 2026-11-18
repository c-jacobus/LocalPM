"""Improving MAP phase recovery at FIXED bias -- the configuration the previous experiment
established is the one that matters (bias-fitting is not the obstacle; see
`heft_p3_1_bias_vs_phase.py`'s docstring and `PHASE_RESULTS.md`).

Three levers, in the order the record supports, all measured against the SAME mock, the SAME cold
start and the SAME metrics as the ablation (imported, not re-derived -- convention drift between
sibling scripts is this project's most expensive recurring failure mode):

  budget  plain L-BFGS at a much larger iteration budget. `PHASE_RESULTS.md` measures
          `kappa ~ 1e6-1e8`, so L-BFGS needs `~sqrt(kappa) = 1e3-1e4` iterations; every MAP number
          in the record was taken at 60-400. This tests the cheapest hypothesis first: that the
          plateau is a truncation artefact rather than a basin.

  ladder  the `k_max` ladder WITH A TAPER, which the record establishes as the best remedy found
          (cold start, no initializer needed; the taper is what makes it reproducible -- 6 seeds
          gave 4.2% spread with a taper against 46.3% and seven carry failures with a hard mask).
          Reimplemented here rather than imported so the mock/noise/start/metrics are identical to
          the ablation by construction.

  both    ladder stages at the larger per-stage budget.

  linfirst  NEW, and the one the diagnosis actually implies. `heft_p3_1_bias_vs_phase.py` measures
          that phase recovery improves monotonically as the QUADRATIC bias operators are removed
          from the problem (`r[unw]` at matched budget: full 0.065 -> linear 0.247 -> matter 0.397)
          while PROFILING the bias changes nothing (`bfit` 0.062 vs `full` 0.065) -- so the
          obstacle is `O_delta2`/`O_s2` being quadratic in the field, which makes the likelihood
          quartic and genuinely multimodal, not the estimation of their coefficients. The remedy
          that follows: fit a deliberately LINEARIZED bias model first (a misspecified but
          unimodal objective, which the ablation shows recovers far more phase), then refine under
          the full, correct model started from there. This is deployable -- it needs no truth, only
          the choice to zero the quadratic coefficients in the FIT for one stage, while the DATA
          keeps them. It also supplies a mechanistic reason the `k_max` ladder works at all: the
          quadratic operators carry most of their power at high `k` (measured separately: 80.5% of
          `O_delta2`'s power sits above `k=0.456`), so band-limiting suppresses the quadratic
          contribution preferentially rather than merely "removing couplings".

THE TAPER, and the normalization check it needs. The band-limited likelihood weights the residual
in Fourier space by `W(k)`, a smoothstep in `log k` spanning a factor `width` centred on `k_max`:

    -2 lnL  =  sum_k  w_H(k) W(k)^2 |resid_k|^2 / (N * noise_var)

`w_H` is the Hermitian multiplicity (2 for interior rfft modes, 1 on the `kz in {0, Nyq}` planes)
and the `1/N` comes from Parseval for numpy's unnormalized `rfftn`. Getting either factor wrong
silently rescales the likelihood relative to the prior, which is exactly the class of bug that
produced this track's whitening retraction -- so `--gate` asserts that at `W == 1` this Fourier
form reproduces `heft_diff_forward.make_loglik`'s own real-space value.

A hard mask is deliberately NOT offered: the record measures it as strictly worse and unstable
(modes outside the band get zero likelihood support, so the prior zeroes them and a narrow early
stage ERASES high-k content, `r[worst] -> -0.211`).

Usage: python3 heft_p3_1_map_improve.py gate
       python3 heft_p3_1_map_improve.py <budget|ladder|both> [n_iters] [noise_frac] [taper_width]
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
from hyppm.inference.heft_diff_forward import RES, BOXSIZE, make_forward, make_loglik, build_q_grid
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_map import (rAcosdphi_by_kshell, build_mass_for_config, run_map_lbfgs,
                           assert_descent_direction)
from hyppm.inference.heft_p3_1_bias_vs_phase import ARMS, med_abs_dphi

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"


def hermitian_weight(shape_rfft):
    w = onp.full(shape_rfft, 2.0)
    w[..., 0] = 1.0
    w[..., -1] = 1.0
    return w


def smoothstep_taper(kmag, k_max, width):
    """W(k): 1 below the band, smoothstepping to 0 over a factor `width` in k centred on k_max.
    `width<=1` degenerates to a hard mask, which the record measures as strictly worse."""
    if width <= 1.0:
        return (kmag <= k_max).astype(onp.float64)
    lo, hi = k_max / onp.sqrt(width), k_max * onp.sqrt(width)
    u = onp.clip((onp.log(onp.maximum(kmag, 1e-30)) - onp.log(lo)) /
                 (onp.log(hi) - onp.log(lo)), 0.0, 1.0)
    return 1.0 - u * u * (3.0 - 2.0 * u)


def make_loglik_tapered(forward, d_target, noise_var, W, w_H, n_vox):
    Wj = jnp.asarray((W ** 2) * w_H)

    def loglik(s_hat):
        resid = forward(s_hat) - d_target
        rk = jnp.fft.rfftn(resid)
        return -0.5 * jnp.sum(Wj * jnp.abs(rk) ** 2) / (n_vox * noise_var)
    return loglik


def build_problem(arm="full", noise_frac=1e-1, noise_seed=12345, truth_seed=0,
                  fit_arms=()):
    """The mock, whitening, grids and cold start -- byte-identical to the ablation's own setup.

    `fit_arms`: extra bias presets to ALSO build forward models for, so a stage can fit under a
    deliberately different (e.g. linearized) bias model than the one that generated the data.
    The mock always uses `arm`."""
    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)
    fwd = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, ARMS[arm])
    fwd_fit = {a: make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, ARMS[a]) for a in fit_arms}
    s2x, x2s, log_prior_whitened, draw_prior = build_whitening_heft(
        RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    s_true = draw_prior(onp.random.default_rng(truth_seed))
    d_clean = jax.lax.stop_gradient(fwd(s_true))
    var_d = float(jnp.var(d_clean))
    noise_var = var_d * noise_frac + 1e-12
    noise = onp.random.default_rng(noise_seed).normal(scale=onp.sqrt(noise_var),
                                                      size=d_clean.shape)
    d_target = d_clean + jnp.asarray(noise)
    kv = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*kv)))
    k_f, k_nyq = 2 * onp.pi / BOXSIZE, onp.pi * RES / BOXSIZE
    k_edges = onp.geomspace(k_f, k_nyq * 1.001, 6)
    x_start = s2x(draw_prior(onp.random.default_rng(7)))
    return dict(fwd=fwd, fwd_fit=fwd_fit, d_target=d_target, noise_var=noise_var,
                s2x=s2x, x2s=x2s,
                log_prior=log_prior_whitened, s_true=s_true, kmag=kmag, k_edges=k_edges,
                x_start=x_start, k_nyq=k_nyq, var_d=var_d)


def gate():
    """At W==1 the Fourier-space tapered likelihood must equal the real-space one exactly."""
    P = build_problem()
    n_vox = RES ** 3
    w_H = hermitian_weight(onp.fft.rfftn(onp.zeros((RES,) * 3)).shape)
    W1 = onp.ones_like(P["kmag"])
    ll_real = make_loglik(P["fwd"], P["d_target"], P["noise_var"])
    ll_four = make_loglik_tapered(P["fwd"], P["d_target"], P["noise_var"], W1, w_H, n_vox)
    for lbl, s in (("truth", P["s_true"]), ("cold", P["x2s"](P["x_start"]))):
        a, b = float(ll_real(s)), float(ll_four(s))
        rel = abs(a - b) / max(abs(a), 1e-30)
        print(f"  {lbl:6s} real={a:.10e} fourier={b:.10e} rel={rel:.3e} "
              f"[{'OK' if rel < 1e-10 else 'FAIL'}]", flush=True)
        if rel >= 1e-10:
            return False
    print("GATE PASS (Parseval + Hermitian weight correct)", flush=True)
    return True


def report(x, P, neg_log_post, label):
    s = P["x2s"](x)
    tbl = rAcosdphi_by_kshell(s, P["s_true"], P["kmag"], P["k_edges"])
    med = med_abs_dphi(s, P["s_true"], P["kmag"], P["k_edges"])
    nlp = float(neg_log_post(x))
    print(f"  [{label}] -lnP={nlp:.6e}", flush=True)
    print(f"    {'shell':>22s} {'n':>7s} {'cos(dphi)':>10s} {'med|dphi|':>10s} {'A':>8s}",
          flush=True)
    rows = []
    for (lo, hi, n, r, A, c), md in zip(tbl, med):
        print(f"    [{lo:7.4f},{hi:7.4f}) {n:7d} {c:10.4f} {md:10.4f} {A:8.4f}", flush=True)
        rows.append({"k_lo": lo, "k_hi": hi, "n": n, "cos_dphi": float(c),
                     "med_abs_dphi": md, "A": float(A), "r": float(r)})
    return rows, nlp


def main():
    mode = sys.argv[1]
    if mode == "gate":
        sys.exit(0 if gate() else 1)
    n_iters = int(sys.argv[2]) if len(sys.argv) > 2 else 250
    noise_frac = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-1
    width = float(sys.argv[4]) if len(sys.argv) > 4 else 6.0

    # `linfirst` needs a second forward model: the DATA keeps the quadratic operators, the first
    # fitting STAGE deliberately does not.
    stage1_arm = sys.argv[5] if len(sys.argv) > 5 else "linear"
    truth_seed = int(os.environ.get("HEFT_TRUTH_SEED", "0"))
    P = build_problem(noise_frac=noise_frac, truth_seed=truth_seed,
                      noise_seed=12345 + truth_seed,
                      fit_arms=(stage1_arm,) if mode == "linfirst" else ())
    n_vox = RES ** 3
    w_H = hermitian_weight(onp.fft.rfftn(onp.zeros((RES,) * 3)).shape)

    # FULL-k objective: the thing every arm is finally scored on, and the final ladder stage.
    ll_full = make_loglik(P["fwd"], P["d_target"], P["noise_var"])

    def nlp_full(x):
        return -(P["log_prior"](x) + ll_full(P["x2s"](x)))
    vg_full = jax.value_and_grad(nlp_full)

    print(f"=== MAP improvement: mode={mode} (RES={RES}, BOXSIZE={BOXSIZE}, "
          f"noise_frac={noise_frac:.1e}, n_iters={n_iters}, taper_width={width}, "
          f"truth_seed={truth_seed}) ===", flush=True)

    def mass_for(loglik):
        def lx(x):
            return loglik(P["x2s"](x))
        return build_mass_for_config(lx, P["s2x"](P["s_true"]), P["kmag"], P["k_edges"],
                                     RES, BOXSIZE)

    t0 = time.time()
    mass_full = mass_for(ll_full)
    print(f"    mass(full-k) measured in {time.time()-t0:.1f}s", flush=True)

    rows_start, nlp_start = report(P["x_start"], P, nlp_full, "COLD START")
    _, g0 = vg_full(P["x_start"])
    assert_descent_direction(nlp_full, P["x_start"], g0, mass_full, label=f", {mode}")

    x = P["x_start"]
    t1 = time.time()
    stages = []
    if mode == "budget":
        x = run_map_lbfgs(nlp_full, vg_full, x, mass_full, P["s_true"], P["x2s"], P["kmag"],
                          P["k_edges"], n_iters, label="budget")
        stages.append({"k_max": None, "n_iters": n_iters})
    elif mode == "linfirst":
        # Stage 1: MISSPECIFIED-but-unimodal model (quadratic bias coefficients zeroed in the FIT
        # only; the data still contains them). Stage 2: the full, correct model from there.
        ll_1 = make_loglik(P["fwd_fit"][stage1_arm], P["d_target"], P["noise_var"])
        def nlp_1(xx):
            return -(P["log_prior"](xx) + ll_1(P["x2s"](xx)))
        vg_1 = jax.value_and_grad(nlp_1)
        mass_1 = mass_for(ll_1)
        half = max(n_iters // 2, 1)
        print(f"    [stage 1] fit bias preset '{stage1_arm}' = {ARMS[stage1_arm]}", flush=True)
        x = run_map_lbfgs(nlp_1, vg_1, x, mass_1, P["s_true"], P["x2s"], P["kmag"],
                          P["k_edges"], half, label=f"stage1 {stage1_arm}")
        r1, n1 = report(x, P, nlp_full, f"after stage1 ({stage1_arm} model)")
        stages.append({"stage": f"1-{stage1_arm}", "n_iters": half, "rows": r1, "nlp_full": n1})
        print(f"    [stage 2] fit under the FULL, correct bias model", flush=True)
        x = run_map_lbfgs(nlp_full, vg_full, x, mass_full, P["s_true"], P["x2s"], P["kmag"],
                          P["k_edges"], n_iters - half, label="stage2 full")
        r2, n2 = report(x, P, nlp_full, "after stage2 (full model)")
        stages.append({"stage": "2-full", "n_iters": n_iters - half, "rows": r2, "nlp_full": n2})
    else:
        # ladder: k_max rungs, re-fitting ALL modes at every stage (initialize, never freeze).
        # Skip the narrowest rung per the record's own best arm (start at k_max=0.2), and finish
        # on the FULL-k objective -- the record's C6 correction is explicit that restricting the
        # DATA is right for search and wrong as a final estimator (~9x Fisher loss even in-band).
        rungs = [0.2 * P["k_nyq"] / 1.0053, 0.4 * P["k_nyq"] / 1.0053, None]
        per = max(n_iters // len(rungs), 1)
        for i, km in enumerate(rungs):
            if km is None:
                f_i, vg_i, mass_i, lbl = nlp_full, vg_full, mass_full, "stage full-k"
            else:
                W = smoothstep_taper(P["kmag"], km, width)
                ll_i = make_loglik_tapered(P["fwd"], P["d_target"], P["noise_var"], W, w_H, n_vox)
                def f_i(xx, _ll=ll_i):
                    return -(P["log_prior"](xx) + _ll(P["x2s"](xx)))
                vg_i = jax.value_and_grad(f_i)
                mass_i = mass_for(ll_i)
                lbl = f"stage k_max={km:.4f}"
                print(f"    [{lbl}] W: frac(W>0.5)={float((W>0.5).mean()):.4f}", flush=True)
            x = run_map_lbfgs(f_i, vg_i, x, mass_i, P["s_true"], P["x2s"], P["kmag"],
                              P["k_edges"], per, label=lbl)
            r_i, n_i = report(x, P, nlp_full, f"after {lbl}")
            stages.append({"k_max": km, "n_iters": per, "rows": r_i, "nlp_full": n_i})
    t_map = time.time() - t1

    rows_map, nlp_map = report(x, P, nlp_full, "MAP")
    rows_truth, nlp_truth = report(P["s2x"](P["s_true"]), P, nlp_full, "AT TRUTH")

    out = {"mode": mode, "truth_seed": truth_seed, "stage1_arm": stage1_arm if mode == "linfirst" else None, "res": RES, "boxsize": BOXSIZE, "noise_frac": noise_frac,
           "n_iters": n_iters, "taper_width": width, "t_map_s": t_map,
           "nlp_start": nlp_start, "nlp_map": nlp_map, "nlp_truth": nlp_truth,
           "start": rows_start, "map": rows_map, "truth": rows_truth, "stages": stages}
    # The stage-1 model MUST be in the filename: two `linfirst` arms differing only in their
    # stage-1 bias preset otherwise collide and the later writer silently wins. This is the same
    # class of bug as C18 (concurrent arms differing only in their START sharing an output path).
    tag = f"{mode}" + (f"-{stage1_arm}" if mode == "linfirst" else "")
    seed_tag = "" if truth_seed == 0 else f"_s{truth_seed}"
    p = (RESULTS_DIR /
         f"heft_map_improve_{tag}_n{n_iters}_res{RES}_nf{noise_frac:g}{seed_tag}.json")
    p.write_text(json.dumps(out, indent=1))
    frac = (nlp_start - nlp_map) / (nlp_start - nlp_truth)
    print(f"\nfrac of start->truth -lnP gap closed: {frac:.4f}   MAP wall {t_map:.1f}s")
    print(f"saved {p}\nDONE", flush=True)


if __name__ == "__main__":
    main()
