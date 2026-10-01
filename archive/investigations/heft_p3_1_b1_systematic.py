"""Is `b_1 = 0.978` a systematic in the forward model, or an unlucky noise realization?

Two things, cheapest first, in the order the critique asked for.

**PART 1 -- the mock-vs-fit configuration assertion.** The A.2 chain reported
`b_1 = 0.97810` against a truth of `1.0`, and J2 (marginalized, at the TRUE field) reported
`0.97749` -- central values agreeing to `0.06%`, both `2.2%` low. Two measurements that share a
central value that precisely are measuring the same thing, so either both are unlucky in the same
way (they share the noise realization, so this is possible) or the mock's generating configuration
differs from the fit's. `T(k) = 1 - c1 k^2 - c2 k^4` has NO constant term, so a scale-independent
amplitude offset cannot be absorbed by the sampled nuisance and lands entirely on `b_1` -- and
`O_1` is `ones_like(delta_Lf)` ADVECTED, i.e. the matter density field, so `b_1` IS the overall
amplitude. That makes `b_1` the single most exposed parameter to any such mismatch.

The sharpest available form of the assertion, sharper than a config diff: the data-generating path
is `forward(s_true) = sum_i b_true_i * dep_i`, composed in REAL space with no `T(k)`; the fit's
model at `(c1,c2)=(0,0)` is `sum_i b_i * irfftn(T_k * rfftn(dep_i))` with `T_k == 1`. These are the
same expression. So on NOISELESS data the normal equations must return `b_hat = b_true` to solver
precision. If they return `0.978`, the systematic is real and is located here. If they return
`1.000000`, no configuration mismatch exists and `0.978` is noise -- which Part 2 then confirms
against the actual noise distribution rather than by assertion.

The one caveat the critique itself raised is checked too: `d_clean` is generated from `s_true`
DIRECTLY while the fit's operators come from `x2s(s2x(s_true))`, so the whitening round trip is
part of the mock-vs-fit path and is asserted separately.

**PART 2 -- fixed truth, many noise realizations.** Hold `s_true` fixed, draw `n` independent noise
realizations, and marginalize `b` analytically at the true field each time. This is exact (no
sampling, no chain, no equilibration) and it answers the question directly: if `b_1` reads `0.978`
every time, it is a systematic; if it scatters around `1.0` with the predicted width, this
realization was unlucky. Reports the pull `(b_post - b_true)/sd` per operator -- mean and width --
which is the same statistic J5 will report per parameter, so this is also a free dry run of J5's
own estimator on a case where the answer is known.

Standing rule this run also respects: `nsigma` at a field with suppressed power is not comparable
across fields, so the operator's own variance is quoted alongside every number.
"""
import os
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_diff_forward import (RES, BOXSIZE, BUDGET_FRAC, LAM, WORDER, N_BULLFROG_STEPS, CS,
                               build_q_grid, make_forward, make_forward_deposited)
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_operators_jax import OPERATOR_NAMES, build_operators_jax
from heft_bias_profile_fourier import transfer_T
from hyppm.inference.heft_p3_1_map import TRUE_BIAS
from heft_p3_1_marginalize_b import normal_equations, marginalize_b

LOGD = os.environ.get("FLATDIR_OUT", "/pscratch/sd/c/cjacobus/hyppm_runs/heft_p3_1_logs")


def main():
    nbar = float(os.environ.get("MB_NBAR", "3e-4"))
    n_noise = int(os.environ.get("B1_NNOISE", "40"))
    sp_wide = float(os.environ.get("MB_PRIOR_SD", "10.0"))
    dx = BOXSIZE / RES
    k_ops = len(OPERATOR_NAMES)
    b_true = onp.array([TRUE_BIAS[nm] for nm in OPERATOR_NAMES])

    print(f"=== b_1 systematic-vs-realization test: RES={RES}, n_bar={nbar:.1e} ===", flush=True)

    # ---- PART 1a: the configuration the mock and the fit actually share -------------------
    # Both paths are closures over the SAME module-level constants and the SAME cosmology object,
    # so this is an assertion that no second value exists anywhere, not a comparison of two configs.
    print(f"\n--- PART 1a: configuration (single-sourced; both paths close over these) ---",
          flush=True)
    print(f"  RES={RES}  BOXSIZE={BOXSIZE}  dx={dx:.6f}", flush=True)
    print(f"  BUDGET_FRAC={BUDGET_FRAC!r}  N_BULLFROG_STEPS={N_BULLFROG_STEPS}  WORDER={WORDER}"
          f"  CS={CS}", flush=True)
    print(f"  LAM={LAM:.10f}  (= pi*RES/BOXSIZE = {onp.pi*RES/BOXSIZE:.10f}, no filtering)",
          flush=True)
    print(f"  A_INI={hc.A_INI:.10f}  A_END={hc.A_END:.10f}  Z_INIT={1/hc.A_INI-1:.4f}", flush=True)
    print(f"  cosmology QUIJOTE_COSMO_KWARGS = {hc.QUIJOTE_COSMO_KWARGS}", flush=True)

    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)
    forward = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, TRUE_BIAS)
    fwd_dep = make_forward_deposited(cosmo, q_grid, hc.A_INI, hc.A_END)
    s2x, x2s, lpw, draw = build_whitening_heft(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    s_true = draw(onp.random.default_rng(int(os.environ.get("HEFT_TRUTH_SEED", "0"))))

    # ---- PART 1b: the whitening round trip is part of the mock-vs-fit path ----------------
    print(f"\n--- PART 1b: whitening round trip (mock uses s_true; fit uses x2s(s2x(s_true))) ---",
          flush=True)
    s_rt = x2s(s2x(s_true))
    num = float(jnp.max(jnp.abs(s_rt - s_true)))
    den = float(jnp.max(jnp.abs(s_true)))
    print(f"  max|x2s(s2x(s_true)) - s_true| = {num:.6e}   (relative to max|s_true|={den:.6e}:"
          f" {num/den:.3e})", flush=True)
    rt_ok = num / den < 1e-12
    print(f"  >>> round trip {'EXACT' if rt_ok else 'NOT EXACT -- this alone would bias b'}",
          flush=True)

    # ---- PART 1c: operator normalisation and the mean subtractions ------------------------
    delta_L = jnp.fft.irfftn(s_rt, s=(RES,) * 3)
    ops = build_operators_jax(delta_L, BOXSIZE, LAM)
    print(f"\n--- PART 1c: operator normalisation / <O> conventions (pre-advection) ---",
          flush=True)
    print(f"  mask_frac = {float(ops['mask_frac']):.10f}  (1.0 => sharp-k filter passes"
          f" everything)", flush=True)
    print(f"  {'operator':>10} {'mean':>14} {'variance':>14}", flush=True)
    for nm in OPERATOR_NAMES:
        print(f"  {nm:>10} {float(jnp.mean(ops[nm])):+14.6e} {float(jnp.var(ops[nm])):14.6e}",
              flush=True)

    dep_true = fwd_dep(s_rt)
    print(f"  post-advection (what the fit's design matrix actually uses):", flush=True)
    print(f"  {'operator':>10} {'mean':>14} {'variance':>14}", flush=True)
    op_var = {}
    for nm in OPERATOR_NAMES:
        op_var[nm] = float(jnp.var(dep_true[nm]))
        print(f"  {nm:>10} {float(jnp.mean(dep_true[nm])):+14.6e} {op_var[nm]:14.6e}", flush=True)

    # ---- PART 1d: THE ASSERTION -- noiseless data must return b_true exactly --------------
    d_clean = jax.lax.stop_gradient(forward(s_true))
    d_fit = sum(TRUE_BIAS[nm] * dep_true[nm] for nm in OPERATOR_NAMES)
    resid = float(jnp.max(jnp.abs(d_clean - d_fit)))
    scale = float(jnp.sqrt(jnp.mean(d_clean ** 2)))
    print(f"\n--- PART 1d: does the FIT model at b_true reproduce the MOCK exactly? ---",
          flush=True)
    print(f"  max|forward(s_true) - sum_i b_true_i dep_i| = {resid:.6e}   "
          f"(rms(d_clean)={scale:.6e}, relative {resid/scale:.3e})", flush=True)

    nv = 1.0 / (nbar * dx ** 3)
    kv = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*kv)))
    wH = onp.full(kmag.shape, 2.0); wH[..., 0] = 1.0; wH[..., -1] = 1.0
    inv_var_k = jnp.asarray(wH / (RES ** 3 * nv))
    kj = jnp.asarray(kmag)

    A0, Atb0, b_hat0, ll0 = normal_equations(dep_true, d_clean, kj, inv_var_k, 0.0, 0.0)
    print(f"\n  b_hat from NOISELESS data (must equal b_true to solver precision):", flush=True)
    print(f"  {'operator':>10} {'b_hat':>14} {'true':>8} {'abs err':>12} {'rel err':>11}",
          flush=True)
    worst = 0.0
    for i, nm in enumerate(OPERATOR_NAMES):
        ae = abs(b_hat0[i] - b_true[i])
        re = ae / max(abs(b_true[i]), 1e-300)
        worst = max(worst, re)
        print(f"  {nm:>10} {b_hat0[i]:+14.8f} {b_true[i]:+8.3f} {ae:12.3e} {re:11.3e}", flush=True)
    cfg_ok = worst < 1e-8
    print(f"  >>> CONFIGURATION ASSERTION {'PASS' if cfg_ok else 'FAIL'}: worst relative error "
          f"{worst:.3e} vs gate 1e-8", flush=True)
    if cfg_ok:
        print(f"      The mock's generating configuration IS the fit's. No scale-independent\n"
              f"      amplitude offset exists to land on b_1, so `0.978` is a property of the\n"
              f"      NOISE realization, not of the forward model. Part 2 measures that\n"
              f"      distribution instead of asserting it.", flush=True)
    else:
        print(f"      A real systematic is located HERE, in the mock-vs-fit path, and it is the\n"
              f"      explanation for b_1. Part 2's scatter will be centred off 1.0.", flush=True)

    # ---- PART 2: fixed truth, many noise realizations ------------------------------------
    print(f"\n--- PART 2: fixed s_true, {n_noise} independent noise realizations, b marginalized "
          f"exactly each time ---", flush=True)
    Sig = onp.eye(k_ops) * sp_wide ** 2
    posts, sds = [], []
    for j in range(n_noise):
        noise = onp.random.default_rng(1000 + j).normal(scale=onp.sqrt(nv), size=(RES,) * 3)
        d_t = d_clean + jnp.asarray(noise)
        A, Atb, b_hat, ll_hat = normal_equations(dep_true, d_t, kj, inv_var_k, 0.0, 0.0)
        lz, b_post, cov_post = marginalize_b(A, b_hat, ll_hat, onp.zeros(k_ops), Sig)
        posts.append(b_post); sds.append(onp.sqrt(onp.diag(cov_post)))
        if j < 3 or j == n_noise - 1:
            print(f"  seed {1000+j}: b_1 = {b_post[0]:+.6f} +/- {onp.sqrt(cov_post[0,0]):.6f}",
                  flush=True)
    posts = onp.array(posts); sds = onp.array(sds)

    print(f"\n  NOTE seed 1000 is the realization the A.2/J2 numbers were measured on.", flush=True)
    print(f"\n  {'operator':>10} {'mean over':>11} {'scatter':>10} {'mean sd':>10} {'true':>8} "
          f"{'pull mean':>10} {'pull sd':>8} {'op var':>11}", flush=True)
    print(f"  {'':>10} {'noise':>11} {'(measured)':>10} {'(predicted)':>10}", flush=True)
    pulls = (posts - b_true[None, :]) / sds
    for i, nm in enumerate(OPERATOR_NAMES):
        print(f"  {nm:>10} {posts[:, i].mean():+11.6f} {posts[:, i].std():10.6f} "
              f"{sds[:, i].mean():10.6f} {b_true[i]:+8.3f} {pulls[:, i].mean():+10.3f} "
              f"{pulls[:, i].std():8.3f} {op_var[nm]:11.3e}", flush=True)

    # the decisive read on b_1
    se = posts[:, 0].std() / onp.sqrt(n_noise)
    print(f"\n  === b_1 verdict ===", flush=True)
    print(f"  seed-1000 (the quoted realization): {posts[0, 0]:+.6f}", flush=True)
    print(f"  mean over {n_noise} realizations:        {posts[:, 0].mean():+.6f} +/- {se:.6f}"
          f"  (standard error of the mean)", flush=True)
    print(f"  distance of the MEAN from 1.0:      {abs(posts[:, 0].mean()-1.0)/se:.2f} "
          f"standard errors", flush=True)
    print(f"  measured scatter {posts[:, 0].std():.6f} vs predicted sd "
          f"{sds[:, 0].mean():.6f}  (ratio {posts[:,0].std()/sds[:,0].mean():.3f})", flush=True)
    syst = abs(posts[:, 0].mean() - 1.0) > 3 * se
    print(f"  >>> b_1 is {'A SYSTEMATIC (mean displaced from truth)' if syst else 'NOT a systematic -- it scatters around the truth'}",
          flush=True)
    print(f"  >>> the predicted sd is {'CALIBRATED' if 0.8 < posts[:,0].std()/sds[:,0].mean() < 1.25 else 'MIS-CALIBRATED'}"
          f" (pull width {pulls[:,0].std():.3f}, should be ~1)", flush=True)
    onp.save(os.path.join(LOGD, "b1_multinoise_posts.npy"), posts)
    onp.save(os.path.join(LOGD, "b1_multinoise_sds.npy"), sds)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
