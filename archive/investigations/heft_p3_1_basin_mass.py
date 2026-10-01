"""Which basin holds more posterior MASS -- not just which is deeper?

The line scan established two local minima separated by a `1528`-nat barrier, with the recon basin
`48.67` nats SHALLOWER than the truth basin, and separately a WFRECON basin `120` nats DEEPER than
the truth basin but with much worse shell-1 phase. Depth alone does not rank basins: under the
Laplace approximation the posterior mass of a basin is

        log Z_basin  =  -U_min  -  0.5 * log det H  +  const

so a shallower basin can dominate if it is WIDER. Since `n_real` here is `270,336`, the
`log det H` term is a sum over a quarter-million dofs and can trivially swamp a `50-120` nat depth
difference -- which is exactly why "the deeper basin has worse phase" was recorded as an open
question rather than a conclusion.

ESTIMATOR. `log det H = sum_shells n_real(shell) * log(1 + F_shell)` using the same shell-wise
Rademacher/Hutchinson Fisher probe used throughout this track, measured separately AT EACH
BASIN. In whitened coordinates the prior contributes exactly `1` per real dof, so `1 + F_shell` is
the mean eigenvalue in that shell and the sum is the standard diagonal-in-shells Laplace estimate.

**Its limitation, stated up front because this track has been burned by a mean-eigenvalue estimate
before**: a Hutchinson probe measures the MEAN eigenvalue per shell, while `log det` needs the mean
of `log(eigenvalue)`. By Jensen, `mean(log lambda) <= log(mean lambda)`, so this OVERESTIMATES
`log det H` for any shell with eigenvalue spread -- and the flat-direction test measured real
spread (shell 4's random-direction curvature was `2.8` while the curvature along `d` there was
`17.2`). The bias is in the same direction for both basins, so the DIFFERENCE is far better
conditioned than either absolute value; that is what is reported, along with the per-shell
contributions so the reader can see where the difference comes from. This is an
order-of-magnitude discriminator, not a Bayes factor.
"""
import os
import sys

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_diff_forward import RES, BOXSIZE, build_q_grid, make_forward, make_loglik
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_map import TRUE_BIAS
from heft_p3_1_real_noise import measure_shell_fisher
from heft_p3_1_r_decomposition import decompose

LOGD = os.environ.get("FLATDIR_OUT", "/pscratch/sd/c/cjacobus/hyppm_runs/heft_p3_1_logs")


def main():
    nbar = float(os.environ.get("BM_NBAR", "3e-4"))
    noise_seed = int(os.environ.get("BM_NOISE_SEED", "0"))
    dx = BOXSIZE / RES
    print(f"=== basin posterior MASS (Laplace) : RES={RES}, n_bar={nbar:.1e} ===", flush=True)
    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)
    forward = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, TRUE_BIAS)
    s2x, x2s, lpw, draw = build_whitening_heft(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    s_true = draw(onp.random.default_rng(int(os.environ.get("HEFT_TRUTH_SEED", "0"))))
    d_clean = jax.lax.stop_gradient(forward(s_true))
    nv = 1.0 / (nbar * dx ** 3)
    d_target = d_clean + jnp.asarray(
        onp.random.default_rng(1000 + noise_seed).normal(scale=onp.sqrt(nv), size=(RES,) * 3))
    ll = make_loglik(forward, d_target, nv)

    def loglik_x(x):
        return ll(x2s(x))

    def U(x):
        return -(lpw(x) + loglik_x(x))

    kv = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*kv)))
    k_f, k_nyq = 2 * onp.pi / BOXSIZE, onp.pi / dx
    k_edges = onp.geomspace(k_f, k_nyq * 1.001, 6)

    basins = {}
    for nm in ("TRUTH", "RECON"):
        p = os.path.join(LOGD, f"flatdir_x_{nm}_s{noise_seed}.npy")
        if not os.path.exists(p):
            print(f"  missing {p}", flush=True)
            return
        basins[nm] = jnp.asarray(onp.load(p))

    # MULTIPLE probe seeds: the whole comparison turned out to hinge on a Fisher difference of
    # ~0.007 in the outermost shell, estimated by a single Rademacher vector in a 123,264-dim
    # subspace. A one-probe estimate has no error bar, and this track has already retracted one
    # conclusion built on a Hutchinson mean. The SAME seeds are used at both basins so the probe
    # DIRECTIONS are common and the difference is paired (much lower variance than two
    # independent estimates).
    n_probe = int(os.environ.get("BM_NPROBE", "5"))
    res = {}
    for nm, x in basins.items():
        print(f"\n--- probing the Fisher AT the {nm} basin ({n_probe} probe seeds) ---",
              flush=True)
        allrows = []
        for sd in range(n_probe):
            allrows.append(measure_shell_fisher(loglik_x, x, kmag, k_edges, seed=42 + sd))
        u = float(U(x))
        ph = [r[5] for r in decompose(x2s(x), s_true, kmag, k_edges)]
        res[nm] = (u, allrows, ph)
        Fm = [onp.mean([allrows[j][i][3] for j in range(n_probe)]) for i in range(len(allrows[0]))]
        print(f"  -lnP = {u:.8e}   cos(dphi) = " + " ".join(f"{v:.4f}" for v in ph), flush=True)
        print(f"  mean F by shell: " + " ".join(f"{v:.4e}" for v in Fm), flush=True)

    # PAIRED per-seed log-det difference, so the probe-noise error bar is the scatter over seeds.
    print(f"\n=== per-shell log-det contributions  (n_real * log(1+F)), per probe seed ===",
          flush=True)
    nsh = len(res["TRUTH"][1][0])
    tots = []
    for j in range(n_probe):
        t = 0.0
        for i in range(nsh):
            lo, hi, n, Fa = res["TRUTH"][1][j][i]
            _, _, _, Fb = res["RECON"][1][j][i]
            t += 2 * n * (onp.log1p(Fa) - onp.log1p(Fb))
        tots.append(t)
    print(f"  d logdet(H) per seed: " + " ".join(f"{v:+.1f}" for v in tots), flush=True)
    tot = float(onp.mean(tots))
    tot_sd = float(onp.std(tots, ddof=1)) if n_probe > 1 else float("nan")
    print(f"  mean = {tot:+.2f}   sd over seeds = {tot_sd:.2f}", flush=True)
    print(f"\n  {'shell':>18} {'n_real':>9} {'F(TRUTH)':>12} {'F(RECON)':>12} "
          f"{'d logdet':>14} {'sd':>10}", flush=True)
    for i in range(nsh):
        lo, hi, n, _ = res["TRUTH"][1][0][i]
        Fa = onp.mean([res["TRUTH"][1][j][i][3] for j in range(n_probe)])
        Fb = onp.mean([res["RECON"][1][j][i][3] for j in range(n_probe)])
        ds = [2 * n * (onp.log1p(res["TRUTH"][1][j][i][3])
                       - onp.log1p(res["RECON"][1][j][i][3])) for j in range(n_probe)]
        print(f"  [{lo:7.4f},{hi:7.4f}) {2*n:9d} {Fa:12.4e} {Fb:12.4e} "
              f"{onp.mean(ds):+14.2f} {onp.std(ds, ddof=1) if n_probe>1 else 0:10.2f}", flush=True)

    dU = res["RECON"][0] - res["TRUTH"][0]
    # CORRECTED SIGN. log Z_i = -U_i - 0.5*logdet(H_i), so
    #   log Z_R - log Z_T = -(U_R - U_T) - 0.5*(logdet_R - logdet_T) = -dU + 0.5*(logdet_T-logdet_R)
    # and `tot` IS (logdet_T - logdet_R), so the width term ADDS. The first version of this file
    # subtracted it, which flipped the verdict from "favours RECON" to "favours TRUTH" -- caught by
    # checking the physical direction: the RECON basin has SMALLER high-k Fisher, hence smaller
    # det H, hence it is WIDER, hence it must hold MORE mass, not less.
    dlogZ = -dU + 0.5 * tot
    dlogZ_sd = 0.5 * tot_sd
    print(f"\n=== Laplace mass comparison (RECON relative to TRUTH) ===", flush=True)
    print(f"  depth term      -dU                = {-dU:+14.2f} nats", flush=True)
    print(f"  width term      +0.5*d logdet(H)   = {+0.5*tot:+14.2f} nats  "
          f"(RECON is WIDER: smaller high-k Fisher -> smaller det H)", flush=True)
    print(f"  ---------------------------------------------------------", flush=True)
    print(f"  log Z(RECON) - log Z(TRUTH)        = {dlogZ:+14.2f} +/- {dlogZ_sd:.2f} nats  "
          f"(= 10^{dlogZ/onp.log(10):+.1f})", flush=True)
    print(f"  significance of the sign: {abs(dlogZ)/max(dlogZ_sd,1e-30):.1f} sigma "
          f"(probe noise only)", flush=True)
    fav = "RECON" if dlogZ > 0 else "TRUTH"
    print(f"\n  >>> the Laplace estimate favours the {fav} basin.", flush=True)
    print(f"  >>> phase: TRUTH basin " + " ".join(f"{v:.3f}" for v in res['TRUTH'][2]), flush=True)
    print(f"  >>> phase: RECON basin " + " ".join(f"{v:.3f}" for v in res['RECON'][2]), flush=True)
    if (fav == "RECON") != (res["RECON"][2][0] > res["TRUTH"][2][0]):
        print(f"  >>> AND IT FAVOURS THE WORSE-PHASE BASIN: the posterior's own mass ranking "
              f"disagrees with phase\n      fidelity, which no choice of ESTIMATOR can repair -- "
              f"that is a model/noise statement, not a\n      sampler or optimizer one.", flush=True)
    else:
        print(f"  >>> and it favours the BETTER-phase basin, so mass ranking and phase agree here "
              f"and the\n      remaining problem is purely SEARCH (finding that basin from a "
              f"truth-free start).", flush=True)
    print(f"\n  CAVEAT: the width term is a diagonal-in-shells Hutchinson estimate and is "
          f"Jensen-biased\n  UPWARD in each basin; the bias partly cancels in the difference but "
          f"is not controlled. Treat\n  the sign as informative and the magnitude as an order of "
          f"magnitude.", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
