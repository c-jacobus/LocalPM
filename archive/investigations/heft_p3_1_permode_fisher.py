"""Is the shrinkage-gate discrepancy AGGREGATION, or is it an UNCONVERGED OPTIMIZER?

The claim under test (PHASE_RESULTS.md): the `150-2920x` gap between measured and predicted
shrinkage is Jensen/aggregation -- `F(k)` varies within a shell and the shell MEAN misrepresents
`E[1/(1+F)]`.

**That explanation fails an order-of-magnitude check.** Aggregation cannot push `<a>` below the
SMALLEST per-mode `c(k)=F/(1+F)` in the shell. Arm C at `noise_frac=1e-4` has shell-mean
`F ~ 1.4e5`, so if `F` were even roughly uniform every mode would have `c > 0.99999` and `<a>`
could not fall below that -- yet the measured `1-A` is `0.062`, i.e. `<a>=0.938`. To get there by
aggregation alone a large population of modes would need `F <~ 15` against a shell mean of `1.4e5`,
i.e. 4-5 orders of magnitude of spread inside a shell spanning only a factor ~1.5 in `k`, over
which `P_lin` varies by ~3x. Independently: the optimizer reached `-lnP = 1411` where
`f(truth)=2055` is pure prior, and `c^2 * 2055 <= 1411` forces `c <~ 0.83` -- nowhere near
`F/(1+F)`.

So either `F(k)` really does span 4-5 decades within a shell, or the runs are far from the MAP
(`kappa ~ 1e6-1e8` needs `~sqrt(kappa) = 1e3-1e4` L-BFGS iterations; the gate runs used 400).

This measures the per-mode `F(k)` DISTRIBUTION directly, by finite-differencing individual modes
(exact for a quadratic, k-diagonal model), and then computes the EXACT aggregation effect with no
optimizer anywhere in the loop:

    c(k) = F(k)/(1+F(k)),   A_exact = sum(w*c)/sum(w),   w = |s_true|^2

`A_exact` is what the MAP's shell-aggregated amplitude MUST be for the linear k-diagonal arm C.
Comparing `A_exact` against `A_pred` (from the shell-mean `F`) gives the true size of the Jensen
effect; comparing it against the optimizer's `A_meas` gives the convergence gap. Those two numbers
settle which explanation is right.
"""
import sys
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_diff_forward import RES, BOXSIZE, build_q_grid, make_loglik
from hyppm.inference.heft_prior import build_whitening_heft
from heft_p3_1_phase_mechanism import make_forward_unadvected, NOQUAD_BIAS

EPS = 1e-2
N_PER_SHELL = 24


def main():
    noise_frac = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-4
    print(f"=== per-mode Fisher distribution, ARM C (linear, k-diagonal), "
          f"noise_frac={noise_frac:.1e} ===", flush=True)
    q_grid = build_q_grid(RES, BOXSIZE)
    forward = make_forward_unadvected(q_grid, NOQUAD_BIAS)
    s2x, x2s, lpw, draw = build_whitening_heft(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    s_true = draw(onp.random.default_rng(0))
    d_target = jax.lax.stop_gradient(forward(s_true))
    var_d = float(jnp.var(d_target))
    nv = var_d * noise_frac + 1e-12
    ll = make_loglik(forward, d_target, nv)

    def loglik_x(x):
        return ll(x2s(x))

    x_true = s2x(s_true)
    k_vecs = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    k_f, k_nyq = 2 * onp.pi / BOXSIZE, onp.pi * RES / BOXSIZE
    k_edges = onp.geomspace(k_f, k_nyq * 1.001, 6)

    ll0 = float(loglik_x(x_true))
    st = onp.asarray(s_true)
    rng = onp.random.default_rng(11)

    print(f"\n{'k-shell':>16} {'sampled':>8} {'F_min':>11} {'F_med':>11} {'F_max':>11} "
          f"{'log10 spread':>13} {'<c> (exact)':>12} {'1-<c>':>11}", flush=True)
    t0 = time.time()
    summary = []
    for i in range(len(k_edges) - 1):
        m = (kmag >= k_edges[i]) & (kmag < k_edges[i + 1])
        idxs = onp.argwhere(m)
        if len(idxs) == 0:
            continue
        pick = idxs[rng.choice(len(idxs), size=min(N_PER_SHELL, len(idxs)), replace=False)]
        Fs, ws = [], []
        for idx in pick:
            t = tuple(int(v) for v in idx)
            e = jnp.zeros(kmag.shape, dtype=jnp.float64).at[t].set(1.0)
            # likelihood curvature along this single mode's real part (exact for a quadratic)
            lp = float(loglik_x(x_true + EPS * e))
            lm = float(loglik_x(x_true - EPS * e))
            beta = -(lp + lm - 2 * ll0) / (EPS ** 2)      # curvature of -loglik
            Fs.append(max(beta, 0.0))                      # prior curvature is 1 per real dof
            ws.append(abs(st[t]) ** 2)
        Fs = onp.asarray(Fs); ws = onp.asarray(ws)
        c = Fs / (1.0 + Fs)
        c_exact = float((ws * c).sum() / ws.sum()) if ws.sum() > 0 else float(c.mean())
        spread = onp.log10(max(Fs.max(), 1e-30) / max(Fs.min(), 1e-30))
        summary.append((k_edges[i], k_edges[i + 1], len(pick), Fs, c_exact))
        print(f"  {k_edges[i]:.4f}-{k_edges[i+1]:.4f} {len(pick):8d} {Fs.min():11.4e} "
              f"{onp.median(Fs):11.4e} {Fs.max():11.4e} {spread:13.2f} {c_exact:12.8f} "
              f"{1-c_exact:11.4e}", flush=True)
    print(f"  ({time.time()-t0:.0f}s)", flush=True)

    print("\n=== interpretation ===", flush=True)
    print("If log10 spread is ~4-5 within a shell, aggregation can explain the gate discrepancy.",
          flush=True)
    print("If it is ~1 and 1-<c> stays ~1e-5, aggregation CANNOT, and the gate's 1-A_meas ~ 0.06 "
          "is an unconverged-optimizer artifact.", flush=True)
    print("\nCompare 1-<c> above against the gate's own measured 1-A_meas at this noise "
          "(arm C, 400 iters): 6.21e-2, 1.43e-1, 6.08e-2, 6.73e-2, 3.32e-2", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
