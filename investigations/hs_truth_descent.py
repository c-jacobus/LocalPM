"""Sec 58: does the likelihood really hold the information the diagonal Fisher claims?

`hs_fisher_narrow.py`'s per-shell `F` implies, if it were the Fisher's SPECTRUM, that the posterior
mode fits the band `0.5 sum_dof F/(1+F)` nats better than the truth does (10,334 nats at k_max = 0.6
for seed 0). No arm measured in secs 52-58 beats the truth on that band at all. That is either
because none of them reaches the mode, or because the diagonal, conditional `F` overstates the
information -- and this settles it WITHOUT any optimiser, anneal, freeze or draw in the way:

start AT THE TRUTH, with every mode at its true value (no held draw anywhere), and take the
preconditioned Newton-like step the diagonal model itself prescribes,

    x <- x_true - t H^-1 g,     H = 1 + F(k) (shell-diagonal),  g = grad(-log posterior),

over a ladder of t. In the diagonal-quadratic model the best step is t = 1 and buys
`0.5 g^T H^-1 g` nats -- whose expectation is exactly that same `0.5 sum F/(1+F)`. What a line
search along that direction ACTUALLY buys is the measurement. Iterating a few times bounds it from
below without a line-search or convergence argument.

usage: python hs_truth_descent.py [SEED] [KMAX] [NITER]     (writes RUN/truth_descent.json)
"""
import json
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
from hyppm.inference.heft_p3_1_map import _ip
from hyppm.inference.heft_p3_1_map_improve import hermitian_weight, smoothstep_taper
from hyppm.tracer import hs_collapse_anneal as A
from hyppm.tracer.hs_marginal_noise import FISHER

R = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
RES, BOX = 128, 250.0


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    kmax = float(sys.argv[2]) if len(sys.argv) > 2 else 0.6
    niter = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    dx = BOX / RES
    cosmo = hc.build_cosmo()
    B, tau, masses, bvec, sig_los, gamma = A.load_collapse_config()
    fwd = A.make_collapse_forward_at_s(cosmo, RES, BOX, hc.A_INI, 1.0, 8, B, tau, sig_los)
    s2x, x2s, log_prior, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    x_true = s2x(draw(np.random.default_rng(seed))).at[0, 0, 0].set(0.0)
    kv = get_fourier_grid((RES,) * 3, boxsize=BOX, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = np.sqrt(sum(k ** 2 for k in np.broadcast_arrays(*kv)))
    wH = np.asarray(hermitian_weight((RES, RES, RES // 2 + 1)))
    noise_var = 1.0 / (3.0e-4 * dx ** 3)
    norm_ll = 1.0 / (RES ** 3 * noise_var)
    Wl = jnp.asarray(smoothstep_taper(kmag, kmax, 6.0) ** 2 * wH)
    d_clean = fwd(x2s(x_true), bvec, None, 8.0)
    D = jnp.fft.rfftn(d_clean + jnp.asarray(np.random.default_rng(12345).normal(
        scale=np.sqrt(noise_var), size=d_clean.shape)))

    def nll(xx):                    # -log likelihood on the band (the quantity every arm reports)
        rk = jnp.fft.rfftn(fwd(x2s(xx), bvec, None, 8.0)) - D
        return 0.5 * norm_ll * jnp.sum(Wl * jnp.abs(rk) ** 2)

    # the runner's own objective and conventions: f = -log_prior + nll, descent along
    # conj(grad) / mass under the REAL inner product `_ip` (heft_p3_1_map)
    U = jax.jit(lambda xx: nll(xx) - log_prior(xx))
    vg = jax.jit(jax.value_and_grad(lambda xx: nll(xx) - log_prior(xx)))

    sh = json.load(open(R / FISHER[seed] / "fisher_narrow.json"))["shells"]
    Farr = np.zeros(kmag.shape)
    for r in sh:
        Farr[(kmag >= r["k_lo"]) & (kmag < r["k_hi"])] = max(r["F"], 0.0)
    H = jnp.asarray(1.0 + Farr)
    # what the diagonal model predicts, summed over real dof on the FULL grid
    k1 = np.fft.fftfreq(RES, d=1.0 / RES) * (2 * np.pi / BOX)
    kfull = np.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k1[None, None, :] ** 2)
    pred_sum = 0.0
    for r in sh:
        n = int(((kfull >= r["k_lo"]) & (kfull < r["k_hi"])).sum())
        F = max(r["F"], 0.0)
        pred_sum += 0.5 * n * F / (1.0 + F)

    t0 = time.time()
    x = x_true
    L0 = float(nll(x))
    print(f"  seed {seed}  band k_max = {kmax}   -lnL(truth) = {L0:.1f}", flush=True)
    print(f"  diagonal-F prediction for the mode's gain: {pred_sum:,.0f} nats", flush=True)
    hist = []
    for it in range(niter):
        u, g = vg(x)
        G = jnp.conj(g)
        step = G / H                              # the diagonal Newton direction
        quad = 0.5 * _ip(G, step)
        cand = []
        for t in (0.25, 0.5, 1.0, 2.0, 4.0):
            xt = x - t * step
            cand.append((float(U(xt)), t, xt))
        best = min(cand, key=lambda c: c[0])
        gain_ll = L0 - float(nll(best[2]))
        print(f"    it {it}: 0.5 g^T H^-1 g = {quad:10.1f} nats   best t = {best[1]:.2f}"
              f"   U {float(u):.1f} -> {best[0]:.1f}   cumulative -lnL gain over truth"
              f" = {gain_ll:+9.1f}   ({time.time()-t0:.0f}s)", flush=True)
        hist.append(dict(it=it, quad=quad, t=best[1], U=best[0], gain_ll=gain_ll))
        if best[0] >= float(u) - 1e-9:
            print("    no descent along the preconditioned direction -- stop")
            break
        x = best[2]
    json.dump(dict(seed=seed, kmax=kmax, nll_truth=L0, pred_diag=pred_sum, hist=hist),
              open(R / FISHER[seed] / "truth_descent.json", "w"), indent=1)
    print(f"  wrote {R / FISHER[seed] / 'truth_descent.json'}")


if __name__ == "__main__":
    main()
