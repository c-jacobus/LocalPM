"""Gate for `hs_band_hmc.py`: run its own leapfrog against a target whose answer is known exactly.

The one piece of new machinery in the sampler is the momentum: it must be a valid rfft of a REAL
field with covariance `M`, and its kinetic energy must use the SAME degree-of-freedom convention as
`heft_prior.log_prior_whitened` (`-0.5 sum |x|^2` over rfft entries, no hermitian weight). A factor
of two in either place leaves the chain looking healthy -- acceptance near 1, `dH` small -- while
sampling the WRONG distribution, at variance 0.5 or 2 instead of 1.

So: drop the likelihood, keep everything else, and sample the prior. Every shell must come back at
unit variance and the shell's own `r` with the starting point must decay to zero.

usage: python hs_band_hmc_gate.py [N_ITER] [L_LEAP]
"""
import sys

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_prior import build_whitening_heft

RES, BOX = 128, 250.0


def main():
    n_iter = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    n_leap = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    s2x, x2s, log_prior, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    kv = get_fourier_grid((RES,) * 3, boxsize=BOX, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = np.sqrt(sum(k ** 2 for k in np.broadcast_arrays(*kv)))
    band = jnp.asarray((kmag <= 0.6) & (kmag > 0))
    # a NON-trivial mass, so the test exercises the same M-weighted momentum the real chain uses
    M = jnp.asarray(1.0 + 50.0 * np.exp(-(kmag / 0.1) ** 2))
    vg = jax.jit(jax.value_and_grad(lambda xx: -log_prior(xx)))

    def grad_band(xx):
        u, g = vg(xx)
        return float(u), jnp.where(band, jnp.conj(g), 0.0)

    # a D ~ 5.7e4-dimensional Gaussian needs eps ~ D^(-1/4); adapt it like the real chain does
    rng = np.random.default_rng(7)
    eps, x = 0.02, jnp.zeros(kmag.shape, dtype=jnp.complex128)
    u_cur, g_cur = grad_band(x)
    edges = [0.0251, 0.0578, 0.1327, 0.3049, 0.6]
    acc, var_acc, n = [], np.zeros(len(edges) - 1), 0
    for it in range(n_iter):
        p = jnp.where(band, jnp.sqrt(M) * s2x(draw(rng)), 0.0)
        H0 = u_cur + 0.5 * float(jnp.sum(jnp.where(band, jnp.abs(p) ** 2 / M, 0.0)))
        xp, gp = x, g_cur
        p = p - 0.5 * eps * gp
        for l in range(n_leap):
            xp = xp + eps * jnp.where(band, p / M, 0.0)
            u_new, gp = grad_band(xp)
            p = p - (eps if l < n_leap - 1 else 0.5 * eps) * gp
        dH = u_new + 0.5 * float(jnp.sum(jnp.where(band, jnp.abs(p) ** 2 / M, 0.0))) - H0
        a = float(np.exp(min(0.0, -dH)))
        if rng.random() < a:
            x, u_cur, g_cur = xp, u_new, gp
        acc.append(a)
        if it < n_iter // 4:
            eps *= float(np.exp(0.2 * (a - 0.7)))
        if it >= n_iter // 4:                     # a zero start needs a burn-in like any other
            xn = np.asarray(x)
            for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
                m = (kmag >= lo) & (kmag < hi)
                var_acc[i] += float(np.mean(np.abs(xn[m]) ** 2))
            n += 1
    var = var_acc / n
    # interior rfft entries carry 2 real dof, so E|x|^2 = 2 there; the k_z in {0, Nyq} planes are
    # mixed, so the shell mean sits slightly below 2 -- compare each shell against its own count
    print(f"  acceptance {np.mean(acc[n_iter // 4:]):.3f} after adaptation (eps = {eps:.4f}),"
          f" {n_iter} iterations (kept {n})")
    print(f"  {'shell':>18} {'E|x|^2 sampled':>16} {'prior draws':>14} {'ratio':>8}")
    ref = np.zeros(len(edges) - 1)
    for j in range(40):                            # the same statistic on independent prior draws
        xd = np.asarray(s2x(draw(rng)))
        for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            m = (kmag >= lo) & (kmag < hi)
            ref[i] += float(np.mean(np.abs(xd[m]) ** 2)) / 40
    ok = True
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        r = var[i] / ref[i]
        ok &= 0.9 < r < 1.1
        print(f"  [{lo:.4f},{hi:.4f}) {var[i]:16.4f} {ref[i]:14.4f} {r:8.4f}")
    print("  GATE PASS" if ok else "  GATE FAIL (the sampled prior does not match prior draws)")


if __name__ == "__main__":
    main()
