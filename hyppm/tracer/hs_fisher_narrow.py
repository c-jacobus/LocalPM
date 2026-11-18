"""Sec 58: the information ceiling, measured in NARROW shells at an anneal's endpoint.

For a whitened Gaussian posterior, a mode whose likelihood Fisher is F (per real degree of freedom,
the prior's curvature being 1) can be recovered by the posterior mean with correlation at most
sqrt(F / (1 + F)) against the truth; in a shell, the ceiling on the shell's r is
sqrt(mean_modes F/(1+F)). This measures F directly on narrow shells -- no log-interpolation between
wide ones -- at a run's final iterate, on that run's final objective (s = 8, taper at KMAX), with the
same Rademacher / central-FD probe as `build_mass_for_config` on the LOG-LIKELIHOOD only.

Caveat, stated with the number: F is the curvature of the likelihood at one point of a nonlinear
model, diagonal in k by construction; mode coupling can carry information this misses (in either
direction), so the ceiling is an estimate, not a bound.

usage: python hs_fisher_narrow.py SEED RUN_DIR KMAX       (writes RUN_DIR/fisher_narrow.json)
"""
from hyppm._optional import optional as _optional  # DISCO-DJ is optional: legacy paths only (hyppm/_optional.py)
import json
import sys
import time
from pathlib import Path

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
get_fourier_grid = _optional('discodj.core.grids', 'get_fourier_grid')

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_map_improve import hermitian_weight, smoothstep_taper
from hyppm.tracer import hs_collapse_anneal as A

R = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
RES, BOX = 128, 250.0


def shell_edges():
    kf = 2 * np.pi / BOX
    lo = np.geomspace(kf * 0.999, 0.25, 8)
    mid = np.arange(0.30, 0.751, 0.05)
    hi = np.array([0.9, 1.1, np.pi * RES / BOX * np.sqrt(3) * 1.001])
    return np.concatenate([lo, mid, hi])


def main():
    seed, run, kmax = int(sys.argv[1]), sys.argv[2], float(sys.argv[3])
    dx = BOX / RES
    cosmo = hc.build_cosmo()
    B, tau, masses, bvec, sig_los, gamma = A.load_collapse_config()
    fwd = A.make_collapse_forward_at_s(cosmo, RES, BOX, hc.A_INI, 1.0, 8, B, tau, sig_los)
    s2x, x2s, _, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    x_true = s2x(draw(np.random.default_rng(seed))).at[0, 0, 0].set(0.0)
    kv = get_fourier_grid((RES,) * 3, boxsize=BOX, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = np.sqrt(sum(k ** 2 for k in np.broadcast_arrays(*kv)))
    wH = hermitian_weight((RES, RES, RES // 2 + 1))
    noise_var = 1.0 / (3.0e-4 * dx ** 3)
    norm_ll = 1.0 / (RES ** 3 * noise_var)
    Wl = jnp.asarray(smoothstep_taper(kmag, kmax, 6.0) ** 2 * wH)
    d_clean = fwd(x2s(x_true), bvec, None, 8.0)
    D = jnp.fft.rfftn(d_clean + jnp.asarray(np.random.default_rng(12345).normal(
        scale=np.sqrt(noise_var), size=d_clean.shape)))

    def loglik(xx):
        rk = jnp.fft.rfftn(fwd(x2s(xx), bvec, None, 8.0)) - D
        return -0.5 * norm_ll * jnp.sum(Wl * jnp.abs(rk) ** 2)

    x0 = jnp.asarray(np.load(R / run / "frames.npz")["x_final"])
    grad = jax.grad(loglik)
    prng = np.random.default_rng(42)
    edges = shell_edges()
    rows = []
    print(f"  seed {seed}  {run}  objective band k_max = {kmax}")
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (kmag >= lo) & (kmag < hi)
        n = int(m.sum())
        v = np.zeros(kmag.shape)
        v[m] = prng.choice([-1.0, 1.0], size=n) / np.sqrt(n)
        v = jnp.asarray(v)
        t0 = time.time()
        eps = 1e-2
        F = -float(jnp.sum(v * jnp.real(grad(x0 + eps * v) - grad(x0 - eps * v)))) / (2 * eps)
        rows.append(dict(k_lo=float(lo), k_hi=float(hi), n=n, F=F,
                         ceiling=float(np.sqrt(max(F, 0.0) / (1.0 + max(F, 0.0))))))
        print(f"    k [{lo:.3f},{hi:.3f})  n={n:7d}  F={F:10.4g}  ceiling={rows[-1]['ceiling']:.3f}"
              f"  ({time.time()-t0:.0f}s)", flush=True)
    json.dump(dict(seed=seed, run=run, kmax=kmax, shells=rows),
              open(R / run / "fisher_narrow.json", "w"), indent=1)
    print(f"  wrote {R / run / 'fisher_narrow.json'}")


if __name__ == "__main__":
    main()
