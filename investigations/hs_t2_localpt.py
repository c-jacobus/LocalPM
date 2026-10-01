"""Route B, LOCAL ladder: tempering only inside a region, validated on the T2 surrogate.

The global scale ladder has communication barrier Lambda = 16-42 on T2 (hs_route_b_barrier.py):
56-140 rungs, intractable on the collapse model. Lambda grows as the square root of the number of
degrees of freedom the rungs disagree on, so a ladder that differs only inside a patch should need
a handful. Each rung inflates the noise ONLY INSIDE the patch:

    U_beta(x) = prior + (1 / 2 sigma^2) sum_x w_beta(x) r(x)^2,
    w_beta(x) = 1 - (1 - beta) p(x),   p a smooth window (1 in the patch, 0 outside)

-- a valid probability model for every beta (noise variance sigma^2 / w_beta, spatially varying),
so every rung is normalisable and beta = 1 is the EXACT posterior. `hs_pt_engine.ScalePT` runs it
unchanged: it only ever forms `sum W * (cached residual quantity)`, so passing real-space weight
maps as the "taper" and real-space r^2 as the cached quantity turns the scale ladder into a
spatial one with zero new sampler code. For beta = 0 the hottest rung ignores the patch's data
entirely: the patch is sampled from the prior conditioned on its surroundings.

Checks (G4 on the cold rung, G6 swap acceptance, round trips): the cold rung must reproduce the
exact analytic posterior; swaps must be in the useful range with 4 rungs.

usage: python hs_t2_localpt.py [N_ITER] [N_RUNGS] [PATCH_R]
"""
import json
import sys
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_map_improve import hermitian_weight
from hs_pt_engine import ScalePT

RES, BOX, N_BAR = 128, 250.0, 3.0e-4
OUTJ = Path(__file__).resolve().parent.parent / "results"
SHELLS = onp.array([0.0251, 0.0578, 0.1327, 0.3049, 0.7014, 1.6085])


def patch_window(RES, BOX, centre, Rp, edge=8.0):
    dx = BOX / RES
    grid = onp.arange(RES) * dx
    d = onp.sqrt(sum((((grid - grid[centre[ax]] + BOX / 2) % BOX - BOX / 2) ** 2)
                     .reshape([-1 if a == ax else 1 for a in range(3)]) for ax in range(3)))
    w = onp.clip((Rp + edge - d) / edge, 0.0, 1.0)
    return onp.sin(0.5 * onp.pi * w) ** 2


def main():
    n_iter = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    n_rungs = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    Rp = float(sys.argv[3]) if len(sys.argv) > 3 else 14.0
    dx = BOX / RES
    s2x, x2s, _, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    kv = get_fourier_grid((RES,) * 3, boxsize=BOX, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*kv)))
    wH = onp.asarray(hermitian_weight((RES, RES, RES // 2 + 1)))
    interior = wH == 2
    c = onp.asarray(x2s(jnp.ones(kmag.shape, dtype=jnp.complex128))).real
    a = 2.0 * onp.exp(-(kmag / 0.3) ** 2) * c
    sigma2 = 1.0 / (N_BAR * dx ** 3)
    rng = onp.random.default_rng(0)
    x_true = s2x(draw(rng)).at[0, 0, 0].set(0.0)
    d_real = onp.fft.irfftn(a * onp.asarray(x_true), s=(RES,) * 3) + rng.normal(
        scale=onp.sqrt(sigma2), size=(RES,) * 3)
    aj, dj = jnp.asarray(a), jnp.asarray(d_real)
    p = patch_window(RES, BOX, (RES // 2,) * 3, Rp)
    SH = [(kmag >= lo) & (kmag < hi) & interior for lo, hi in zip(SHELLS[:-1], SHELLS[1:])]

    def U(x, w):
        r = jnp.fft.irfftn(aj * x, s=(RES,) * 3) - dj
        r2 = r ** 2
        return 0.5 * jnp.sum(jnp.abs(x) ** 2) + 0.5 / sigma2 * jnp.sum(w * r2), r2
    vg = jax.jit(jax.value_and_grad(U, has_aux=True))
    pu = jax.jit(lambda x: 0.5 * jnp.sum(jnp.abs(x) ** 2))

    def rpg(x, w):
        (u, r2), g = vg(x, w)
        return r2, jnp.conj(g), pu(x), None

    maps = {}

    def weight(beta):
        b = round(float(beta), 6)
        if b not in maps:
            maps[b] = jnp.asarray(1.0 - (1.0 - b) * p)
        return maps[b]

    lam_exact = 1.0 + 2.0 * (1.0 / (RES ** 3 * sigma2)) * a ** 2    # the exact posterior's precision
    D_hat = onp.fft.rfftn(d_real)
    mean_exact = 2.0 / (RES ** 3 * sigma2) * a * D_hat / lam_exact
    betas = list(onp.linspace(1.0, 0.0, n_rungs))
    pt = ScalePT(rpg, pu, weight, 1.0 / sigma2, lambda r: s2x(draw(r)), jnp.asarray(lam_exact),
                 jnp.asarray(kmag > 0), betas, n_leap=40, eps0=0.03, seed=3)
    # the engine forms 0.5 * norm_ll * sum W * cached; here cached = r^2 and norm_ll = 1/sigma^2
    pt.init([s2x(draw(onp.random.default_rng(200 + j))).at[0, 0, 0].set(0.0)
             for j in range(n_rungs)])
    burn = n_iter // 5
    acc_m = onp.zeros(kmag.shape, complex)
    acc_2 = onp.zeros(kmag.shape)
    n = 0
    t0 = time.time()
    for it in range(n_iter):
        for r in pt.rungs:
            pt.hmc_step(r, adapt=it < burn // 2)
        pt.swap_sweep()
        if it == burn // 2:
            pt.adapt_schedule()
        if it >= burn:
            xx = onp.asarray(pt.rungs[0].x)
            acc_m += xx
            acc_2 += onp.abs(xx) ** 2
            n += 1
        if it % 50 == 0:
            print(f"  it {it}: {json.dumps(pt.status())}  ({time.time()-t0:.0f}s)", flush=True)
    mh, var_h = acc_m / n, acc_2 / n - onp.abs(acc_m / n) ** 2
    rows = []
    for m in SH:
        v_an = onp.sum(2.0 / lam_exact[m])
        err2 = onp.sum(onp.abs(mh[m] - mean_exact[m]) ** 2)
        rows.append(dict(chi2_mc=float(err2 / (v_an / n)), var_ratio=float(onp.sum(var_h[m]) / v_an)))
    st = pt.status()
    print(f"  COLD rung vs exact posterior, per shell: "
          + " | ".join(f"chi2mc {r['chi2_mc']:.2f} var {r['var_ratio']:.3f}" for r in rows))
    print(f"  final: {json.dumps(st)}")
    OUTJ.mkdir(parents=True, exist_ok=True)
    json.dump(dict(n_iter=n_iter, n_rungs=n_rungs, patch_R=Rp, cold_vs_exact=rows, status=st),
              open(OUTJ / f"T2_localpt_R{Rp:g}_n{n_rungs}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
