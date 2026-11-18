"""Sec 58: how much of the ceiling is lost because the modes above k_pin are UNKNOWN.

`hs_fisher_narrow.py` measures the CONDITIONAL Fisher: the curvature along one mode with every
other mode, including the held ones above k_pin, fixed at their current values. The anneal never
knows those; it holds a draw. A draw is not the truth, so the model it builds differs from the
model the truth builds even when every fitted mode is exact, and that difference acts as extra
noise on the band -- noise the shot-noise-only Fisher does not include.

This measures that stochastic term directly:

    Delta = fwd(truth) - fwd(truth below k_cut + draw above k_cut)

shell-averaged into P_stoch(k), against the shot-noise power the likelihood assumes. The ratio
q(k) = P_stoch/P_shot turns the conditional Fisher into a marginal one, F' = F/(1+q), and with it a
corrected ceiling sqrt(F'/(1+F')). It also prints `0.5*norm_ll*sum W|Delta|^2` -- the -lnL penalty a
PERFECT fit of the band pays for not knowing the modes above k_cut, directly comparable to the
measured -lnL excess of each arm over the truth's.

usage: python hs_marginal_noise.py [SEED] [NDRAW]      (writes RUN/marginal_noise.json)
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
from hyppm.tracer.hs_fisher_narrow import shell_edges

R = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
RES, BOX = 128, 250.0
FISHER = {0: "hs_collapse_anneal_tslavedfull_freezeslide1rs_kf0.6",
          1: "hs_collapse_anneal_tslavedfull_freezeslide1rs_kf0.6_t1"}
CUTS = (0.402, 0.6)          # the two bands secs 55-58 report -lnL on


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    ndraw = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    dx = BOX / RES
    cosmo = hc.build_cosmo()
    B, tau, masses, bvec, sig_los, gamma = A.load_collapse_config()
    fwd = A.make_collapse_forward_at_s(cosmo, RES, BOX, hc.A_INI, 1.0, 8, B, tau, sig_los)
    s2x, x2s, _, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    x_true = s2x(draw(np.random.default_rng(seed))).at[0, 0, 0].set(0.0)
    kv = get_fourier_grid((RES,) * 3, boxsize=BOX, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = np.sqrt(sum(k ** 2 for k in np.broadcast_arrays(*kv)))
    wH = np.asarray(hermitian_weight((RES, RES, RES // 2 + 1)))
    noise_var = 1.0 / (3.0e-4 * dx ** 3)
    norm_ll = 1.0 / (RES ** 3 * noise_var)
    p_shot = noise_var * RES ** 3                      # E|n_k|^2 for numpy's unnormalised rfftn

    t0 = time.time()
    m_true = jnp.fft.rfftn(fwd(x2s(x_true), bvec, None, 8.0))
    noise = np.random.default_rng(12345).normal(scale=np.sqrt(noise_var), size=(RES,) * 3)
    p_shot_emp = float(np.sum(wH * np.abs(np.fft.rfftn(noise)) ** 2) / np.sum(wH))
    print(f"  seed {seed}  shot-noise power: analytic {p_shot:.5g}  realisation {p_shot_emp:.5g}"
          f"  ({time.time()-t0:.0f}s)", flush=True)

    edges = shell_edges()
    out = dict(seed=seed, ndraw=ndraw, p_shot=p_shot, p_shot_emp=p_shot_emp, cuts={})
    fish = json.load(open(R / FISHER[seed] / "fisher_narrow.json"))["shells"]
    for cut in CUTS:
        above = jnp.asarray(kmag > cut)
        Wl = jnp.asarray(smoothstep_taper(kmag, cut, 6.0) ** 2 * wH)
        acc = np.zeros(kmag.shape)
        nats = []
        for j in range(ndraw):
            xd = s2x(draw(np.random.default_rng(10_000 + 97 * seed + j))).at[0, 0, 0].set(0.0)
            xm = jnp.where(above, xd, x_true)
            d = jnp.fft.rfftn(fwd(x2s(xm), bvec, None, 8.0)) - m_true
            acc += np.abs(np.asarray(d)) ** 2
            nats.append(0.5 * float(norm_ll * jnp.sum(Wl * jnp.abs(d) ** 2)))
        acc /= ndraw
        rows = []
        for (lo, hi), fr in zip(zip(edges[:-1], edges[1:]), fish):
            m = (kmag >= lo) & (kmag < hi)
            if not m.any():
                continue
            ps = float(np.sum(wH[m] * acc[m]) / np.sum(wH[m]))
            q = ps / p_shot
            F, Fm = fr["F"], fr["F"] / (1.0 + q)
            rows.append(dict(k_lo=float(lo), k_hi=float(hi), P_stoch=ps, q=q, F=F, F_marg=Fm,
                             ceiling=fr["ceiling"],
                             ceiling_marg=float(np.sqrt(max(Fm, 0.0) / (1.0 + max(Fm, 0.0))))))
        out["cuts"][f"{cut}"] = dict(nats=nats, nats_mean=float(np.mean(nats)), shells=rows)
        print(f"  cut k > {cut}:  -lnL penalty of a PERFECT band fit = {np.mean(nats):8.1f} nats"
              f"  (draws: {' '.join(f'{v:.0f}' for v in nats)})", flush=True)
        for r in rows:
            if r["k_lo"] > 0.75:
                continue
            print(f"    k [{r['k_lo']:.3f},{r['k_hi']:.3f})  P_stoch/P_shot={r['q']:8.3f}"
                  f"  F {r['F']:9.3g} -> {r['F_marg']:9.3g}"
                  f"   ceiling {r['ceiling']:.3f} -> {r['ceiling_marg']:.3f}")
    json.dump(out, open(R / FISHER[seed] / "marginal_noise.json", "w"), indent=1)
    print(f"  wrote {R / FISHER[seed] / 'marginal_noise.json'}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
