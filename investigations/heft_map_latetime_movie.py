"""MAP convergence at RES=128 / L=250 h^-1 Mpc, snapshotting the LATE-TIME (z=0) field.

Differences from `heft_map_convergence_movie.py`, all deliberate:
  * the snapshot is `forward(s)` -- the z=0 composite HEFT tracer field the data actually
    constrains -- not the initial density. `A_END = 1.0` in `heft_common`, so the forward model
    already integrates to z=0; nothing about the epoch needed changing.
  * NO display smoothing anywhere. The earlier IC animation low-passed both panels at the
    F(k)=1 ceiling because the MAP provably cannot recover the initial field above it, so a raw
    comparison there comes out misleading. That argument does NOT transfer to the late-time
    field: this is the quantity the likelihood is written on, so full resolution is the honest
    view and small-scale disagreement is a real, reportable part of the result.
  * shot noise is specified PHYSICALLY as `Var = 1/(n_bar dx^3)` rather than as a fraction of
    the signal variance, so the noise level is a property of the tracer and the cell size rather
    than of whatever the model happens to output. `noise_frac` is reported, not assumed.

Usage: HEFT_RES=128 HEFT_BOXSIZE=250 python3 heft_map_latetime_movie.py <n_iters> [n_bar] [stride]
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_diff_forward import RES, BOXSIZE, make_forward, make_loglik, build_q_grid
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_map import build_mass_for_config, run_map_lbfgs, rAcosdphi_by_kshell
from hyppm.inference.heft_p3_1_map_improve import hermitian_weight, smoothstep_taper, make_loglik_tapered
from hyppm.inference.heft_p3_1_bias_vs_phase import ARMS, med_abs_dphi
from discodj.core.grids import get_fourier_grid

OUT = Path("/pscratch/sd/c/cjacobus/hyppm_runs/map_movie_latetime")


def main():
    n_iters = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    n_bar = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0e-4     # DESI LRG
    stride = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    OUT.mkdir(parents=True, exist_ok=True)
    width = 6.0
    dx = BOXSIZE / RES

    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)
    fwd = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, ARMS["full"])
    s2x, x2s, log_prior, draw_prior = build_whitening_heft(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)

    t0 = time.time()
    s_true = draw_prior(onp.random.default_rng(0))
    d_clean = jax.lax.stop_gradient(fwd(s_true))
    d_clean.block_until_ready()
    t_fwd = time.time() - t0
    var_d = float(jnp.var(d_clean))
    noise_var = 1.0 / (n_bar * dx ** 3)          # physical shot noise at this cell size
    noise = onp.random.default_rng(12345).normal(scale=onp.sqrt(noise_var), size=d_clean.shape)
    d_target = d_clean + jnp.asarray(noise)
    print(f"=== late-time MAP movie: RES={RES} L={BOXSIZE} dx={dx:.4f} z=0 (a_end={hc.A_END}) ===",
          flush=True)
    print(f"    one forward = {t_fwd:.1f}s | var(d_clean)={var_d:.4e} | "
          f"n_bar={n_bar:.1e} -> noise_var=1/(n_bar dx^3)={noise_var:.4e} "
          f"(noise_frac={noise_var/var_d:.3f}, rms_noise/rms_signal="
          f"{onp.sqrt(noise_var/var_d):.2f})", flush=True)

    ll_full = make_loglik(fwd, d_target, noise_var)

    def nlp(x):
        return -(log_prior(x) + ll_full(x2s(x)))
    vg = jax.value_and_grad(nlp)

    kv = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*kv)))
    k_f, k_nyq = 2 * onp.pi / BOXSIZE, onp.pi * RES / BOXSIZE
    k_edges = onp.geomspace(k_f, k_nyq * 1.001, 6)
    n_vox = RES ** 3
    w_H = hermitian_weight(onp.fft.rfftn(onp.zeros((RES,) * 3)).shape)

    def mass_for(loglik):
        return build_mass_for_config(lambda x: loglik(x2s(x)), s2x(s_true), kmag, k_edges,
                                     RES, BOXSIZE)

    t0 = time.time()
    mass_full = mass_for(ll_full)
    print(f"    mass(full-k) in {time.time()-t0:.0f}s", flush=True)

    zc = RES // 2
    truth_late = onp.asarray(d_clean)[:, :, zc].astype(onp.float32)
    data_late = onp.asarray(d_target)[:, :, zc].astype(onp.float32)
    frames, meta = [], []

    def snap(stage, it, x):
        s = x2s(x)
        fit_late = onp.asarray(jax.lax.stop_gradient(fwd(s)))[:, :, zc].astype(onp.float32)
        tbl = rAcosdphi_by_kshell(s, s_true, kmag, k_edges)
        frames.append(fit_late)
        meta.append({"stage": stage, "it": int(it), "nlp": float(nlp(x)),
                     "cos": [float(t[5]) for t in tbl],
                     "med": med_abs_dphi(s, s_true, kmag, k_edges)})

    x = s2x(draw_prior(onp.random.default_rng(7)))
    snap("start", -1, x)
    rungs = [0.2 * k_nyq / 1.0053, 0.4 * k_nyq / 1.0053, None]
    per = max(n_iters // len(rungs), 1)
    t0 = time.time()
    for km in rungs:
        if km is None:
            f_i, vg_i, mass_i, lbl = nlp, vg, mass_full, "full-k"
        else:
            W = smoothstep_taper(kmag, km, width)
            ll_i = make_loglik_tapered(fwd, d_target, noise_var, W, w_H, n_vox)
            def f_i(xx, _ll=ll_i):
                return -(log_prior(xx) + _ll(x2s(xx)))
            vg_i = jax.value_and_grad(f_i)
            mass_i = mass_for(ll_i)
            lbl = f"k_max={km:.3f}"
        cb = (lambda it, xx, fc, _l=lbl: snap(_l, it, xx) if (it % stride == 0) else None)
        x = run_map_lbfgs(f_i, vg_i, x, mass_i, s_true, x2s, kmag, k_edges, per,
                          label=lbl, on_iter=cb)
    print(f"... {len(frames)} frames in {time.time()-t0:.0f}s", flush=True)

    onp.savez_compressed(OUT / "frames.npz", frames=onp.asarray(frames),
                         truth=truth_late, data=data_late)
    (OUT / "meta.json").write_text(json.dumps(
        {"res": RES, "boxsize": BOXSIZE, "dx": dx, "z": 0.0, "n_bar": n_bar,
         "noise_var": noise_var, "var_d": var_d, "noise_frac": noise_var / var_d,
         "n_iters": n_iters, "stride": stride,
         "k_edges": [float(v) for v in k_edges], "meta": meta}, indent=1))
    print(f"saved {OUT}\nDONE", flush=True)


if __name__ == "__main__":
    main()
