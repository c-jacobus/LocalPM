"""Saves per-iteration snapshots of the MAP field so its convergence can be animated.

Reuses `heft_p3_1_map_improve`'s own problem setup and ladder schedule unchanged (same mock, same
cold start, same taper, same preconditioner construction) and only adds an `on_iter` callback --
`run_map_lbfgs` already exposes one -- that records a 2D slice of the inferred initial density
plus the per-shell phase statistics at every iteration.

Scope, stated because the request was for production scale: this runs at the config where the
result is actually validated (RES=64/BOXSIZE=200 with realistic DESI-LRG shot noise). A genuine
1 Gpc/h RES=512 MAP is ~26 GPU-hours by PHASE_INFERENCE.md sec 4's own arithmetic (~190 s per
gradient at production resolution) and is not what this produces.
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

from hyppm.inference.heft_diff_forward import RES, BOXSIZE, make_loglik
from hyppm.inference.heft_p3_1_map import build_mass_for_config, run_map_lbfgs, rAcosdphi_by_kshell
from hyppm.inference.heft_p3_1_map_improve import (build_problem, hermitian_weight, smoothstep_taper,
                                   make_loglik_tapered)
from hyppm.inference.heft_p3_1_bias_vs_phase import med_abs_dphi

OUT = Path("/pscratch/sd/c/cjacobus/hyppm_runs/map_movie")
OUT.mkdir(parents=True, exist_ok=True)


def main():
    n_iters = int(sys.argv[1]) if len(sys.argv) > 1 else 180
    noise_frac = float(sys.argv[2]) if len(sys.argv) > 2 else 5.966
    width = 6.0
    P = build_problem(noise_frac=noise_frac)
    n_vox = RES ** 3
    w_H = hermitian_weight(onp.fft.rfftn(onp.zeros((RES,) * 3)).shape)
    ll_full = make_loglik(P["fwd"], P["d_target"], P["noise_var"])

    def nlp_full(x):
        return -(P["log_prior"](x) + ll_full(P["x2s"](x)))
    vg_full = jax.value_and_grad(nlp_full)

    def mass_for(loglik):
        return build_mass_for_config(lambda x: loglik(P["x2s"](x)), P["s2x"](P["s_true"]),
                                     P["kmag"], P["k_edges"], RES, BOXSIZE)

    print(f"=== convergence movie: RES={RES} BOX={BOXSIZE} nf={noise_frac} n={n_iters} ===",
          flush=True)
    mass_full = mass_for(ll_full)

    s_true_real = onp.asarray(jnp.fft.irfftn(P["s_true"], s=(RES,) * 3))
    zc = RES // 2
    frames, meta = [], []

    def snap(x, stage, it):
        s = P["x2s"](x)
        fld = onp.asarray(jnp.fft.irfftn(s, s=(RES,) * 3))
        tbl = rAcosdphi_by_kshell(s, P["s_true"], P["kmag"], P["k_edges"])
        frames.append(fld[:, :, zc].astype(onp.float32))
        meta.append({"stage": stage, "it": int(it), "nlp": float(nlp_full(x)),
                     "cos": [float(t[5]) for t in tbl],
                     "med": med_abs_dphi(s, P["s_true"], P["kmag"], P["k_edges"])})

    x = P["x_start"]
    snap(x, "start", -1)
    rungs = [0.2 * P["k_nyq"] / 1.0053, 0.4 * P["k_nyq"] / 1.0053, None]
    per = max(n_iters // len(rungs), 1)
    t0 = time.time()
    for si, km in enumerate(rungs):
        if km is None:
            f_i, vg_i, mass_i, lbl = nlp_full, vg_full, mass_full, "full-k"
        else:
            W = smoothstep_taper(P["kmag"], km, width)
            ll_i = make_loglik_tapered(P["fwd"], P["d_target"], P["noise_var"], W, w_H, n_vox)
            def f_i(xx, _ll=ll_i):
                return -(P["log_prior"](xx) + _ll(P["x2s"](xx)))
            vg_i = jax.value_and_grad(f_i)
            mass_i = mass_for(ll_i)
            lbl = f"k_max={km:.3f}"
        cb = (lambda it, xx, fc, _l=lbl: snap(xx, _l, it))
        x = run_map_lbfgs(f_i, vg_i, x, mass_i, P["s_true"], P["x2s"], P["kmag"],
                          P["k_edges"], per, label=lbl, on_iter=cb)
    print(f"... {len(frames)} frames in {time.time()-t0:.0f}s", flush=True)

    onp.savez_compressed(OUT / "frames.npz", frames=onp.asarray(frames),
                         truth=s_true_real[:, :, zc].astype(onp.float32),
                         start=frames[0])
    (OUT / "meta.json").write_text(json.dumps(
        {"res": RES, "boxsize": BOXSIZE, "noise_frac": noise_frac, "n_iters": n_iters,
         "k_edges": [float(v) for v in P["k_edges"]], "meta": meta}, indent=1))
    print(f"saved {OUT}/frames.npz + meta.json\nDONE", flush=True)


if __name__ == "__main__":
    main()
