"""Two things bundled together because they answer the same question (RESULTS.md, twenty-second
session follow-up):

1. Compare the multi-chunk tiling assembly AND its monolithic `run_no_split` reference against
   DISCO-DJ's OWN true spectral-gradient reference (`dj.run_nbody()`, same convention as
   `run_gpc_volume_v3.py`) -- not just against each other. If the fundamental-mode anomaly shows up
   in "monolithic vs true" too, it isn't a chunking-specific defect. Rebuilds `dj` fresh (CPU,
   same seed/params as `multi_chunk_resolution_scan.py`) since the IC cache only stores the
   derived kernel arrays, not the `dj` object `run_nbody()` needs; the whole reference computation
   (build + run_nbody + CIC deposit) runs on CPU, matching the established fix for DISCO-DJ's own
   memory-hungry internals, and is cached to $SCRATCH.

2. Tests the candidate fix (`checkpointed_multi_chunk_meanfix.py`) for the anomaly: the per-chunk
   field solve's `delta_res = delta_actual - jnp.mean(delta_actual)` incorrectly applies
   `hyperbolic._project_zero_mode`'s BOX-level convention (correct there: the global mean of a
   density-contrast field over a periodic box is exactly zero, so the subtraction only removes CIC
   shot noise) at the CHUNK-local scale (wrong: a chunk's own local mean is real large-scale
   signal, not noise) -- exactly CLAUDE.md's own long-flagged, never-resolved "Ablation 3" concern.
   Reruns the 8 chunks with the fix (reusing the cached IC/monolithic reference, no need to redo
   those), and compares both chunk variants against BOTH the monolithic and the true reference.
"""
import gc
import json
import os
import sys
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter

from hyppm import diagnostics
import buffer_width_test as bwt
from multi_chunk_resolution_scan import (
    chunk_bounds, build_super_box_cached, cheap_cosmo, N_CHUNKS_PER_AXIS, BOXSIZE_TARGET, CACHE_DIR,
)
from checkpointed_multi_chunk import run_open_buffered_subbox_general_checkpointed as run_chunk_orig
from checkpointed_multi_chunk_meanfix import run_open_buffered_subbox_general_meanfix as run_chunk_fixed

RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def build_true_reference_cached(tag, res_super, boxsize_super):
    """DISCO-DJ's own unsplit, spectral-gradient FFT BullFrog (dj.run_nbody), same convention as
    run_gpc_volume_v3.py's reference. Built + run entirely on CPU (matches the fix already
    validated for DISCO-DJ's own memory-hungry with_lpt/scatter internals at this resolution)."""
    cache_path = CACHE_DIR / f"true_discodj_{tag}.npy"
    if cache_path.exists():
        print(f"    ... loading cached true-DISCO-DJ reference from {cache_path}")
        return onp.load(cache_path)

    print("    ... building + running DISCO-DJ's true reference on CPU")
    with jax.default_device(jax.devices("cpu")[0]):
        dj = DiscoDJ(dim=3, res=res_super, boxsize=boxsize_super, cosmo=bwt.COSMO_KWARGS, precision="double")
        dj = (dj.with_timetables()
                .with_linear_ps(transfer_function="Eisenstein-Hu")
                .with_ics(white_noise_space="real", seed=bwt.SEED, convert_to_numpy=False)
                .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
        X_final, P_final, a_final = dj.run_nbody(
            a_ini=bwt.A_INI, a_end=bwt.A_END, n_steps=bwt.N_P, time_var="D", stepper="bullfrog",
            method="pm", res_pm=res_super, antialias=0, grad_kernel_order=4, laplace_kernel_order=0,
            worder=2, deconvolve=False, nlpt_order_ics=2, exact_growth=True, convert_to_numpy=False)
        pos_true = onp.asarray(jnp.asarray(X_final).reshape(-1, 3))
        n_part_tot = pos_true.shape[0]
        mesh0 = jnp.zeros((res_super,) * 3, dtype=jnp.float64)
        delta_true = onp.asarray(scatter(mesh0, jnp.asarray(pos_true), n_part_tot, res_super,
                                         boxsize_super, dtype_num=64, worder=2))
    onp.save(cache_path, delta_true)
    print(f"    ... cached to {cache_path}")
    return delta_true


def load_mono(tag):
    return onp.load(CACHE_DIR / f"mono_{tag}.npy")


def assemble(tag, res_super, cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, run_chunk_fn,
            chunk_prefix, buf_cells):
    res_sub_core = res_super // N_CHUNKS_PER_AXIS
    assembled = onp.zeros((res_super,) * 3)
    for ix in range(N_CHUNKS_PER_AXIS):
        for iy in range(N_CHUNKS_PER_AXIS):
            for iz in range(N_CHUNKS_PER_AXIS):
                lo_x, hi_x, lo_y, hi_y, lo_z, hi_z = chunk_bounds(res_sub_core, ix, iy, iz)
                chunk_cache = CACHE_DIR / f"{chunk_prefix}_{tag}_{ix}{iy}{iz}.npy"
                if chunk_cache.exists():
                    delta_c_core = onp.load(chunk_cache)
                    print(f"    chunk ({ix},{iy},{iz}): loaded cache")
                else:
                    pos_c, n_part_c, boxsize_c, res_c = run_chunk_fn(
                        cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid,
                        lo_x - buf_cells, hi_x + buf_cells, lo_y - buf_cells, hi_y + buf_cells,
                        lo_z - buf_cells, hi_z + buf_cells, use_checkpoint=True)
                    mesh_c = jnp.zeros((res_c,) * 3, dtype=jnp.float64)
                    delta_c_full = onp.asarray(scatter(mesh_c, pos_c, n_part_c, res_c, boxsize_c,
                                                       dtype_num=64, worder=2))
                    b = buf_cells
                    delta_c_core = delta_c_full[b:b + res_sub_core, b:b + res_sub_core, b:b + res_sub_core]
                    onp.save(chunk_cache, delta_c_core)
                    print(f"    chunk ({ix},{iy},{iz}): computed + cached")
                    del pos_c, delta_c_full
                    gc.collect()
                assembled[lo_x:hi_x, lo_y:hi_y, lo_z:hi_z] = delta_c_core
    return assembled


def rk_pk(a, b, boxsize):
    k_r, r_k, nm_r = diagnostics.cross_correlation_coefficient(jnp.asarray(a), jnp.asarray(b), boxsize)
    k_t, p_a, nm_t = diagnostics.power_spectrum(jnp.asarray(a), boxsize)
    _, p_b, _ = diagnostics.power_spectrum(jnp.asarray(b), boxsize)
    with onp.errstate(divide="ignore", invalid="ignore"):
        t_k = p_a / p_b
    return dict(k_r=onp.asarray(k_r), r_k=onp.asarray(r_k), n_modes_r=onp.asarray(nm_r),
               k_t=onp.asarray(k_t), t_k=onp.asarray(t_k), n_modes_t=onp.asarray(nm_t))


def summarize(label, d, k_max=0.1):
    mr = (d["n_modes_r"] > 0) & (d["k_r"] <= k_max)
    mt = (d["n_modes_t"] > 0) & (d["k_t"] <= k_max)
    max_1mr = float(onp.max(1 - d["r_k"][mr])) if onp.any(mr) else None
    max_amp = float(onp.max(onp.abs(d["t_k"][mt] - 1))) if onp.any(mt) else None
    # also report the lowest-k point specifically (where the anomaly lives)
    lo_idx = onp.argmin(onp.where(d["n_modes_t"] > 0, d["k_t"], onp.inf))
    print(f"  {label:32s}: max(1-r) k<{k_max}={max_1mr:.5f}  max|amp-1| k<{k_max}={max_amp:.5f}  "
         f"lowest-k P_ratio={d['t_k'][lo_idx]:.4f} (k={d['k_t'][lo_idx]:.5f})")
    return {"max_1mr": max_1mr, "max_amp": max_amp,
           "lowest_k": float(d["k_t"][lo_idx]), "lowest_k_p_ratio": float(d["t_k"][lo_idx])}


def main(res_target):
    tag = str(res_target)
    res_super = res_target
    boxsize_super = BOXSIZE_TARGET
    dx = boxsize_super / res_super
    res_sub_core = res_super // N_CHUNKS_PER_AXIS
    buf_cells = int(round(100.0 / dx))

    bwt.RES_SUPER = res_super
    bwt.BOXSIZE_SUPER = boxsize_super
    bwt.RES_SUB_CORE = res_sub_core
    bwt.DX = dx
    bwt.LO_CORE = (res_super - res_sub_core) // 2
    bwt.HI_CORE = bwt.LO_CORE + res_sub_core

    print(f"=== res_super={res_super} boxsize={boxsize_super} dx={dx:.4f} buf_cells={buf_cells} ===")

    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = build_super_box_cached(tag)
    delta_mono = load_mono(tag)
    delta_true = build_true_reference_cached(tag, res_super, boxsize_super)

    print("=== assembling with ORIGINAL (local-mean-subtracted) chunk code ===")
    assembled_orig = assemble(tag, res_super, cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid,
                              run_chunk_orig, "chunk", buf_cells)

    print("=== assembling with FIXED (no local-mean-subtraction) chunk code ===")
    assembled_fixed = assemble(tag, res_super, cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid,
                               run_chunk_fixed, "chunkfix", buf_cells)

    print("\n=== r(k)/P(k) summaries (k<0.1 science band) ===")
    comparisons = {
        "mono_vs_true": rk_pk(delta_mono, delta_true, boxsize_super),
        "orig_vs_mono": rk_pk(assembled_orig, delta_mono, boxsize_super),
        "orig_vs_true": rk_pk(assembled_orig, delta_true, boxsize_super),
        "fixed_vs_mono": rk_pk(assembled_fixed, delta_mono, boxsize_super),
        "fixed_vs_true": rk_pk(assembled_fixed, delta_true, boxsize_super),
    }
    summary = {}
    for label, d in comparisons.items():
        summary[label] = summarize(label, d)

    out = {"tag": tag, "res_super": res_super, "boxsize_super": boxsize_super, "dx": dx,
          "buf_cells": buf_cells, "summary": summary}
    with open(RESULTS_DIR / f"multi_chunk_meanfix_test_{tag}.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))

    # cache raw k-resolved arrays too, for plotting
    onp.savez(RESULTS_DIR / f"multi_chunk_meanfix_test_{tag}_curves.npz",
             **{f"{label}_{k}": v for label, d in comparisons.items() for k, v in d.items()})
    print("DONE")


if __name__ == "__main__":
    res_target = int(sys.argv[1]) if len(sys.argv) > 1 else 512
    main(res_target)
