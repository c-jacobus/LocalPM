"""Sweep over box size / chunk resolution / buffer width / ghost-mesh-decoupling factor to map
out where `hyppm.chunked.run_chunk` fits in GRADIENT (backprop) memory on a single 40GB GPU --
per explicit user instruction: "perform a sweep over box size and resolution to find the best
way to chunk up a volume of this kind while retaining memory in a backprop context for HMC."

Uses SYNTHETIC random gp/gm (not real cosmological ICs, `q` from a plain DiscoDJ Lagrangian grid)
-- this is a MEMORY/FEASIBILITY sweep, not an accuracy one (accuracy is already validated
separately and extensively, see RESULTS.md/CLAUDE.md). Only array SHAPES matter for the question
asked, so a fixed nominal `dx_local=3.4722 Mpc/h` (this session's real, native-resolution work)
is held fixed throughout; "box size" is swept via the ghost mesh's own physical extent
(`RES_GHOST * GHOST_FACTOR * dx_local`), independent of chunk (core) size.

One config per process (mirrors this whole session's CLI pattern); run many in parallel across
GPUs via a driver script, each writing its own small JSON result file, aggregated afterward.

Records, per config: forward-pass feasibility + peak memory, checkpointed-forward regression
(vs the plain forward, at reduced n_p=2 for speed -- checkpointing makes per-step peak memory
independent of total step count, so n_p doesn't change the memory answer), and gradient
feasibility + peak memory + wall time. `jax.devices()[0].memory_stats()['peak_bytes_in_use']` is
the memory metric (a real high-water-mark, not just pass/fail).
"""
import json
import sys
import time
import traceback

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ

from hyppm.chunked import run_chunk

COSMO_KWARGS = dict(Omega_c=0.26589017566477285, Omega_b=0.049301692328524445, h=0.6736,
                    n_s=0.9649, sigma8=0.8079)
DX_LOCAL = 2000.0 / 576.0  # fixed, native-resolution nominal spacing (Mpc/h) used throughout


def peak_gib():
    """`memory_stats()` returns None under XLA_PYTHON_CLIENT_ALLOCATOR=platform (no BFC
    bookkeeping) -- which is exactly the allocator this project needs for the large, near-ceiling
    configs this sweep cares about most. Fall back to a direct nvidia-smi read of the current
    device's own used memory (a real, if slightly coarser, high-water-mark proxy: this process
    holds the GPU alone, so "used" IS this run's own peak so far at the time of the call)."""
    stats = jax.devices()[0].memory_stats()
    if stats is not None and stats.get("peak_bytes_in_use") is not None:
        return stats["peak_bytes_in_use"] / 1024 ** 3
    import os
    import subprocess
    try:
        idx = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        out = subprocess.check_output(
            ["nvidia-smi", f"--id={idx}", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        return float(out.decode().strip()) / 1024
    except Exception:
        return None


def run_one(res_core, buf_cells, res_ghost, ghost_factor, n_chunks_ghost, chunk_size_local=None,
           n_p=2, tag=""):
    res_local = res_core + 2 * buf_cells
    dx_ghost = DX_LOCAL * ghost_factor
    boxsize_local = res_local * DX_LOCAL
    boxsize_ghost = res_ghost * dx_ghost

    result = {"tag": tag, "res_core": res_core, "buf_cells": buf_cells, "res_local": res_local,
             "res_ghost": res_ghost, "ghost_factor": ghost_factor, "boxsize_ghost_mpc": boxsize_ghost,
             "n_chunks_ghost": n_chunks_ghost, "chunk_size_local": chunk_size_local, "n_p": n_p}

    cosmo = (DiscoDJ(dim=3, res=4, boxsize=2000.0, cosmo=COSMO_KWARGS, precision="double")
            .with_timetables().cosmo)
    key = jax.random.PRNGKey(0)
    k1, k2 = jax.random.split(key)
    q_local = jnp.asarray(onp.asarray(
        DiscoDJ(dim=3, res=res_local, boxsize=boxsize_local, cosmo=COSMO_KWARGS,
               precision="double").q), dtype=jnp.float64).reshape(-1, 3)
    gp_local = jax.random.normal(k1, q_local.shape, dtype=jnp.float64) * 0.05
    gm_local = jnp.zeros_like(gp_local)
    q_ghost = jnp.asarray(onp.asarray(
        DiscoDJ(dim=3, res=res_ghost, boxsize=boxsize_ghost, cosmo=COSMO_KWARGS,
               precision="double").q), dtype=jnp.float64).reshape(-1, 3)
    gp_ghost = jax.random.normal(k2, q_ghost.shape, dtype=jnp.float64) * 0.05
    gm_ghost = jnp.zeros_like(gp_ghost)

    common = dict(res_local=res_local, boxsize_local=boxsize_local, dx_local=DX_LOCAL,
                 res_ghost=res_ghost, boxsize_ghost=boxsize_ghost, dx_ghost=dx_ghost,
                 lo_x=-buf_cells, hi_x=res_core + buf_cells,
                 lo_y=-buf_cells, hi_y=res_core + buf_cells,
                 lo_z=-buf_cells, hi_z=res_core + buf_cells,
                 a_ini=1.0 / 100.0, a_end=1.0 / 1.2, n_p=n_p, cs=1.0, shell_width=10,
                 chunk_size_local=chunk_size_local, chunk_size_ghost=None,
                 n_chunks_ghost=n_chunks_ghost,
                 apply_correction=True, warm_start_predictor="growth_scaled",
                 warmstart_step0=200, warmstart_per_step=0)

    try:
        t0 = time.time()
        pos, _, _, _ = run_chunk(cosmo, q_local, gp_local, gm_local, q_ghost, gp_ghost, gm_ghost,
                                 use_checkpoint=True, **common)
        pos.block_until_ready()
        result["forward_ok"] = True
        result["forward_wall_s"] = time.time() - t0
        result["forward_peak_gib"] = peak_gib()
    except Exception as e:
        result["forward_ok"] = False
        result["forward_error"] = f"{type(e).__name__}: {str(e)[:300]}"
        result["forward_wall_s"] = None
        result["forward_peak_gib"] = peak_gib()
        result["grad_ok"] = None
        return result

    def loss(gp_local_):
        x_final, _, _, _ = run_chunk(cosmo, q_local, gp_local_, gm_local, q_ghost, gp_ghost,
                                     gm_ghost, use_checkpoint=True, **common)
        return 0.5 * jnp.sum(x_final ** 2)

    try:
        t0 = time.time()
        g = jax.grad(loss)(gp_local)
        g.block_until_ready()
        result["grad_ok"] = True
        result["grad_wall_s"] = time.time() - t0
        result["grad_peak_gib"] = peak_gib()
    except Exception as e:
        result["grad_ok"] = False
        result["grad_error"] = f"{type(e).__name__}: {str(e)[:300]}"
        result["grad_wall_s"] = None
        result["grad_peak_gib"] = peak_gib()

    return result


if __name__ == "__main__":
    # CLI: res_core buf_cells res_ghost ghost_factor n_chunks_ghost [chunk_size_local] [out_json]
    res_core = int(sys.argv[1])
    buf_cells = int(sys.argv[2])
    res_ghost = int(sys.argv[3])
    ghost_factor = int(sys.argv[4])
    n_chunks_ghost = int(sys.argv[5])
    chunk_size_local = int(sys.argv[6]) if len(sys.argv) > 6 and sys.argv[6] != "0" else None
    out_json = sys.argv[7] if len(sys.argv) > 7 else None
    tag = f"core{res_core}_buf{buf_cells}_ghost{res_ghost}_gf{ghost_factor}"

    print(f"=== sweep config {tag} ===", flush=True)
    try:
        r = run_one(res_core, buf_cells, res_ghost, ghost_factor, n_chunks_ghost,
                   chunk_size_local, tag=tag)
    except Exception as e:
        r = {"tag": tag, "fatal_error": f"{type(e).__name__}: {str(e)[:500]}",
            "traceback": traceback.format_exc()[-2000:]}
    print(json.dumps(r, indent=2), flush=True)
    if out_json:
        with open(out_json, "w") as f:
            json.dump(r, f, indent=2)
