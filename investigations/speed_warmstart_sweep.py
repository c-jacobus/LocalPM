"""Sweep warmstart_per_step (and optionally warmstart_step0) on a REAL lightcone chunk (not the
toy chunk1 diagnostic) to find the minimum that still suppresses the grid-aligned ringing
artifact, using the profiling harness's own timing breakdown plus a direct ringing check (row/col-
mean z-score of the raw scattered density, the same metric used throughout the ringing
investigation)."""
import sys
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter

from diagnose_cross_ablation import run_chunk_ablation
from lightcone_extract import CACHE_DIR


def ringing_severity(pos_full, boxsize_local, ngrid_out=256):
    n_part_local = pos_full.shape[0]
    mesh0 = jnp.zeros((ngrid_out,) * 3, dtype=jnp.float64)
    delta_3d = scatter(mesh0, jnp.asarray(pos_full, dtype=jnp.float64), n_part_local, ngrid_out,
                      boxsize_local, dtype_num=64, worder=4)
    delta_3d = onp.asarray(delta_3d)
    sl = delta_3d[:, :, ngrid_out // 2 - 5:ngrid_out // 2 + 5].mean(axis=2)
    row_mean = sl.mean(axis=0)
    col_mean = sl.mean(axis=1)
    # ringing shows as strong ADJACENT-CELL alternation (period-2), distinct from smooth cosmic
    # structure -- measure via the first-difference's own std (large for alternating noise, small
    # for smoothly-varying real structure) rather than a plain std (which real structure also has).
    row_altern = onp.std(onp.diff(row_mean))
    col_altern = onp.std(onp.diff(col_mean))
    return dict(row_std=float(row_mean.std()), col_std=float(col_mean.std()),
               row_altern=float(row_altern), col_altern=float(col_altern))


if __name__ == "__main__":
    ix, iy = int(sys.argv[1]), int(sys.argv[2])
    warmstart_step0 = int(sys.argv[3])
    warmstart_per_step = int(sys.argv[4])
    tag = f"s0_{warmstart_step0}_sp_{warmstart_per_step}"

    t0 = time.time()
    out_path = run_chunk_ablation(ix, iy, tag, warmstart_step0=warmstart_step0,
                                  warmstart_per_step=warmstart_per_step, force=True)
    wall = time.time() - t0

    with onp.load(out_path) as d:
        pos_full = onp.asarray(d["pos_full"], dtype=onp.float64)
        boxsize_local = float(d["boxsize_local"])
        wall_time_s = float(d["wall_time_s"])

    sev = ringing_severity(pos_full, boxsize_local)
    print(f"RESULT tag={tag} wall_total={wall:.2f}s wall_time_s(internal)={wall_time_s:.2f}s "
         f"row_std={sev['row_std']:.4f} col_std={sev['col_std']:.4f} "
         f"row_altern={sev['row_altern']:.4f} col_altern={sev['col_altern']:.4f}")
    print("DONE")
