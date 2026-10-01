"""Diagnose whether `hyperbolic._project_zero_mode`'s per-substep mean-subtraction of each
chunk's own LOCAL density (`checkpointed_multi_chunk.py`: `delta_res = delta_actual -
jnp.mean(delta_actual)`) is the mechanism behind the res_super=512 low-k P(k) anomaly (RESULTS.md,
twenty-second/twenty-third sessions). The docstring's own justification for this projection
("the true zero mode is fixed by the analytic 2LPT term") is explicit about being written for the
OLD split architecture, where delta_res was a residual after subtracting an analytic 2LPT
baseline -- for an OPEN CHUNK's own `delta_actual` (the FULL local density, not a residual), the
local mean is a genuine large-scale signal (this octant's own true over/underdensity relative to
the global mean), not shot noise. If each chunk's dynamics discards this signal from its own
SOURCE term every substep, while relying on 2LPT ghosts (at the BOUNDARY only) to supply large-
scale information, a systematic per-chunk bias could result, exactly of the kind that assembles
into a low-k-concentrated P(k) anomaly.

Pure CPU post-processing of ALREADY-CACHED arrays (mono reference + per-chunk cores) -- no GPU
needed, no new dynamics run for this diagnostic pass.
"""
import sys
from pathlib import Path

import numpy as onp

import multi_chunk_resolution_scan as mcrs
from multi_chunk_resolution_scan import chunk_bounds, N_CHUNKS_PER_AXIS, BOXSIZE_TARGET


def diagnose(tag, res_super):
    res_sub_core = res_super // N_CHUNKS_PER_AXIS
    delta_mono = onp.load(mcrs.CACHE_DIR / f"mono_{tag}.npy")

    print(f"\n=== tag={tag} res_super={res_super} ===")
    print(f"{'chunk':>8} {'local_mean_delta':>18} {'mean(delta_c_core)':>20} "
         f"{'mean(residual)':>16} {'residual/local_mean':>20}")
    rows = []
    for ix in range(N_CHUNKS_PER_AXIS):
        for iy in range(N_CHUNKS_PER_AXIS):
            for iz in range(N_CHUNKS_PER_AXIS):
                lo_x, hi_x, lo_y, hi_y, lo_z, hi_z = chunk_bounds(res_sub_core, ix, iy, iz)
                delta_mono_core = delta_mono[lo_x:hi_x, lo_y:hi_y, lo_z:hi_z]
                local_mean_delta = float(onp.mean(delta_mono_core))

                chunk_cache = mcrs.CACHE_DIR / f"chunk_{tag}_{ix}{iy}{iz}.npy"
                delta_c_core = onp.load(chunk_cache)
                mean_c = float(onp.mean(delta_c_core))
                residual = delta_c_core - delta_mono_core
                mean_resid = float(onp.mean(residual))
                ratio = mean_resid / local_mean_delta if abs(local_mean_delta) > 1e-8 else float("nan")

                print(f"{f'({ix},{iy},{iz})':>8} {local_mean_delta:>18.6f} {mean_c:>20.6f} "
                     f"{mean_resid:>16.6f} {ratio:>20.4f}")
                rows.append(dict(chunk=(ix, iy, iz), local_mean_delta=local_mean_delta,
                                mean_c=mean_c, mean_resid=mean_resid, ratio=ratio))

    lmd = onp.array([r["local_mean_delta"] for r in rows])
    mr = onp.array([r["mean_resid"] for r in rows])
    corr = float(onp.corrcoef(lmd, mr)[0, 1]) if onp.std(lmd) > 0 and onp.std(mr) > 0 else float("nan")
    slope = float(onp.polyfit(lmd, mr, 1)[0]) if onp.std(lmd) > 0 else float("nan")
    print(f"\ncorr(local_mean_delta, mean_residual) = {corr:.4f}")
    print(f"linear fit slope (mean_residual vs local_mean_delta) = {slope:.4f}  "
         f"(slope~-1 would mean the chunk fully discards its own true local mean)")
    return rows


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "512_seed1"
    res_super = int(sys.argv[2]) if len(sys.argv) > 2 else 512
    diagnose(tag, res_super)
