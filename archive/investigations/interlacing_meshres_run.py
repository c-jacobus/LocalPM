"""Runs the interlaced-CIC dynamical driver (`run_no_split_interlaced.py`) at a given res_pm,
whole-box real-phase Quijote IC, N_P=16, compared against real ground truth at RES_ANALYSIS=512
(native). Mirrors `quijote_meshres_sweep_run.py`'s own structure exactly, swapping in the
interlaced driver for the dynamics call only -- the final analysis deposit stays plain CIC
(unchanged comparison methodology).

Usage: `python3 interlacing_meshres_run.py <res_pm> [--force]`
"""
import sys
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm import hyperbolic

from abacus_realphase_wholebox_vs_abacus_res768 import deconvolve_full, scatter_batched, power_and_cross
from run_no_split_interlaced import run_no_split_lowmem_fp32safe_interlaced
from quijote_realphase_wholebox_compare import (
    QUIJOTE_COSMO_KWARGS, BOXSIZE_SUPER, RES_PM as RES_PARTICLE, A_INI, A_END, N_P, CS,
    CACHE_DIR as WHOLEBOX_CACHE_DIR, build_quijote_true_field,
)

CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/interlacing_meshres_sweep")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RES_ANALYSIS = RES_PARTICLE


def run_level(res_pm, force=False):
    out_path = CACHE_DIR / f"delta_meshres{res_pm}_interlaced.npy"
    if out_path.exists() and not force:
        print(f"[cache hit] {out_path}", flush=True)
        return onp.load(out_path), None

    t0 = time.time()
    q_grid = onp.load(WHOLEBOX_CACHE_DIR / "q_grid_512.npy")
    gp_grid = onp.load(WHOLEBOX_CACHE_DIR / "gp_grid_512.npy")
    q_j = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float32)
    gp_j = jnp.asarray(gp_grid.reshape(-1, 3), dtype=jnp.float32)
    gm_j = jnp.float32(0.0)
    del q_grid, gp_grid
    n_part = RES_PARTICLE ** 3

    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables().cosmo)
    tau = float(hyperbolic.critical_damping(CS, 2 * onp.pi / BOXSIZE_SUPER))
    batch_size = None if res_pm <= RES_PARTICLE else max(1, n_part // 8)

    print(f"\n=== interlaced dynamics: res_pm={res_pm}, N_P={N_P} ===", flush=True)
    t1 = time.time()
    out = run_no_split_lowmem_fp32safe_interlaced(cosmo, q_j, gp_j, gm_j, BOXSIZE_SUPER, res_pm,
                                                  A_INI, A_END, N_P, cs=CS, tau=tau,
                                                  dtype_num=32, check_momentum=True,
                                                  batch_size=batch_size)
    pos = onp.asarray(out["pos"])
    t_dyn = time.time() - t1
    print(f"... dynamics done in {t_dyn:.1f}s, pos.shape={pos.shape}", flush=True)

    assert pos.shape[0] == n_part
    delta = onp.asarray(scatter_batched(pos, n_part, RES_ANALYSIS, BOXSIZE_SUPER, 64, 2,
                                        batch_size=n_part // 4))
    mass_total = float((delta + 1.0).sum())
    rel_err = abs(mass_total - n_part) / n_part
    print(f"MASS AUDIT: sum(1+delta)={mass_total:.6f} (expect {n_part}), rel_err={rel_err:.3e}",
         flush=True)
    assert rel_err < 1e-8, "mass audit FAILED"

    delta_deconv = deconvolve_full(delta, BOXSIZE_SUPER, worder=2)
    onp.save(out_path, delta_deconv.astype(onp.float32))
    print(f"... saved to {out_path}, t_dyn={t_dyn:.1f}s, total {time.time()-t0:.1f}s", flush=True)
    return delta_deconv, t_dyn


def compare_vs_truth(delta, delta_truth, label):
    k, Pa, Pb, r, nm = power_and_cross(delta.astype(onp.float64), delta_truth.astype(onp.float64),
                                       BOXSIZE_SUPER, n_bins=RES_ANALYSIS // 2)
    ratio = onp.where(Pb > 0, Pa / Pb, onp.nan)
    valid = nm > 0
    for kmax in (0.1, 0.5, 1.0):
        band = valid & (k <= kmax)
        dev = onp.abs(ratio[band] - 1)
        i_w = onp.nanargmax(dev)
        print(f"  [{label}] k<={kmax}: max|P_ratio-1|={dev[i_w]:.4f} at k={k[band][i_w]:.4f}, "
             f"max(1-r)={onp.nanmax(1-r[band]):.3e}", flush=True)


if __name__ == "__main__":
    res_pm_arg = int(sys.argv[1])
    force_arg = "--force" in sys.argv[2:]
    delta, t_dyn = run_level(res_pm_arg, force=force_arg)
    delta_truth = build_quijote_true_field()
    compare_vs_truth(delta, delta_truth, f"res_pm={res_pm_arg} interlaced")
    if t_dyn is not None:
        print(f"t_dyn={t_dyn:.1f}s", flush=True)
    print("DONE", flush=True)
