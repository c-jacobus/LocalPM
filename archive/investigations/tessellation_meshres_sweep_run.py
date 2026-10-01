"""Sweeps FORCE-MESH resolution (res_pm) below the particle grid (res_particle=512, Quijote's own
native grid) using tessellation deposit as the dynamical density source
(`tessellation_dynamics.run_no_split_lowmem_fp32safe_tessellation`, already supports res_pm !=
res_particle and an arbitrary n_q -- no new driver code needed). Whole box, real-phase Quijote IC,
N_P=16, compared against real Quijote ground truth at RES_ANALYSIS=512 (native particle grid,
never cropped). Baseline to beat: 592s dynamics wall time at res_pm=1024 (CIC, this project's own
already-validated reference, TESSELATION_RESULTS.md's own top-of-file baseline).

Usage: `python3 tessellation_meshres_sweep_run.py <res_pm> <n_q> [--force]`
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

from abacus_realphase_wholebox_vs_abacus_res768 import (
    deconvolve_full, scatter_batched, power_and_cross,
)
from tessellation_dynamics import run_no_split_lowmem_fp32safe_tessellation
from quijote_realphase_wholebox_compare import (
    QUIJOTE_COSMO_KWARGS, BOXSIZE_SUPER, RES_PM as RES_PARTICLE, A_INI, A_END, N_P, CS,
    CACHE_DIR as WHOLEBOX_CACHE_DIR, build_quijote_true_field,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/tessellation_meshres_sweep")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RES_ANALYSIS = RES_PARTICLE   # always 512 -- Quijote's own native particle grid, never cropped


def run_level(res_pm, n_q, force=False):
    out_path = CACHE_DIR / f"delta_meshres{res_pm}_nq{n_q}.npy"
    if out_path.exists() and not force:
        print(f"[cache hit] {out_path}", flush=True)
        with onp.load(out_path.with_suffix(".npz")) as d:
            return d["delta"], float(d["t_dyn"])

    t0 = time.time()
    q_grid = onp.load(WHOLEBOX_CACHE_DIR / "q_grid_512.npy")
    gp_grid = onp.load(WHOLEBOX_CACHE_DIR / "gp_grid_512.npy")
    q_j = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float32)
    gp_j = jnp.asarray(gp_grid.reshape(-1, 3), dtype=jnp.float32)
    gm_j = jnp.float32(0.0)
    del q_grid, gp_grid
    n_part = RES_PARTICLE ** 3
    print(f"... loaded native IC, n_part={n_part}, {time.time()-t0:.1f}s", flush=True)

    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables().cosmo)
    tau = float(hyperbolic.critical_damping(CS, 2 * onp.pi / BOXSIZE_SUPER))

    print(f"\n=== dynamics: res_pm={res_pm} (particles fixed at {RES_PARTICLE}^3), n_q={n_q}, "
         f"z_ic=127->z=0, N_P={N_P} ===", flush=True)
    t1 = time.time()
    out = run_no_split_lowmem_fp32safe_tessellation(
        cosmo, q_j, gp_j, gm_j, BOXSIZE_SUPER, res_pm, RES_PARTICLE, A_INI, A_END, N_P, n_q=n_q,
        cs=CS, tau=tau, dtype_num=32, check_momentum=True, batch_size=None)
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
    onp.savez(out_path.with_suffix(".npz"), delta=delta_deconv.astype(onp.float32), t_dyn=t_dyn)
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
    n_q_arg = int(sys.argv[2])
    force_arg = "--force" in sys.argv[3:]
    delta, t_dyn = run_level(res_pm_arg, n_q_arg, force=force_arg)
    delta_truth = build_quijote_true_field()
    compare_vs_truth(delta, delta_truth, f"res_pm={res_pm_arg} n_q={n_q_arg}")
    print(f"t_dyn={t_dyn:.1f}s", flush=True)
    print("DONE", flush=True)
