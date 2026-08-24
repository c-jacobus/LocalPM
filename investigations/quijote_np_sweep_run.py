"""Time-resolution (BullFrog step count, N_P) sweep at this project's new standard grid scale
(RES_PARTICLE=512, RES_PM=1024, BOXSIZE_SUPER=1000 Mpc/h), per direct user request -- searching
for a similar trend to the mesh-resolution sweep, this time varying TIME resolution instead of
FORCE-MESH resolution, holding everything else (real-phase Quijote IC, whole box, no crop, real
N-body ground truth) fixed. Reuses the same validated whole-box machinery
(`run_no_split_lowmem_fp32safe`/`scatter_batched`/`deconvolve_full`) as every other sweep in this
project's Quijote track -- only `n_bullfrog_steps` varies.

`N_P=16` reuses the already-cached `RES_PM=1024` whole-box result from
`quijote_meshres_sweep_run.py` directly rather than rerunning identical work.

Usage: `python3 quijote_np_sweep_run.py <n_p>`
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
    deconvolve_full, scatter_batched, run_no_split_lowmem_fp32safe,
)
from quijote_realphase_wholebox_compare import (
    QUIJOTE_COSMO_KWARGS, BOXSIZE_SUPER, RES_PM as RES_PARTICLE, A_INI, A_END, CS,
    CACHE_DIR as WHOLEBOX_CACHE_DIR,
)
from quijote_meshres_sweep_run import CACHE_DIR as MESHRES_CACHE_DIR

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "p_suite"
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_np_sweep")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

RES_PM_FIXED = 1024   # the new project-wide default mesh resolution for a 1 Gpc/h box
RES_ANALYSIS = RES_PARTICLE  # 512, matching Quijote's own native particle grid


def run_level(n_p, force=False):
    out_path = CACHE_DIR / f"delta_np{n_p}.npy"
    if out_path.exists() and not force:
        print(f"[cache hit] {out_path}", flush=True)
        return onp.load(out_path)

    if n_p == 16:
        src = MESHRES_CACHE_DIR / "delta_meshres1024.npy"
        print(f"[reuse] n_p=16 == already-validated RES_PM=1024 whole-box result -- copying "
             f"from {src}", flush=True)
        delta = onp.load(src)
        onp.save(out_path, delta)
        return delta

    t0 = time.time()
    q_grid = onp.load(WHOLEBOX_CACHE_DIR / "q_grid_512.npy")
    gp_grid = onp.load(WHOLEBOX_CACHE_DIR / "gp_grid_512.npy")
    q_j = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float32)
    gp_j = jnp.asarray(gp_grid.reshape(-1, 3), dtype=jnp.float32)
    gm_j = jnp.float32(0.0)
    del q_grid, gp_grid
    n_part = RES_PARTICLE ** 3
    print(f"... loaded native real-phase IC, n_part={n_part}, {time.time()-t0:.1f}s", flush=True)

    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=QUIJOTE_COSMO_KWARGS,
                     precision="double")
            .with_timetables().cosmo)
    tau = float(hyperbolic.critical_damping(CS, 2 * onp.pi / BOXSIZE_SUPER))
    batch_size = max(1, n_part // 8)  # RES_PM_FIXED=1024 > RES_PARTICLE=512 -- batch proactively

    print(f"\n=== dynamics: N_P={n_p} (res_pm fixed at {RES_PM_FIXED}, particles fixed at "
         f"{RES_PARTICLE}^3), z_ic=127->z=0 ===", flush=True)
    t1 = time.time()
    out = run_no_split_lowmem_fp32safe(cosmo, q_j, gp_j, gm_j, BOXSIZE_SUPER, RES_PM_FIXED,
                                       A_INI, A_END, n_p, cs=CS, tau=tau, dtype_num=32,
                                       check_momentum=False, batch_size=batch_size)
    pos = onp.asarray(out["pos"])
    t_dyn = time.time() - t1
    print(f"... dynamics done in {t_dyn:.1f}s, pos.shape={pos.shape}", flush=True)

    assert pos.shape[0] == n_part, f"particle count changed: {pos.shape[0]} != {n_part}"
    delta = onp.asarray(scatter_batched(pos, n_part, RES_ANALYSIS, BOXSIZE_SUPER, 64, 2,
                                        batch_size=n_part // 4))
    mass_total = float((delta + 1.0).sum())
    rel_err = abs(mass_total - n_part) / n_part
    print(f"MASS AUDIT: sum(1+delta)={mass_total:.6f} (expect {n_part}), rel_err={rel_err:.3e}",
         flush=True)
    assert rel_err < 1e-8, "mass audit FAILED"

    delta_deconv = deconvolve_full(delta, BOXSIZE_SUPER, worder=2)
    onp.save(out_path, delta_deconv.astype(onp.float32))
    print(f"... saved to {out_path}, total {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)
    return delta_deconv


if __name__ == "__main__":
    n_p_arg = int(sys.argv[1])
    force_arg = "--force" in sys.argv[2:]
    run_level(n_p_arg, force=force_arg)
