"""A6 -- two-tier stencil, production run. Same cosmology/IC/schedule as this project's
established RES_PM=1024/RES_PART=512/N_P=16 whole-box real-phase Quijote baseline."""
import sys
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm import hyperbolic

from stencil_pm_driver_twotier import run_no_split_two_tier
from short_range_lagrangian import load_delta_f_table
from quijote_realphase_wholebox_compare import (
    QUIJOTE_COSMO_KWARGS, BOXSIZE_SUPER, RES_PM as RES_PARTICLE, A_INI, A_END, N_P, CS,
    CACHE_DIR as WHOLEBOX_CACHE_DIR,
)

CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
STENCIL_CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/stencil_pm")


def main(res_pm=1024, w_dense=2, w_shell=6, stride=2):
    out_path = CACHE_DIR / f"a6_pos_respm{res_pm}_wd{w_dense}_ws{w_shell}_s{stride}.npy"
    t0 = time.time()
    q_grid = onp.load(WHOLEBOX_CACHE_DIR / "q_grid_512.npy")
    gp_grid = onp.load(WHOLEBOX_CACHE_DIR / "gp_grid_512.npy")
    q_j = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float32)
    gp_j = jnp.asarray(gp_grid.reshape(-1, 3), dtype=jnp.float32)
    gm_j = jnp.float32(0.0)

    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables().cosmo)
    tau = float(hyperbolic.critical_damping(CS, 2 * onp.pi / BOXSIZE_SUPER))
    dx_mesh = BOXSIZE_SUPER / res_pm
    calib_path = STENCIL_CACHE_DIR / "pm_pair_force_calibration.json"
    eps_soft = 0.3 * dx_mesh  # STENCIL_RESULTS.md's own established, validated production
                             # softening -- NOT `load_delta_f_table`'s own raw default (0.05),
                             # which that project's own `stencil_particle_tracking.py` explicitly
                             # labels "bad_eps0.05" (vs "good_eps0.3dx"). Omitting this in an
                             # earlier version of this launcher caused a real, measured accuracy
                             # REGRESSION vs the CIC baseline (max|P_ratio-1| at k<=1.0: 0.1324 ->
                             # 0.4882) -- found by direct comparison after the fact, not assumed.
    r_arr_ext, delta_f_ext, r_taper, calib = load_delta_f_table(dx_mesh, eps_soft=eps_soft,
                                                                calib_path=calib_path)
    print(f"calib dx_mesh={calib['dx_mesh']}, expected={dx_mesh}, eps_soft={eps_soft:.4f}",
         flush=True)

    batch_size = max(1, (RES_PARTICLE ** 3) // 8)

    print(f"=== A6 production: res_pm={res_pm}, w_dense={w_dense}, w_shell={w_shell}, "
         f"stride={stride}, N_P={N_P} ===", flush=True)
    out = run_no_split_two_tier(
        cosmo, q_j, gp_j, gm_j, BOXSIZE_SUPER, res_pm, RES_PARTICLE, A_INI, A_END, N_P,
        w_dense=w_dense, w_shell=w_shell, stride=stride, r_arr_ext=r_arr_ext,
        delta_f_ext=delta_f_ext, cs=CS, tau=tau, dtype_num=32, check_momentum=True,
        batch_size=batch_size)
    pos = onp.asarray(out["pos"])
    print(f"... A6 dynamics done in {time.time()-t0:.1f}s, pos.shape={pos.shape}", flush=True)
    onp.save(out_path, pos.astype(onp.float32))
    print(f"Saved {out_path}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    res_pm = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
    main(res_pm=res_pm)
