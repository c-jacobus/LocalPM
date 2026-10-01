"""A3 -- collapse-gated stencil, production run. Same cosmology/IC/schedule as this project's
established RES_PM=1024/RES_PART=512/N_P=16 whole-box real-phase Quijote baseline.

Session-2 follow-up critique, priority #7 ("A3 is done -- adopt it at f=0.25, eps_soft=0.4, with
AOT compile, and stop tuning it"): `f=0.25` (was `0.1`) and `aot_compile=True` (was unavailable)
are now the DEFAULTS -- the f-scaling curve already showed `f=0.25` captures `~94.6%` of the full
dense stencil's own gain at a quarter of the cost, and `aot_compile=True` gives a real, verified
speedup with no accuracy cost (bit-identical to `aot_compile=False` at a single BullFrog step;
multi-step differences are ordinary N-body chaos, not a bug -- see `test_a3_aot_singlestep.py`/
`test_a3_aot_regression.py`).

**`eps_soft_frac` REVERTED to `0.3` (a later, third follow-up critique's own finding)**: `0.4`
minimizes `P_ratio`/`1-r` at the fiducial cosmology, but measured directly on `S_sigma8` (this
project's own stated "binding constraint" for inference use), `0.4` is measurably WORSE than `0.3`
at every k tested (`2-8%` larger `|S_sigma8|`, growing with k) -- see `investigations/
s_theta_eps_compare.py`. `0.3` is the default here for exactly that reason; pass `eps_soft_frac=0.4`
explicitly for pure forward-model accuracy work at a fixed, known cosmology where `S_theta`
robustness is not the concern."""
import sys
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm import hyperbolic

from stencil_pm_driver_gated import run_no_split_gated_stencil
from short_range_lagrangian import load_delta_f_table
from quijote_realphase_wholebox_compare import (
    QUIJOTE_COSMO_KWARGS, BOXSIZE_SUPER, RES_PM as RES_PARTICLE, A_INI, A_END, N_P, CS,
    CACHE_DIR as WHOLEBOX_CACHE_DIR,
)

CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
STENCIL_CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/stencil_pm")


def main(res_pm=1024, w=3, f=0.25, K=1, eps_soft_frac=0.3, aot_compile=True):
    out_path = CACHE_DIR / f"a3_pos_respm{res_pm}_w{w}_f{f}_K{K}_eps{eps_soft_frac}.npy"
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
    eps_soft = eps_soft_frac * dx_mesh  # Session-2 sweep param (default 0.3, the established,
                             # validated production softening) -- NOT `load_delta_f_table`'s raw
                             # default (0.05, explicitly labeled "bad" elsewhere in this project).
    r_arr_ext, delta_f_ext, r_taper, calib = load_delta_f_table(dx_mesh, eps_soft=eps_soft,
                                                                calib_path=calib_path)
    print(f"calib dx_mesh={calib['dx_mesh']}, expected={dx_mesh}, eps_soft={eps_soft:.4f} "
         f"(frac={eps_soft_frac})", flush=True)

    batch_size = max(1, (RES_PARTICLE ** 3) // 8)

    print(f"=== A3 production: res_pm={res_pm}, w={w}, f={f}, K={K}, N_P={N_P}, "
         f"aot_compile={aot_compile} ===", flush=True)
    out = run_no_split_gated_stencil(
        cosmo, q_j, gp_j, gm_j, BOXSIZE_SUPER, res_pm, RES_PARTICLE, A_INI, A_END, N_P,
        w=w, r_arr_ext=r_arr_ext, delta_f_ext=delta_f_ext, f=f, K=K, cs=CS, tau=tau,
        dtype_num=32, check_momentum=True, batch_size=batch_size, aot_compile=aot_compile)
    pos = onp.asarray(out["pos"])
    print(f"... A3 dynamics done in {time.time()-t0:.1f}s, pos.shape={pos.shape}", flush=True)
    onp.save(out_path, pos.astype(onp.float32))
    print(f"Saved {out_path}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    res_pm = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    f = float(sys.argv[3]) if len(sys.argv) > 3 else 0.25
    K = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    eps_soft_frac = float(sys.argv[5]) if len(sys.argv) > 5 else 0.3
    aot_compile = (sys.argv[6] != "noaot") if len(sys.argv) > 6 else True
    main(res_pm=res_pm, w=w, f=f, K=K, eps_soft_frac=eps_soft_frac, aot_compile=aot_compile)
