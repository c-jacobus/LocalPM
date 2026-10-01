"""A2 -- in-loop adaptive softening, production run. Same cosmology/IC/schedule as this project's
established RES_PM=1024/RES_PART=512/N_P=16 whole-box real-phase Quijote baseline
(`halo_model_positions_run.py`), with the force deposit+gather replaced by
`run_no_split_adaptive_softening` (adaptive_deposit.py's variable-width kernel, sigma_p
recomputed from CURRENT `J` every step).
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

from run_no_split_adaptive_softening import run_no_split_adaptive_softening
from quijote_realphase_wholebox_compare import (
    QUIJOTE_COSMO_KWARGS, BOXSIZE_SUPER, RES_PM as RES_PARTICLE, A_INI, A_END, N_P, CS,
    CACHE_DIR as WHOLEBOX_CACHE_DIR,
)

CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse")
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def main(res_pm=1024, S=4, freeze_sigma_step0=False, tag="", kernel="gaussian"):
    suffix = ("_frozensigma" if freeze_sigma_step0 else "") + tag
    kernel_tag = "_bspline" if kernel == "bspline" else ""
    out_path = CACHE_DIR / f"a2_pos_respm{res_pm}_S{S}{kernel_tag}{suffix}.npy"
    t0 = time.time()
    q_grid = onp.load(WHOLEBOX_CACHE_DIR / "q_grid_512.npy")
    gp_grid = onp.load(WHOLEBOX_CACHE_DIR / "gp_grid_512.npy")
    q_j = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float32)
    gp_j = jnp.asarray(gp_grid.reshape(-1, 3), dtype=jnp.float32)
    gm_j = jnp.float32(0.0)

    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables().cosmo)
    tau = float(hyperbolic.critical_damping(CS, 2 * onp.pi / BOXSIZE_SUPER))

    print(f"=== A2 production: res_pm={res_pm}, res_particle={RES_PARTICLE}, S={S}, "
         f"N_P={N_P}, freeze_sigma_step0={freeze_sigma_step0}, kernel={kernel} ===", flush=True)
    out = run_no_split_adaptive_softening(
        cosmo, q_j, gp_j, gm_j, BOXSIZE_SUPER, res_pm, A_INI, A_END, N_P,
        res_particle=RES_PARTICLE, S=S, cs=CS, tau=tau, dtype_num=32, check_momentum=True,
        deposit_chunk=2_000_000, freeze_sigma_step0=freeze_sigma_step0, kernel=kernel)
    pos = onp.asarray(out["pos"])
    print(f"... A2 dynamics done in {time.time()-t0:.1f}s, pos.shape={pos.shape}", flush=True)
    onp.save(out_path, pos.astype(onp.float32))
    print(f"Saved {out_path}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    res_pm = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
    S = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    freeze_sigma_step0 = (len(sys.argv) > 3 and sys.argv[3] == "freeze")
    tag = sys.argv[4] if len(sys.argv) > 4 else ""
    kernel = sys.argv[5] if len(sys.argv) > 5 else "gaussian"
    main(res_pm=res_pm, S=S, freeze_sigma_step0=freeze_sigma_step0, tag=tag, kernel=kernel)
