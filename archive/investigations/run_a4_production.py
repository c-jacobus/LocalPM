"""A4 -- symmetric adhesion, production run (QUARANTINED). Same cosmology/IC/schedule as this
project's established RES_PM=1024/RES_PART=512/N_P=16 whole-box real-phase Quijote baseline.
Also saves the BASELINE (no-adhesion) run's own final `pi` for the velocity-dispersion
comparison, if not already cached from an earlier baseline run."""
import sys
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm import hyperbolic

from run_no_split_adhesion import run_no_split_adhesion
from abacus_realphase_wholebox_vs_abacus_res768 import run_no_split_lowmem_fp32safe
from quijote_realphase_wholebox_compare import (
    QUIJOTE_COSMO_KWARGS, BOXSIZE_SUPER, RES_PM as RES_PARTICLE, A_INI, A_END, N_P, CS,
    CACHE_DIR as WHOLEBOX_CACHE_DIR,
)

CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse")
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def main(res_pm=1024, alpha=0.1):
    t0 = time.time()
    q_grid = onp.load(WHOLEBOX_CACHE_DIR / "q_grid_512.npy")
    gp_grid = onp.load(WHOLEBOX_CACHE_DIR / "gp_grid_512.npy")
    q_j = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float32)
    gp_j = jnp.asarray(gp_grid.reshape(-1, 3), dtype=jnp.float32)
    gm_j = jnp.float32(0.0)

    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables().cosmo)
    tau = float(hyperbolic.critical_damping(CS, 2 * onp.pi / BOXSIZE_SUPER))
    batch_size = max(1, (RES_PARTICLE ** 3) // 8)

    print(f"=== A4 production: res_pm={res_pm}, alpha={alpha}, N_P={N_P} ===", flush=True)
    out = run_no_split_adhesion(
        cosmo, q_j, gp_j, gm_j, BOXSIZE_SUPER, res_pm, RES_PARTICLE, A_INI, A_END, N_P,
        alpha=alpha, w_adhesion=1, cs=CS, tau=tau, dtype_num=32, check_momentum=True,
        batch_size=batch_size)
    pos = onp.asarray(out["pos"])
    pi_final = onp.asarray(out["pi"])
    print(f"... A4 dynamics done in {time.time()-t0:.1f}s, pos.shape={pos.shape}", flush=True)
    onp.save(CACHE_DIR / f"a4_pos_respm{res_pm}_alpha{alpha}.npy", pos.astype(onp.float32))
    pi_path = CACHE_DIR / f"adhesion_pi_final_alpha{alpha}.npy"
    onp.save(pi_path, pi_final.astype(onp.float32))
    print(f"Saved a4_pos_respm{res_pm}_alpha{alpha}.npy and {pi_path.name}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    res_pm = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
    alpha = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1
    main(res_pm=res_pm, alpha=alpha)
