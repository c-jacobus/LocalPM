"""Runs the established baseline whole-box real-phase Quijote dynamics (RES_PM=1024, RES_PART=512,
N_P=16, this project's own already-validated production config) and saves the RAW final particle
positions (not just the deconvolved analysis density) -- needed for the halo-collapse ROC
discriminator (HC2) and every arm's own `F`/invariant computation, none of which can be done from
a density field alone.
"""
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm import hyperbolic

from abacus_realphase_wholebox_vs_abacus_res768 import run_no_split_lowmem_fp32safe
from quijote_realphase_wholebox_compare import (
    QUIJOTE_COSMO_KWARGS, BOXSIZE_SUPER, RES_PM as RES_PARTICLE, A_INI, A_END, N_P, CS,
    CACHE_DIR as WHOLEBOX_CACHE_DIR,
)

CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RES_PM = 1024


def run_and_save_positions(force=False):
    out_path = CACHE_DIR / f"model_pos_respm{RES_PM}.npy"
    if out_path.exists() and not force:
        print(f"[cache hit] {out_path}", flush=True)
        return onp.load(out_path)

    t0 = time.time()
    q_grid = onp.load(WHOLEBOX_CACHE_DIR / "q_grid_512.npy")
    gp_grid = onp.load(WHOLEBOX_CACHE_DIR / "gp_grid_512.npy")
    q_j = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float32)
    gp_j = jnp.asarray(gp_grid.reshape(-1, 3), dtype=jnp.float32)
    gm_j = jnp.float32(0.0)
    n_part = RES_PARTICLE ** 3

    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables().cosmo)
    tau = float(hyperbolic.critical_damping(CS, 2 * onp.pi / BOXSIZE_SUPER))
    batch_size = max(1, n_part // 8)

    print(f"=== model dynamics: res_pm={RES_PM}, saving raw positions ===", flush=True)
    out = run_no_split_lowmem_fp32safe(cosmo, q_j, gp_j, gm_j, BOXSIZE_SUPER, RES_PM, A_INI, A_END,
                                       N_P, cs=CS, tau=tau, dtype_num=32, check_momentum=False,
                                       batch_size=batch_size)
    pos = onp.asarray(out["pos"])
    print(f"... dynamics done in {time.time()-t0:.1f}s, pos.shape={pos.shape}", flush=True)
    onp.save(out_path, pos.astype(onp.float32))
    # also save q_grid's own flat form for convenience (psi = pos - q, needed by every arm)
    onp.save(CACHE_DIR / "q_flat_512.npy", q_grid.reshape(-1, 3).astype(onp.float32))
    print(f"Saved {out_path}", flush=True)
    return pos


if __name__ == "__main__":
    run_and_save_positions(force=False)
    print("DONE", flush=True)
