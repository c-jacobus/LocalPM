"""Session-2 follow-up critique, priority #4 (conditional on the force-comparison result leaning
toward 'time integration'): `quijote_np_sweep_run.py` only ever cached the DECONVOLVED DENSITY per
N_P level, never raw positions -- so the mu-calibration slope (which needs `psi=x-q`, hence real
positions, not just a density field) was never computable from those cached runs. This reruns just
the two N_P EXTREMES already characterized there (`N_P=4`, `N_P=64`) and saves raw positions;
`N_P=16` is free (already cached, `halo_collapse/model_pos_respm1024.npy`).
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

from abacus_realphase_wholebox_vs_abacus_res768 import run_no_split_lowmem_fp32safe
from quijote_realphase_wholebox_compare import (
    QUIJOTE_COSMO_KWARGS, BOXSIZE_SUPER, RES_PM as RES_PARTICLE, A_INI, A_END, CS,
    CACHE_DIR as WHOLEBOX_CACHE_DIR,
)

CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RES_PM_FIXED = 1024


def main(n_p, force=False):
    out_path = CACHE_DIR / f"model_pos_respm1024_np{n_p}.npy"
    if out_path.exists() and not force:
        print(f"[cache hit] {out_path}", flush=True)
        return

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

    print(f"=== N_P={n_p} whole-box dynamics, saving raw positions ===", flush=True)
    out = run_no_split_lowmem_fp32safe(cosmo, q_j, gp_j, gm_j, BOXSIZE_SUPER, RES_PM_FIXED,
                                       A_INI, A_END, n_p, cs=CS, tau=tau, dtype_num=32,
                                       check_momentum=False, batch_size=batch_size)
    pos = onp.asarray(out["pos"])
    print(f"... dynamics done in {time.time()-t0:.1f}s, pos.shape={pos.shape}", flush=True)
    onp.save(out_path, pos.astype(onp.float32))
    print(f"Saved {out_path}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
