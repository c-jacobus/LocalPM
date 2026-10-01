"""Session-2 highest-priority control (per a domain-expert critique): run A2's own launcher/ICs/
schedule EXACTLY as production, with the adaptive kernel switched OFF to plain CIC (`use_cic=True`
in `run_no_split_adaptive_softening`). If the SAME ~12-15% uniform low-k excess appears here too,
the anomaly is in this launcher's own code path (deposit/gather chunking, dtype handling, etc.),
not in the adaptive-softening MECHANISM. If this control instead reproduces the established CIC
baseline cleanly, the anomaly is specific to the adaptive kernel itself.
"""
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


def main(res_pm=768):
    out_path = CACHE_DIR / f"a2_cic_control_pos_respm{res_pm}.npy"
    t0 = time.time()
    q_grid = onp.load(WHOLEBOX_CACHE_DIR / "q_grid_512.npy")
    gp_grid = onp.load(WHOLEBOX_CACHE_DIR / "gp_grid_512.npy")
    q_j = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float32)
    gp_j = jnp.asarray(gp_grid.reshape(-1, 3), dtype=jnp.float32)
    gm_j = jnp.float32(0.0)

    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables().cosmo)
    tau = float(hyperbolic.critical_damping(CS, 2 * onp.pi / BOXSIZE_SUPER))

    print(f"=== A2 CIC-control: res_pm={res_pm}, res_particle={RES_PARTICLE}, N_P={N_P}, "
         f"use_cic=True ===", flush=True)
    n_part_tot = RES_PARTICLE ** 3
    deposit_chunk = n_part_tot // 64  # `scatter_batched`'s own chunking requires an EXACT divisor
                                      # of n_part_tot (a power-of-2 fraction, matching this
                                      # project's established convention elsewhere) -- 2_000_000
                                      # does not divide 512^3 evenly and crashed on first attempt.
    out = run_no_split_adaptive_softening(
        cosmo, q_j, gp_j, gm_j, BOXSIZE_SUPER, res_pm, A_INI, A_END, N_P,
        res_particle=RES_PARTICLE, S=4, cs=CS, tau=tau, dtype_num=32, check_momentum=True,
        deposit_chunk=deposit_chunk, use_cic=True)
    pos = onp.asarray(out["pos"])
    print(f"... dynamics done in {time.time()-t0:.1f}s, pos.shape={pos.shape}", flush=True)
    onp.save(out_path, pos.astype(onp.float32))
    print(f"Saved {out_path}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    import sys
    res_pm = int(sys.argv[1]) if len(sys.argv) > 1 else 768
    main(res_pm=res_pm)
