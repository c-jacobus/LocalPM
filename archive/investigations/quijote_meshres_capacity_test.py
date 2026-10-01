"""Pure memory-capacity probe, per direct user question: holding this project's new default
resolution FIXED (dx_particle=1.953125 Mpc/h, dx_mesh=0.976563 Mpc/h -- RES_PM always 2x
RES_PARTICLE), how large a box fits a single whole-box (unchunked, periodic) run on one 40GB GPU?

Uses SYNTHETIC (random-shaped, not real-phase) ICs on a plain regular grid -- this question is
about whether the DYNAMICS driver's own memory footprint fits, not about reproducing any real
simulation's accuracy, so no DiscoDJ IC generation or real external data is needed. A short
N_P=2 run is enough: the peak memory pattern (persistent x/pi/phi/phi_prev plus one step's own
transient scatter/gather/field-solve arrays) is already fully established within the first
step and does not grow with more steps.

Usage: `python3 quijote_meshres_capacity_test.py <res_particle>`
(RES_PM is always 2*res_particle; BOXSIZE = res_particle*1.953125, holding dx fixed.)
"""
import sys
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm import hyperbolic

from abacus_realphase_wholebox_vs_abacus_res768 import run_no_split_lowmem_fp32safe
from quijote_realphase_wholebox_compare import QUIJOTE_COSMO_KWARGS, CS

DX_PARTICLE = 1.953125
MESH_OVERSAMPLE = 2
N_P_TEST = 2


def main():
    res_particle = int(sys.argv[1])
    res_pm = res_particle * MESH_OVERSAMPLE
    boxsize = res_particle * DX_PARTICLE

    print(f"=== capacity probe: res_particle={res_particle}, res_pm={res_pm}, "
         f"boxsize={boxsize:.2f} Mpc/h ===", flush=True)

    t0 = time.time()
    n_part = res_particle ** 3
    idx = onp.arange(res_particle, dtype=onp.float32) * DX_PARTICLE
    q_grid = onp.stack(onp.meshgrid(idx, idx, idx, indexing="ij"), axis=-1)
    q_j = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float32)
    del q_grid
    rng = onp.random.default_rng(0)
    gp_j = jnp.asarray(
        (rng.standard_normal((n_part, 3)) * 5.0).astype(onp.float32))  # synthetic ~Mpc/h-scale
    gm_j = jnp.float32(0.0)
    print(f"... built synthetic IC, n_part={n_part}, {time.time()-t0:.1f}s", flush=True)

    cosmo = (DiscoDJ(dim=3, res=4, boxsize=boxsize, cosmo=QUIJOTE_COSMO_KWARGS, precision="double")
            .with_timetables().cosmo)
    tau = float(hyperbolic.critical_damping(CS, 2 * onp.pi / boxsize))
    a_ini = 1.0 / 128.0
    a_end = 1.0

    batch_size = max(1, n_part // 8)
    t1 = time.time()
    out = run_no_split_lowmem_fp32safe(cosmo, q_j, gp_j, gm_j, boxsize, res_pm, a_ini, a_end,
                                       N_P_TEST, cs=CS, tau=tau, dtype_num=32,
                                       check_momentum=False, batch_size=batch_size)
    jax.block_until_ready(out["pos"])
    print(f"... SUCCEEDED: {N_P_TEST}-step dynamics done in {time.time()-t1:.1f}s "
         f"(res_particle={res_particle}, res_pm={res_pm}, boxsize={boxsize:.2f})", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
