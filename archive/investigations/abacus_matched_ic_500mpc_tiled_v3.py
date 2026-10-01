"""V3: combines V2's two force/warm-start levers with a FINER BullFrog time resolution
(N_p=16 instead of 6), per explicit user request to evaluate corrections aimed at closing the
remaining r(k) gap. Motivation: this project's own established "few large BullFrog steps
under-produce small-scale nonlinear power vs a fully-resolved N-body" hypothesis (CLAUDE.md,
Abacus harness Step 2) points at TIME resolution, not force discretization, as the leading
candidate for the r(k) decline at high k -- the field solve's own substep count is CFL-bound by
elapsed time per step, not by N_p (established: total substep count is roughly INVARIANT to N_p
at fixed total elapsed time), so raising N_p mainly refines the PARTICLE kick-drift-kick time
integration's own truncation error, not the tested-and-already-adequate field relaxation.
"""
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
import buffer_width_test as bwt
import checkpointed_multi_chunk as cmc

from abacus_matched_ic_500mpc_tiled import (
    RES_CORE_TOTAL, N_CHUNKS_PER_AXIS, RES_SUB_CORE, BOXSIZE_CORE_TOTAL, BUFFER_MPC, BUF_CELLS,
    RES_SUB_LOCAL, build_super_box_kernels,
)
from abacus_matched_ic_500mpc_openboundary import (
    COSMO_KWARGS, BOXSIZE_SUPER, RES_SUPER, DX, A_INI, A_END, CS, TAU,
    WARMSTART_STEP0, WARMSTART_PER_STEP,
)

N_P_V3 = 16  # up from 6

CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_matched_ic_500mpc_tiled_v3")
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def run_subchunk(ix, iy, iz, q_grid, gp_grid, force=False):
    out_path = CACHE_DIR / f"subchunk_{ix}_{iy}_{iz}_buf{BUF_CELLS}_np{N_P_V3}.npz"
    if out_path.exists() and not force:
        print(f"[cache hit] subchunk ({ix},{iy},{iz}): {out_path}", flush=True)
        d = onp.load(out_path)
        return d["pos"], float(d["boxsize_local"]), int(d["res_local"]), int(d["lo"])

    bwt.RES_SUPER = RES_SUPER
    bwt.BOXSIZE_SUPER = BOXSIZE_SUPER
    bwt.DX = DX
    bwt.A_INI = A_INI
    bwt.A_END = A_END
    bwt.N_P = N_P_V3
    bwt.CS = CS
    bwt.TAU = TAU

    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=COSMO_KWARGS, precision="double")
            .with_timetables().cosmo)
    gm_grid = onp.zeros_like(gp_grid)

    lo_x, hi_x = ix * RES_SUB_CORE - BUF_CELLS, ix * RES_SUB_CORE + RES_SUB_CORE + BUF_CELLS
    lo_y, hi_y = iy * RES_SUB_CORE - BUF_CELLS, iy * RES_SUB_CORE + RES_SUB_CORE + BUF_CELLS
    lo_z, hi_z = iz * RES_SUB_CORE - BUF_CELLS, iz * RES_SUB_CORE + RES_SUB_CORE + BUF_CELLS
    res_local = hi_x - lo_x
    assert res_local == RES_SUB_LOCAL == (hi_y - lo_y) == (hi_z - lo_z)
    n_part_full = RES_SUPER ** 3
    n_part_local = res_local ** 3
    chunk_size_full = n_part_full // 64
    chunk_size_local = n_part_local // 8 if n_part_local % 8 == 0 else None

    t0 = time.time()
    print(f"=== subchunk ({ix},{iy},{iz}) [V3: N_p={N_P_V3} + apply_correction + growth_scaled "
         f"warm start]: res_local={res_local}, lo=({lo_x},{lo_y},{lo_z}) ===", flush=True)
    x_local, n_part_local_out, boxsize_local, res_local_out = \
        cmc.run_open_buffered_subbox_general_checkpointed(
            cosmo, jnp.asarray(q_grid), jnp.asarray(gp_grid), jnp.asarray(gm_grid),
            lo_x, hi_x, lo_y, hi_y, lo_z, hi_z, use_checkpoint=True,
            chunk_size_local=chunk_size_local, chunk_size_full=chunk_size_full,
            warmstart_step0=WARMSTART_STEP0, warmstart_per_step=WARMSTART_PER_STEP,
            apply_correction=True, warm_start_predictor="growth_scaled")
    x_local = onp.asarray(x_local)
    print(f"subchunk ({ix},{iy},{iz}) done, {time.time()-t0:.1f}s, pos.shape={x_local.shape}",
         flush=True)

    onp.savez(out_path, pos=x_local, boxsize_local=boxsize_local, res_local=res_local_out, lo=lo_x)
    return x_local, float(boxsize_local), int(res_local_out), lo_x


def load_owned(ix, iy, iz):
    d = onp.load(CACHE_DIR / f"subchunk_{ix}_{iy}_{iz}_buf{BUF_CELLS}_np{N_P_V3}.npz")
    pos_local = d["pos"]
    res_local = int(d["res_local"])
    lo_x = int(d["lo"])
    assert res_local == RES_SUB_LOCAL

    idx = onp.arange(res_local)
    owned_1d = (idx >= BUF_CELLS) & (idx < BUF_CELLS + RES_SUB_CORE)
    owned_3d = owned_1d[:, None, None] & owned_1d[None, :, None] & owned_1d[None, None, :]
    owned_flat = owned_3d.reshape(-1)
    assert owned_flat.sum() == RES_SUB_CORE ** 3
    pos_owned_local = pos_local[owned_flat]

    global_offset = onp.array([lo_x, iy * RES_SUB_CORE - BUF_CELLS, iz * RES_SUB_CORE - BUF_CELLS]) * DX
    return pos_owned_local + global_offset


def run_one_subchunk_cli(ix, iy, iz):
    q_grid, gp_grid = build_super_box_kernels()
    run_subchunk(ix, iy, iz, q_grid, gp_grid)


if __name__ == "__main__":
    import sys
    ix, iy, iz = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    run_one_subchunk_cli(ix, iy, iz)
