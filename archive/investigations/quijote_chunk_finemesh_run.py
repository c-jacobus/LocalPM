"""Per direct user follow-up to the whole-box Quijote baseline: does chunking the box into
smaller, open-boundary/buffered pieces (this project's own already-validated `hyppm.chunked.
run_chunk` architecture) let us afford a FORCE MESH finer than the particle grid, and does that
finer mesh improve P(k)/r(k) toward the ~1% target (out to k~0.5) that KALEIDO's ML surrogate
already demonstrated is achievable on this same data?

Design: ONE FIXED chunk (native grid range [0,128) per axis -- a 250 Mpc/h core -- with a
100 Mpc/h buffer, `BUF_CELLS_NATIVE=51`), held IDENTICAL across every level of the sweep --
same particles, same buffer, same everything except the LOCAL MESH's own oversample factor `F`
relative to the native particle grid (`res_local_MESH = res_local_particle * F`,
`dx_local_mesh = dx_native / F`). This isolates force-mesh fineness as the ONLY variable, per the
user's own explicit ask to test whether improvement is monotonic with resolution. `run_chunk`'s
own API already supports this directly -- `res_local`/`boxsize_local`/`dx_local` (the LOCAL MESH)
and `n_part_local` (from `q_local.shape[0]`, the actual extracted PARTICLE count) are independent
parameters; nothing in `hyppm/chunked.py` needs to change.

The GHOST source is the FULL native (RES=512) periodic Quijote box's own real-phase Lagrangian
grid (exactly what `quijote_realphase_wholebox_compare.py` already built and cached) -- for a
genuinely periodic box, wraparound gives the EXACT surrounding tidal field, no padding needed;
`ghost_factor = round(dx_ghost/dx_local)` is exact by construction (dx_local is always an exact
integer fraction of the native dx_ghost).

Usage: `python3 quijote_chunk_finemesh_run.py <F>`
"""
import sys
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm.chunked import run_chunk

from lightcone_run_chunk_buffered import extract_cube_general_numpy
from quijote_realphase_wholebox_compare import (
    QUIJOTE_COSMO_KWARGS, BOXSIZE_SUPER, RES_PM as RES_NATIVE, DX as DX_NATIVE, A_INI, A_END, N_P,
    CS, CACHE_DIR as WHOLEBOX_CACHE_DIR,
)

CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_chunk_finemesh")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Fixed chunk geometry -- IDENTICAL for every F in the sweep.
RES_CORE_NATIVE = 128                                    # 250 Mpc/h core
BUF_CELLS_NATIVE = 51                                     # ~99.6 Mpc/h buffer (established default)
LO_NATIVE = -BUF_CELLS_NATIVE
HI_NATIVE = RES_CORE_NATIVE + BUF_CELLS_NATIVE
RES_LOCAL_PARTICLE = HI_NATIVE - LO_NATIVE                # 230 native cells/particles per axis
BOXSIZE_CORE = RES_CORE_NATIVE * DX_NATIVE                # 250.0 Mpc/h
BOXSIZE_LOCAL = RES_LOCAL_PARTICLE * DX_NATIVE            # 449.21875 Mpc/h (core+buffer)
GLOBAL_OFFSET = LO_NATIVE * DX_NATIVE                     # same on all 3 axes (cubic chunk)


def run_finemesh_level(F, force=False):
    tag = f"F{F}"
    out_path = CACHE_DIR / f"level_{tag}.npz"
    if out_path.exists() and not force:
        print(f"[cache hit] {out_path}", flush=True)
        return out_path

    t0 = time.time()
    q_grid = onp.load(WHOLEBOX_CACHE_DIR / "q_grid_512.npy", mmap_mode="r")
    gp_grid = onp.load(WHOLEBOX_CACHE_DIR / "gp_grid_512.npy", mmap_mode="r")

    q_local_np, gp_local_np, _ = extract_cube_general_numpy(
        q_grid, gp_grid, gp_grid,  # gm placeholder (Zel'dovich-only; 3rd return discarded below)
        LO_NATIVE, HI_NATIVE, LO_NATIVE, HI_NATIVE, LO_NATIVE, HI_NATIVE, RES_NATIVE, DX_NATIVE)
    print(f"    ... extracted local chunk, n_part_local={q_local_np.shape[0]}, "
         f"{time.time()-t0:.1f}s", flush=True)

    # Static Lagrangian-ownership mask (index-based, matches extract_cube_general_numpy's own
    # flatten ordering exactly -- particle i's LOCAL native index is i's own position in the
    # (RES_LOCAL_PARTICLE,)*3 grid before flattening).
    local_idx = onp.arange(RES_LOCAL_PARTICLE)
    in_core_1d = (local_idx >= BUF_CELLS_NATIVE) & (local_idx < BUF_CELLS_NATIVE + RES_CORE_NATIVE)
    in_core_flat = (in_core_1d[:, None, None] & in_core_1d[None, :, None]
                   & in_core_1d[None, None, :]).reshape(-1)

    q_local = jnp.asarray(q_local_np, dtype=jnp.float64)
    gp_local = jnp.asarray(gp_local_np, dtype=jnp.float32)
    gm_local = jnp.float32(0.0)
    del q_local_np, gp_local_np

    q_ghost_flat = jnp.asarray(onp.asarray(q_grid).reshape(-1, 3), dtype=jnp.float64)
    gp_ghost_flat = jnp.asarray(onp.asarray(gp_grid).reshape(-1, 3), dtype=jnp.float32)
    gm_ghost_flat = jnp.float32(0.0)
    del q_grid, gp_grid
    print(f"    ... loaded ghost source (native whole box), {time.time()-t0:.1f}s", flush=True)

    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=QUIJOTE_COSMO_KWARGS,
                     precision="double")
            .with_timetables().cosmo)

    res_local = RES_LOCAL_PARTICLE * F
    dx_local = BOXSIZE_LOCAL / res_local
    lo_fine = LO_NATIVE * F
    hi_fine = HI_NATIVE * F
    shell_width = 10 * F   # keeps the physical inflow-shell thickness fixed (~19.5 Mpc/h) across F

    print(f"=== level F={F}: res_local(mesh)={res_local}, dx_local={dx_local:.6f} Mpc/h, "
         f"boxsize_local={BOXSIZE_LOCAL:.4f}, shell_width={shell_width} ===", flush=True)

    t1 = time.time()
    pos_local, n_part_local, boxsize_local_out, res_local_out = run_chunk(
        cosmo, q_local, gp_local, gm_local,
        q_ghost_flat, gp_ghost_flat, gm_ghost_flat,
        res_local, BOXSIZE_LOCAL, dx_local,
        RES_NATIVE, BOXSIZE_SUPER, DX_NATIVE,
        lo_fine, hi_fine, lo_fine, hi_fine, lo_fine, hi_fine,
        A_INI, A_END, N_P, cs=CS,
        shell_width=shell_width, apply_correction=True,
    )
    pos_local = onp.asarray(pos_local)
    t_dyn = time.time() - t1
    print(f"    ... dynamics done in {t_dyn:.1f}s, n_part_local={n_part_local}", flush=True)

    pos_global = pos_local + GLOBAL_OFFSET
    onp.savez_compressed(
        out_path, pos_global=pos_global.astype(onp.float64), in_core=in_core_flat,
        F=F, res_local_mesh=res_local, dx_local_mesh=dx_local, boxsize_local=BOXSIZE_LOCAL,
        res_core_native=RES_CORE_NATIVE, boxsize_core=BOXSIZE_CORE, buf_cells_native=BUF_CELLS_NATIVE,
        global_offset=GLOBAL_OFFSET, n_p=N_P, wall_time_s=time.time() - t0, t_dyn=t_dyn,
    )
    print(f"    ... saved to {out_path}, wall_total={time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)
    return out_path


if __name__ == "__main__":
    F_arg = int(sys.argv[1])
    force_arg = "--force" in sys.argv[2:]
    run_finemesh_level(F_arg, force=force_arg)
