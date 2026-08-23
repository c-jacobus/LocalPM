"""Shared super-box IC for the 4x1x1 Gpc/h lightcone DIAGNOSTIC (faster-turnaround test harness,
per direct user request after the 5x5x1 figure was found "riddled with artifacts"): ONE coherent
periodic 2LPT realization at BOXSIZE_SUPER=4000 Mpc/h, RES_SUPER=1024 (RES_SUB_CORE=256 per
unit-Gpc chunk, same matched-scaling convention as lightcone_extract.py), from which only the row
of 4 chunks (0,0,0)..(3,0,0) is ever extracted/run -- a cubic super-box is still required (DiscoDJ's
own `boxsize` parameter is a scalar, no per-axis rectangular support), even though only one row of
chunks is actually used.

**Ghost resolution is DECOUPLED from local resolution, per direct user instruction (this session,
after a higher-resolution request made the previous single-shared-resolution design hit a real GPU
memory wall).** `lightcone4_run_chunk.py`'s per-step ghost potential needs the FULL super-box's
flattened 2LPT kernel arrays resident on GPU (`_compute_ghost_phi`) -- at RES_SUPER=1024 that's
~72GB for the three (q, grad_phi_ini, grad_inv_mu2) arrays alone, far past a 40GB GPU. Since the
ghost source is a genuinely SMOOTH, perturbative (2LPT-order) long-range background field, it does
not need fine resolution -- `build_and_cache_ghost_super_box_ic` derives a coarser RES_SUPER_GHOST
version by BLOCK-AVERAGING (box-filter decimation) the SAME fine realization's own kernels, not an
independent lower-resolution DiscoDJ build. This is deliberate: DiscoDJ's `with_ics(white_noise_
space="real")` does NOT give a shared/consistent large-scale field across different resolutions
(unlike the "fourier"+stable-mode-ordering convention this project uses elsewhere for genuine
cross-resolution comparisons) -- an independently-built coarse IC at the same seed would be an
UNCORRELATED realization, silently breaking the whole point of ghost-based boundary matching.
Block-averaging the fine grid instead guarantees the coarse ghost field is an exact coarse-graining
of the SAME density field the local dynamics actually sees.

Entirely parallel to (does not import from or modify) lightcone_extract.py -- kept fully separate,
including its own CACHE_DIR, so this diagnostic can never collide with or invalidate the existing
5x5x1 pipeline's cached IC/chunks. CACHE_DIR is resolution-specific (includes RES_SUB_CORE) so this
higher-resolution run also never collides with or overwrites the previous RES_SUB_CORE=128 4x1x1
diagnostic's own cached chunks/results.
"""
import gc
import os
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm import forcesplit

from lightcone_geometry import COSMO_KWARGS

RES_SUB_CORE = 256         # matched res=res_pm per chunk (1 Gpc/h each) -- same convention as
                           # lightcone_extract.py.
N_CHUNKS_PER_AXIS = 4
DX = 3.90625               # = 4000/1024, held fixed at production's own local resolution
BOXSIZE_SUPER_PHYSICAL = N_CHUNKS_PER_AXIS * RES_SUB_CORE * DX   # 4000 -- the LOGICAL tiling extent
                                                                 # (unpadded); use this, not the
                                                                 # padded BOXSIZE_SUPER below, for
                                                                 # any physical/damping reference
                                                                 # scale (e.g. TAU's own k_F).

# Padding margin (root-cause fix, see RESULTS.md / diagnose_wraparound_*.py): every chunk's buffer
# extraction AND ghost-face lookup ((lo-1)%RES_SUPER, hi%RES_SUPER) must land strictly inside
# [0,RES_SUPER) -- a chunk whose buffer wraps around the periodic super-box samples the ghost
# potential from the OPPOSITE side of the box (physically unrelated for a lightcone) and excites a
# spurious standing-wave/resonance artifact in the open-boundary field solver. OFFSET must exceed
# buf_cells (=round(150/DX)=38) strictly; 40 gives a 2-cell safety margin.
OFFSET = 40
BUF_CELLS_REF = 38         # = round(150.0/DX) -- kept here only to document/verify the OFFSET>buf_cells
                           # margin below; the actual buf_cells used per-run is computed from
                           # whatever buffer_mpc is passed to run_chunk4.
assert OFFSET > BUF_CELLS_REF, "OFFSET must exceed buf_cells so ghost-face lookups never wrap"

RES_SUPER = N_CHUNKS_PER_AXIS * RES_SUB_CORE + 2 * OFFSET   # 1104 -- padded so NO chunk in the row
                                                            # (including the two end chunks) ever
                                                            # needs modular wraparound.
BOXSIZE_SUPER = RES_SUPER * DX   # 4312.5 -- grows with the padding; DX (the physically-meaningful
                                 # resolution) stays fixed at production's own value.
RES_SUPER_GHOST = RES_SUPER // 2   # 552 -- coarser mesh for the smooth 2LPT ghost/boundary
                                   # potential only (see module docstring); must evenly divide
                                   # RES_SUPER (was hardcoded 512, which no longer divides the new
                                   # padded RES_SUPER=1104 evenly).
assert RES_SUPER % RES_SUPER_GHOST == 0
DX_GHOST = BOXSIZE_SUPER / RES_SUPER_GHOST
SEED = 0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)

CACHE_DIR = Path(os.environ.get("SCRATCH", "/tmp")) / "hyppm_runs" / f"lightcone4_cache_res{RES_SUB_CORE}"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
IC_CACHE_PATH = CACHE_DIR / f"superbox_ic_res{RES_SUPER}_box{int(BOXSIZE_SUPER)}_seed{SEED}.npz"
GHOST_IC_CACHE_PATH = (CACHE_DIR
    / f"superbox_ghost_ic_res{RES_SUPER_GHOST}_from{RES_SUPER}_box{int(BOXSIZE_SUPER)}_seed{SEED}.npz")


def build_and_cache_super_box_ic():
    """Build (or load, if cached) the RES_SUPER^3 2LPT kernels on CPU. Returns numpy arrays
    (q_grid, grad_phi_ini_grid, grad_inv_mu2_grid), each shape (RES_SUPER, RES_SUPER, RES_SUPER, 3).
    """
    if IC_CACHE_PATH.exists():
        print(f"    ... loading cached super-box IC from {IC_CACHE_PATH}")
        with onp.load(IC_CACHE_PATH) as d:
            return d["q_grid"], d["grad_phi_ini_grid"], d["grad_inv_mu2_grid"]

    print(f"    ... building super-box IC on CPU: RES_SUPER={RES_SUPER}, BOXSIZE_SUPER={BOXSIZE_SUPER}")
    t0 = time.time()
    with jax.default_device(jax.devices("cpu")[0]):
        dj = DiscoDJ(dim=3, res=RES_SUPER, boxsize=BOXSIZE_SUPER, cosmo=COSMO_KWARGS, precision="double")
        dj = (dj.with_timetables()
                .with_linear_ps(transfer_function="Eisenstein-Hu")
                .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=True)
                .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=True))
        q_grid = onp.asarray(dj.q)
        grad_phi_ini_grid, grad_inv_mu2_grid = forcesplit.extract_kernels(dj._lpt.psi)
        grad_phi_ini_grid = onp.asarray(grad_phi_ini_grid)
        grad_inv_mu2_grid = onp.asarray(grad_inv_mu2_grid)
    print(f"    ... built in {time.time()-t0:.1f}s, q_grid.shape={q_grid.shape}")

    onp.savez(IC_CACHE_PATH, q_grid=q_grid, grad_phi_ini_grid=grad_phi_ini_grid,
             grad_inv_mu2_grid=grad_inv_mu2_grid)
    print(f"    ... cached to {IC_CACHE_PATH}")
    del dj
    gc.collect()
    return q_grid, grad_phi_ini_grid, grad_inv_mu2_grid


def _block_average(grid, factor):
    """Simple box-filter decimation: average each `factor`^3 block of cells into one coarse cell.
    Exact coarse-graining of the SAME realization (not an independent lower-res draw) -- see module
    docstring for why this matters for ghost-field consistency. `grid` shape (N,N,N,3) -> (N//factor,)*3+(3,)."""
    n = grid.shape[0]
    assert n % factor == 0, f"{n} not divisible by factor={factor}"
    nc = n // factor
    g = grid.reshape(nc, factor, nc, factor, nc, factor, grid.shape[-1])
    return g.mean(axis=(1, 3, 5))


def build_and_cache_ghost_super_box_ic():
    """Build (or load, if cached) the coarser RES_SUPER_GHOST^3 2LPT kernels for the ghost/boundary
    potential channel, by block-averaging the fine RES_SUPER^3 kernels (see module docstring)."""
    if GHOST_IC_CACHE_PATH.exists():
        print(f"    ... loading cached ghost super-box IC from {GHOST_IC_CACHE_PATH}")
        with onp.load(GHOST_IC_CACHE_PATH) as d:
            return d["q_grid_ghost"], d["grad_phi_ini_grid_ghost"], d["grad_inv_mu2_grid_ghost"]

    q_grid, gp_grid, gm_grid = build_and_cache_super_box_ic()
    factor = RES_SUPER // RES_SUPER_GHOST
    print(f"    ... block-averaging fine kernels {RES_SUPER}->{RES_SUPER_GHOST} (factor={factor}) "
         f"for the ghost channel")
    t0 = time.time()
    q_grid_ghost = _block_average(q_grid, factor)
    gp_grid_ghost = _block_average(gp_grid, factor)
    gm_grid_ghost = _block_average(gm_grid, factor)
    print(f"    ... block-averaged in {time.time()-t0:.1f}s, q_grid_ghost.shape={q_grid_ghost.shape}")

    onp.savez(GHOST_IC_CACHE_PATH, q_grid_ghost=q_grid_ghost, grad_phi_ini_grid_ghost=gp_grid_ghost,
             grad_inv_mu2_grid_ghost=gm_grid_ghost)
    print(f"    ... cached to {GHOST_IC_CACHE_PATH}")
    return q_grid_ghost, gp_grid_ghost, gm_grid_ghost


if __name__ == "__main__":
    print(f"RES_SUPER={RES_SUPER} (local), RES_SUPER_GHOST={RES_SUPER_GHOST}, DX={DX:.4f} Mpc/h, "
         f"DX_GHOST={DX_GHOST:.4f} Mpc/h, N_CHUNKS_PER_AXIS={N_CHUNKS_PER_AXIS} (row only)")
    q_grid, gp_grid, gm_grid = build_and_cache_super_box_ic()
    print(f"q_grid stats: shape={q_grid.shape}, min={q_grid.min():.2f}, max={q_grid.max():.2f}")
    q_grid_ghost, gp_grid_ghost, gm_grid_ghost = build_and_cache_ghost_super_box_ic()
    print(f"q_grid_ghost stats: shape={q_grid_ghost.shape}, min={q_grid_ghost.min():.2f}, "
         f"max={q_grid_ghost.max():.2f}")
    print("DONE")
