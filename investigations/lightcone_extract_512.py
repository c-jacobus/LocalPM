"""Parametrized IC-build module for the RES_SUB_CORE=512-per-Gpc-chunk volume-limit investigation
(per explicit user request: "run a similar visualization at 512^3 particles per Gpc chunk... what
maximum volume can we handle"). Parallels `lightcone_extract.py` exactly (same DiscoDJ/CPU-build
convention, same OFFSET-padding wraparound-avoidance fix), just parametrized to a much finer
per-chunk resolution and (per the memory-scaling investigation this module's own docstring in
RESULTS.md records) N_CHUNKS_PER_AXIS=1 -- the largest volume this specific resolution supports on
ONE GPU without the ghost-mesh-decoupling technique `lightcone4_extract.py` already validates as
the next lever if a larger volume is wanted later. Kept in its own module (own CACHE_DIR, suffixed
by resolution) so it can never collide with or invalidate the existing RES_SUB_CORE=128 5x5x1
production cache.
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

RES_SUB_CORE = 512        # particles per (1 Gpc/h)^3 chunk, per explicit user request
N_CHUNKS_PER_AXIS = 1     # the max this resolution supports on one GPU w/o ghost-mesh decoupling
                          # -- see RESULTS.md's newest section for the memory-scaling investigation
                          # that determined this (GPU ghost computation OOMs already at N=2).
DX = 1000.0 / RES_SUB_CORE   # = 1.953125 Mpc/h
BOXSIZE_SUPER_PHYSICAL = N_CHUNKS_PER_AXIS * RES_SUB_CORE * DX   # 1000 (unpadded logical extent)

BUFFER_MPC_REF = 150.0
BUF_CELLS_REF = round(BUFFER_MPC_REF / DX)   # 77
OFFSET = 90                                  # > buf_cells, keeps RES_SUPER a multiple of 4
assert OFFSET > BUF_CELLS_REF, "OFFSET must exceed buf_cells so ghost-face lookups never wrap"

RES_SUPER = N_CHUNKS_PER_AXIS * RES_SUB_CORE + 2 * OFFSET   # 692
assert RES_SUPER % 4 == 0, "DiscoDJ requires resolution to be a multiple of 4"
BOXSIZE_SUPER = RES_SUPER * DX   # 1351.5625
SEED = 0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)

# Ghost-mesh DECOUPLING (per explicit user request, following lightcone4_extract.py's own already-
# validated technique/rationale): the per-step ghost/boundary potential only needs the SMOOTH,
# perturbative (2LPT-order) long-range field -- holding the FULL fine-resolution (q,gp,gm) arrays
# on GPU for this purpose alone is what forced the buffer=100/150+inflow-BC configs to fail (see
# RESULTS.md's newest section: the ghost arrays are a FIXED, buffer-independent ~11.9GB at the fine
# RES_SUPER=692 resolution). Factor=2 (RES_SUPER_GHOST=346, the SAME factor validated in
# lightcone4_extract.py) cuts this to ~1.49GB -- an exact coarse-graining of the SAME realization
# (via block-averaging, NOT an independent lower-res DiscoDJ build, which would be an uncorrelated
# field under this project's own "real"-space white-noise convention -- see lightcone4_extract.py's
# module docstring for the full argument). Local dynamics/extraction below are COMPLETELY UNCHANGED
# -- still fine RES_SUPER resolution; only the ghost SOURCE changes.
_GHOST_DECIMATION_FACTOR = 2
RES_SUPER_GHOST = RES_SUPER // _GHOST_DECIMATION_FACTOR   # 346
assert RES_SUPER % RES_SUPER_GHOST == 0
DX_GHOST = BOXSIZE_SUPER / RES_SUPER_GHOST

CACHE_DIR = Path(os.environ.get("SCRATCH", "/tmp")) / "hyppm_runs" / "lightcone_cache_res512"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
IC_CACHE_PATH = CACHE_DIR / f"superbox_ic_res{RES_SUPER}_box{int(round(BOXSIZE_SUPER*1000))}_seed{SEED}.npz"
GHOST_IC_CACHE_PATH = (CACHE_DIR
    / f"superbox_ghost_ic_res{RES_SUPER_GHOST}_from{RES_SUPER}_box{int(round(BOXSIZE_SUPER*1000))}_seed{SEED}.npz")


def build_and_cache_super_box_ic():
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
    """Box-filter decimation: average each `factor`^3 block of cells into one coarse cell. Exact
    coarse-graining of the SAME realization (not an independent lower-res draw) -- see module
    docstring. `grid` shape (N,N,N,3) -> (N//factor,)*3+(3,). Identical to
    lightcone4_extract._block_average; duplicated here (not imported) to keep this module fully
    self-contained/parallel to lightcone4_extract.py, per this project's own established convention
    for resolution-specific investigation modules."""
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
    print(f"RES_SUPER={RES_SUPER} (local), RES_SUPER_GHOST={RES_SUPER_GHOST}, DX={DX:.6f} Mpc/h, "
         f"DX_GHOST={DX_GHOST:.6f} Mpc/h, N_CHUNKS_PER_AXIS={N_CHUNKS_PER_AXIS}, "
         f"RES_SUB_CORE={RES_SUB_CORE}")
    t0 = time.time()
    q_grid, gp_grid, gm_grid = build_and_cache_super_box_ic()
    print(f"q_grid stats: shape={q_grid.shape}, min={q_grid.min():.2f}, max={q_grid.max():.2f}, "
         f"total {time.time()-t0:.1f}s")
    q_grid_ghost, gp_grid_ghost, gm_grid_ghost = build_and_cache_ghost_super_box_ic()
    print(f"q_grid_ghost stats: shape={q_grid_ghost.shape}, min={q_grid_ghost.min():.2f}, "
         f"max={q_grid_ghost.max():.2f}")
    print("DONE")
