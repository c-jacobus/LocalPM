"""Shared super-box IC for the 5x5x1 Gpc/h lightcone build: ONE coherent periodic 2LPT
realization at BOXSIZE_SUPER=5000 Mpc/h, RES_SUPER=640 (RES_SUB_CORE=128 per unit-Gpc chunk,
matched res=res_pm per this project's own established "matched scaling beats mesh-only" finding),
sliced into 25 non-overlapping (1 Gpc/h)^3 chunks (the iz=0 layer of what would otherwise be a
5x5x5 virtual grid -- the "5x5x1" volume is literally the bottom slab of a periodic 5 Gpc/h cube;
higher iz layers are never touched).

Deliberate simplification vs this project's own established open-buffer/2LPT-ghost multi-chunk
architecture (checkpointed_multi_chunk.py etc.): each chunk here is evolved as its OWN independent
PERIODIC box via the unmodified `driver.run_no_split` (no ghost zones, no buffer). This is exactly
this project's OWN FIRST multi-chunk version, before buffer/ghost refinement was added -- already
measured (twentieth/twenty-second session) to give seam RMS ~1.6x interior RMS and k<0.1 max(1-r)
~0.001, i.e. a real but modest seam artifact, not a broken one. Sharing ONE coherent large-scale IC
field across all 25 chunks (rather than independent per-chunk seeds) is what actually matters for
a visually seamless cosmic web -- it is what suppresses gross density discontinuities at chunk
boundaries; residual small-scale seam noise at this level was already judged acceptable for
qualitative/visual purposes in this project's own history. If visible seams turn out to matter for
the final figure, the next lever is swapping in the validated open-buffer-ghost machinery per
chunk, not abandoning the shared-super-box premise.

DISCO-DJ's own with_lpt (2nd-order LPT kernel generation) needs a large contiguous allocation --
routed through the CPU (host RAM) rather than GPU for this one-time, non-iterative setup step,
following multi_chunk_resolution_scan.py's own already-validated build_super_box_cached technique.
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

RES_SUB_CORE = 128         # matched res=res_pm per chunk (1 Gpc/h each). A higher-resolution
                           # (176) attempt was tried and abandoned per explicit user redirect --
                           # the visible "wrinkled Lagrangian grid" at high-z/far chunks is real
                           # physics (distant material genuinely less collapsed) and is better
                           # addressed by rendering a phase-sheet density FIELD instead of raw
                           # particle scatter (see lightcone_density_slice.py), not by brute-force
                           # finer particle sampling.
N_CHUNKS_PER_AXIS = 5
DX = 5000.0 / (N_CHUNKS_PER_AXIS * RES_SUB_CORE)   # = 7.8125, held fixed at the original resolution
BOXSIZE_SUPER_PHYSICAL = N_CHUNKS_PER_AXIS * RES_SUB_CORE * DX   # 5000 -- the LOGICAL tiling extent
                                                                 # (unpadded); use this, not the
                                                                 # padded BOXSIZE_SUPER below, for
                                                                 # any physical/damping reference
                                                                 # scale (e.g. TAU's own k_F).

# Padding margin (root-cause fix for the grid-aligned ringing artifact -- see RESULTS.md's newest
# session, diagnose_wraparound_fix_nowrap.py, and lightcone4_extract.py's own analogous fix): every
# chunk's buffer extraction AND ghost-face lookup ((lo-1)%RES_SUPER, hi%RES_SUPER) must land
# strictly inside [0,RES_SUPER) on every axis -- a chunk whose buffer wraps around the periodic
# super-box samples the ghost potential from the OPPOSITE side of the box (physically unrelated for
# a lightcone) and excites a spurious standing-wave/resonance artifact in the open-boundary field
# solver. Every one of the 25 chunks here has iz=0 (only the bottom layer of the virtual 5x5x5 grid
# is ever used), so EVERY chunk wraps in z at minimum; edge chunks (ix/iy in {0,4}) also wrap x/y.
# OFFSET must exceed buf_cells (=round(150/DX)=19) strictly; 26 gives a healthy safety margin AND
# (since N_CHUNKS_PER_AXIS*RES_SUB_CORE=640 is already a multiple of 4) keeps RES_SUPER=640+2*26=692
# a multiple of 4 -- DiscoDJ's own hard requirement ("Resolution must be a multiple of 4 for now").
OFFSET = 26
BUF_CELLS_REF = 19        # = round(150.0/DX) -- documents the OFFSET>buf_cells margin above; the
                          # actual buf_cells used per-run is computed from whatever buffer_mpc is
                          # passed to run_chunk_buffered.
assert OFFSET > BUF_CELLS_REF, "OFFSET must exceed buf_cells so ghost-face lookups never wrap"

RES_SUPER = N_CHUNKS_PER_AXIS * RES_SUB_CORE + 2 * OFFSET   # 692 -- padded so NO chunk in the
                                                            # 5x5 grid (including edge/corner
                                                            # chunks and the universal z=0 wrap)
                                                            # ever needs modular wraparound.
assert RES_SUPER % 4 == 0, "DiscoDJ requires resolution to be a multiple of 4"
BOXSIZE_SUPER = RES_SUPER * DX   # 5390.625 -- grows with the padding; DX (the physically
                                 # meaningful resolution) stays fixed at the original value.
SEED = 0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)

CACHE_DIR = Path(os.environ.get("SCRATCH", "/tmp")) / "hyppm_runs" / "lightcone_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
IC_CACHE_PATH = CACHE_DIR / f"superbox_ic_res{RES_SUPER}_box{int(BOXSIZE_SUPER)}_seed{SEED}.npz"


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


def extract_chunk_local(q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, ix, iy, iz=0):
    """Non-overlapping, buffer-free extraction of chunk (ix,iy,iz)'s own local kernels, in LOCAL
    (chunk-relative, starting at 0) coordinates -- a simple slice (no periodic wraparound needed:
    every chunk boundary here is an EXACT multiple of RES_SUB_CORE offset from OFFSET, never
    negative/overflowing given OFFSET's own margin). Inputs may be numpy or jax arrays. OFFSET is
    applied here purely so this (superseded, buffer-free) path stays correctly located within the
    padded super-box `build_and_cache_super_box_ic` now returns (the padding itself is irrelevant
    to this buffer-free path, which never needed wraparound avoidance -- but the grid it reads FROM
    grew/shifted, so the indexing must follow).

    :return: (q_local, grad_phi_ini_local, grad_inv_mu2_local), each flat (RES_SUB_CORE^3, 3)
    """
    lo_x, hi_x = OFFSET + ix * RES_SUB_CORE, OFFSET + (ix + 1) * RES_SUB_CORE
    lo_y, hi_y = OFFSET + iy * RES_SUB_CORE, OFFSET + (iy + 1) * RES_SUB_CORE
    lo_z, hi_z = OFFSET + iz * RES_SUB_CORE, OFFSET + (iz + 1) * RES_SUB_CORE

    q_sub = onp.asarray(q_grid[lo_x:hi_x, lo_y:hi_y, lo_z:hi_z])
    gp_sub = onp.asarray(grad_phi_ini_grid[lo_x:hi_x, lo_y:hi_y, lo_z:hi_z])
    gm_sub = onp.asarray(grad_inv_mu2_grid[lo_x:hi_x, lo_y:hi_y, lo_z:hi_z])

    # q_grid stores RAW (unwrapped) global positions idx*DX at each cell -- subtract the chunk's
    # own global origin (lo*DX per axis) to get local coordinates starting at 0, matching
    # multi_chunk_tiling.extract_cube_general's convention (verified there against a roll-based
    # equivalence check) but simplified here since there is no wraparound to account for.
    shift = onp.array([lo_x * DX, lo_y * DX, lo_z * DX])
    q_local = (q_sub - shift).reshape(-1, 3)
    gp_local = gp_sub.reshape(-1, 3)
    gm_local = gm_sub.reshape(-1, 3)
    return q_local, gp_local, gm_local


def preextract_all_chunks(iz=0):
    """Load the (large, ~19GB) super-box IC ONCE and write each of the 25 chunks' own SMALL
    (~38MB) local-kernel cache file -- avoids every one of the 25 per-chunk dynamics processes
    (lightcone_run_chunk.py, run as SEPARATE OS processes for GPU parallelism, so they cannot
    share an in-memory cache) each re-reading the full super-box from disk (~590GB of redundant
    I/O across a naive 25x repeat, vs one ~19GB read here)."""
    q_grid, gp_grid, gm_grid = build_and_cache_super_box_ic()
    for ix in range(N_CHUNKS_PER_AXIS):
        for iy in range(N_CHUNKS_PER_AXIS):
            out_path = CACHE_DIR / f"chunk_local_kernels_{ix}_{iy}_{iz}.npz"
            if out_path.exists():
                continue
            q_l, gp_l, gm_l = extract_chunk_local(q_grid, gp_grid, gm_grid, ix, iy, iz)
            onp.savez(out_path, q_local=q_l, grad_phi_ini_local=gp_l, grad_inv_mu2_local=gm_l)
            print(f"    ... cached local kernels for chunk ({ix},{iy},{iz}) -> {out_path}")


def load_chunk_local_kernels(ix, iy, iz=0):
    """Load a single chunk's own pre-extracted local kernels (see preextract_all_chunks) -- the
    per-process entry point lightcone_run_chunk.py actually uses, so each of the 25 parallel
    single-GPU processes reads only its own ~38MB file, never the full super-box."""
    p = CACHE_DIR / f"chunk_local_kernels_{ix}_{iy}_{iz}.npz"
    if not p.exists():
        preextract_all_chunks(iz=iz)
    with onp.load(p) as d:
        return d["q_local"], d["grad_phi_ini_local"], d["grad_inv_mu2_local"]


if __name__ == "__main__":
    print(f"RES_SUPER={RES_SUPER}, DX={DX:.4f} Mpc/h, N_CHUNKS_PER_AXIS={N_CHUNKS_PER_AXIS}")
    q_grid, gp_grid, gm_grid = build_and_cache_super_box_ic()
    print(f"q_grid stats: shape={q_grid.shape}, min={q_grid.min():.2f}, max={q_grid.max():.2f}")

    q_l, gp_l, gm_l = extract_chunk_local(q_grid, gp_grid, gm_grid, 0, 0, 0)
    print(f"chunk (0,0,0) local q range: [{q_l.min():.3f}, {q_l.max():.3f}] "
         f"(expect within [0, {RES_SUB_CORE*DX:.3f}])")
    assert q_l.min() >= -1e-6 and q_l.max() <= RES_SUB_CORE * DX + 1.0

    q_l44, _, _ = extract_chunk_local(q_grid, gp_grid, gm_grid, 4, 4, 0)
    expected_lo = 4 * RES_SUB_CORE * DX
    print(f"chunk (4,4,0) local q range: [{q_l44.min():.3f}, {q_l44.max():.3f}] "
         f"(expect within [0, {RES_SUB_CORE*DX:.3f}] after LOCAL shift; global lo={expected_lo:.3f})")
    assert q_l44.min() >= -1e-6 and q_l44.max() <= RES_SUB_CORE * DX + 1.0
    print("DONE")
