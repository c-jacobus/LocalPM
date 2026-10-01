"""Shared super-box IC for a CENTER-OBSERVER 4x4x1 Gpc/h lightcone build (4 Gpc/h x 4 Gpc/h square,
later clipped to its own inscribed circle -> a genuine 4 Gpc DIAMETER field of view), per explicit
user request for a new production-quality lightcone with the observer placed at the volume's own
center rather than at a corner (every prior lightcone build in this project, `lightcone_extract.py`
et al., placed the observer at global logical (0,0,0), the corner of chunk (0,0,0)).

Mechanism: the underlying super-box IC is a PERIODIC realization, so "observer at a corner" vs
"observer at the center of an NxN grid of chunks" is just a different, equally valid choice of
where to put the coordinate origin within the same periodic universe -- there is nothing
structurally special about the corner placement used before. Concretely: chunks are indexed
ix,iy in {0,1,2,3} (iz=0 only, a single z-layer, exactly as in the 5x5x1/25-chunk build), each
spanning [ix*1000,(ix+1)*1000] Mpc/h in the LOGICAL (unpadded) coordinate frame -- identical
indexing convention to `lightcone_extract.py`. The observer sits at logical (2000,2000,500): the
exact geometric center of the whole 4x4x1 volume (the shared corner of chunks (1,1),(1,2),(2,1),
(2,2) in x,y; the z-midpoint of the single iz=0 layer in z) -- giving full 360-degree coverage in
x,y around the observer (unlike the corner layout's own quarter-disk field of view), and a THIN
z-slice through z=500 needs NO isochrone z-projection correction (Z_MID_rel=0 by construction,
since the slice is centered exactly on the observer's own z-height).

Reuses `lightcone_center_run_chunk.py`'s generalized near/far-corner distance function (a chunk's
own core-box nearest/farthest point from an ARBITRARY observer position, not assuming the observer
sits at the chunk grid's own corner) -- this module only builds/caches the shared IC and defines
the grid geometry constants; see that module for the per-chunk dynamics.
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

RES_SUB_CORE = 128          # matched res=res_pm per (1 Gpc/h)^3 chunk -- same established choice
                            # as every other lightcone build in this project.
N_CHUNKS_PER_AXIS = 4       # 4x4 grid -> exactly 4 Gpc/h x 4 Gpc/h, clipped later to its own
                            # inscribed circle (radius 2000 Mpc/h) for a genuine 4 Gpc DIAMETER FOV.
DX = 1000.0 / RES_SUB_CORE  # = 7.8125 Mpc/h -- identical dx to every other lightcone build (dx
                            # depends only on BOXSIZE_CHUNK/RES_SUB_CORE, not on the grid size).
BOXSIZE_SUPER_PHYSICAL = N_CHUNKS_PER_AXIS * RES_SUB_CORE * DX   # 4000 -- the LOGICAL tiling
                                                                 # extent (unpadded); use this, not
                                                                 # the padded BOXSIZE_SUPER below,
                                                                 # for any physical/damping
                                                                 # reference scale (e.g. TAU's own
                                                                 # k_F).

OBSERVER_POS = onp.array([2000.0, 2000.0, 500.0])  # exact center of the 4x4x1 volume, in the
                                                    # LOGICAL (unpadded) coordinate frame.

# Padding margin, same rationale/derivation as `lightcone_extract.py`'s own OFFSET (root-cause fix
# for the grid-aligned-ringing wraparound artifact): every chunk's buffer extraction AND ghost-face
# lookup must land strictly inside [0,RES_SUPER) on every axis. Every chunk here has iz=0 (only the
# bottom layer of a virtual 4x4x4 grid is ever used), so every chunk wraps in z at minimum; edge
# chunks (ix/iy in {0,3}) also wrap x/y. OFFSET must exceed buf_cells (=round(150/DX)=19) strictly.
OFFSET = 26
BUF_CELLS_REF = 19
assert OFFSET > BUF_CELLS_REF, "OFFSET must exceed buf_cells so ghost-face lookups never wrap"

RES_SUPER = N_CHUNKS_PER_AXIS * RES_SUB_CORE + 2 * OFFSET   # 512+52=564
assert RES_SUPER % 4 == 0, "DiscoDJ requires resolution to be a multiple of 4"
BOXSIZE_SUPER = RES_SUPER * DX   # 4406.25 -- grows with padding; DX stays fixed.
SEED = 0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)

CACHE_DIR = Path(os.environ.get("SCRATCH", "/tmp")) / "hyppm_runs" / "lightcone_center_cache"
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


def chunk_near_far_dist(ix, iy, iz, observer_pos=OBSERVER_POS):
    """General near/far-corner distance from an ARBITRARY observer position to chunk (ix,iy,iz)'s
    own core box [ix,ix+1)x[iy,iy+1)x[iz,iz+1) * BOXSIZE_CHUNK -- generalizes the corner-observer
    layout's own `core_offset`/`core_offset+BOXSIZE_CHUNK` shortcut (which assumed the observer
    sits at the grid's own (0,0,0) corner, so the near/far corners are always the chunk's own
    lower/upper corner) to a center-observer layout, where the nearest/farthest corner depends on
    which SIDE of the observer the chunk sits on, per axis independently."""
    core_lo = onp.array([ix, iy, iz]) * 1000.0
    core_hi = core_lo + 1000.0
    nearest = onp.clip(observer_pos, core_lo, core_hi)
    far_per_axis = onp.where(onp.abs(core_lo - observer_pos) > onp.abs(core_hi - observer_pos),
                             core_lo, core_hi)
    r_min = float(onp.linalg.norm(nearest - observer_pos))
    r_max = float(onp.linalg.norm(far_per_axis - observer_pos))
    return r_min, r_max


if __name__ == "__main__":
    print(f"RES_SUPER={RES_SUPER}, DX={DX:.4f} Mpc/h, N_CHUNKS_PER_AXIS={N_CHUNKS_PER_AXIS}, "
         f"OBSERVER_POS={OBSERVER_POS}")
    for ix in range(N_CHUNKS_PER_AXIS):
        for iy in range(N_CHUNKS_PER_AXIS):
            r_min, r_max = chunk_near_far_dist(ix, iy, 0)
            print(f"  chunk ({ix},{iy}): r_min={r_min:8.2f}  r_max={r_max:8.2f} Mpc/h")
    # the 4 central chunks must touch the observer exactly (r_min=0)
    for ix, iy in [(1, 1), (1, 2), (2, 1), (2, 2)]:
        r_min, _ = chunk_near_far_dist(ix, iy, 0)
        assert r_min < 1e-6, f"chunk ({ix},{iy}) should touch the observer, got r_min={r_min}"
    print("DONE")
