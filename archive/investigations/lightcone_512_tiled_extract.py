"""IC-build module for the "tile into smaller chunks inside a bigger super-box" test -- per
explicit user request, following up on the single-whole-box-chunk investigation
(lightcone_512_chunk_ablation.py) which found a genuine ~11-19% P(k)/r(k) architecture error in the
science band, traced to the super-box being only marginally bigger than the core+buffer (no real
extra long-wavelength content for the buffer to draw on: BOXSIZE_SUPER_PHYSICAL=1351.5625 vs a 1000
Mpc/h core+100 Mpc/h buffer -- only ~76 Mpc/h of pure wraparound-avoidance padding beyond the
buffer, not real additional volume).

This module builds a GENUINELY bigger super-box (BOXSIZE_SUPER=2000 Mpc/h, i.e. 500 Mpc/h of real
padding beyond the assembled 1000 Mpc/h core on each side) at the SAME fixed dx=1.953125 Mpc/h used
throughout this investigation (so the existing periodic-ablation/spectral-reference P(k)/r(k)
machinery -- diagnostics, mesh resolution -- all still applies unchanged), and tiles the assembled
1000 Mpc/h core into a 2x2x2 grid of 500 Mpc/h sub-chunks (RES_SUB_CHUNK=256).

The ghost/boundary channel is sourced from a COARSE (factor=2) block-averaged decimation of this
bigger box -- this project's own already-validated ghost-mesh-decoupling mechanism, reused here to
directly answer the user's own question ("can we use coarse BCs to get the long-wavelength info?"):
yes -- the LOCAL per-chunk dynamics stay at the fine dx=1.953125 Mpc/h, but the boundary VALUES
feeding each chunk's open BC come from a coarse mesh, so the extra long-wavelength reach of a
bigger box is affordable without paying fine-resolution cost for the whole thing.

NOTE: this is an INDEPENDENT realization from lightcone_extract_512.py's own super-box (different
resolution/boxsize -> different Fourier k-grid -> DiscoDJ's white_noise_space="real" convention
does NOT give a phase-consistent sub-realization across different box sizes, even at the same
seed -- already established elsewhere in this project). The periodic-ablation/spectral-reference
baselines built from THIS box's own core (see lightcone_512_tiled_periodic_ablation.py /
lightcone_512_tiled_spectral_reference.py) must be used for the tiled-assembly comparison, not the
original single-chunk-test baselines.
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

DX = 1.953125                              # FIXED -- matches the whole investigation exactly
RES_CORE_TOTAL = 512                       # assembled core -- SAME footprint as the single-chunk test
BOXSIZE_CORE_TOTAL = RES_CORE_TOTAL * DX   # 1000.0
N_CHUNKS_PER_AXIS = 2
RES_SUB_CHUNK = RES_CORE_TOTAL // N_CHUNKS_PER_AXIS   # 256 (500 Mpc/h per sub-chunk)

PAD_MPC = 500.0                            # REAL extra volume beyond the assembled core, EACH side
OFFSET = int(round(PAD_MPC / DX))          # 256
BUFFER_MPC = 150.0                         # per-sub-chunk buffer, this project's own production default
BUF_CELLS = int(round(BUFFER_MPC / DX))    # 77
assert OFFSET > BUF_CELLS, "OFFSET must exceed buf_cells so ghost-face lookups never wrap"

RES_SUPER = RES_CORE_TOTAL + 2 * OFFSET    # 1024
assert RES_SUPER % 4 == 0, "DiscoDJ requires resolution to be a multiple of 4"
BOXSIZE_SUPER = RES_SUPER * DX             # 2000.0
SEED = 0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)

_GHOST_DECIMATION_FACTOR = 2
RES_SUPER_GHOST = RES_SUPER // _GHOST_DECIMATION_FACTOR   # 512
assert RES_SUPER % RES_SUPER_GHOST == 0
DX_GHOST = BOXSIZE_SUPER / RES_SUPER_GHOST

CACHE_DIR = Path(os.environ.get("SCRATCH", "/tmp")) / "hyppm_runs" / "lightcone_cache_res512_tiled"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
# Raw, uncompressed .npy files (one per array), NOT .npz -- verified directly
# (investigations/lightcone_512_tiled_extract.py history, this session) that `onp.load(npz_path,
# mmap_mode='r')` does NOT give a true lazy view for this project's npz caches on this node
# (indexing a "mmap'd" .npz member still fully materialized the array: 35.7s / 24GB RSS to read a
# 10x10x10 slice out of a 1024^3x3 float64 array). A bare `.npy` file DOES mmap correctly (verified
# `type()==numpy.memmap`, ~2ms open, ~24MB RSS to slice the same-shaped array) -- the fix is the
# container format, not a numpy version issue. Old .npz caches are migrated in place the first time
# `_ic_dir`/`_ghost_ic_dir` is asked for a load and finds no .npy files yet, so the ~24-minute
# with_lpt build is never re-paid.
_IC_DIR = CACHE_DIR / f"superbox_ic_res{RES_SUPER}_box{int(round(BOXSIZE_SUPER*1000))}_seed{SEED}"
_GHOST_IC_DIR = (CACHE_DIR
    / f"superbox_ghost_ic_res{RES_SUPER_GHOST}_from{RES_SUPER}_box{int(round(BOXSIZE_SUPER*1000))}_seed{SEED}")
_OLD_IC_CACHE_PATH = CACHE_DIR / f"superbox_ic_res{RES_SUPER}_box{int(round(BOXSIZE_SUPER*1000))}_seed{SEED}.npz"
_OLD_GHOST_IC_CACHE_PATH = (CACHE_DIR
    / f"superbox_ghost_ic_res{RES_SUPER_GHOST}_from{RES_SUPER}_box{int(round(BOXSIZE_SUPER*1000))}_seed{SEED}.npz")

_IC_KEYS = ("q_grid", "grad_phi_ini_grid", "grad_inv_mu2_grid")
_GHOST_KEYS = ("q_grid_ghost", "grad_phi_ini_grid_ghost", "grad_inv_mu2_grid_ghost")


def _load_npy_dir(npy_dir, keys):
    return tuple(onp.load(npy_dir / f"{k}.npy", mmap_mode="r") for k in keys)


def _save_npy_dir(npy_dir, keys, arrays):
    npy_dir.mkdir(parents=True, exist_ok=True)
    for k, a in zip(keys, arrays):
        onp.save(npy_dir / f"{k}.npy", a)


def _migrate_npz_to_npy(npz_path, npy_dir, keys):
    print(f"    ... migrating {npz_path} -> {npy_dir}/*.npy (one-time, avoids rebuilding)", flush=True)
    t0 = time.time()
    with onp.load(npz_path) as d:
        arrays = [onp.asarray(d[k]) for k in keys]
    _save_npy_dir(npy_dir, keys, arrays)
    print(f"    ... migrated in {time.time()-t0:.1f}s", flush=True)
    del arrays
    gc.collect()


def build_and_cache_super_box_ic():
    if not all((_IC_DIR / f"{k}.npy").exists() for k in _IC_KEYS) and _OLD_IC_CACHE_PATH.exists():
        _migrate_npz_to_npy(_OLD_IC_CACHE_PATH, _IC_DIR, _IC_KEYS)

    if all((_IC_DIR / f"{k}.npy").exists() for k in _IC_KEYS):
        print(f"    ... mmap-loading cached super-box IC from {_IC_DIR}", flush=True)
        return _load_npy_dir(_IC_DIR, _IC_KEYS)

    print(f"    ... building super-box IC on CPU: RES_SUPER={RES_SUPER}, BOXSIZE_SUPER={BOXSIZE_SUPER}",
         flush=True)
    t0 = time.time()
    with jax.default_device(jax.devices("cpu")[0]):
        dj = DiscoDJ(dim=3, res=RES_SUPER, boxsize=BOXSIZE_SUPER, cosmo=COSMO_KWARGS, precision="double")
        dj = (dj.with_timetables()
                .with_linear_ps(transfer_function="Eisenstein-Hu")
                .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=True))
        print(f"    ... with_ics done in {time.time()-t0:.1f}s", flush=True)
        dj = dj.with_lpt(n_order=2, exact_growth=True, convert_to_numpy=True)
        q_grid = onp.asarray(dj.q)
        grad_phi_ini_grid, grad_inv_mu2_grid = forcesplit.extract_kernels(dj._lpt.psi)
        grad_phi_ini_grid = onp.asarray(grad_phi_ini_grid)
        grad_inv_mu2_grid = onp.asarray(grad_inv_mu2_grid)
    print(f"    ... built in {time.time()-t0:.1f}s, q_grid.shape={q_grid.shape}", flush=True)

    _save_npy_dir(_IC_DIR, _IC_KEYS, (q_grid, grad_phi_ini_grid, grad_inv_mu2_grid))
    print(f"    ... cached to {_IC_DIR}", flush=True)
    del dj
    gc.collect()
    return q_grid, grad_phi_ini_grid, grad_inv_mu2_grid


def _block_average(grid, factor):
    n = grid.shape[0]
    assert n % factor == 0, f"{n} not divisible by factor={factor}"
    nc = n // factor
    g = grid.reshape(nc, factor, nc, factor, nc, factor, grid.shape[-1])
    return g.mean(axis=(1, 3, 5))


def build_and_cache_ghost_super_box_ic():
    if (not all((_GHOST_IC_DIR / f"{k}.npy").exists() for k in _GHOST_KEYS)
            and _OLD_GHOST_IC_CACHE_PATH.exists()):
        _migrate_npz_to_npy(_OLD_GHOST_IC_CACHE_PATH, _GHOST_IC_DIR, _GHOST_KEYS)

    if all((_GHOST_IC_DIR / f"{k}.npy").exists() for k in _GHOST_KEYS):
        print(f"    ... mmap-loading cached ghost super-box IC from {_GHOST_IC_DIR}", flush=True)
        return _load_npy_dir(_GHOST_IC_DIR, _GHOST_KEYS)

    q_grid, gp_grid, gm_grid = build_and_cache_super_box_ic()
    factor = _GHOST_DECIMATION_FACTOR
    print(f"    ... block-averaging fine kernels {RES_SUPER}->{RES_SUPER_GHOST} (factor={factor})",
         flush=True)
    t0 = time.time()
    q_grid_ghost = _block_average(onp.asarray(q_grid), factor)
    gp_grid_ghost = _block_average(onp.asarray(gp_grid), factor)
    gm_grid_ghost = _block_average(onp.asarray(gm_grid), factor)
    print(f"    ... block-averaged in {time.time()-t0:.1f}s, shape={q_grid_ghost.shape}", flush=True)

    _save_npy_dir(_GHOST_IC_DIR, _GHOST_KEYS, (q_grid_ghost, gp_grid_ghost, gm_grid_ghost))
    print(f"    ... cached to {_GHOST_IC_DIR}", flush=True)
    return q_grid_ghost, gp_grid_ghost, gm_grid_ghost


if __name__ == "__main__":
    print(f"RES_SUPER={RES_SUPER}, BOXSIZE_SUPER={BOXSIZE_SUPER}, OFFSET={OFFSET}, "
         f"BUF_CELLS={BUF_CELLS}, RES_SUB_CHUNK={RES_SUB_CHUNK}, RES_SUPER_GHOST={RES_SUPER_GHOST}, "
         f"DX_GHOST={DX_GHOST:.6f}", flush=True)
    t0 = time.time()
    q_grid, gp_grid, gm_grid = build_and_cache_super_box_ic()
    print(f"q_grid stats: shape={q_grid.shape}, min={q_grid.min():.2f}, max={q_grid.max():.2f}, "
         f"total {time.time()-t0:.1f}s", flush=True)
    build_and_cache_ghost_super_box_ic()
    print(f"total {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)
