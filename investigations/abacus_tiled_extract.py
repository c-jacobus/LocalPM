"""Abacus-cosmology adaptation of `lightcone_512_tiled_extract.py` -- per user request, extending
the decisive `abacus_res768_compare.py` single-global-mesh result with a CHUNKED/mosaic approach:
tile a 1000 Mpc/h core (assembled from a 2x2x2 grid of 500 Mpc/h sub-chunks, each at the SAME fine
dx=1.953125 Mpc/h -- 1.33x finer than the single-global res_pm=768 test's own dx=2.604) inside a
genuinely bigger super-box, using this branch's own already-validated tiling/ghost-decoupling
machinery UNCHANGED except for cosmology.

BOXSIZE_SUPER (2000 Mpc/h) happens to exactly match Abacus's own real box size -- so the super-box
built here, at Abacus's own cosmology, directly represents (statistically, not phase-matched) the
same volume Abacus's own AbacusSummit_base_c000_ph000 box occupies. Z_INIT=99 (Abacus's own real
convention, matching abacus_res768_compare.py) rather than the lightcone pipeline's own z_init=49.

Everything else (RES_SUPER=1024, RES_CORE_TOTAL=512, N_CHUNKS_PER_AXIS=2, BUF_CELLS=77 at
buffer=150 Mpc/h, ghost decimation factor=2) is IDENTICAL to the already-validated lightcone
tiling pipeline -- only cosmology and the cache directory (to avoid clobbering the existing
lightcone IC cache) differ.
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

# Abacus's own real header values (AbacusSummit_base_c000_ph000), matching abacus_res768_compare.py
# / abacus_forward_model_compare.py exactly.
COSMO_KWARGS = dict(Omega_c=0.26589017566477285, Omega_b=0.049301692328524445, h=0.6736,
                   n_s=0.9649, sigma8=0.8079)

DX = 1.953125
RES_CORE_TOTAL = 512
BOXSIZE_CORE_TOTAL = RES_CORE_TOTAL * DX   # 1000.0
N_CHUNKS_PER_AXIS = 2
RES_SUB_CHUNK = RES_CORE_TOTAL // N_CHUNKS_PER_AXIS   # 256 (500 Mpc/h per sub-chunk)

PAD_MPC = 500.0
OFFSET = int(round(PAD_MPC / DX))          # 256
BUFFER_MPC = 150.0
BUF_CELLS = int(round(BUFFER_MPC / DX))    # 77
assert OFFSET > BUF_CELLS

RES_SUPER = RES_CORE_TOTAL + 2 * OFFSET    # 1024
assert RES_SUPER % 4 == 0
BOXSIZE_SUPER = RES_SUPER * DX              # 2000.0 -- matches Abacus's own real box size exactly
SEED = 0
Z_INIT = 99.0                                # Abacus's own real convention
A_INI = 1.0 / (1.0 + Z_INIT)

_GHOST_DECIMATION_FACTOR = 2
RES_SUPER_GHOST = RES_SUPER // _GHOST_DECIMATION_FACTOR
assert RES_SUPER % RES_SUPER_GHOST == 0
DX_GHOST = BOXSIZE_SUPER / RES_SUPER_GHOST

CACHE_DIR = Path(os.environ.get("SCRATCH", "/tmp")) / "hyppm_runs" / "abacus_cache_res512_tiled"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
_IC_DIR = CACHE_DIR / f"superbox_ic_res{RES_SUPER}_box{int(round(BOXSIZE_SUPER*1000))}_seed{SEED}"
_GHOST_IC_DIR = (CACHE_DIR
    / f"superbox_ghost_ic_res{RES_SUPER_GHOST}_from{RES_SUPER}_box{int(round(BOXSIZE_SUPER*1000))}_seed{SEED}")

_IC_KEYS = ("q_grid", "grad_phi_ini_grid", "grad_inv_mu2_grid")
_GHOST_KEYS = ("q_grid_ghost", "grad_phi_ini_grid_ghost", "grad_inv_mu2_grid_ghost")


def _load_npy_dir(npy_dir, keys):
    return tuple(onp.load(npy_dir / f"{k}.npy", mmap_mode="r") for k in keys)


def _save_npy_dir(npy_dir, keys, arrays):
    npy_dir.mkdir(parents=True, exist_ok=True)
    for k, a in zip(keys, arrays):
        onp.save(npy_dir / f"{k}.npy", a)


def build_and_cache_super_box_ic():
    if all((_IC_DIR / f"{k}.npy").exists() for k in _IC_KEYS):
        print(f"    ... mmap-loading cached super-box IC from {_IC_DIR}", flush=True)
        return _load_npy_dir(_IC_DIR, _IC_KEYS)

    print(f"    ... building super-box IC on CPU: RES_SUPER={RES_SUPER}, BOXSIZE_SUPER={BOXSIZE_SUPER}, "
         f"Abacus cosmology, z_init={Z_INIT}", flush=True)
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
    assert n % factor == 0
    nc = n // factor
    g = grid.reshape(nc, factor, nc, factor, nc, factor, grid.shape[-1])
    return g.mean(axis=(1, 3, 5))


def build_and_cache_ghost_super_box_ic():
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
    print(f"q_grid stats: shape={q_grid.shape}, total {time.time()-t0:.1f}s", flush=True)
    build_and_cache_ghost_super_box_ic()
    print(f"total {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)
