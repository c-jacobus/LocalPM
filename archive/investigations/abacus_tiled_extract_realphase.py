"""REAL-PHASE version of `abacus_tiled_extract.py` -- per direct user instruction, following the
`lowk_cosmic_variance_control.py` finding that the ~40% low-k P_ratio swings in
`abacus_tiled_pk_comparison.png` are dominated by cosmic variance from comparing our own
INDEPENDENTLY-drawn Gaussian IC against Abacus's own real, unmatched-phase box -- not an
architecture defect. This module builds the SAME super-box geometry (RES_SUPER=1024,
BOXSIZE_SUPER=2000, N_CHUNKS_PER_AXIS=2, buffer=150 Mpc/h, ghost decimation factor=2, z_init=99)
but sources the density field from Abacus's own REAL `ic_dens_N1152.asdf` (downsampled 1152->1024
via the exact Fourier-domain truncation already validated in `abacus_chunked_highres_compare.py`
for the analogous 576->512 case -- same 1.125 ratio, same lossless-within-the-comparison-band
argument), eliminating the phase mismatch entirely.

Zel'dovich-ONLY (`grad_inv_mu2_grid` = zeros), matching `abacus_chunked_highres_compare.py`'s own
established precedent exactly: Abacus's real `ic_dens` is already time-evolved to z_init=99, so
`psi_1` (linear in delta) is exactly correct once rescaled by 1/D(a_ini), but `psi_2_ex` is
QUADRATIC in phi1 and would carry an unresolved growth-scaling ambiguity if built the same way --
this project's own G6 gate already showed the 2nd-order term barely matters after 6 BullFrog steps,
and this config uses N_P=16 (more steps, so BullFrog regenerates even more of the missing growth).

Same interface as `abacus_tiled_extract.py` (`build_and_cache_super_box_ic`,
`build_and_cache_ghost_super_box_ic`, and all the same-VALUED module constants) so
`abacus_tiled_subchunk.py` can be pointed at this module via the established monkey-patching
convention (`abacus_chunked_highres_compare.py`'s own `bwt.X = ...` pattern, verified safe by
reading the source) without touching its own code.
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

from hyppm.ic.local_2lpt import fft_2lpt
from abacus_tiled_extract import COSMO_KWARGS  # identical Abacus cosmology, re-exported

IC_DIR = "/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/ic/AbacusSummit_base_c000_ph000"
DENS_PATH = f"{IC_DIR}/ic_dens_N1152.asdf"
RES_NATIVE = 1152

DX = 1.953125
RES_CORE_TOTAL = 512
BOXSIZE_CORE_TOTAL = RES_CORE_TOTAL * DX   # 1000.0
N_CHUNKS_PER_AXIS = 2
RES_SUB_CHUNK = RES_CORE_TOTAL // N_CHUNKS_PER_AXIS   # 256

PAD_MPC = 500.0
OFFSET = int(round(PAD_MPC / DX))          # 256
BUFFER_MPC = 150.0
BUF_CELLS = int(round(BUFFER_MPC / DX))    # 77
assert OFFSET > BUF_CELLS

RES_SUPER = RES_CORE_TOTAL + 2 * OFFSET    # 1024
assert RES_SUPER % 4 == 0
BOXSIZE_SUPER = RES_SUPER * DX              # 2000.0 -- matches Abacus's own real box size exactly
Z_INIT = 99.0
A_INI = 1.0 / (1.0 + Z_INIT)

_GHOST_DECIMATION_FACTOR = 2
RES_SUPER_GHOST = RES_SUPER // _GHOST_DECIMATION_FACTOR
assert RES_SUPER % RES_SUPER_GHOST == 0
DX_GHOST = BOXSIZE_SUPER / RES_SUPER_GHOST

CACHE_DIR = Path(os.environ.get("SCRATCH", "/tmp")) / "hyppm_runs" / "abacus_cache_res512_tiled_realphase"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
_IC_DIR = CACHE_DIR / f"superbox_ic_res{RES_SUPER}_box{int(round(BOXSIZE_SUPER*1000))}_realphase"
_GHOST_IC_DIR = (CACHE_DIR
    / f"superbox_ghost_ic_res{RES_SUPER_GHOST}_from{RES_SUPER}_box{int(round(BOXSIZE_SUPER*1000))}_realphase")

_IC_KEYS = ("q_grid", "grad_phi_ini_grid", "grad_inv_mu2_grid")
_GHOST_KEYS = ("q_grid_ghost", "grad_phi_ini_grid_ghost", "grad_inv_mu2_grid_ghost")


def _load_npy_dir(npy_dir, keys):
    return tuple(onp.load(npy_dir / f"{k}.npy", mmap_mode="r") for k in keys)


def _save_npy_dir(npy_dir, keys, arrays):
    npy_dir.mkdir(parents=True, exist_ok=True)
    for k, a in zip(keys, arrays):
        onp.save(npy_dir / f"{k}.npy", a)


def fourier_downsample(delta, n2):
    """Exact frequency-domain truncation -- identical to abacus_chunked_highres_compare.py's own
    already-validated function (lossless within any k well inside the smaller grid's Nyquist)."""
    n1 = delta.shape[0]
    assert n2 % 2 == 0 and n1 % 2 == 0
    X = onp.fft.fftn(onp.asarray(delta))
    half = n2 // 2
    idx = onp.r_[0:half + 1, n1 - half + 1:n1]
    Y = X[onp.ix_(idx, idx, idx)]
    y = onp.fft.ifftn(Y).real * (n2 / n1) ** 3
    return y


def build_and_cache_super_box_ic():
    if all((_IC_DIR / f"{k}.npy").exists() for k in _IC_KEYS):
        print(f"    ... mmap-loading cached REAL-PHASE super-box IC from {_IC_DIR}", flush=True)
        return _load_npy_dir(_IC_DIR, _IC_KEYS)

    t0 = time.time()
    import abacusnbody.data.asdf as abasdf  # noqa: F401 -- registers the blosc ASDF decompressor
    import asdf
    with asdf.open(DENS_PATH, lazy_load=False) as af:
        density_native = onp.asarray(af.tree["data"]["density"], dtype=onp.float64)
    print(f"    ... loaded real Abacus ic_dens_N{RES_NATIVE}, {time.time()-t0:.1f}s", flush=True)

    delta_fine = fourier_downsample(density_native, RES_SUPER)
    print(f"    ... downsampled {RES_NATIVE}->{RES_SUPER}: mean_native={density_native.mean():.3e} "
         f"mean_fine={delta_fine.mean():.3e} std_native={density_native.std():.4f} "
         f"std_fine={delta_fine.std():.4f}, {time.time()-t0:.1f}s", flush=True)
    del density_native
    gc.collect()

    # RES_SUPER=1024 is 8x the cell count of abacus_chunked_highres_compare.py's own RES_SUPER=512
    # precedent, where this ran fine on GPU by default -- at this scale, get_fourier_grid's own
    # k_sq concatenate materializes multiple full-mesh temporaries and OOMs a 40GB GPU (measured:
    # a 12GB allocation request failed even with the GPU otherwise idle). Forced onto CPU instead,
    # matching the q_grid build immediately below, which already needed this same treatment.
    with jax.default_device(jax.devices("cpu")[0]):
        psi_1, _ = fft_2lpt(jnp.asarray(delta_fine), BOXSIZE_SUPER, aliased=True)
        psi_1 = onp.asarray(psi_1)
    del delta_fine
    gc.collect()

    dj_cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=COSMO_KWARGS, precision="double")
               .with_timetables())
    cosmo = dj_cosmo.cosmo
    D_ai = float(forcesplit.growth_D(cosmo, A_INI))
    print(f"    ... D(a_ini={A_INI:.6f}) = {D_ai:.6e}", flush=True)
    grad_phi_ini_grid = (psi_1 / D_ai).reshape(RES_SUPER, RES_SUPER, RES_SUPER, 3)
    grad_inv_mu2_grid = onp.zeros_like(grad_phi_ini_grid)  # Zel'dovich-only, see module docstring

    with jax.default_device(jax.devices("cpu")[0]):
        dj_grid = DiscoDJ(dim=3, res=RES_SUPER, boxsize=BOXSIZE_SUPER, cosmo=COSMO_KWARGS,
                          precision="double")
        q_grid = onp.asarray(dj_grid.q).reshape(RES_SUPER, RES_SUPER, RES_SUPER, 3)
    print(f"    ... built REAL-PHASE super-box IC in {time.time()-t0:.1f}s, "
         f"q_grid.shape={q_grid.shape}", flush=True)

    _save_npy_dir(_IC_DIR, _IC_KEYS, (q_grid, grad_phi_ini_grid, grad_inv_mu2_grid))
    print(f"    ... cached to {_IC_DIR}", flush=True)
    return q_grid, grad_phi_ini_grid, grad_inv_mu2_grid


def _block_average(grid, factor):
    n = grid.shape[0]
    assert n % factor == 0
    nc = n // factor
    g = grid.reshape(nc, factor, nc, factor, nc, factor, grid.shape[-1])
    return g.mean(axis=(1, 3, 5))


def build_and_cache_ghost_super_box_ic():
    if all((_GHOST_IC_DIR / f"{k}.npy").exists() for k in _GHOST_KEYS):
        print(f"    ... mmap-loading cached REAL-PHASE ghost super-box IC from {_GHOST_IC_DIR}",
             flush=True)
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
