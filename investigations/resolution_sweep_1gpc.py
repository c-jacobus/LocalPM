"""Resolution sweep on a 1 Gpc/h central sub-region of the real AbacusSummit_base_c000_ph000 box,
using this project's own standard non-periodic open-boundary/buffer/2LPT-ghost mechanism
(`hyppm.chunked.run_chunk`) throughout, chunking as needed at the finer resolutions -- per
explicit user request: "run a resolution sweep on a 1 Gpc central box of the abacus baseline with
our standard non-periodic mechanism and buffer, start at 128^3 in the Gpc core and extend to
1024^3, chunking as needed... plot showing spectral ratios overlaid and labeled by resolution...
figure showing slices side by side for the entire family."

**Geometry, chosen deliberately to avoid periodic-wraparound bookkeeping entirely**: the 1 Gpc/h
core spans GLOBAL comoving [500, 1500) Mpc/h on all 3 axes -- the middle half of the real 2000
Mpc/h box, comfortably interior on every side so no chunk (core OR buffer) ever needs to wrap
around a box edge. Any interior location is equally valid for a resolution-sweep test; this one
was chosen purely for implementation simplicity, not physics.

**Real data, one shared realization across the whole sweep**: Abacus's native `ic_dens_N2048`
(dx=0.9765625 Mpc/h -- EXACTLY resolution 1024 for a 1 Gpc/h region) is cropped ONCE to a native
window covering the core + a 125 Mpc/h buffer margin on every side (1280^3 native cells = exactly
1250.0 Mpc/h, chosen so every coarser target shares this SAME physical window via a clean power-
of-2 decimation), via `abacus_chunked_highres_compare.fourier_downsample`'s own already-validated
exact-frequency-truncation technique (reused directly, not reimplemented) for every target
resolution in {128, 256, 512}. All four sweep points therefore share the IDENTICAL underlying
phases, differing only in how much of the real small-scale power survives -- the only way a
"does resolution improve high-k fidelity" comparison is meaningful (not confounded by sample
variance across independent realizations).

**Ghost source**: a single RES_GHOST=64 mesh (Fourier-downsampled from the already-cached native
N576 super-box kernels, `abacus_matched_ic_500mpc_openboundary_full2000.build_full_kernels`),
covering the TRUE full 2000 Mpc/h box, shared unchanged across every sweep point -- ghost-mesh-
decoupling (this project's own established technique: the boundary/ghost channel is smooth and
doesn't need fine resolution) means one cheap, fixed ghost works at every core resolution, with
`ghost_factor` (an exact integer at every point: 4/8/16/32 for RES_CORE=128/256/512/1024) doing
the work.

**Chunking**: RES_CORE=128 and 256 fit as a single chunk (matching this session's own established
memory ceiling). RES_CORE=512 tiles into 2^3=8 chunks, RES_CORE=1024 into 4^3=64 chunks, both with
a fixed per-chunk core of 256 cells (comfortably inside the memory range validated by this
session's chunked_memory_sweep.py) -- i.e. resolution grows by TILING MORE identically-sized,
already-validated chunks, never by growing a single chunk past its own tested ceiling.

Zel'dovich-only throughout (matching every other real-data script this session), 2LPT computed
ONCE per resolution on the WHOLE core+buffer window (never per-chunk), with each chunk slicing its
own sub-window from that shared result -- matching the established, already-validated pattern
(never re-deriving 2LPT locally per chunk, which would be a different, less accurate computation).
"""
import gc
import json
import glob
import sys
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import asdf

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter
from abacusnbody.data.read_abacus import read_asdf
from abacusnbody.data.compaso_halo_catalog import CompaSOHaloCatalog

from hyppm import forcesplit
from hyppm.chunked import run_chunk
from hyppm.diagnostics import power_spectrum, cross_correlation_coefficient

from discodj.core.grids import get_fourier_grid
from discodj.core.kernels import inv_laplace_kernel, gradient_kernel

from abacus_ic_recovery_test import ABACUS_COSMO_KWARGS
from abacus_chunked_highres_compare import fourier_downsample
from abacus_matched_ic_500mpc_openboundary_full2000 import build_full_kernels


def zeldovich_psi1(delta_ini, boxsize):
    """The LINEAR (Zel'dovich) term of `local_2lpt.fft_2lpt`, EXACTLY -- copied from its own
    unconditional lines 71-75 (psi_1 there never depends on the `aliased` flag or the S2/phi2/
    psi_2_ex branch at all), but skipping the S2/phi2/psi_2_ex computation entirely since this
    sweep is Zel'dovich-only (gm_local=zeros) and would otherwise discard that whole -- expensive,
    and at res_local=640 the actual proximate cause of a GPU OOM -- computation unused. Not an
    approximation: bit-identical to fft_2lpt's own first return value."""
    shape = delta_ini.shape
    k_vecs = get_fourier_grid(shape, boxsize=boxsize, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=True)["k_vecs"]
    inv_lap = inv_laplace_kernel(k_vecs, order=0, with_jax=True)
    grads = [gradient_kernel(k_vecs, axis=ax, order=0, with_jax=True) for ax in range(3)]
    fdelta = jnp.fft.rfftn(delta_ini)
    fphi1 = inv_lap * fdelta
    return jnp.stack([jnp.fft.irfftn(-g * fphi1, s=shape) for g in grads], axis=-1)


def zeldovich_psi1_maybe_cpu(delta_ini_np, boxsize, res_local):
    """Routes through CPU (this project's own already-established technique for FFTs too large
    for one GPU, `jax.default_device(jax.devices("cpu")[0])` -- see lightcone_extract.py etc.) at
    res_local>=640, where `get_fourier_grid`'s own internal DENSE meshgrid (built unconditionally
    to compute |k|, regardless of `sparse_k_vecs`) alone needs ~25-40GiB at res_local=1280 -- too
    big for a 40GB GPU no matter how minimal the downstream computation. Below that, GPU is faster
    and already validated (res_local=320 succeeded directly)."""
    if res_local >= 640:
        with jax.default_device(jax.devices("cpu")[0]):
            psi_1 = zeldovich_psi1(jnp.asarray(delta_ini_np), boxsize)
            return onp.asarray(psi_1)
    return onp.asarray(zeldovich_psi1(jnp.asarray(delta_ini_np), boxsize))

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/resolution_sweep_1gpc")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

IC_DIR = "/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/ic/AbacusSummit_base_c000_ph000"
DENS_PATH_N2048 = f"{IC_DIR}/ic_dens_N2048.asdf"
BOX_DIR = "/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/AbacusSummit_base_c000_ph000"
Z_LABEL = "z0.200"

BOXSIZE_TOTAL = 2000.0
RES_NATIVE_N2048 = 2048
DX_NATIVE = BOXSIZE_TOTAL / RES_NATIVE_N2048  # 0.9765625

CORE_LO_MPC, CORE_HI_MPC = 500.0, 1500.0  # the "1 Gpc central box" -- interior, no wraparound
BOXSIZE_CORE = CORE_HI_MPC - CORE_LO_MPC  # 1000.0
CORE_LO_NATIVE = int(round(CORE_LO_MPC / DX_NATIVE))  # 512
CORE_HI_NATIVE = int(round(CORE_HI_MPC / DX_NATIVE))  # 1536

RES_GHOST = 64
A_INI = 1.0 / 100.0
A_END = 1.0 / 1.2  # z=0.2, matching this session's own Abacus-track convention
N_P = 6
CS = 1.0

# Per-resolution config: RES_LOCAL (core+buffer, in THAT resolution's own cells), BUF_CELLS,
# chunk_core (per-chunk core size), n_chunks_per_axis. Chosen so that (a) EVERY resolution shares
# the EXACT SAME overall physical window, 1250.0 Mpc/h (a 125 Mpc/h buffer on each side of the
# 1000 Mpc/h core -- comfortably inside this project's own established 100-150 Mpc/h convention),
# so the shared native master crop below (1280 native N2048 cells = 1250.0 Mpc/h exactly) covers
# every resolution via a CLEAN power-of-2 decimation (8x/4x/2x/1x); (b) every per-chunk resolution
# (chunk_core + 2*buf_cells) is a multiple of 4 (DiscoDJ's own "resolution must be a multiple of 4"
# constructor constraint, already hit once earlier this session); (c) every array size involved is
# highly composite (2^a*5, never a large-prime factor) for fast FFTs in `local_2lpt.fft_2lpt`,
# called once per resolution on the WHOLE overall window.
CONFIG = {
    128: dict(res_local=160, buf_cells=16, chunk_core=128, n_chunks_axis=1),
    256: dict(res_local=320, buf_cells=32, chunk_core=256, n_chunks_axis=1),
    512: dict(res_local=640, buf_cells=64, chunk_core=256, n_chunks_axis=2),
    # buf_cells=64 (not 128): chunk_res_local=256+2*64=384, matching res_core=512's own
    # already-proven chunk size exactly (chunk_size_local can't help here -- comoving_to_grid_
    # space converts ALL positions before any chunked loop even starts, a documented,
    # already-encountered memory wall, CLAUDE.md's "NEITHER legitimate production-quality BC
    # combination fits" section) -- 62.5 Mpc/h buffer, below this project's 100-150 convention but
    # not unprecedented (buffer=50 configs are already-documented, legitimate reduced-buffer
    # capacity fallbacks elsewhere in this project). res_local (the SHARED overall window) is
    # unaffected -- only how much of it each chunk borrows.
    1024: dict(res_local=1280, buf_cells=64, chunk_core=256, n_chunks_axis=4),
}
BOXSIZE_LOCAL_SHARED = 1250.0  # Mpc/h -- IDENTICAL overall window for every resolution
MASTER_NATIVE_CELLS = 1280  # BOXSIZE_LOCAL_SHARED / DX_NATIVE, exact
MASTER_NATIVE_LO = ((CORE_LO_NATIVE + CORE_HI_NATIVE) // 2) - MASTER_NATIVE_CELLS // 2  # 384
MASTER_NATIVE_HI = MASTER_NATIVE_LO + MASTER_NATIVE_CELLS  # 1664


def build_ghost_kernels(force=False):
    """RES_GHOST=64, Fourier-downsampled from the already-cached native-N576 super-box kernels
    (build_full_kernels), covering the TRUE full 2000 Mpc/h box. Shared, unchanged, across every
    resolution in the sweep -- matches abacus_chunked_highres_compare.build_super_box_kernels' own
    already-validated pattern (downsample density BEFORE 2LPT, not psi_1 after -- but for the
    LINEAR Zel'dovich operator these are exactly equivalent; done this way here since we already
    have grad_phi_ini cached at 576^3 from build_full_kernels, one exact linear downsample of it
    reproduces exactly what re-deriving from a downsampled density would give)."""
    out_path = CACHE_DIR / f"ghost_kernels_res{RES_GHOST}.npz"
    if out_path.exists() and not force:
        d = onp.load(out_path)
        return d["q_ghost"], d["gp_ghost"]

    t0 = time.time()
    q576, gp576, _ = build_full_kernels()
    gp576 = onp.asarray(gp576)
    gp_ghost = onp.stack([fourier_downsample(gp576[..., c], RES_GHOST) for c in range(3)], axis=-1)
    del q576, gp576
    gc.collect()

    dx_ghost = BOXSIZE_TOTAL / RES_GHOST
    q_ghost = onp.asarray(DiscoDJ(dim=3, res=RES_GHOST, boxsize=BOXSIZE_TOTAL,
                                  cosmo=ABACUS_COSMO_KWARGS, precision="double").q)
    q_ghost = q_ghost.reshape(RES_GHOST, RES_GHOST, RES_GHOST, 3)
    onp.savez(out_path, q_ghost=q_ghost, gp_ghost=gp_ghost)
    print(f"[ghost] built RES_GHOST={RES_GHOST}, dx_ghost={dx_ghost:.6f}, {time.time()-t0:.1f}s",
         flush=True)
    return q_ghost, gp_ghost


def build_master_density_crop(force=False):
    """ONE real, native N2048 crop -- [MASTER_NATIVE_LO, MASTER_NATIVE_HI) on all 3 axes,
    (1252,1252,1252) float32 -- covering every resolution's own core+buffer need. No wraparound
    (core is comfortably interior)."""
    out_path = CACHE_DIR / "master_density_n2048_crop.npy"
    if out_path.exists() and not force:
        return onp.load(out_path)

    t0 = time.time()
    with asdf.open(DENS_PATH_N2048, lazy_load=True) as af:
        d = af.tree["data"]["density"]
        crop = onp.asarray(d[MASTER_NATIVE_LO:MASTER_NATIVE_HI, MASTER_NATIVE_LO:MASTER_NATIVE_HI,
                             MASTER_NATIVE_LO:MASTER_NATIVE_HI], dtype=onp.float64)
    print(f"[master] cropped ic_dens_N2048 [{MASTER_NATIVE_LO}:{MASTER_NATIVE_HI}]^3 -> "
         f"{crop.shape}, {time.time()-t0:.1f}s", flush=True)
    onp.save(out_path, crop.astype(onp.float32))
    return crop.astype(onp.float32)


def build_resolution_density(res_core, master_crop, D_i):
    """Returns the BARE (a=1-normalized) density for THIS resolution's own core+buffer window,
    shape (res_local,)^3, covering the SAME 1250.0 Mpc/h physical window at every resolution.
    RES_CORE=1024 uses the native master crop directly (no downsampling -- it IS native
    resolution, res_local=1280=MASTER_NATIVE_CELLS exactly); the others Fourier-downsample the
    SAME master by a clean power-of-2 factor."""
    cfg = CONFIG[res_core]
    res_local = cfg["res_local"]
    master = onp.asarray(master_crop, dtype=onp.float64)
    grown = master if res_local == MASTER_NATIVE_CELLS else fourier_downsample(master, res_local)
    return grown / D_i


def run_resolution(res_core, force=False):
    out_path = CACHE_DIR / f"assembled_pos_res{res_core}.npz"
    if out_path.exists() and not force:
        d = onp.load(out_path)
        return d["pos"]

    t_start = time.time()
    cfg = CONFIG[res_core]
    res_local, buf_cells, chunk_core, n_chunks_axis = (cfg["res_local"], cfg["buf_cells"],
                                                        cfg["chunk_core"], cfg["n_chunks_axis"])
    dx_local = BOXSIZE_CORE / res_core
    boxsize_local_overall = res_local * dx_local
    dx_ghost = BOXSIZE_TOTAL / RES_GHOST
    ghost_factor = int(round(dx_ghost / dx_local))
    assert abs(ghost_factor * dx_local - dx_ghost) < 1e-6, (ghost_factor, dx_local, dx_ghost)
    core_offset = res_core // 2  # fine-index of the core's own start, in THIS resolution's units

    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_TOTAL, cosmo=ABACUS_COSMO_KWARGS,
                     precision="double").with_timetables().cosmo)
    D_i = float(forcesplit.growth_D(cosmo, A_INI))

    q_ghost, gp_ghost = build_ghost_kernels()
    q_ghost = jnp.asarray(q_ghost.reshape(-1, 3), dtype=jnp.float64)
    gp_ghost = jnp.asarray(gp_ghost.reshape(-1, 3), dtype=jnp.float64)
    gm_ghost = jnp.zeros_like(gp_ghost)

    master_crop = build_master_density_crop()
    delta_bare = build_resolution_density(res_core, master_crop, D_i)
    del master_crop
    gc.collect()
    print(f"[{res_core}] density ready, shape={delta_bare.shape}, mean={delta_bare.mean():.3e}, "
         f"std={delta_bare.std():.4f}, {time.time()-t_start:.1f}s", flush=True)

    gp_overall = zeldovich_psi1_maybe_cpu(delta_bare, boxsize_local_overall, res_local)
    del delta_bare
    gc.collect()
    print(f"[{res_core}] psi_1 (overall window) ready, {time.time()-t_start:.1f}s", flush=True)

    all_pos_core = []
    n_chunks_total = n_chunks_axis ** 3
    chunk_i = 0
    for ci in range(n_chunks_axis):
        for cj in range(n_chunks_axis):
            for ck in range(n_chunks_axis):
                chunk_i += 1
                tag = f"{res_core}_{ci}{cj}{ck}"
                chunk_cache = CACHE_DIR / f"chunk_{tag}_pos.npz"
                if chunk_cache.exists():
                    pos_core_global = onp.load(chunk_cache)["pos"].astype(onp.float64)
                    all_pos_core.append(pos_core_global)
                    continue
                t_chunk0 = time.time()
                lo_x = core_offset + ci * chunk_core - buf_cells
                hi_x = core_offset + (ci + 1) * chunk_core + buf_cells
                lo_y = core_offset + cj * chunk_core - buf_cells
                hi_y = core_offset + (cj + 1) * chunk_core + buf_cells
                lo_z = core_offset + ck * chunk_core - buf_cells
                hi_z = core_offset + (ck + 1) * chunk_core + buf_cells
                # overall window starts at (core_offset - buf_cells) in fine units -> local slice:
                win_lo = core_offset - buf_cells
                sl_x = slice(lo_x - win_lo, hi_x - win_lo)
                sl_y = slice(lo_y - win_lo, hi_y - win_lo)
                sl_z = slice(lo_z - win_lo, hi_z - win_lo)
                chunk_res_local = chunk_core + 2 * buf_cells
                boxsize_chunk_local = chunk_res_local * dx_local

                q_local = jnp.asarray(onp.asarray(
                    DiscoDJ(dim=3, res=chunk_res_local, boxsize=boxsize_chunk_local,
                           cosmo=ABACUS_COSMO_KWARGS, precision="double").q),
                    dtype=jnp.float64).reshape(-1, 3)
                gp_local = jnp.asarray(gp_overall[sl_x, sl_y, sl_z, :].reshape(-1, 3),
                                       dtype=jnp.float64)
                gm_local = jnp.zeros_like(gp_local)

                pos_local, n_part_local, _, _ = run_chunk(
                    cosmo, q_local, gp_local, gm_local, q_ghost, gp_ghost, gm_ghost,
                    res_local=chunk_res_local, boxsize_local=boxsize_chunk_local, dx_local=dx_local,
                    res_ghost=RES_GHOST, boxsize_ghost=BOXSIZE_TOTAL, dx_ghost=dx_ghost,
                    lo_x=lo_x, hi_x=hi_x, lo_y=lo_y, hi_y=hi_y, lo_z=lo_z, hi_z=hi_z,
                    a_ini=A_INI, a_end=A_END, n_p=N_P, cs=CS, shell_width=min(10, buf_cells // 2),
                    chunk_size_local=chunk_res_local ** 2 if chunk_res_local >= 512 else None,
                    chunk_size_ghost=None, n_chunks_ghost=1,
                    apply_correction=True, warm_start_predictor="growth_scaled",
                    warmstart_step0=1000, warmstart_per_step=0, use_checkpoint=False)
                pos_local = onp.asarray(pos_local)
                dt_chunk = time.time() - t_chunk0
                print(f"[{res_core}] chunk {chunk_i}/{n_chunks_total} ({tag}) done, "
                     f"{dt_chunk:.1f}s", flush=True)

                core_mask_3d = onp.zeros((chunk_res_local,) * 3, dtype=bool)
                core_mask_3d[buf_cells:buf_cells + chunk_core, buf_cells:buf_cells + chunk_core,
                            buf_cells:buf_cells + chunk_core] = True
                pos_core = pos_local[core_mask_3d.ravel()].astype(onp.float64)
                pos_core_global = (pos_core - buf_cells * dx_local
                                  + onp.array([ci, cj, ck]) * chunk_core * dx_local
                                  + CORE_LO_MPC)
                onp.savez(chunk_cache, pos=pos_core_global.astype(onp.float32))
                all_pos_core.append(pos_core_global)

    pos_all = onp.concatenate(all_pos_core, axis=0).astype(onp.float64)
    print(f"[{res_core}] all {n_chunks_total} chunk(s) done, n_part={pos_all.shape[0]} "
         f"(expected {res_core**3}), total {time.time()-t_start:.1f}s", flush=True)
    onp.savez(out_path, pos=pos_all.astype(onp.float32))
    return pos_all


def build_ground_truth(res_core, force=False):
    """Real Abacus field_rv_A + halo_info, FILTERED to the [500,1500) Mpc/h sub-region on all 3
    axes (not deposited on the full 2000 Mpc/h box then cropped -- filtering first is cheaper and
    avoids ever materializing a full-box mesh), deposited onto a res_core^3/BOXSIZE_CORE mesh.
    Mirrors abacus_gpc_chunked_max_res_v3.build_real_ground_truth_fullbox's own already-fixed
    chunk_size-divisibility handling (manual fixed-size sub-slicing, not scatter's own chunk_size,
    which needs an exact divisor real Abacus slab files don't reliably have)."""
    out_path = CACHE_DIR / f"gt_res{res_core}.npz"
    if out_path.exists() and not force:
        d = onp.load(out_path)
        return d["delta"], float(d["P_shot"]), int(d["n_eff"])

    t0 = time.time()
    # float32 mesh at res_core>=1024 (4GiB not 8GiB/array -- `scatter`'s own internal accumulation
    # needs >=2 mesh-sized buffers alive at once, and 2x8GiB was enough to OOM a 40GB GPU even with
    # small per-call particle counts; see the same fix applied to `delta_assembled` in `main()`).
    mesh_dtype_num = 32 if res_core >= 1024 else 64
    mesh_dtype = jnp.float32 if res_core >= 1024 else jnp.float64
    mesh = jnp.zeros((res_core,) * 3, dtype=mesh_dtype)
    n_sample_total = 0
    field_files = sorted(glob.glob(f"{BOX_DIR}/halos/{Z_LABEL}/field_rv_A/*.asdf"))
    for i, fn in enumerate(field_files):
        tab = read_asdf(fn, load=["pos"], verbose=False)
        pos = onp.asarray(tab["pos"], dtype=onp.float64) + BOXSIZE_TOTAL / 2.0
        mask = onp.all((pos >= CORE_LO_MPC) & (pos < CORE_HI_MPC), axis=-1)
        pos = pos[mask] - CORE_LO_MPC
        n = pos.shape[0]
        n_sample_total += n
        if n == 0:
            continue
        w_val = 1.0 / 0.03
        sub = 4
        base = n // sub
        bounds = [0] + [base * (k + 1) for k in range(sub - 1)] + [n]
        for lo_s, hi_s in zip(bounds[:-1], bounds[1:]):
            if hi_s <= lo_s:
                continue
            w = jnp.full((hi_s - lo_s, 1), w_val, dtype=mesh_dtype)
            mesh = scatter(mesh, jnp.asarray(pos[lo_s:hi_s], dtype=mesh_dtype), hi_s - lo_s,
                          res_core, BOXSIZE_CORE, dtype_num=mesh_dtype_num, worder=2, weight=w)
        if i % 20 == 0 or i == len(field_files) - 1:
            print(f"  [gt field {i+1}/{len(field_files)}] {time.time()-t0:.1f}s", flush=True)

    halo_files = sorted(glob.glob(f"{BOX_DIR}/halos/{Z_LABEL}/halo_info/*.asdf"))
    n_halo_total = 0.0
    for i, fn in enumerate(halo_files):
        cat = CompaSOHaloCatalog(fn, fields=["N", "x_L2com"])
        x = onp.asarray(cat.halos["x_L2com"], dtype=onp.float64) + BOXSIZE_TOTAL / 2.0
        N = onp.asarray(cat.halos["N"], dtype=onp.float64)
        mask = onp.all((x >= CORE_LO_MPC) & (x < CORE_HI_MPC), axis=-1)
        x, N = x[mask] - CORE_LO_MPC, N[mask]
        n_halo_total += float(N.sum())
        if x.shape[0] > 0:
            w = jnp.asarray(N.reshape(-1, 1), dtype=mesh_dtype)
            mesh = scatter(mesh, jnp.asarray(x, dtype=mesh_dtype), x.shape[0], res_core,
                          BOXSIZE_CORE, dtype_num=mesh_dtype_num, worder=2, weight=w)
        if i % 20 == 0 or i == len(halo_files) - 1:
            print(f"  [gt halo {i+1}/{len(halo_files)}] {time.time()-t0:.1f}s", flush=True)

    n_true_diffuse = n_sample_total / 0.03
    n_true_total = n_true_diffuse + n_halo_total
    rho_bar = n_true_total / res_core ** 3
    delta = onp.asarray(mesh) / rho_bar - 1.0
    P_shot = BOXSIZE_CORE ** 3 / n_true_diffuse
    onp.savez(out_path, delta=delta.astype(onp.float32), P_shot=P_shot, n_eff=int(n_true_total))
    print(f"[gt {res_core}] built, n_eff={int(n_true_total)}, {time.time()-t0:.1f}s", flush=True)
    return delta, P_shot, int(n_true_total)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "setup"
    if mode == "setup":
        build_ghost_kernels()
        build_master_density_crop()
        print("SETUP DONE", flush=True)
        return

    res_core = int(mode)
    t0 = time.time()
    pos_all = run_resolution(res_core)
    n_part = pos_all.shape[0]

    # pos_all is stored in GLOBAL frame ([500,1500) Mpc/h, matching this project's own convention
    # of saving assembled positions globally) -- build_ground_truth's own mesh uses LOCAL
    # ([0,1000)) coordinates (subtracting CORE_LO_MPC before scatter), so pos_all needs the SAME
    # shift here before depositing onto a boxsize=BOXSIZE_CORE mesh for a like-for-like
    # comparison. Missing this the first time round gave a near-total r(k)~0 (particles split
    # across the mesh's own periodic wrap boundary at the [0,1000) frame's edges) -- caught by
    # exactly the kind of direct k-resolved check this project's own methodology insists on.
    pos_local_frame = (pos_all.astype(onp.float64) - CORE_LO_MPC)
    # `scatter`'s own `chunk_size` param can't help here -- `comoving_to_grid_space` converts the
    # WHOLE position array before any chunked loop starts (the same documented DISCO-DJ memory
    # wall already hit in `run_resolution`'s per-chunk dynamics). Manually sub-slice the position
    # array itself before each call instead (mirrors `build_ground_truth`'s own established
    # pattern below): repeated `scatter` calls accumulate onto the SAME mesh.
    # dtype_num=32 for the mesh (4GiB not 8GiB per array at res_core=1024) -- this is a diagnostic
    # P(k)/r(k) comparison, not a precision-critical result, and float32 (~7 digits) is far more
    # than enough at dx~1 Mpc/h cell size. Still hit RESOURCE_EXHAUSTED at float64/n_sub=64 (the
    # mesh array itself, not the particle buffer, is what's tight at this resolution).
    # CRITICAL: `scatter()` called WITHOUT an explicit `weight` returns density CONTRAST
    # (`out/(n_part_tot/res^dim) - 1`), using THAT CALL's OWN `n_part_tot` as the implied mean --
    # exactly the already-documented Abacus-harness bug (CLAUDE.md: "calling it once per slab...
    # subtracts a spurious -1 [n_calls] times, not once, and the results cannot be accumulated
    # across slabs at all"). Fixed the SAME way: explicit unit `weight` routes through the RAW,
    # unnormalized (additive) code path; normalize ONCE at the very end (matches
    # `build_ground_truth`'s own already-correct pattern below).
    mesh_acc = jnp.zeros((res_core,) * 3, dtype=jnp.float32)
    n_sub = 256
    base = n_part // n_sub
    bounds = [0] + [base * (k + 1) for k in range(n_sub - 1)] + [n_part]
    pos_local_frame_j = jnp.asarray(pos_local_frame, dtype=jnp.float32)
    for lo_s, hi_s in zip(bounds[:-1], bounds[1:]):
        if hi_s <= lo_s:
            continue
        w = jnp.ones((hi_s - lo_s, 1), dtype=jnp.float32)
        mesh_acc = scatter(mesh_acc, pos_local_frame_j[lo_s:hi_s], hi_s - lo_s, res_core,
                          BOXSIZE_CORE, dtype_num=32, worder=2, weight=w)
    rho_bar_assembled = n_part / res_core ** 3
    delta_assembled = onp.asarray(mesh_acc, dtype=onp.float64) / rho_bar_assembled - 1.0
    delta_gt, P_shot_gt, n_eff_gt = build_ground_truth(res_core)
    delta_gt = onp.asarray(delta_gt, dtype=onp.float64)

    n_bins = res_core // 4
    # power_spectrum/cross_correlation_coefficient's own rfftn output at res_core=1024 is
    # ~8.6GiB (complex128) -- another GPU memory wall independent of the scatter one above (this
    # project's own established "CPU-routed technique" for FFTs too large for one GPU).
    if res_core >= 1024:
        with jax.default_device(jax.devices("cpu")[0]):
            delta_assembled_d = jnp.asarray(delta_assembled)
            delta_gt_d = jnp.asarray(delta_gt)
            k, p_a, _ = power_spectrum(delta_assembled_d, BOXSIZE_CORE, n_bins=n_bins)
            _, p_gt, _ = power_spectrum(delta_gt_d, BOXSIZE_CORE, n_bins=n_bins)
            _, r_k, _ = cross_correlation_coefficient(delta_assembled_d, delta_gt_d, BOXSIZE_CORE,
                                                      n_bins=n_bins)
    else:
        k, p_a, _ = power_spectrum(delta_assembled, BOXSIZE_CORE, n_bins=n_bins)
        _, p_gt, _ = power_spectrum(delta_gt, BOXSIZE_CORE, n_bins=n_bins)
        _, r_k, _ = cross_correlation_coefficient(delta_assembled, delta_gt, BOXSIZE_CORE,
                                                  n_bins=n_bins)
    p_ratio = p_a / p_gt

    onp.savez(CACHE_DIR / f"result_res{res_core}.npz",
             delta_assembled=delta_assembled.astype(onp.float32),
             delta_gt=delta_gt.astype(onp.float32),
             k=k, p_a=p_a, p_gt=p_gt, r_k=r_k, p_ratio=p_ratio,
             res_core=res_core, boxsize_core=BOXSIZE_CORE, n_part=n_part,
             wall_s=time.time() - t0)
    print(f"[{res_core}] RESULT: n_part={n_part}, wall={time.time()-t0:.1f}s", flush=True)
    print(f"[{res_core}] k<=0.1: mean r={float(onp.mean(r_k[k<=0.1])):.4f}, "
         f"mean P_ratio={float(onp.mean(p_ratio[k<=0.1])):.4f}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
