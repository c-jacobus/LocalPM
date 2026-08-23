"""Resolution scan of the multi-chunk tiling assembly test (RESULTS.md, twenty-first session
introduced the test at ONE resolution; this generalizes it per a twenty-second-session request).

Re-framing per the user's own clarification: "1 Gpc box" means the TOTAL tiled/reconstructed
volume, not the super-box-minus-core margin the original test used. So here BOXSIZE_SUPER=1000
(fixed, =1 Gpc/h) always, and RES_SUPER *is* the "N^3 particle" resolution being scanned
(128/256/512) -- the box is exactly 2x2x2-tileable into L_core=500 chunks (buffer=100 Mpc/h,
unchanged from the original convention), sourced by 2LPT ghosts from that SAME 1 Gpc box (there is
no separate, larger super-box beyond the tiled region itself -- periodic wraparound supplies
"exterior" context, exactly as the original 8-chunk test already relied on since every chunk in a
2x2x2 grid touches an edge).

This is a materially CHEAPER architecture than naively scaling the original test's own
RES_SUPER=2*RES_SUB_CORE convention to RES_SUB_CORE=512 would have been (that needs RES_SUPER=1024,
whose three persistent full-grid arrays alone need ~72GB -- infeasible on any single GPU here).
Under this re-framing, RES_SUPER=512 needs only ~9.7GB for those same three arrays.

Uses `buffer_width_test`'s functions with its module-level globals monkey-patched per resolution
(safe: `run_reference_super`/`build_super_box` resolve RES_SUPER/BOXSIZE_SUPER/etc. as bare module
globals AT CALL TIME, not as closure-captured values -- verified by reading the source before
relying on this) and `checkpointed_multi_chunk.run_open_buffered_subbox_general_checkpointed` (the
memory-efficient per-chunk path already validated in the twenty-first session) for each of the 8
chunks. Physical near-seam/deep-interior distance thresholds (23.4375 Mpc / 156.25 Mpc, matching
the original test's 3-cell / 20-cell thresholds AT ITS OWN dx=7.8125) are held FIXED IN PHYSICAL
UNITS across the scan, not fixed in cell count, so "near seam" and "deep interior" mean the same
physical thing at every resolution -- a deliberate choice for a fair cross-resolution comparison,
not a literal replay of the original script's hardcoded cell counts.

Validate first (res_super=256 target arg) against the ORIGINAL 21st-session config by comparison,
not reproduction: that config was RES_SUPER=256/BOXSIZE_SUPER=2000 (RES_SUB_CORE=128, L_core=1000)
-- a DIFFERENT box (2 Gpc, not 1 Gpc) under this new framing, so its own numbers
(rel_rms=0.088, max(1-r) k<0.1=0.00073) are not expected to reproduce exactly here; they remain
the point of reference for "does chunking degrade gracefully," not a byte-for-byte target.
"""
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import buffer_width_test as bwt
from discodj import DiscoDJ
from checkpointed_multi_chunk import (
    run_open_buffered_subbox_general_checkpointed as run_chunk,
    run_open_buffered_subbox_prextracted_checkpointed as run_chunk_prextracted,
)
from multi_chunk_tiling import extract_cube_general
from buffer_kband_convergence import kbinned_diagnostics
from discodj.core.scatter_and_gather import scatter
import build_2lpt_ghost_history

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "p_suite"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CACHE_DIR = Path(os.environ.get("SCRATCH", "/tmp")) / "hyppm_runs" / "multichunk_ic_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

BOXSIZE_TARGET = 1000.0   # h^-1 Mpc = 1 Gpc/h, fixed -- the "1 Gpc box" itself
N_CHUNKS_PER_AXIS = 2
B_MPC = 100.0              # physical buffer width, unchanged from the original convention
NEAR_SEAM_MPC = 3 * 7.8125       # = 23.4375, matches the original test's "<=3 cells" AT ITS OWN dx
INTERIOR_MARGIN_MPC = 20 * 7.8125  # = 156.25, matches the original test's ">=20 cells"
K_SCIENCE_MAX = 0.1


def chunk_bounds(res_sub_core, ix, iy, iz):
    lo_x, hi_x = ix * res_sub_core, (ix + 1) * res_sub_core
    lo_y, hi_y = iy * res_sub_core, (iy + 1) * res_sub_core
    lo_z, hi_z = iz * res_sub_core, (iz + 1) * res_sub_core
    return lo_x, hi_x, lo_y, hi_y, lo_z, hi_z


def cheap_cosmo(boxsize_super):
    """`cosmo` carries cosmological parameters (Omega_c, h, sigma8, ...) PLUS the growth-factor
    timetables `with_timetables()` populates (`bullfrog_schedule` needs `Dplus_unnormed_at_1` etc.)
    -- both independent of grid resolution, so rebuild via a trivial res=4 DiscoDJ (matching
    `build_super_box`'s own `.with_timetables()` call) instead of caching/pickling the object."""
    return DiscoDJ(dim=3, res=4, boxsize=boxsize_super, cosmo=bwt.COSMO_KWARGS,
                  precision="double").with_timetables().cosmo


def build_super_box_cached(tag):
    """DISCO-DJ's own with_lpt (2nd-order LPT kernel generation) needs a single ~13GB+ contiguous
    GPU allocation at res_super=512 -- more than fits alongside everything else on a 32GB card,
    and unrelated to this investigation's own chunking logic (it fails before any chunk is ever
    touched). Route this ONE-TIME, non-iterative setup step through the CPU (170GB+ host RAM
    available, vs the GPU's fixed budget) instead, and cache the result to $SCRATCH so a later
    resumption (e.g. after the chunk loop below fails partway through) never needs to redo it."""
    cache_path = CACHE_DIR / f"ic_{tag}.npz"
    if cache_path.exists():
        print(f"    ... loading cached IC from {cache_path}")
        with onp.load(cache_path) as d:
            q_grid = jnp.asarray(d["q_grid"])
            grad_phi_ini_grid = jnp.asarray(d["grad_phi_ini_grid"])
            grad_inv_mu2_grid = jnp.asarray(d["grad_inv_mu2_grid"])
        cosmo = cheap_cosmo(float(bwt.BOXSIZE_SUPER))
        return cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid

    print("    ... building IC on CPU (host RAM, avoids the GPU allocation wall)")
    with jax.default_device(jax.devices("cpu")[0]):
        cosmo, q_grid_cpu, grad_phi_ini_grid_cpu, grad_inv_mu2_grid_cpu = bwt.build_super_box()
        q_grid_np = onp.asarray(q_grid_cpu)
        grad_phi_ini_np = onp.asarray(grad_phi_ini_grid_cpu)
        grad_inv_mu2_np = onp.asarray(grad_inv_mu2_grid_cpu)
    onp.savez(cache_path, q_grid=q_grid_np, grad_phi_ini_grid=grad_phi_ini_np,
             grad_inv_mu2_grid=grad_inv_mu2_np)
    print(f"    ... cached to {cache_path}")

    gpu = jax.devices("gpu")[0]
    q_grid = jax.device_put(jnp.asarray(q_grid_np), gpu)
    grad_phi_ini_grid = jax.device_put(jnp.asarray(grad_phi_ini_np), gpu)
    grad_inv_mu2_grid = jax.device_put(jnp.asarray(grad_inv_mu2_np), gpu)
    cosmo = cheap_cosmo(float(bwt.BOXSIZE_SUPER))
    return cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid


def run_config(res_super, boxsize_super, tag, free_ic_during_mono=False,
               chunk_size_local=None, chunk_size_full=None, free_ic_during_chunks=False,
               apply_zero_mode_projection=True, m_substep_multiplier=1, m_extra_time_multiplier=1,
               tidal_smoothing_scale=None, oracle_phi_tag=None, precomputed_ghost_tag=None):
    assert res_super % N_CHUNKS_PER_AXIS == 0
    res_sub_core = res_super // N_CHUNKS_PER_AXIS
    dx = boxsize_super / res_super
    buf_cells = int(round(B_MPC / dx))
    near_seam_cells = max(1, int(round(NEAR_SEAM_MPC / dx)))
    interior_margin_cells = max(near_seam_cells + 1, int(round(INTERIOR_MARGIN_MPC / dx)))

    bwt.RES_SUPER = res_super
    bwt.BOXSIZE_SUPER = boxsize_super
    bwt.RES_SUB_CORE = res_sub_core
    bwt.DX = dx
    bwt.LO_CORE = (res_super - res_sub_core) // 2
    bwt.HI_CORE = bwt.LO_CORE + res_sub_core

    t0 = time.time()
    print(f"=== [{tag}] res_super={res_super} boxsize_super={boxsize_super} dx={dx:.4f} "
         f"res_sub_core={res_sub_core} buf_cells={buf_cells} near_seam_cells={near_seam_cells} "
         f"interior_margin_cells={interior_margin_cells} ===")

    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = build_super_box_cached(tag)
    print(f"    ... IC build/load {time.time()-t0:.1f}s")

    tm = time.time()
    mono_cache = CACHE_DIR / f"mono_{tag}.npy"
    if mono_cache.exists():
        print(f"=== [{tag}] monolithic reference: loading cache {mono_cache} ===")
        delta_mono = onp.load(mono_cache)
    else:
        print(f"=== [{tag}] monolithic reference ===")
        if free_ic_during_mono:
            # At res_super=512, `run_reference_super`'s own internal `.reshape(-1,3)` allocates a
            # SEPARATE ~3.2GB buffer per kernel array rather than aliasing (confirmed empirically
            # this session: JAX reshape is not a view here) -- so the grid-shaped copies below
            # (needed again for the chunk loop) and their flat copies (needed for the dynamics
            # call) are simultaneously live for the whole ~6-step monolithic run, on this session's
            # 40GB-A100-only node close enough to that ceiling that it's the difference between
            # fitting and OOMing (no larger single-GPU option exists on this cluster). Move the
            # grid-shaped copies to host, upload ALREADY-flat versions instead (confirmed
            # empirically: reshape-to-identical-shape IS a true no-op, same buffer, zero extra
            # memory) so only ONE ~9.7GB copy is GPU-resident during the call, then restore the
            # grid-shaped GPU copies from the same host arrays afterward for the chunk loop
            # (bit-identical, no LPT recompute). Off by default -- 128/256 never needed this.
            q_grid_cpu = onp.asarray(q_grid)
            grad_phi_ini_grid_cpu = onp.asarray(grad_phi_ini_grid)
            grad_inv_mu2_grid_cpu = onp.asarray(grad_inv_mu2_grid)
            del q_grid, grad_phi_ini_grid, grad_inv_mu2_grid
            gc.collect()
            jax.clear_caches()
            gpu = jax.devices("gpu")[0]
            q_flat = jax.device_put(jnp.asarray(q_grid_cpu.reshape(-1, 3)), gpu)
            grad_phi_ini_flat = jax.device_put(jnp.asarray(grad_phi_ini_grid_cpu.reshape(-1, 3)), gpu)
            grad_inv_mu2_flat = jax.device_put(jnp.asarray(grad_inv_mu2_grid_cpu.reshape(-1, 3)), gpu)
            pos_super, n_part_super = bwt.run_reference_super(cosmo, q_flat, grad_phi_ini_flat, grad_inv_mu2_flat)
            del q_flat, grad_phi_ini_flat, grad_inv_mu2_flat
            gc.collect()
            jax.clear_caches()
            q_grid = jax.device_put(jnp.asarray(q_grid_cpu), gpu)
            grad_phi_ini_grid = jax.device_put(jnp.asarray(grad_phi_ini_grid_cpu), gpu)
            grad_inv_mu2_grid = jax.device_put(jnp.asarray(grad_inv_mu2_grid_cpu), gpu)
            del q_grid_cpu, grad_phi_ini_grid_cpu, grad_inv_mu2_grid_cpu
        else:
            pos_super, n_part_super = bwt.run_reference_super(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid)
        mesh_super = jnp.zeros((res_super,) * 3, dtype=jnp.float64)
        delta_mono = onp.asarray(scatter(mesh_super, pos_super, n_part_super, res_super, boxsize_super,
                                         dtype_num=64, worder=2))
        onp.save(mono_cache, delta_mono)
        del pos_super
        gc.collect()
        jax.clear_caches()
    print(f"    ... {time.time()-tm:.1f}s")

    chunk_specs = []
    for ix in range(N_CHUNKS_PER_AXIS):
        for iy in range(N_CHUNKS_PER_AXIS):
            for iz in range(N_CHUNKS_PER_AXIS):
                lo_x, hi_x, lo_y, hi_y, lo_z, hi_z = chunk_bounds(res_sub_core, ix, iy, iz)
                chunk_specs.append((ix, iy, iz, lo_x - buf_cells, hi_x + buf_cells,
                                   lo_y - buf_cells, hi_y + buf_cells, lo_z - buf_cells, hi_z + buf_cells))

    q_full_flat = gp_full_flat = gm_full_flat = None
    local_extracts_cpu = {}
    if free_ic_during_chunks and not all(
            (CACHE_DIR / f"chunk_{tag}_{ix}{iy}{iz}.npy").exists() for ix, iy, iz, *_ in chunk_specs):
        # Same duplication problem as `free_ic_during_mono`, but INSIDE each chunk's own dynamics
        # call: `extract_cube_general` needs q_grid/grad_phi_ini_grid/grad_inv_mu2_grid GRID-
        # SHAPED, while the per-step full-superbox ghost scatter needs them FLAT -- both were
        # built from the SAME grid-shaped parameters inside one call, so both (~19GB combined at
        # res_super=512) were simultaneously GPU-resident, still enough to OOM a 40GB A100 even
        # after chunking scatter/gather and hoisting the per-step reshape (both already fixed this
        # session). Extract every chunk's own (small) local kernels FIRST while the grid-shaped
        # copies are still resident, cache each to host immediately (not held on GPU
        # simultaneously), THEN free the grid-shaped copies and build flat full-box versions ONCE
        # (identical across every chunk) -- so during the actual per-chunk DYNAMICS, only ONE of
        # {grid-shaped, flat} is ever GPU-resident, never both. Off by default -- 128/256 never
        # needed this.
        print(f"=== [{tag}] extracting local kernels for {len(chunk_specs)} chunks before freeing "
             f"grid-shaped IC ===")
        for ix, iy, iz, lx, hx, ly, hy, lz, hz in chunk_specs:
            if (CACHE_DIR / f"chunk_{tag}_{ix}{iy}{iz}.npy").exists():
                continue
            q_l, gp_l, gm_l = extract_cube_general(
                q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lx, hx, ly, hy, lz, hz)
            local_extracts_cpu[(ix, iy, iz)] = (onp.asarray(q_l), onp.asarray(gp_l), onp.asarray(gm_l))
        q_grid_cpu = onp.asarray(q_grid)
        grad_phi_ini_grid_cpu = onp.asarray(grad_phi_ini_grid)
        grad_inv_mu2_grid_cpu = onp.asarray(grad_inv_mu2_grid)
        del q_grid, grad_phi_ini_grid, grad_inv_mu2_grid
        gc.collect()
        jax.clear_caches()
        gpu = jax.devices("gpu")[0]
        q_full_flat = jax.device_put(jnp.asarray(q_grid_cpu.reshape(-1, 3)), gpu)
        gp_full_flat = jax.device_put(jnp.asarray(grad_phi_ini_grid_cpu.reshape(-1, 3)), gpu)
        gm_full_flat = jax.device_put(jnp.asarray(grad_inv_mu2_grid_cpu.reshape(-1, 3)), gpu)
        del q_grid_cpu, grad_phi_ini_grid_cpu, grad_inv_mu2_grid_cpu

        if precomputed_ghost_tag is not None:
            # Speed optimization (this session): build the 2LPT ghost potential ONCE per step,
            # shared across all 8 chunks, instead of each chunk redundantly recomputing the SAME
            # full-superbox 2LPT scatter + FFT-Poisson solve (~27% of a chunk's own total time,
            # `profile_chunk_timing_breakdown.py`). Uses the SAME flat kernels just built above.
            build_2lpt_ghost_history.build_and_cache_2lpt_ghost_history(
                precomputed_ghost_tag, cosmo, q_full_flat, gp_full_flat, gm_full_flat,
                boxsize_super, res_super, bwt.A_INI, bwt.A_END, bwt.N_P,
                chunk_size_full=chunk_size_full)

    assembled = onp.zeros((res_super,) * 3)
    for ix, iy, iz, lo_x_b, hi_x_b, lo_y_b, hi_y_b, lo_z_b, hi_z_b in chunk_specs:
        tc = time.time()
        chunk_cache = CACHE_DIR / f"chunk_{tag}_{ix}{iy}{iz}.npy"
        lo_x, hi_x, lo_y, hi_y, lo_z, hi_z = chunk_bounds(res_sub_core, ix, iy, iz)
        if chunk_cache.exists():
            delta_c_core = onp.load(chunk_cache)
            print(f"=== [{tag}] chunk ({ix},{iy},{iz}): loaded cache, {time.time()-tc:.1f}s ===")
        else:
            if free_ic_during_chunks:
                gpu = jax.devices("gpu")[0]
                q_l_cpu, gp_l_cpu, gm_l_cpu = local_extracts_cpu[(ix, iy, iz)]
                q_l = jax.device_put(jnp.asarray(q_l_cpu), gpu)
                gp_l = jax.device_put(jnp.asarray(gp_l_cpu), gpu)
                gm_l = jax.device_put(jnp.asarray(gm_l_cpu), gpu)
                res_local_this = hi_x_b - lo_x_b
                pos_c, n_part_c, boxsize_c, res_c = run_chunk_prextracted(
                    cosmo, q_l, gp_l, gm_l, q_full_flat, gp_full_flat, gm_full_flat,
                    res_local_this, res_super, lo_x_b, hi_x_b, lo_y_b, hi_y_b, lo_z_b, hi_z_b,
                    use_checkpoint=True, chunk_size_local=chunk_size_local, chunk_size_full=chunk_size_full,
                    apply_zero_mode_projection=apply_zero_mode_projection,
                    m_substep_multiplier=m_substep_multiplier,
                    m_extra_time_multiplier=m_extra_time_multiplier,
                    tidal_smoothing_scale=tidal_smoothing_scale,
                    oracle_phi_tag=oracle_phi_tag, precomputed_ghost_tag=precomputed_ghost_tag)
                del q_l, gp_l, gm_l
            else:
                pos_c, n_part_c, boxsize_c, res_c = run_chunk(
                    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid,
                    lo_x_b, hi_x_b, lo_y_b, hi_y_b, lo_z_b, hi_z_b, use_checkpoint=True,
                    chunk_size_local=chunk_size_local, chunk_size_full=chunk_size_full,
                    apply_zero_mode_projection=apply_zero_mode_projection,
                    m_substep_multiplier=m_substep_multiplier,
                    m_extra_time_multiplier=m_extra_time_multiplier,
                    tidal_smoothing_scale=tidal_smoothing_scale,
                    oracle_phi_tag=oracle_phi_tag, precomputed_ghost_tag=precomputed_ghost_tag)
            mesh_c = jnp.zeros((res_c,) * 3, dtype=jnp.float64)
            delta_c_full = onp.asarray(scatter(mesh_c, pos_c, n_part_c, res_c, boxsize_c,
                                               dtype_num=64, worder=2))
            b = buf_cells
            delta_c_core = delta_c_full[b:b + res_sub_core, b:b + res_sub_core, b:b + res_sub_core]
            onp.save(chunk_cache, delta_c_core)
            print(f"=== [{tag}] chunk ({ix},{iy},{iz}) done, {time.time()-tc:.1f}s ===")
            del pos_c, delta_c_full
            gc.collect()
        assembled[lo_x:hi_x, lo_y:hi_y, lo_z:hi_z] = delta_c_core

    rel_rms = float(onp.linalg.norm(assembled - delta_mono) / onp.linalg.norm(delta_mono))

    rows = kbinned_diagnostics(assembled, delta_mono, boxsize_super, res_super, K_SCIENCE_MAX, B_MPC, n_bins=16)
    max_1mr = max(r["one_minus_r"] for r in rows)
    max_ampdev = max(abs(r["amp_ratio"] - 1) for r in rows)

    resid = assembled - delta_mono
    ax = onp.arange(res_super)
    seam_planes = [res_sub_core - 1, res_sub_core]
    d0 = onp.minimum(onp.abs(ax - seam_planes[0]), onp.abs(ax - seam_planes[1]))
    dist_to_seam_x = d0[:, None, None]
    dist_to_seam_y = d0[None, :, None]
    dist_to_seam_z = d0[None, None, :]
    min_dist = onp.minimum(onp.minimum(dist_to_seam_x, dist_to_seam_y), dist_to_seam_z)
    near_seam_mask = min_dist <= near_seam_cells
    deep_interior_mask = min_dist >= interior_margin_cells

    rms_near_seam = float(onp.sqrt(onp.mean(resid[near_seam_mask] ** 2)))
    rms_deep_interior = float(onp.sqrt(onp.mean(resid[deep_interior_mask] ** 2)))
    rms_overall = float(onp.sqrt(onp.mean(resid ** 2)))
    seam_ratio = rms_near_seam / rms_deep_interior

    fresid = onp.fft.fftn(resid)
    kfreq = onp.fft.fftfreq(res_super, d=dx) * 2 * onp.pi
    kx, ky, kz = onp.meshgrid(kfreq, kfreq, kfreq, indexing="ij")
    k_mag = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    power = onp.abs(fresid) ** 2
    k_f_super = 2 * onp.pi / boxsize_super
    n_max = int(K_SCIENCE_MAX / k_f_super) + 1
    comb_rows = []
    for n in range(1, n_max + 1):
        k_target = n * k_f_super
        shell = (k_mag >= k_target - 0.3 * k_f_super) & (k_mag < k_target + 0.3 * k_f_super)
        if shell.sum() == 0:
            continue
        comb_rows.append({"n": n, "mean_power": float(power[shell].mean())})
    even_powers = [r["mean_power"] for r in comb_rows if r["n"] % 2 == 0]
    odd_powers = [r["mean_power"] for r in comb_rows if r["n"] % 2 == 1]
    even_odd_ratio = float(onp.mean(even_powers) / onp.mean(odd_powers)) if odd_powers and even_powers else None

    result = {
        "tag": tag, "res_super": res_super, "boxsize_super": boxsize_super, "dx": dx,
        "res_sub_core": res_sub_core, "buf_cells": buf_cells,
        "near_seam_cells": near_seam_cells, "interior_margin_cells": interior_margin_cells,
        "rel_rms": rel_rms, "max_1mr_science_band": max_1mr, "max_ampdev_science_band": max_ampdev,
        "rms_near_seam": rms_near_seam, "rms_deep_interior": rms_deep_interior,
        "rms_overall": rms_overall, "seam_ratio": seam_ratio,
        "even_odd_power_ratio": even_odd_ratio, "wall_time_s": time.time() - t0,
    }
    print(json.dumps(result, indent=2))
    with open(RESULTS_DIR / f"multi_chunk_resolution_scan_{tag}.json", "w") as f:
        json.dump(result, f, indent=2)

    # q_grid/grad_phi_ini_grid/grad_inv_mu2_grid are already gone (never restored) when
    # free_ic_during_chunks freed them for the last time -- no explicit del needed for those (or
    # q_full_flat/gp_full_flat/gm_full_flat): the frame is about to be destroyed on return, which
    # dereferences every local regardless; gc.collect()+clear_caches() below is what actually
    # matters for reclaiming GPU memory before this function's caller runs the next resolution.
    del cosmo, delta_mono, assembled
    gc.collect()
    jax.clear_caches()
    return result


if __name__ == "__main__":
    res_targets = [int(a) for a in sys.argv[1:]] or [128, 256, 512]
    results = []
    for res_target in res_targets:
        results.append(run_config(res_target, BOXSIZE_TARGET, tag=f"{res_target}"))

    print("\n=== SUMMARY ===")
    print(f"{'res':>6} {'rel_rms':>10} {'max(1-r)':>10} {'max|amp-1|':>12} {'seam_ratio':>11} {'even/odd':>10} {'wall_s':>8}")
    for r in results:
        print(f"{r['res_super']:>6} {r['rel_rms']:>10.4f} {r['max_1mr_science_band']:>10.5f} "
             f"{r['max_ampdev_science_band']:>12.5f} {r['seam_ratio']:>11.3f} "
             f"{(r['even_odd_power_ratio'] or float('nan')):>10.3f} {r['wall_time_s']:>8.1f}")
