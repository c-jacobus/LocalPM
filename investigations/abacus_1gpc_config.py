"""Config + forward-model builder for a genuine 1 Gpc/h chunk with real open (aperiodic) boundary
conditions, real Abacus IC phases -- the production-scale successor to `hmc_chunked_no_bias.py`'s
own RES_CORE=144 (500 Mpc/h) config, per explicit user request to attempt a converging HMC chain
"using a single 1 Gpc chunk with aperiodic BCs".

RES_CORE=288 at Abacus's native dx=3.4722 Mpc/h (576=4*144=2*288, so 288*DX=1000.0 Mpc/h exactly,
same "no resampling needed" property `abacus_matched_ic_500mpc.py` already established for 144).
BUF_CELLS=30 (~104 Mpc/h, this project's own established buffer default) gives RES_LOCAL=348 --
just past the previously-measured res_core=256(fits)/320(fails) gradient-memory ceiling for
`hyppm.chunked.run_chunk` at a SAME-RESOLUTION ghost mesh (CLAUDE.md's "Memory-scaling sweep").
Per that same sweep's own recommendation ("ghost-mesh-decoupling ... holding res_ghost<=432-576
... supports arbitrarily large target volumes"), the ghost/boundary channel is sourced from a
factor-2 BLOCK-AVERAGED (`lightcone4_extract._block_average`, exact coarse-graining of the SAME
real Abacus realization, not an independent draw) decimation of the already-cached native
RES_SUPER=576 kernels (`abacus_matched_ic_500mpc_openboundary_full2000.build_full_kernels()`,
cache hit -- no expensive rebuild needed) down to RES_SUPER_GHOST=288, freeing the memory
headroom RES_LOCAL=348 needs.
"""
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ

from hyppm import forcesplit, kernelsplit
from hyppm.chunked import run_chunk
from discodj.core.scatter_and_gather import scatter

from abacus_matched_ic_500mpc import (COSMO_KWARGS, DX, RES_NATIVE_FULL, BOXSIZE_FULL, DENS_PATH,
                                      A_INI, Z_INIT)
from abacus_matched_ic_500mpc_openboundary_full2000 import build_full_kernels
from lightcone4_extract import _block_average
from hyppm.ic.local_2lpt import fft_2lpt

CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_1gpc_chunk")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

RES_CORE = 288
BUF_CELLS = 30
BOXSIZE_CORE = RES_CORE * DX  # 1000.0
RES_LOCAL = RES_CORE + 2 * BUF_CELLS  # 348
BOXSIZE_LOCAL = RES_LOCAL * DX

BOXSIZE_SUPER = BOXSIZE_FULL       # 2000.0
GHOST_DECIMATION_FACTOR = 2
RES_SUPER_GHOST = RES_NATIVE_FULL // GHOST_DECIMATION_FACTOR  # 288
DX_GHOST = BOXSIZE_SUPER / RES_SUPER_GHOST
N_CHUNKS_GHOST = 8

Z_FINAL_CHAIN = 0.2
A_END_CHAIN = 1.0 / (1.0 + Z_FINAL_CHAIN)
N_P = 2
N_LEAP = 3


def build_ghost_kernels(force=False):
    """Real-Abacus-phase ghost source at RES_SUPER_GHOST, via factor-2 block-average decimation of
    the already-cached native RES_SUPER=576 kernels -- exact coarse-graining of the SAME
    realization (not an independent lower-res draw), matching `lightcone4_extract`'s own established
    mechanism, just fed by real Abacus data instead of a synthetic IC."""
    out_path = CACHE_DIR / f"ghost_kernels_res{RES_SUPER_GHOST}_from{RES_NATIVE_FULL}.npz"
    if out_path.exists() and not force:
        d = onp.load(out_path)
        return d["q_ghost"], d["gp_ghost"], d["gm_ghost"]

    t0 = time.time()
    q_fine, gp_fine, gm_fine = build_full_kernels()  # cache hit expected (native full2000 build)
    print(f"[build_ghost_kernels] loaded fine (res={RES_NATIVE_FULL}) kernels, "
         f"{time.time()-t0:.1f}s", flush=True)

    q_ghost = _block_average(onp.asarray(q_fine, dtype=onp.float64), GHOST_DECIMATION_FACTOR)
    gp_ghost = _block_average(onp.asarray(gp_fine, dtype=onp.float64), GHOST_DECIMATION_FACTOR)
    gm_ghost = _block_average(onp.asarray(gm_fine, dtype=onp.float64), GHOST_DECIMATION_FACTOR)
    del q_fine, gp_fine, gm_fine
    print(f"[build_ghost_kernels] block-averaged {RES_NATIVE_FULL}->{RES_SUPER_GHOST} "
         f"(factor={GHOST_DECIMATION_FACTOR}), {time.time()-t0:.1f}s", flush=True)

    onp.savez(out_path, q_ghost=q_ghost.astype(onp.float32), gp_ghost=gp_ghost.astype(onp.float32),
             gm_ghost=gm_ghost.astype(onp.float32))
    print(f"[build_ghost_kernels] cached -> {out_path}", flush=True)
    return q_ghost, gp_ghost, gm_ghost


def load_true_local_density(force=False):
    """Real Abacus ic_dens_N576, cropped (periodic-wrap numpy indexing) to this config's own
    [-BUF_CELLS, RES_CORE+BUF_CELLS) local window -- mirrors `hmc_chunked_no_bias.
    load_true_local_density`, scaled up to RES_CORE=288/BUF_CELLS=30."""
    out_path = CACHE_DIR / f"delta_local_true_grown_res{RES_LOCAL}.npy"
    if out_path.exists() and not force:
        return onp.load(out_path)
    import asdf
    t0 = time.time()
    with asdf.open(DENS_PATH, lazy_load=False) as af:
        density_576 = onp.asarray(af.tree["data"]["density"], dtype=onp.float64)
    print(f"[load_true_local_density] loaded ic_dens_N576, {time.time()-t0:.1f}s", flush=True)
    lo, hi = -BUF_CELLS, RES_CORE + BUF_CELLS
    idx = onp.arange(lo, hi) % RES_NATIVE_FULL
    delta_local_grown = density_576[onp.ix_(idx, idx, idx)]
    onp.save(out_path, delta_local_grown)
    return delta_local_grown


def build_forward_model():
    """Everything needed to evaluate the forward model / true fields for this 1 Gpc/h config --
    mirrors `hmc_chunked_no_bias.build_forward_model`'s own structure exactly, so every downstream
    HMC/diagnostic script written against that convention transfers unchanged."""
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=COSMO_KWARGS, precision="double")
            .with_timetables().cosmo)
    D_i = float(forcesplit.growth_D(cosmo, A_INI))
    print(f"D_i = growth_D(a_ini={A_INI:.6e}) = {D_i:.6e}  (RES_CORE={RES_CORE}, "
         f"BOXSIZE_CORE={BOXSIZE_CORE:.2f}, RES_LOCAL={RES_LOCAL}, RES_SUPER_GHOST={RES_SUPER_GHOST})",
         flush=True)

    print("--- ghost kernels (decoupled, factor-2 block-average; cache hit expected) ---",
         flush=True)
    q_ghost, gp_ghost, gm_ghost = build_ghost_kernels()
    q_ghost = jnp.asarray(q_ghost, dtype=jnp.float64).reshape(-1, 3)
    gp_ghost = jnp.asarray(gp_ghost, dtype=jnp.float64).reshape(-1, 3)
    gm_ghost = jnp.asarray(gm_ghost, dtype=jnp.float64).reshape(-1, 3)

    print("--- true local IC (real Abacus ic_dens_N576 crop) ---", flush=True)
    delta_local_grown = load_true_local_density()
    delta_ini_true_bare = jnp.asarray(delta_local_grown / D_i, dtype=jnp.float64)
    q_local = jnp.asarray(onp.asarray(
        DiscoDJ(dim=3, res=RES_LOCAL, boxsize=BOXSIZE_LOCAL, cosmo=COSMO_KWARGS,
               precision="double").q), dtype=jnp.float64).reshape(-1, 3)

    def bare_delta_to_gp_gm(delta_bare):
        psi_1, _ = fft_2lpt(delta_bare, BOXSIZE_LOCAL, aliased=True)
        gp = psi_1.reshape(-1, 3)
        gm = jnp.zeros_like(gp)  # Zel'dovich-only, matching build_ghost_kernels' own convention
        return gp, gm

    # chunk_size_local: an OOM was observed in production (Fisher-mass-matrix calibration, several
    # forward() calls into the same process -- likely cumulative memory pressure, not a hard
    # per-call ceiling, since an isolated single-gradient smoke test at this exact resolution
    # succeeded) inside exactly the LOCAL gather() call this chunks. RES_LOCAL**3//8 is this
    # project's own established divisor (matches N_CHUNKS_GHOST's own per-chunk-count convention
    # elsewhere) -- real, established memory lever (CLAUDE.md's "chunk_size affects ONLY memory,
    # never speed" finding), not a new/untested one.
    chunk_size_local = RES_LOCAL ** 3 // 8
    chunk_size_ghost = RES_SUPER_GHOST ** 3 // 8
    run_chunk_kwargs = dict(
        res_local=RES_LOCAL, boxsize_local=BOXSIZE_LOCAL, dx_local=DX,
        res_ghost=RES_SUPER_GHOST, boxsize_ghost=BOXSIZE_SUPER, dx_ghost=DX_GHOST,
        lo_x=-BUF_CELLS, hi_x=RES_CORE + BUF_CELLS, lo_y=-BUF_CELLS, hi_y=RES_CORE + BUF_CELLS,
        lo_z=-BUF_CELLS, hi_z=RES_CORE + BUF_CELLS,
        a_ini=A_INI, a_end=A_END_CHAIN, n_p=N_P, cs=1.0, shell_width=10,
        chunk_size_local=chunk_size_local, chunk_size_ghost=chunk_size_ghost,
        n_chunks_ghost=N_CHUNKS_GHOST,
        apply_correction=True, warm_start_predictor="growth_scaled",
        warmstart_step0=1000, warmstart_per_step=0, use_checkpoint=True,
    )

    core_mask_3d = onp.zeros((RES_LOCAL,) * 3, dtype=bool)
    core_mask_3d[BUF_CELLS:BUF_CELLS + RES_CORE, BUF_CELLS:BUF_CELLS + RES_CORE,
                BUF_CELLS:BUF_CELLS + RES_CORE] = True
    core_mask_3d = jnp.asarray(core_mask_3d)

    # NOTE: `forward` is deliberately NOT jax.jit-wrapped. That was tried (per a suspected "fresh
    # closure per call never hits JAX's compile cache" mechanism behind a real, repeated OOM --
    # see ATLAS_WIENER_WARMSTART.md sec 9.5) and reverted: `run_chunk` has MULTIPLE genuinely
    # non-jittable internal dependencies -- `kernelsplit.refit_composite_ratio` (numpy/scipy,
    # worked around via `functools.lru_cache` + an eager pre-warm call, see that function's own
    # docstring) AND DISCO-DJ's own `Cosmology.get_interpolated_property` (hit next, inside the
    # particle-inflow-BC branch, `TracerArrayConversionError` again) -- `run_chunk` was simply
    # never designed to run inside an outer jit trace; every existing caller in this project
    # calls it eagerly. Fighting this by patching one non-jittable dependency at a time doesn't
    # converge. The OOM itself is instead worked around at the process level -- see
    # `hmc_1gpc_wf_warmstart.py`'s own per-iteration subprocess isolation.
    kernelsplit.refit_composite_ratio(RES_LOCAL, BOXSIZE_LOCAL)  # still worth pre-warming/caching
                                                                 # (real, standing inefficiency:
                                                                 # run_chunk recomputes this on
                                                                 # EVERY eager call otherwise too)

    def forward(gp, gm):
        pos_final, n_part, boxsize_local, res_local = run_chunk(cosmo, q_local, gp, gm, q_ghost,
                                                                 gp_ghost, gm_ghost,
                                                                 **run_chunk_kwargs)
        mesh0 = jnp.zeros((RES_LOCAL,) * 3, dtype=jnp.float64)
        return scatter(mesh0, pos_final, n_part, RES_LOCAL, BOXSIZE_LOCAL, dtype_num=64, worder=2)

    return dict(forward=forward, bare_delta_to_gp_gm=bare_delta_to_gp_gm, cosmo=cosmo, D_i=D_i,
               delta_ini_true_bare=delta_ini_true_bare, core_mask_3d=core_mask_3d)


if __name__ == "__main__":
    t0 = time.time()
    m = build_forward_model()
    forward, bare_delta_to_gp_gm = m["forward"], m["bare_delta_to_gp_gm"]
    delta_ini_true_bare = m["delta_ini_true_bare"]
    print(f"setup done, {time.time()-t0:.1f}s -- running one forward() smoke test", flush=True)
    gp_true, gm_true = bare_delta_to_gp_gm(delta_ini_true_bare)
    t1 = time.time()
    out = forward(gp_true, gm_true)
    out.block_until_ready()
    print(f"forward() smoke test OK, shape={out.shape}, {time.time()-t1:.1f}s", flush=True)
    print("DONE", flush=True)
