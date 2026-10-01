"""PROMOTED into `hyppm/chunked.py` (per explicit user instruction: "validate the chunking
methodology and promote to main"). This file now re-exports `hyppm.chunked`'s own
`run_chunk`/`fine_range_to_coarse_idx`/`fine_single_to_coarse_idx`/`chunked_ghost_density`
instead of keeping a second, driftable copy of the implementation -- existing scripts/CLI
harnesses that `import chunked_core` (this file's own `__main__` regression block included)
continue to work unchanged.

Original consolidation note (see RESULTS.md for the full validation account, kept here for
history): this merged three previously-independent, drifted implementations of "one BullFrog
step of the open-boundary/buffer/ghost architecture" -- `checkpointed_multi_chunk.py`'s
`_run_open_buffered_subbox_core` (real `jax.checkpoint`, `apply_zero_mode_projection`,
`m_substep_multiplier`/`m_extra_time_multiplier`), `abacus_openboundary_inflow_core.py`
(particle-inflow BC, `chunked_ghost_density`, per-axis general bounds -- but, despite its name,
no actual `jax.checkpoint` anywhere), and `abacus_gpc_ghost_decoupled_core.py`/
`_checkpointed.py` (ghost-mesh-decoupling, cubic-only bounds). None was a superset of the
others; `hyppm.chunked.run_chunk` is. See `hyppm/chunked.py`'s own module docstring for the full
architecture description and what was deliberately NOT ported (`oracle_phi_tag`/
`precomputed_ghost_tag`/`tidal_smoothing_scale`, all still available unmodified in
`checkpointed_multi_chunk.py`).
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.chunked import (fine_range_to_coarse_idx, fine_single_to_coarse_idx,
                           chunked_ghost_density, run_chunk)

__all__ = ["fine_range_to_coarse_idx", "fine_single_to_coarse_idx", "chunked_ghost_density",
          "run_chunk"]


if __name__ == "__main__":
    import sys
    from discodj import DiscoDJ
    from abacus_ic_recovery_test import patch_abacus_cosmology, ABACUS_COSMO_KWARGS

    RES_TEST = int(sys.argv[1]) if len(sys.argv) > 1 else 144
    BUF_TEST = 30
    RES_LOCAL_TEST = RES_TEST + 2 * BUF_TEST
    BOXSIZE_TOTAL = 2000.0
    RES_GHOST_TEST = int(sys.argv[2]) if len(sys.argv) > 2 else 144
    DX_GHOST_TEST = BOXSIZE_TOTAL / RES_GHOST_TEST
    _ghost_factor_test = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    DX_LOCAL_TEST = DX_GHOST_TEST / _ghost_factor_test
    BOXSIZE_LOCAL_TEST = RES_LOCAL_TEST * DX_LOCAL_TEST

    print(f"=== chunked_core.run_chunk (== hyppm.chunked.run_chunk): regression vs "
         f"abacus_gpc_ghost_decoupled_{{core,checkpointed}}.py, RES_TEST={RES_TEST} "
         f"(RES_LOCAL={RES_LOCAL_TEST}), RES_GHOST={RES_GHOST_TEST} ===", flush=True)
    t0 = time.time()
    patch_abacus_cosmology()
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_TOTAL, cosmo=ABACUS_COSMO_KWARGS,
                     precision="double").with_timetables().cosmo)

    key = jax.random.PRNGKey(0)
    k1, k2 = jax.random.split(key)
    q_local = jnp.asarray(onp.asarray(
        DiscoDJ(dim=3, res=RES_LOCAL_TEST, boxsize=BOXSIZE_LOCAL_TEST, cosmo=ABACUS_COSMO_KWARGS,
               precision="double").q).reshape(-1, 3), dtype=jnp.float64)
    gp_local = jax.random.normal(k1, q_local.shape, dtype=jnp.float64) * 0.05
    gm_local = jnp.zeros_like(gp_local)

    q_ghost = jnp.asarray(onp.asarray(
        DiscoDJ(dim=3, res=RES_GHOST_TEST, boxsize=BOXSIZE_TOTAL, cosmo=ABACUS_COSMO_KWARGS,
               precision="double").q).reshape(-1, 3), dtype=jnp.float64)
    gp_ghost = jax.random.normal(k2, q_ghost.shape, dtype=jnp.float64) * 0.05
    gm_ghost = jnp.zeros_like(gp_ghost)

    import os
    chunk_size_local = int(os.environ.get("CHUNK_SIZE_LOCAL", "0")) or None
    chunk_size_ghost = int(os.environ.get("CHUNK_SIZE_GHOST", "0")) or None
    n_chunks_ghost = int(os.environ.get("N_CHUNKS_GHOST", "1"))
    common = dict(res_local=RES_LOCAL_TEST, boxsize_local=BOXSIZE_LOCAL_TEST, dx_local=DX_LOCAL_TEST,
                 res_ghost=RES_GHOST_TEST, boxsize_ghost=BOXSIZE_TOTAL, dx_ghost=DX_GHOST_TEST,
                 lo_x=-BUF_TEST, hi_x=RES_TEST + BUF_TEST,
                 lo_y=-BUF_TEST, hi_y=RES_TEST + BUF_TEST,
                 lo_z=-BUF_TEST, hi_z=RES_TEST + BUF_TEST,
                 a_ini=1.0 / 100.0, a_end=1.0 / 1.2, n_p=6, cs=1.0, shell_width=10,
                 chunk_size_local=chunk_size_local, chunk_size_ghost=chunk_size_ghost,
                 n_chunks_ghost=n_chunks_ghost,
                 apply_correction=True, warm_start_predictor="growth_scaled",
                 warmstart_step0=1000, warmstart_per_step=0)
    print(f"chunk_size_local={chunk_size_local}  chunk_size_ghost={chunk_size_ghost}  "
         f"n_chunks_ghost={n_chunks_ghost}", flush=True)

    print("--- regression: chunked_core.run_chunk (per-axis, use_checkpoint=False) vs "
         "abacus_gpc_ghost_decoupled_core.run_chunk_ghost_decoupled (cubic) ---", flush=True)
    from abacus_gpc_ghost_decoupled_core import run_chunk_ghost_decoupled
    old_common = dict(common)
    lo_x = old_common.pop("lo_x"); hi_x = old_common.pop("hi_x")
    old_common.pop("lo_y"); old_common.pop("hi_y"); old_common.pop("lo_z"); old_common.pop("hi_z")
    t1 = time.time()
    pos_old, _, _, _ = run_chunk_ghost_decoupled(cosmo, q_local, gp_local, gm_local, q_ghost,
                                                 gp_ghost, gm_ghost, lo_fine=lo_x, hi_fine=hi_x,
                                                 **old_common)
    print(f"old core (uncheckpointed): {time.time()-t1:.1f}s", flush=True)
    t1 = time.time()
    pos_new_nock, _, _, _ = run_chunk(cosmo, q_local, gp_local, gm_local, q_ghost, gp_ghost,
                                      gm_ghost, use_checkpoint=False, **common)
    print(f"new core (use_checkpoint=False): {time.time()-t1:.1f}s", flush=True)
    rel_old = float(jnp.linalg.norm(pos_new_nock - pos_old) / jnp.linalg.norm(pos_old))
    print(f"rel diff (new vs old core, cubic case): {rel_old:.3e}", flush=True)
    assert rel_old < 1e-10, "MISMATCH vs abacus_gpc_ghost_decoupled_core -- merge introduced a bug!"
    print("PASS: new core reproduces the old (cubic) core exactly.", flush=True)

    print("\n--- checkpointed forward vs uncheckpointed forward (new core, per-axis) ---",
         flush=True)
    t1 = time.time()
    pos_ck, _, _, _ = run_chunk(cosmo, q_local, gp_local, gm_local, q_ghost, gp_ghost, gm_ghost,
                                use_checkpoint=True, **common)
    print(f"checkpointed forward: {time.time()-t1:.1f}s", flush=True)
    rel_ck = float(jnp.linalg.norm(pos_ck - pos_new_nock) / jnp.linalg.norm(pos_new_nock))
    print(f"rel diff (checkpointed vs uncheckpointed, new core): {rel_ck:.3e}", flush=True)
    assert rel_ck < 1e-10, "checkpointed new core does NOT match its own uncheckpointed forward!"
    print("PASS.", flush=True)

    print("\n--- gradient feasibility test (new core) ---", flush=True)
    def loss(gp_local_):
        x_final, n_part, _, _ = run_chunk(cosmo, q_local, gp_local_, gm_local, q_ghost, gp_ghost,
                                          gm_ghost, use_checkpoint=True, **common)
        return 0.5 * jnp.sum(x_final ** 2)

    t1 = time.time()
    g = jax.grad(loss)(gp_local)
    g.block_until_ready()
    print(f"jax.grad(loss)(gp_local) succeeded: {time.time()-t1:.1f}s  "
         f"grad norm={float(jnp.linalg.norm(g)):.4e}", flush=True)

    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)
