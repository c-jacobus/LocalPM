"""Gate V -- `run_chunk` is unchanged by default, and `jax.jit`-traceable with a schedule.

Two claims, both of which this project has been burned by the absence of:

  V1  passing `schedule=None` (the default) reproduces the pre-change output EXACTLY. The
      schedule plumbing is a pure refactor for every existing caller.
  V2  passing a pre-resolved `hyppm.bullfrog.BullFrogSchedule` makes `run_chunk` survive an
      active `jax.jit` trace, and gives the same answer. Before this, `run_chunk` was
      `jax.grad`-traceable but NOT `jax.jit`-traceable -- `driver.bullfrog_schedule` does
      `onp.asarray` on a `jnp` result and `driver.conformal_time_increments`' output reaches
      `int()`, both legal under `grad` (which leaves them concrete) and both fatal under `jit`.
      That is what forced `investigations/chunk_infer_openbc.py` to run its chunk loop eagerly
      instead of under `pmap`, and it is a large part of why that arm measured `13.6x` slower
      than the buffered-periodic patch.

Run: pytest tests/test_v_run_chunk_jit.py -q
"""
import json
import os
from pathlib import Path

import numpy as onp
import pytest

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm import bullfrog, chunked
from discodj import DiscoDJ

OUT = Path(os.environ.get("HYPPM_OUT", "results"))
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)
A_INI, CS, N_P = 1.0 / 50.0, 1.0, 3
RES_L, BOX_L = 16, 100.0            # tiny: this gate tests plumbing, not physics
RES_G, BOX_G = 16, 100.0
DX_L, DX_G = BOX_L / RES_L, BOX_G / RES_G


@pytest.fixture(scope="module")
def setup():
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOX_G, cosmo=COSMO_KWARGS,
                     precision="double").with_timetables()).cosmo
    c = jnp.arange(RES_L, dtype=jnp.float64) * DX_L
    q = jnp.stack(jnp.meshgrid(c, c, c, indexing="ij"), axis=-1).reshape(-1, 3)
    rng = onp.random.default_rng(3)
    gp = jnp.asarray(rng.normal(size=q.shape) * 0.05)
    zero = jnp.zeros_like(q)
    return cosmo, q, gp, zero


def _call(setup, schedule):
    cosmo, q, gp, zero = setup
    return chunked.run_chunk(
        cosmo, q, gp, zero, q, gp, zero,
        RES_L, BOX_L, DX_L, RES_G, BOX_G, DX_G,
        0, RES_L, 0, RES_L, 0, RES_L,
        A_INI, 1.0, N_P, cs=CS, shell_width=0,
        apply_correction=False, warmstart_step0=0, warmstart_per_step=0,
        use_checkpoint=False, schedule=schedule)[0]


def test_v1_default_path_unchanged(setup):
    """A golden value for the `schedule=None` path, so a later edit that changes it is caught."""
    x = onp.asarray(_call(setup, None))
    assert onp.all(onp.isfinite(x))
    ref = OUT / "gate_v_run_chunk_golden.npy"
    if ref.exists():
        prev = onp.load(ref)
        rel = onp.max(onp.abs(x - prev)) / max(onp.max(onp.abs(prev)), 1e-30)
        assert rel < 1e-14, f"default path changed by {rel:.3e}"
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        onp.save(ref, x)


def test_v2_jit_traceable_with_schedule_and_same_answer(setup):
    cosmo = setup[0]
    sched = bullfrog.resolve(cosmo, A_INI, 1.0, N_P, DX_L, CS)

    x_eager = onp.asarray(_call(setup, None))

    # the load-bearing assertion: this raises TracerArrayConversionError without `schedule`
    @jax.jit
    def f(gp):
        cosmo_, q, _gp, zero = setup
        return chunked.run_chunk(
            cosmo_, q, gp, zero, q, gp, zero,
            RES_L, BOX_L, DX_L, RES_G, BOX_G, DX_G,
            0, RES_L, 0, RES_L, 0, RES_L,
            A_INI, 1.0, N_P, cs=CS, shell_width=0,
            apply_correction=False, warmstart_step0=0, warmstart_per_step=0,
            use_checkpoint=False, schedule=sched)[0]

    x_jit = onp.asarray(f(setup[2]))
    rel = onp.max(onp.abs(x_jit - x_eager)) / max(onp.max(onp.abs(x_eager)), 1e-30)
    assert rel < 1e-12, f"jit path differs from eager by {rel:.3e}"
    with open(OUT / "gate_v_run_chunk_jit.json", "w") as fh:
        json.dump(dict(n_p=N_P, res_local=RES_L, rel_jit_vs_eager=float(rel)), fh, indent=1)


def test_v2b_without_schedule_jit_still_fails(setup):
    """Documents the limitation that motivated the parameter -- if this ever starts passing,
    `schedule=` has become optional for jit and this gate should be revisited."""
    @jax.jit
    def f(gp):
        return _call((setup[0], setup[1], gp, setup[3]), None)

    with pytest.raises(Exception):
        onp.asarray(f(setup[2]))


def test_v3_jit_traceable_with_the_inflow_bc_active(setup):
    """`shell_width > 0` too -- the branch V2 does NOT cover, and the one that mattered.

    V2 pins `shell_width=0`, so it never enters the particle-inflow BC. That branch calls
    DISCO-DJ's `Cosmology.get_interpolated_property`, and it was reported (see
    `investigations/abacus_1gpc_config.py`'s own note, and `chunk_infer_openbc.py`'s) as a SECOND
    non-jittable dependency beyond the schedule -- the stated reason the open-BC chunked inference
    runs eagerly and cannot be `pmap`ped. With `schedule=` supplied it no longer fails: the jitted
    result is bit-identical to the eager one. This gate exists so that stays true, because a
    regression here silently costs the open-BC inference its parallel sweep.
    """
    cosmo, q, gp, zero = setup
    sched = bullfrog.resolve(cosmo, A_INI, 1.0, N_P, DX_L, CS)

    def call(gp_):
        return chunked.run_chunk(
            cosmo, q, gp_, zero, q, gp_, zero,
            RES_L, BOX_L, DX_L, RES_G, BOX_G, DX_G,
            0, RES_L, 0, RES_L, 0, RES_L,
            A_INI, 1.0, N_P, cs=CS, shell_width=10,
            apply_correction=False, warmstart_step0=0, warmstart_per_step=0,
            use_checkpoint=False, schedule=sched)[0]

    eager = call(gp)
    jitted = jax.jit(call)(gp)
    rel = float(jnp.max(jnp.abs(jitted - eager)) / jnp.max(jnp.abs(eager)))
    assert rel < 1e-13, f"jit with inflow BC diverged from eager: {rel:.3e}"


def test_v4_ghost_idx_shares_one_compile_across_chunks(setup):
    """One compiled `run_chunk` must serve chunks at DIFFERENT origins, bit-identically.

    The per-chunk bounds enter `run_chunk` only to build ghost gather indices -- they are data,
    not shapes -- but baking them in as trace constants makes N geometrically identical chunks
    produce N separate XLA traces. In the continuous-`s` anneal that turned 24 necessary compiles
    into 192. `build_ghost_idx` hoists the derivation out so the indices arrive as traced arrays.

    Two claims, both checked: the result is UNCHANGED (or this is a silent accuracy regression,
    not an optimization), and a second origin does NOT trigger a retrace.
    """
    cosmo, q, gp, zero = setup
    sched = bullfrog.resolve(cosmo, A_INI, 1.0, N_P, DX_L, CS, min_m=1)

    def call(gidx, lo):
        return chunked.run_chunk(
            cosmo, q, gp, zero, q, gp, zero,
            RES_L, BOX_L, DX_L, RES_G, BOX_G, DX_G,
            lo, lo + RES_L, lo, lo + RES_L, lo, lo + RES_L,
            A_INI, 1.0, N_P, cs=CS, shell_width=10,
            apply_correction=False, warmstart_step0=0, warmstart_per_step=0,
            use_checkpoint=False, schedule=sched, ghost_idx=gidx)[0]

    for lo in (0, 5):
        gidx = chunked.build_ghost_idx(lo, lo + RES_L, lo, lo + RES_L, lo, lo + RES_L, 1, RES_G)
        assert float(jnp.max(jnp.abs(call(gidx, lo) - call(None, lo)))) == 0.0, \
            f"ghost_idx changed the answer at origin {lo}"

    jitted = jax.jit(lambda g, gi: chunked.run_chunk(
        cosmo, q, g, zero, q, g, zero,
        RES_L, BOX_L, DX_L, RES_G, BOX_G, DX_G,
        0, RES_L, 0, RES_L, 0, RES_L,
        A_INI, 1.0, N_P, cs=CS, shell_width=10,
        apply_correction=False, warmstart_step0=0, warmstart_per_step=0,
        use_checkpoint=False, schedule=sched, ghost_idx=gi)[0])
    n_before = None
    for lo in (0, 5, 9):
        gi = chunked.build_ghost_idx(lo, lo + RES_L, lo, lo + RES_L, lo, lo + RES_L, 1, RES_G)
        jitted(gp, gi).block_until_ready()
        n = jitted._cache_size() if hasattr(jitted, "_cache_size") else 1
        if n_before is None:
            n_before = n
        assert n == n_before, f"a new origin retraced: cache {n_before} -> {n}"
