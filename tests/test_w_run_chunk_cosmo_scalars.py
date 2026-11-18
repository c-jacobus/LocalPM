"""Gate W-cosmo -- `run_chunk(..., cosmo_scalars=)`: the cosmology as DATA (REALISTIC_HALO_MODEL.md 7.27).

  W1  at the same cosmology, `cosmo_scalars = chunked.cosmo_step_scalars(cosmo, a_ini, schedule)` reproduces the
      default path (`schedule` alone) to roundoff -- with and without the shell (2LPT inflow) and the growth-scaled
      warm start, the two places the default path reads the cosmology tables per step.
  W2  under `jax.jit` with the table as an ARGUMENT, a different cosmology (Omega_m +- 0.02 at fixed sigma_8) changes
      the answer and does NOT recompile (one cache entry for two cosmologies) -- the property a joint (Omega_m,
      phases) sampler needs.
  W3  the shell / inflow path with the table matches the default path at that cosmology too.

Run: pytest tests/test_w_run_chunk_cosmo_scalars.py -q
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
BASE = dict(Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)
OM0 = 0.3085
A_INI, CS, N_P = 1.0 / 50.0, 1.0, 3
RES_L, BOX_L = 16, 100.0
RES_G, BOX_G = 16, 100.0
DX_L, DX_G = BOX_L / RES_L, BOX_G / RES_G


def cosmo_of(om):
    kw = dict(BASE, Omega_c=om - BASE["Omega_b"])
    return DiscoDJ(dim=3, res=4, boxsize=BOX_G, cosmo=kw, precision="double").with_timetables().cosmo


@pytest.fixture(scope="module")
def setup():
    c = jnp.arange(RES_L, dtype=jnp.float64) * DX_L
    q = jnp.stack(jnp.meshgrid(c, c, c, indexing="ij"), axis=-1).reshape(-1, 3)
    rng = onp.random.default_rng(3)
    gp = jnp.asarray(rng.normal(size=q.shape) * 0.05)
    gm = jnp.asarray(rng.normal(size=q.shape) * 0.01)
    cos0 = cosmo_of(OM0)
    sched0 = bullfrog.resolve(cos0, A_INI, 1.0, N_P, DX_L, CS)
    return q, gp, gm, cos0, sched0


def _call(setup, cosmo, sched, csc, shell, ws):
    q, gp, gm = setup[:3]
    return chunked.run_chunk(
        cosmo, q, gp, gm, q, gp, gm,
        RES_L, BOX_L, DX_L, RES_G, BOX_G, DX_G,
        0, RES_L, 0, RES_L, 0, RES_L,
        A_INI, 1.0, N_P, cs=CS, shell_width=shell,
        apply_correction=False, warmstart_step0=0, warmstart_per_step=0,
        warm_start_predictor="growth_scaled" if ws else None,
        use_checkpoint=False, schedule=sched, cosmo_scalars=csc, return_momentum=True)


@pytest.mark.parametrize("shell,ws", [(0, False), (3, True)])
def test_w1_table_reproduces_default(setup, shell, ws):
    cos0, sched0 = setup[3], setup[4]
    a = _call(setup, cos0, sched0, None, shell, ws)
    tab = {k: jnp.asarray(v) for k, v in chunked.cosmo_step_scalars(cos0, A_INI, sched0).items()}
    b = _call(setup, cos0, sched0, tab, shell, ws)
    for i in (0, 4):
        rel = float(jnp.max(jnp.abs(a[i] - b[i])) / jnp.max(jnp.abs(a[i])))
        # roundoff only: the table enters as float64 ARRAYS, the default path as Python floats (different fusion /
        # operation order); measured 2.4e-13 on the momenta after 3 steps
        assert rel < 1e-11, f"shell {shell} ws {ws} output {i}: table vs default {rel:.3e}"


def test_w2_jit_no_recompile_and_cosmology_matters(setup):
    q, gp, gm, cos0, sched0 = setup
    rows = {}

    @jax.jit
    def f(tab):
        return chunked.run_chunk(
            cos0, q, gp, gm, q, gp, gm, RES_L, BOX_L, DX_L, RES_G, BOX_G, DX_G, 0, RES_L, 0, RES_L, 0, RES_L,
            A_INI, 1.0, N_P, cs=CS, shell_width=3, apply_correction=False, warmstart_step0=0, warmstart_per_step=0,
            warm_start_predictor="growth_scaled", use_checkpoint=True, schedule=sched0, cosmo_scalars=tab,
            return_momentum=True)[0]
    outs = {}
    for om in (OM0 - 0.02, OM0 + 0.02):
        co = cosmo_of(om)
        sc = bullfrog.resolve(co, A_INI, 1.0, N_P, DX_L, CS)
        # the sampler holds the substep COUNTS at the fiducial (static shapes) and keeps each step's elapsed time
        import dataclasses
        sc = dataclasses.replace(sc, m_n=sched0.m_n,
                                 deta_n=tuple(m * d / m0 for m, d, m0 in zip(sc.m_n, sc.deta_n, sched0.m_n)))
        tab = {k: jnp.asarray(v) for k, v in chunked.cosmo_step_scalars(co, A_INI, sc).items()}
        outs[om] = f(tab)
        # reference: the default path at THIS cosmology with sched0's substep counts but this cosmology's deta
        ref = _call(setup, co, sc, None, 3, True)[0]
        rows[om] = float(jnp.max(jnp.abs(outs[om] - ref)) / jnp.max(jnp.abs(ref)))
    n_cache = f._cache_size()
    diff = float(jnp.max(jnp.abs(outs[OM0 - 0.02] - outs[OM0 + 0.02])))
    rec = dict(n_compiles=int(n_cache), max_pos_diff_between_cosmologies=diff, rel_vs_default_same_cosmology=rows)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gate_w_run_chunk_cosmo_scalars.json").write_text(json.dumps(rec, indent=1))
    assert n_cache == 1, f"recompiled: {n_cache} cache entries for two cosmologies"
    assert len(rows) == 2
    assert diff > 1e-6, "the cosmology table had no effect"
    for om, r in rows.items():
        assert r < 1e-11, f"Omega_m {om}: jit table vs default path {r:.3e}"
