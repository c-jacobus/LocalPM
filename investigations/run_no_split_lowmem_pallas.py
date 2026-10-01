"""Wires the already-verified Pallas fused CIC gather into the LOW-MEMORY driver that actually
fits 512^3 particles, so the fused-gather lever can be measured at the configuration where it
matters.

Why this file exists rather than reusing `run_no_split_pallas_fused.py`: that one is a duplicate of
`run_no_split_production.py`, i.e. a MONOLITHIC `jax.jit` over the whole BullFrog loop, which does
not fit 512^3 particles at all (this project's own established finding). The configuration where
the fused gather can now matter -- `res_pm=320` with `512^3` particles, where SUMMARY.md sec 14.6
measured the field solve at only ~11% of cost and particle work at ~89% -- needs the batched,
eager, buffer-donating `run_no_split_lowmem_fp32safe` path instead.

The change is surgical and confined to ONE call: `kick_drift_batched`'s own per-batch
`jnp.stack([gather(acc_grid[ax], ...) for ax in range(3)])` (three separate DISCO-DJ gathers over
the same positions, each recomputing the same CIC weights) becomes ONE
`pallas_fused_gather.fused_gather_multi` call on the 3 force components stacked into a single
(res,res,res,3) mesh -- exactly the operation `bench_pallas_fused_gather.py` measured at 5.2x in
isolation (and which `run_no_split_pallas_fused.py` then measured at 0.996x end-to-end, because at
THAT configuration -- RES=256 particles, res_pm=512 -- gather was ~0.3% of wall time). `scatter`
is deliberately left as DISCO-DJ's own: the companion Pallas atomic-add scatter kernel measured
~0.99x (a wash), so swapping it in adds a less-tested code path for no expected gain.

Everything else -- the batching, the buffer donation, the momentum accumulation, the dtype-leakage
fix -- is reused UNMODIFIED from the base module by temporarily binding the fused kick/drift into
its own namespace (this project's own established, verified-safe module-global patch pattern),
rather than copying 80 lines that could silently drift.
"""
import functools
from contextlib import contextmanager

import jax
import jax.numpy as jnp

import abacus_realphase_wholebox_vs_abacus_res768 as base
from pallas_fused_gather import fused_gather_multi


def kick_drift_batched_fused(phi, x_mid, pi, dx, boxsize, res, dtype_num, worder, batch_size,
                             alpha_n, beta_n, ddrift2_n, compute_momentum_stats=False,
                             block_n=64):
    """Byte-for-byte the same algebra as `base.kick_drift_batched`, with the three separate
    per-axis `gather()` calls replaced by one fused Pallas gather on a stacked 3-channel mesh."""
    from hyppm.operators import gradient
    assert worder == 2, "Pallas fused gather is CIC-only (worder=2)."
    dim = phi.ndim
    n = x_mid.shape[0]
    # (res,res,res,3): mesh-sized, not particle-sized -- same cost as the base version's list.
    acc_grid = jnp.stack([-gradient(phi, dx, axis=ax) for ax in range(dim)], axis=-1)
    sum_A = jnp.zeros((dim,), dtype=jnp.float64)
    sum_A2 = jnp.zeros((), dtype=jnp.float64)
    for lo in range(0, n, batch_size):
        hi = min(lo + batch_size, n)
        x_mid_b = x_mid[lo:hi]
        pi_b = pi[lo:hi]
        acc_b = fused_gather_multi(acc_grid, x_mid_b, res, boxsize, block_n=block_n)
        pi1_b = alpha_n * pi_b + beta_n * acc_b
        x1_b = x_mid_b + ddrift2_n * pi1_b
        if compute_momentum_stats:
            sum_A = sum_A + jnp.sum(acc_b.astype(jnp.float64), axis=0)
            sum_A2 = sum_A2 + jnp.sum(acc_b.astype(jnp.float64) ** 2)
        pi = base._dynamic_update_slice0(pi, pi1_b, lo)
        x_mid = base._dynamic_update_slice0(x_mid, x1_b, lo)
        del acc_b, pi1_b, x1_b, x_mid_b, pi_b
        jax.block_until_ready((x_mid, pi))
    momentum_ratio = None
    if compute_momentum_stats:
        mean_A = sum_A / n
        rms_A = jnp.sqrt(sum_A2 / (n * dim))
        momentum_ratio = float(jnp.linalg.norm(mean_A) / (rms_A + 1e-300))
    return x_mid, pi, momentum_ratio


@contextmanager
def fused_gather_active(block_n=64):
    """Temporarily bind the fused kick/drift into the base module. Restores on exit even on
    exception, so an aborted run cannot leave the base driver silently patched."""
    orig = base.kick_drift_batched
    base.kick_drift_batched = functools.partial(kick_drift_batched_fused, block_n=block_n)
    try:
        yield
    finally:
        base.kick_drift_batched = orig


def run_no_split_lowmem_fp32safe_pallas(*args, block_n=64, **kwargs):
    with fused_gather_active(block_n=block_n):
        return base.run_no_split_lowmem_fp32safe(*args, **kwargs)
