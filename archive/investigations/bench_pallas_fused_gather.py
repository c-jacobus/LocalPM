"""Benchmark: hand-written Pallas-Triton fused CIC gather (`pallas_fused_gather.fused_gather_multi`
-- weights/indices computed INSIDE the kernel, never round-tripped through HBM) vs DISCO-DJ's own
`gather()` called once per channel (the mechanism `run_no_split`'s force channel actually uses,
one call per force component). Two scales: a small correctness-adjacent sanity scale, and the
RES=256/RES_PM=512/BOXSIZE=1000 production scale used throughout this session's speed work (same
config as `bench_fused_vs_production.py` -- IC-building code reused verbatim from that script).

This benchmarks the GATHER OPERATION ITSELF in isolation (not the full `run_no_split` driver loop)
-- the task at hand is specifically about the scatter/gather mechanism, and correctness against
DISCO-DJ's `gather()` is already separately verified (`test_pallas_gather_correctness.py`,
~1.2e-16 relative). A representative 3-channel mesh (same shape/dtype as a real force-component
mesh) is used; its actual values don't matter for a speed/correctness-of-mechanism comparison.
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import gather as dj_gather

from pallas_fused_gather import fused_gather_multi

COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)


def dj_gather_3ch(mesh3, pos, n_part_tot, res, boxsize, chunk_size=None):
    """DISCO-DJ's own mechanism: one separate gather() call per channel."""
    return jnp.stack([
        dj_gather(mesh3[..., c], pos, n_part_tot=n_part_tot, res=res, boxsize=boxsize,
                  dtype_num=64, chunk_size=chunk_size)
        for c in range(mesh3.shape[-1])
    ], axis=-1)


def bench_at_scale(label, n_part_tot, res, boxsize, pos, mesh3, chunk_size, block_n, n_repeat=3):
    print(f"\n=== {label}: n_part={n_part_tot}, res={res} ===")

    dj_fn = jax.jit(lambda p, m: dj_gather_3ch(m, p, n_part_tot, res, boxsize, chunk_size=chunk_size))
    fused_fn = jax.jit(lambda p, m: fused_gather_multi(m, p, res, boxsize, block_n=block_n))

    # correctness spot-check at this scale
    out_dj = dj_fn(pos, mesh3)
    out_fused = fused_fn(pos, mesh3)
    jax.block_until_ready(out_dj)
    jax.block_until_ready(out_fused)
    rel_err = float(jnp.linalg.norm(out_fused - out_dj) / jnp.linalg.norm(out_dj))
    print(f"  correctness at this scale: rel err = {rel_err:.3e}")

    # cold (includes compile)
    t0 = time.time()
    out = dj_fn(pos, mesh3)
    jax.block_until_ready(out)
    t_cold_dj = time.time() - t0

    t0 = time.time()
    out = fused_fn(pos, mesh3)
    jax.block_until_ready(out)
    t_cold_fused = time.time() - t0

    # warm (repeat, take min)
    warm_dj = []
    for _ in range(n_repeat):
        t0 = time.time()
        out = dj_fn(pos, mesh3)
        jax.block_until_ready(out)
        warm_dj.append(time.time() - t0)

    warm_fused = []
    for _ in range(n_repeat):
        t0 = time.time()
        out = fused_fn(pos, mesh3)
        jax.block_until_ready(out)
        warm_fused.append(time.time() - t0)

    t_warm_dj = min(warm_dj)
    t_warm_fused = min(warm_fused)

    print(f"  DISCO-DJ (3x gather):  cold={t_cold_dj:.4f}s  warm(min of {n_repeat})={t_warm_dj:.4f}s  "
          f"[{warm_dj}]")
    print(f"  Pallas fused gather:   cold={t_cold_fused:.4f}s  warm(min of {n_repeat})={t_warm_fused:.4f}s  "
          f"[{warm_fused}]")
    print(f"  warm speedup (dj/fused): {t_warm_dj / t_warm_fused:.3f}x")
    return dict(rel_err=rel_err, t_cold_dj=t_cold_dj, t_cold_fused=t_cold_fused,
                t_warm_dj=t_warm_dj, t_warm_fused=t_warm_fused)


def main():
    onp.random.seed(0)

    # --- small scale ---
    res_small = 32
    boxsize_small = 100.0
    n_part_small = 50_000
    pos_small = jnp.asarray(onp.random.uniform(0, boxsize_small, size=(n_part_small, 3)), dtype=jnp.float64)
    mesh_small = jnp.asarray(onp.random.randn(res_small, res_small, res_small, 3), dtype=jnp.float64)
    bench_at_scale("small scale", n_part_small, res_small, boxsize_small, pos_small, mesh_small,
                  chunk_size=None, block_n=64)

    # --- production scale (same config as bench_fused_vs_production.py) ---
    RES = 256
    BOXSIZE = 1000.0
    RES_PM = 512
    Z_INIT = 49.0
    SEED = 0

    print(f"\n=== Building IC (RES={RES}, RES_PM={RES_PM}) [reused from bench_fused_vs_production.py] ===")
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=True)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=True))
    q_np = onp.asarray(dj.q, dtype=onp.float64).reshape(-1, 3)
    n_part_tot = q_np.shape[0]
    del dj
    print(f"    n_part_tot={n_part_tot}")

    pos_prod = jnp.asarray(q_np, dtype=jnp.float64)
    mesh_prod = jnp.asarray(onp.random.randn(RES_PM, RES_PM, RES_PM, 3).astype(onp.float64) * 1e-3)
    chunk_size = n_part_tot // 64

    result = bench_at_scale("production scale", n_part_tot, RES_PM, BOXSIZE, pos_prod, mesh_prod,
                            chunk_size=chunk_size, block_n=32, n_repeat=5)

    print("\n=== Summary ===")
    print(result)


if __name__ == "__main__":
    main()
