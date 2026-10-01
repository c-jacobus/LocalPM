"""Benchmark: hand-written Pallas-Triton fused CIC scatter (`pallas_fused_scatter.fused_scatter`,
atomic-add based) vs DISCO-DJ's own `scatter()`, at the RES=256/RES_PM=512/BOXSIZE=1000 production
scale (same IC-building code as `bench_fused_vs_production.py`/`bench_pallas_fused_gather.py`).

Also sweeps `block_n` (the number of particles each Pallas program handles) -- unlike the gather
kernel (see `bench_pallas_fused_gather.py`, where tuning this from the naive default 4096 down to
32-64 flips a 2x LOSS into a 5x WIN), this benchmark exists to check whether the same block_n
sensitivity and payoff exist for the ATOMIC-based scatter kernel too.
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter as dj_scatter

from pallas_fused_scatter import fused_scatter

COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)


def main():
    RES = 256
    BOXSIZE = 1000.0
    RES_PM = 512
    SEED = 0

    print(f"=== Building IC (RES={RES}, RES_PM={RES_PM}) [reused from bench_fused_vs_production.py] ===")
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=True)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=True))
    q_np = onp.asarray(dj.q, dtype=onp.float64).reshape(-1, 3)
    n_part_tot = q_np.shape[0]
    del dj
    print(f"    n_part_tot={n_part_tot}")

    pos = jnp.asarray(q_np, dtype=jnp.float64)
    chunk_size = n_part_tot // 64
    mesh0 = jnp.zeros((RES_PM, RES_PM, RES_PM), dtype=jnp.float64)

    dj_fn = jax.jit(lambda p: dj_scatter(mesh0, p, n_part_tot=n_part_tot, res=RES_PM, boxsize=BOXSIZE,
                                         dtype_num=64, chunk_size=chunk_size))
    out_dj = dj_fn(pos)
    jax.block_until_ready(out_dj)

    times_dj = []
    for _ in range(5):
        t0 = time.time()
        out = dj_fn(pos)
        jax.block_until_ready(out)
        times_dj.append(time.time() - t0)
    t_warm_dj = min(times_dj)
    print(f"\nDISCO-DJ scatter(): warm(min of 5) = {t_warm_dj:.4f}s  [{times_dj}]")

    print("\n=== block_n sweep for the Pallas fused scatter ===")
    best = None
    for block_n in [16, 32, 64, 128, 256, 512, 1024]:
        fused_fn = jax.jit(lambda p, bn=block_n: fused_scatter(p, RES_PM, BOXSIZE, n_part_tot, block_n=bn))
        out_fused = fused_fn(pos)
        jax.block_until_ready(out_fused)
        rel_err = float(jnp.linalg.norm(out_fused - out_dj) / jnp.linalg.norm(out_dj))

        times = []
        for _ in range(3):
            t0 = time.time()
            out = fused_fn(pos)
            jax.block_until_ready(out)
            times.append(time.time() - t0)
        t_warm = min(times)
        speedup = t_warm_dj / t_warm
        print(f"  block_n={block_n:6d}  rel_err={rel_err:.2e}  warm(min)={t_warm:.4f}s  "
              f"speedup={speedup:.3f}x")
        if best is None or t_warm < best[1]:
            best = (block_n, t_warm, speedup)

    print(f"\n=== Best: block_n={best[0]}, warm={best[1]:.4f}s, speedup={best[2]:.3f}x vs DISCO-DJ's {t_warm_dj:.4f}s ===")


if __name__ == "__main__":
    main()
