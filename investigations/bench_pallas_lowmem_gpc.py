"""Gate + benchmark for the Pallas fused gather at the configuration where SUMMARY.md sec 14.6
measured particle work as ~89% of wall time: 1 Gpc/h, 512^3 particles, res_pm=320.

GATE FIRST (this project's own rule -- never trust a timing number from an unverified code path):
`kick_drift_batched_fused` is compared against the base `kick_drift_batched` on identical inputs,
at a small resolution, before any production timing is taken.

Then sweeps `block_n` (the earlier isolated benchmark found the win lives at 32-64 and that the
naive 4096 is 2x SLOWER, so this is not a formality) and reports end-to-end dynamics wall time
against the already-measured non-fused baseline.

Usage: python3 bench_pallas_lowmem_gpc.py gate
       python3 bench_pallas_lowmem_gpc.py bench <res_pm> <block_n> [--np N]
"""
import json
import sys
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm import hyperbolic

import abacus_realphase_wholebox_vs_abacus_res768 as base
from run_no_split_lowmem_pallas import (kick_drift_batched_fused,
                                        run_no_split_lowmem_fp32safe_pallas)
from quijote_realphase_wholebox_compare import (
    QUIJOTE_COSMO_KWARGS, BOXSIZE_SUPER, RES_PM as RES_PARTICLE, A_INI, A_END, N_P, CS,
    CACHE_DIR as WHOLEBOX_CACHE_DIR)
from meshres_budget_speed_test import RES_ANALYSIS

D = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_budget_speed")
D.mkdir(parents=True, exist_ok=True)


def gate():
    """Fused vs base kick/drift on identical inputs, at several block_n."""
    res, npart_side = 64, 64
    boxsize = 200.0
    dx = boxsize / res
    key = jax.random.PRNGKey(0)
    k1, k2, k3 = jax.random.split(key, 3)
    phi = jax.random.normal(k1, (res,) * 3, dtype=jnp.float32)
    n = npart_side ** 3
    x = jax.random.uniform(k2, (n, 3), dtype=jnp.float32) * boxsize
    pi = jax.random.normal(k3, (n, 3), dtype=jnp.float32)
    alpha, beta, dd2 = 0.97, 1.3, 0.11
    ok = True
    # NOTE: both functions DONATE their `x_mid`/`pi` buffers (the base one's whole point), so
    # each call must be handed its own fresh copy -- calling one then the other on the same
    # arrays raises "Array has been deleted". Caught by running this gate, not by reading.
    for block_n in (32, 64, 128, 256):
        xb, pib, mr = base.kick_drift_batched(
            phi, jnp.array(x), jnp.array(pi), dx, boxsize, res, 32, 2, n,
            alpha, beta, dd2, compute_momentum_stats=True)
        xf, pif, mrf = kick_drift_batched_fused(phi, jnp.array(x), jnp.array(pi), dx, boxsize,
                                                res, 32, 2, n, alpha, beta, dd2,
                                                compute_momentum_stats=True, block_n=block_n)
        for name, a, b in (("x1", xb, xf), ("pi1", pib, pif)):
            num = float(jnp.max(jnp.abs(a - b)))
            den = float(jnp.max(jnp.abs(a))) + 1e-30
            rel = num / den
            flag = "OK" if rel < 1e-6 else "FAIL"
            if rel >= 1e-6:
                ok = False
            print(f"  block_n={block_n:4d}  {name:4s} max|d|/max|a| = {rel:.3e}  [{flag}]",
                  flush=True)
        print(f"  block_n={block_n:4d}  momentum ratio base={mr:.3e} fused={mrf:.3e}", flush=True)
    print("GATE PASS" if ok else "GATE FAIL", flush=True)
    return ok


def bench(res_pm, block_n, n_p=N_P):
    q_grid = onp.load(WHOLEBOX_CACHE_DIR / "q_grid_512.npy")
    gp_grid = onp.load(WHOLEBOX_CACHE_DIR / "gp_grid_512.npy")
    q_j = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float32)
    gp_j = jnp.asarray(gp_grid.reshape(-1, 3), dtype=jnp.float32)
    gm_j = jnp.float32(0.0)
    del q_grid, gp_grid
    n_part = RES_PARTICLE ** 3
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables().cosmo)
    tau = float(hyperbolic.critical_damping(CS, 2 * onp.pi / BOXSIZE_SUPER))
    batch_size = None if res_pm <= RES_PARTICLE else max(1, n_part // 8)
    print(f"=== PALLAS-FUSED dynamics: res_pm={res_pm}, block_n={block_n}, N_P={n_p} ===",
          flush=True)
    t1 = time.time()
    out = run_no_split_lowmem_fp32safe_pallas(
        cosmo, q_j, gp_j, gm_j, BOXSIZE_SUPER, res_pm, A_INI, A_END, n_p,
        cs=CS, tau=tau, dtype_num=32, check_momentum=False, batch_size=batch_size,
        subcycle_unroll=8, budget_frac=1.0, block_n=block_n)
    pos = onp.asarray(out["pos"])
    t_dyn = time.time() - t1
    print(f"... dynamics done in {t_dyn:.1f}s", flush=True)
    assert onp.isfinite(pos).all(), "NON-FINITE positions"
    delta = onp.asarray(base.scatter_batched(pos, n_part, RES_ANALYSIS, BOXSIZE_SUPER, 64, 2,
                                             batch_size=n_part // 4))
    rel_err = abs(float((delta + 1.0).sum()) - n_part) / n_part
    print(f"MASS AUDIT rel_err={rel_err:.3e}", flush=True)
    assert rel_err < 1e-8
    delta_deconv = base.deconvolve_full(delta, BOXSIZE_SUPER, worder=2)
    tag = f"respm{res_pm}_pallas_b{block_n}" + ("" if n_p == N_P else f"_np{n_p}")
    onp.save(D / f"delta_{tag}.npy", delta_deconv.astype(onp.float32))
    (D / f"meta_{tag}.json").write_text(json.dumps(
        {"res_pm": res_pm, "block_n": block_n, "n_p": n_p, "t_dyn_s": t_dyn,
         "mass_rel_err": rel_err, "pallas_fused_gather": True}, indent=1))
    print(f"TIMING t_dyn={t_dyn:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "gate":
        sys.exit(0 if gate() else 1)
    res_pm_arg = int(sys.argv[2])
    block_n_arg = int(sys.argv[3])
    npv = N_P
    if "--np" in sys.argv:
        npv = int(sys.argv[sys.argv.index("--np") + 1])
    bench(res_pm_arg, block_n_arg, n_p=npv)
