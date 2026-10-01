"""Speed/accuracy test of the two "the field does not need to reach the border" levers
(SUMMARY.md sec 14), at the 1 Gpc/h Quijote whole-box configuration.

Levers under test, both already implemented and both never measured at production resolution:
  1. `res_pm` below the particle grid -- `res_pm=1024` gives `k_Nyq=3.2`, ~7x past the `F(k)=1`
     information ceiling (0.456 h/Mpc), and cost scales as `res_pm^4`.
  2. `budget_frac` -- truncate the substep COUNT while holding `deta` at its CFL-safe value, so
     the field solve is UNDER-RELAXED, never unstable. Measured SAFE at 0.017 nats (bf=0.2) at
     RES=64 in the HEFT track, where it returned only 2.25x because the field solve is not
     dominant there. At `res_pm>=512` the field solve is 99.7% of cost.
  3. (free, incidental) `subcycle_unroll` -- every number in the existing meshres sweep table was
     taken at `unroll=1`; `driver.field_subcycle`'s own promoted default is 8 (1.83x at res_pm=512).

Methodology is deliberately identical to `quijote_meshres_sweep_run.py` (same cached real-phase
Quijote IC, same fixed 512^3 particle grid, same whole periodic box with NO crop, same RES=512
analysis mesh and deconvolution, same real Gadget ground truth) so every number here is directly
comparable to that sweep's own already-published table.

Usage: python3 meshres_budget_speed_test.py <res_pm> [--bf FRAC] [--unroll N] [--force]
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

from abacus_realphase_wholebox_vs_abacus_res768 import (
    deconvolve_full, scatter_batched, run_no_split_lowmem_fp32safe,
)
from quijote_realphase_wholebox_compare import (
    QUIJOTE_COSMO_KWARGS, BOXSIZE_SUPER, RES_PM as RES_PARTICLE, A_INI, A_END, N_P, CS,
    CACHE_DIR as WHOLEBOX_CACHE_DIR,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_budget_speed")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RES_ANALYSIS = RES_PARTICLE


def tag_for(res_pm, budget_frac, unroll, n_p=N_P):
    base = f"respm{res_pm}_bf{budget_frac:g}_u{unroll}"
    return base if n_p == N_P else base + f"_np{n_p}"


def run_one(res_pm, budget_frac=1.0, unroll=1, force=False, n_p=N_P):
    tag = tag_for(res_pm, budget_frac, unroll, n_p)
    out_path = CACHE_DIR / f"delta_{tag}.npy"
    meta_path = CACHE_DIR / f"meta_{tag}.json"
    if out_path.exists() and meta_path.exists() and not force:
        print(f"[cache hit] {out_path}", flush=True)
        return onp.load(out_path), json.loads(meta_path.read_text())

    t0 = time.time()
    q_grid = onp.load(WHOLEBOX_CACHE_DIR / "q_grid_512.npy")
    gp_grid = onp.load(WHOLEBOX_CACHE_DIR / "gp_grid_512.npy")
    q_j = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float32)
    gp_j = jnp.asarray(gp_grid.reshape(-1, 3), dtype=jnp.float32)
    gm_j = jnp.float32(0.0)
    del q_grid, gp_grid
    n_part = RES_PARTICLE ** 3
    t_ic = time.time() - t0
    print(f"... loaded native IC, n_part={n_part}, {t_ic:.1f}s", flush=True)

    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables().cosmo)
    tau = float(hyperbolic.critical_damping(CS, 2 * onp.pi / BOXSIZE_SUPER))
    batch_size = None if res_pm <= RES_PARTICLE else max(1, n_part // 8)

    print(f"\n=== dynamics: res_pm={res_pm} (particles fixed at {RES_PARTICLE}^3), "
          f"budget_frac={budget_frac}, unroll={unroll}, z_ic=127->z=0, N_P={n_p} ===", flush=True)
    t1 = time.time()
    out = run_no_split_lowmem_fp32safe(cosmo, q_j, gp_j, gm_j, BOXSIZE_SUPER, res_pm,
                                       A_INI, A_END, n_p, cs=CS, tau=tau, dtype_num=32,
                                       check_momentum=False, batch_size=batch_size,
                                       subcycle_unroll=unroll, budget_frac=budget_frac)
    pos = onp.asarray(out["pos"])
    t_dyn = time.time() - t1
    print(f"... dynamics done in {t_dyn:.1f}s, pos.shape={pos.shape}", flush=True)
    assert pos.shape[0] == n_part, f"particle count changed: {pos.shape[0]} != {n_part}"
    assert onp.isfinite(pos).all(), "NON-FINITE positions -- the run diverged"

    delta = onp.asarray(scatter_batched(pos, n_part, RES_ANALYSIS, BOXSIZE_SUPER, 64, 2,
                                        batch_size=n_part // 4))
    mass_total = float((delta + 1.0).sum())
    rel_err = abs(mass_total - n_part) / n_part
    print(f"MASS AUDIT: sum(1+delta)={mass_total:.6f} (expect {n_part}), rel_err={rel_err:.3e}",
          flush=True)
    assert rel_err < 1e-8, "mass audit FAILED"

    delta_deconv = deconvolve_full(delta, BOXSIZE_SUPER, worder=2)
    onp.save(out_path, delta_deconv.astype(onp.float32))
    meta = {"res_pm": res_pm, "budget_frac": budget_frac, "subcycle_unroll": unroll,
            "res_particle": RES_PARTICLE, "boxsize": BOXSIZE_SUPER, "n_p": n_p,
            "t_ic_load_s": t_ic, "t_dyn_s": t_dyn, "t_total_s": time.time() - t0,
            "mass_rel_err": rel_err}
    meta_path.write_text(json.dumps(meta, indent=1))
    print(f"... saved {out_path}, total {time.time()-t0:.1f}s", flush=True)
    print(f"TIMING t_dyn={t_dyn:.1f}s", flush=True)
    print("DONE", flush=True)
    return delta_deconv, meta


if __name__ == "__main__":
    res_pm_arg = int(sys.argv[1])
    argv = sys.argv[2:]
    bf = 1.0
    unroll = 1
    if "--bf" in argv:
        bf = float(argv[argv.index("--bf") + 1])
    if "--unroll" in argv:
        unroll = int(argv[argv.index("--unroll") + 1])
    n_p = N_P
    if "--np" in argv:
        n_p = int(argv[argv.index("--np") + 1])
    run_one(res_pm_arg, budget_frac=bf, unroll=unroll, force=("--force" in argv), n_p=n_p)
