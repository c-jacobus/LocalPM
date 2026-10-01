"""SR8 -- the accuracy result. Whole-box, no crop, real-phase Quijote, RES_PM=1024,
RES_PARTICLE=512, N_P=16, against the cached real N-body ground truth. Sweeps `w in {0,1,2,3,4}`
at the single, corrected `M=1` configuration (see STENCIL_RESULTS.md's design-correction section
for why `M>1` is not implemented). `w=0` reuses the ALREADY-CACHED, already-validated
`quijote_meshres_sweep_run.py` RES_PM=1024 result directly (identical computation, no need to
rerun) -- this IS the design brief's own "baseline to beat."

Reuses the exact whole-box/no-crop/real-phase-IC/mass-audit-gate machinery established throughout
this project's Quijote track (`abacus_realphase_wholebox_vs_abacus_res768.py`,
`quijote_realphase_wholebox_compare.py`, `quijote_meshres_sweep_run.py`) -- only the dynamics call
swaps to `stencil_pm_driver.run_no_split_lowmem_fp32safe_stencil`.

Usage: `python3 stencil_sr8_sweep_run.py <w>`
"""
import sys
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm import hyperbolic

from abacus_realphase_wholebox_vs_abacus_res768 import deconvolve_full, scatter_batched
from quijote_realphase_wholebox_compare import (
    QUIJOTE_COSMO_KWARGS, BOXSIZE_SUPER, RES_PM as RES_PARTICLE, A_INI, A_END, N_P, CS,
    CACHE_DIR as WHOLEBOX_CACHE_DIR,
)
from quijote_meshres_sweep_run import CACHE_DIR as MESHRES_CACHE_DIR
from stencil_pm_driver import run_no_split_lowmem_fp32safe_stencil
from short_range_lagrangian import load_delta_f_table

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/stencil_sr8_sweep")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

RES_PM_FIXED = 1024   # SR8's own spec: RES_PM=1024, RES_PART=512, N_P=16
RES_ANALYSIS = RES_PARTICLE  # 512, matching Quijote's own native particle grid
EPS_SOFT_DEFAULT = 0.05   # Quijote's own physical softening -- the ORIGINAL (now known-bad at
                          # N_P=16) choice; callers sweeping eps_soft override this explicitly.


def run_level(w, eps_soft=EPS_SOFT_DEFAULT, force=False):
    """`eps_soft`: the PHYSICAL softening baked into `load_delta_f_table`'s own `F_exact`
    recomputation (STENCIL_RESULTS.md's domain-expert-critique section) -- NOT the driver's
    `numerical_floor`, which stays at its own tiny default. Cache path is keyed by both `w` and
    `eps_soft` so different softening choices never collide."""
    tag = f"w{w}" if eps_soft == EPS_SOFT_DEFAULT else f"w{w}_eps{eps_soft:.4f}"
    out_path = CACHE_DIR / f"delta_stencil_{tag}.npy"
    if out_path.exists() and not force:
        print(f"[cache hit] {out_path}", flush=True)
        return onp.load(out_path)

    if w == 0:
        src = MESHRES_CACHE_DIR / "delta_meshres1024.npy"
        print(f"[reuse] w=0 == already-validated RES_PM=1024 whole-box baseline -- copying "
             f"from {src}", flush=True)
        delta = onp.load(src)
        onp.save(out_path, delta)
        return delta

    t0 = time.time()
    q_grid = onp.load(WHOLEBOX_CACHE_DIR / "q_grid_512.npy")
    gp_grid = onp.load(WHOLEBOX_CACHE_DIR / "gp_grid_512.npy")
    q_j = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float32)
    gp_j = jnp.asarray(gp_grid.reshape(-1, 3), dtype=jnp.float32)
    gm_j = jnp.float32(0.0)
    del q_grid, gp_grid
    n_part = RES_PARTICLE ** 3
    print(f"... loaded native real-phase IC, n_part={n_part}, {time.time()-t0:.1f}s", flush=True)

    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=QUIJOTE_COSMO_KWARGS,
                     precision="double")
            .with_timetables().cosmo)
    tau = float(hyperbolic.critical_damping(CS, 2 * onp.pi / BOXSIZE_SUPER))
    batch_size = max(1, n_part // 8)   # RES_PM_FIXED=1024 > RES_PARTICLE=512 -- batch proactively

    dx_mesh = BOXSIZE_SUPER / RES_PM_FIXED
    r_arr_ext, delta_f_ext, r_taper, calib = load_delta_f_table(dx_mesh, eps_soft=eps_soft)
    print(f"    loaded stencil calibration: dx_mesh={dx_mesh:.6f}, r_taper={r_taper:.4f}, "
         f"eps_soft={eps_soft:.4f}, Gm_eff={calib['gm_effective']:.4e}", flush=True)

    print(f"\n=== dynamics: STENCIL w={w}, eps_soft={eps_soft:.4f} (res_pm fixed at "
         f"{RES_PM_FIXED}, particles fixed at {RES_PARTICLE}^3), z_ic=127->z=0, N_P={N_P} ===",
         flush=True)
    t1 = time.time()
    out = run_no_split_lowmem_fp32safe_stencil(
        cosmo, q_j, gp_j, gm_j, BOXSIZE_SUPER, RES_PM_FIXED, RES_PARTICLE, A_INI, A_END, N_P,
        w=w, r_arr_ext=r_arr_ext, delta_f_ext=delta_f_ext, cs=CS, tau=tau,
        dtype_num=32, check_momentum=(w > 0), batch_size=batch_size)
    pos = onp.asarray(out["pos"])
    t_dyn = time.time() - t1
    print(f"... dynamics done in {t_dyn:.1f}s, pos.shape={pos.shape}", flush=True)

    assert pos.shape[0] == n_part, f"particle count changed: {pos.shape[0]} != {n_part}"
    delta = onp.asarray(scatter_batched(pos, n_part, RES_ANALYSIS, BOXSIZE_SUPER, 64, 2,
                                        batch_size=n_part // 4))
    mass_total = float((delta + 1.0).sum())
    rel_err = abs(mass_total - n_part) / n_part
    print(f"MASS AUDIT: sum(1+delta)={mass_total:.6f} (expect {n_part}), rel_err={rel_err:.3e}",
         flush=True)
    assert rel_err < 1e-8, "mass audit FAILED"

    delta_deconv = deconvolve_full(delta, BOXSIZE_SUPER, worder=2)
    onp.save(out_path, delta_deconv.astype(onp.float32))
    print(f"... saved to {out_path}, total {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)
    return delta_deconv


if __name__ == "__main__":
    w_arg = int(sys.argv[1])
    eps_arg = float(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith("--") \
        else EPS_SOFT_DEFAULT
    force_arg = "--force" in sys.argv[1:]
    run_level(w_arg, eps_soft=eps_arg, force=force_arg)
