"""Mesh-resolution sweep WITH the validated best stencil config (w=4, eps_soft=0.3*dx_mesh --
found by the eps_soft sweep at res_pm=1024, w-sweep at that eps). `eps_soft` is kept as a
FRACTION of dx_mesh, not a fixed absolute value, and RECOMPUTED at each res_pm's own dx_mesh --
this project's own standing rule (CLAUDE.md, the `refit_composite_ratio` k_lo/k_hi scaling bug)
already learned the hard way that a fixed absolute calibration parameter silently mis-scales at
any resolution other than the one it was tuned at; the mechanism here (impulse size relative to
what a single per-BullFrog-step kick integrates) is governed by the SAME ratio (eps_soft/dx_mesh)
at any resolution, not by an absolute Mpc/h number.

Mirrors `quijote_meshres_sweep_run.py`'s own structure exactly (particles fixed at Quijote's
native 512^3, whole box, no crop, real N-body ground truth) -- only the dynamics call adds the
stencil.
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
from stencil_pm_driver import run_no_split_lowmem_fp32safe_stencil
from short_range_lagrangian import load_delta_f_table, CACHE_DIR as STENCIL_CACHE_DIR

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/stencil_meshres_sweep")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

RES_ANALYSIS = RES_PARTICLE
W_BEST = 4
EPS_FRAC_BEST = 0.3   # of dx_mesh -- the validated sweet spot


def run_level(res_pm_dynamics, w=W_BEST, eps_frac=EPS_FRAC_BEST, force=False):
    out_path = CACHE_DIR / f"delta_stencil_meshres{res_pm_dynamics}_w{w}_epsfrac{eps_frac}.npy"
    if out_path.exists() and not force:
        print(f"[cache hit] {out_path}", flush=True)
        return onp.load(out_path)

    t0 = time.time()
    q_grid = onp.load(WHOLEBOX_CACHE_DIR / "q_grid_512.npy")
    gp_grid = onp.load(WHOLEBOX_CACHE_DIR / "gp_grid_512.npy")
    q_j = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float32)
    gp_j = jnp.asarray(gp_grid.reshape(-1, 3), dtype=jnp.float32)
    gm_j = jnp.float32(0.0)
    del q_grid, gp_grid
    n_part = RES_PARTICLE ** 3

    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=QUIJOTE_COSMO_KWARGS,
                     precision="double")
            .with_timetables().cosmo)
    tau = float(hyperbolic.critical_damping(CS, 2 * onp.pi / BOXSIZE_SUPER))
    batch_size = None if res_pm_dynamics <= RES_PARTICLE else max(1, n_part // 8)

    dx_mesh = BOXSIZE_SUPER / res_pm_dynamics
    eps_soft = eps_frac * dx_mesh
    # F_PM_pair is resolution-specific -- reusing the RES_PM=1024 calibration at a different
    # dx_mesh silently hurts (confirmed directly, STENCIL_RESULTS.md). Use the matching
    # resolution-specific calibration file when this isn't the default 1024 config.
    if res_pm_dynamics == 1024:
        calib_path = None   # default file, already built at this exact dx_mesh
    else:
        calib_path = STENCIL_CACHE_DIR / f"pm_pair_force_calibration_respm{res_pm_dynamics}.json"
        if not calib_path.exists():
            raise FileNotFoundError(
                f"Run `pm_pair_force_calibration_multires.calibrate_for_res_pm({res_pm_dynamics})` "
                f"first -- no resolution-specific calibration found at {calib_path}")
    r_arr_ext, delta_f_ext, r_taper, calib = load_delta_f_table(dx_mesh, eps_soft=eps_soft,
                                                                calib_path=calib_path)
    print(f"    res_pm={res_pm_dynamics}, dx_mesh={dx_mesh:.6f}, eps_soft={eps_soft:.6f} "
         f"({eps_frac}*dx_mesh), w={w}, calib_path={calib_path}", flush=True)

    print(f"\n=== dynamics: STENCIL w={w}, eps_frac={eps_frac} (res_pm={res_pm_dynamics}, "
         f"particles fixed at {RES_PARTICLE}^3), z_ic=127->z=0, N_P={N_P} ===", flush=True)
    t1 = time.time()
    out = run_no_split_lowmem_fp32safe_stencil(
        cosmo, q_j, gp_j, gm_j, BOXSIZE_SUPER, res_pm_dynamics, RES_PARTICLE, A_INI, A_END, N_P,
        w=w, r_arr_ext=r_arr_ext, delta_f_ext=delta_f_ext, cs=CS, tau=tau,
        dtype_num=32, check_momentum=True, batch_size=batch_size)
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
    res_pm_arg = int(sys.argv[1])
    force_arg = "--force" in sys.argv[2:]
    run_level(res_pm_arg, force=force_arg)
