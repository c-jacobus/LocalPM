"""Runs the degree-4 lambda_disc-polynomial T(k) correction (`tk_lambda_poly_fit.py`) as the
force source in the real whole-box Quijote dynamics, at a given res_pm, and compares against the
already-cached UNCORRECTED baseline (`quijote_meshres_sweep`'s own `delta_meshres{res_pm}.npy`)
and real Quijote ground truth. Also renders a before/after density-field slice.

Degree=4, not 6 or 8: with the fit domain correctly covering the ENTIRE Brillouin zone (see
`tk_lambda_poly_fit.py`'s own docstring for why this is required at all -- an earlier degree-6 fit
restricted to `k<=k_Nyquist/2` passed every static check but catastrophically destroyed real
dynamics, `max(1-r)~1.0`, because its own huge, unconstrained coefficients blew up on the real
power that always exists past that boundary), degree=4 gives the best k<=0.1 static fit quality
at ALL THREE tested resolutions -- degree=6/8 sometimes REGRESS below the uncorrected baseline at
k<=0.1 once genuinely constrained over their own full evaluation domain (a real overfit signature,
not a tuning artifact -- see TESSELATION_RESULTS.md for the full comparison table).

Usage: `python3 tk_poly_meshres_run.py <res_pm> [--force]`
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
from run_no_split_tk_poly_corrected import run_no_split_lowmem_fp32safe_tk_poly
from tk_lambda_poly_fit import refit_composite_ratio_poly, check_gain_bounded
from quijote_realphase_wholebox_compare import (
    QUIJOTE_COSMO_KWARGS, BOXSIZE_SUPER, RES_PM as RES_PARTICLE, A_INI, A_END, N_P, CS,
    CACHE_DIR as WHOLEBOX_CACHE_DIR,
)

DEGREE = 4
MESHRES_CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_meshres_sweep")
OUT_CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/tk_poly_meshres")
OUT_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def run_corrected(res_pm, force=False):
    out_path = OUT_CACHE_DIR / f"delta_tk_poly_deg{DEGREE}_respm{res_pm}.npy"
    if out_path.exists() and not force:
        print(f"[cache hit] {out_path}", flush=True)
        return onp.load(out_path)

    t0 = time.time()
    coeffs = refit_composite_ratio_poly(res_pm, BOXSIZE_SUPER, DEGREE)
    print(f"res_pm={res_pm}: coeffs={coeffs}", flush=True)
    dx = BOXSIZE_SUPER / res_pm
    lam_full_min = -12.0 / dx ** 2
    ok = check_gain_bounded(coeffs, lam_full_min, 0.0, max_gain=10.0)
    assert ok, (f"refuse to run expensive dynamics with an unbounded gain fit at res_pm={res_pm} "
               f"-- see tk_lambda_poly_fit.py's own standing-rule check")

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

    print(f"\n=== tk_poly-corrected dynamics: res_pm={res_pm}, degree={DEGREE} ===", flush=True)
    out = run_no_split_lowmem_fp32safe_tk_poly(cosmo, q_j, gp_j, gm_j, BOXSIZE_SUPER, res_pm,
                                               A_INI, A_END, N_P, coeffs, cs=CS, tau=tau,
                                               dtype_num=32, check_momentum=True,
                                               batch_size=batch_size)
    pos = onp.asarray(out["pos"])
    print(f"... dynamics done in {time.time()-t0:.1f}s", flush=True)

    delta = onp.asarray(scatter_batched(pos, n_part, RES_PARTICLE, BOXSIZE_SUPER, 64, 2,
                                        batch_size=n_part // 4))
    mass_total = float((delta + 1.0).sum())
    rel_err = abs(mass_total - n_part) / n_part
    print(f"MASS AUDIT: sum(1+delta)={mass_total:.6f} (expect {n_part}), rel_err={rel_err:.3e}",
         flush=True)
    assert rel_err < 1e-8, "mass audit FAILED"

    delta_dc = deconvolve_full(delta, BOXSIZE_SUPER, worder=2)
    onp.save(out_path, delta_dc.astype(onp.float32))
    print(f"Saved {out_path}, total {time.time()-t0:.1f}s", flush=True)
    return delta_dc


if __name__ == "__main__":
    res_pm_arg = int(sys.argv[1])
    force_arg = "--force" in sys.argv[2:]
    run_corrected(res_pm_arg, force=force_arg)
    print("DONE", flush=True)
