"""Diagnostic (not part of the SR-gate ladder): SR8's first two attempts (wrong sign, then the
corrected sign) BOTH suppress power relative to the w=0 baseline, with the corrected sign
suppressing it MORE, not less -- the opposite of "sign was the whole story." Tests the leading
alternative hypothesis directly: the correction, applied just ONCE per (coarse) BullFrog step
with the full BullFrog-schedule `beta_n` weight, may be a poorly time-resolved, oversized kick for
genuinely close/fast two-body encounters (exactly why sec 2 wanted M-subcycling, dropped here for
units reasons) -- artificial velocity noise/heating that suppresses structure regardless of sign.
If scaling `Delta_F` down (`strength < 1`) moves the result BACK toward the w=0 baseline
monotonically, that supports "correct mechanism, too strong/under-resolved" over "broken design."

w=1 only (cheapest), strength in {1.0, 0.3, 0.1, 0.03}, RES_PM=1024/RES_PARTICLE=512/N_P=16,
whole box, real-phase Quijote IC -- full k-resolved comparison against the same real ground truth,
same as the real SR8 sweep, just varying `strength`.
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

from abacus_realphase_wholebox_vs_abacus_res768 import (
    deconvolve_full, scatter_batched, power_and_cross,
)
from quijote_realphase_wholebox_compare import (
    QUIJOTE_COSMO_KWARGS, BOXSIZE_SUPER, RES_PM as RES_PARTICLE, A_INI, A_END, N_P, CS,
    CACHE_DIR as WHOLEBOX_CACHE_DIR,
)
from stencil_pm_driver import run_no_split_lowmem_fp32safe_stencil
from short_range_lagrangian import load_delta_f_table

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/stencil_strength_diagnostic")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

RES_PM_FIXED = 1024
RES_ANALYSIS = RES_PARTICLE
EPS_SOFT = 0.05
W_FIXED = 1


def run_level(strength, force=False):
    out_path = CACHE_DIR / f"delta_strength_{strength}.npy"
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
    batch_size = max(1, n_part // 8)

    dx_mesh = BOXSIZE_SUPER / RES_PM_FIXED
    r_arr_ext, delta_f_ext, r_taper, calib = load_delta_f_table(dx_mesh)
    delta_f_ext_scaled = delta_f_ext * strength

    print(f"\n=== dynamics: w={W_FIXED}, strength={strength} ===", flush=True)
    t1 = time.time()
    out = run_no_split_lowmem_fp32safe_stencil(
        cosmo, q_j, gp_j, gm_j, BOXSIZE_SUPER, RES_PM_FIXED, RES_PARTICLE, A_INI, A_END, N_P,
        w=W_FIXED, r_arr_ext=r_arr_ext, delta_f_ext=delta_f_ext_scaled, cs=CS,
        tau=tau, dtype_num=32, check_momentum=True, batch_size=batch_size, verbose=False)
    pos = onp.asarray(out["pos"])
    print(f"... dynamics done in {time.time()-t1:.1f}s", flush=True)

    assert pos.shape[0] == n_part
    delta = onp.asarray(scatter_batched(pos, n_part, RES_ANALYSIS, BOXSIZE_SUPER, 64, 2,
                                        batch_size=n_part // 4))
    mass_total = float((delta + 1.0).sum())
    rel_err = abs(mass_total - n_part) / n_part
    assert rel_err < 1e-8, f"mass audit FAILED: {rel_err:.3e}"

    delta_deconv = deconvolve_full(delta, BOXSIZE_SUPER, worder=2)
    onp.save(out_path, delta_deconv.astype(onp.float32))
    print(f"... saved, total {time.time()-t0:.1f}s", flush=True)
    return delta_deconv


def main():
    strengths = [float(x) for x in sys.argv[1:]] if len(sys.argv) > 1 else [1.0, 0.3, 0.1, 0.03]
    delta_truth = onp.load(WHOLEBOX_CACHE_DIR / "quijote_true_delta_deconv_res512_z0.npy")

    from stencil_sr8_sweep_run import CACHE_DIR as SR8_CACHE_DIR
    delta_w0 = onp.load(SR8_CACHE_DIR / "delta_stencil_w0.npy")
    k0, Pa0, Pb0, r0, n0 = power_and_cross(delta_w0.astype(onp.float64),
                                           delta_truth.astype(onp.float64),
                                           BOXSIZE_SUPER, n_bins=RES_ANALYSIS // 2)
    ratio0 = onp.where(Pb0 > 0, Pa0 / Pb0, onp.nan)

    print(f"{'strength':>10} | " + " | ".join(f"k<={kmax}" for kmax in (0.3, 0.5, 1.0)),
         flush=True)
    band01 = (n0 > 0) & (k0 <= 0.3)
    band05 = (n0 > 0) & (k0 <= 0.5)
    band10 = (n0 > 0) & (k0 <= 1.0)
    print(f"{'w=0 (base)':>10} | mean={onp.nanmean(ratio0[band01]):.4f} | "
         f"mean={onp.nanmean(ratio0[band05]):.4f} | mean={onp.nanmean(ratio0[band10]):.4f}",
         flush=True)

    for s in strengths:
        delta = run_level(s)
        k, Pa, Pb, r, n_modes = power_and_cross(delta.astype(onp.float64),
                                                delta_truth.astype(onp.float64),
                                                BOXSIZE_SUPER, n_bins=RES_ANALYSIS // 2)
        ratio = onp.where(Pb > 0, Pa / Pb, onp.nan)
        b01 = (n_modes > 0) & (k <= 0.3)
        b05 = (n_modes > 0) & (k <= 0.5)
        b10 = (n_modes > 0) & (k <= 1.0)
        print(f"{s:>10.3f} | mean={onp.nanmean(ratio[b01]):.4f} | "
             f"mean={onp.nanmean(ratio[b05]):.4f} | mean={onp.nanmean(ratio[b10]):.4f}",
             flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
