"""Domain-expert critique, item 1 follow-up (T10 mechanism): the n_q=1 vs n_q=4 window-
insensitivity argument (T10 measured 0.5206 vs 0.4968 at k<=1.0 despite very different W_tet form
factors) implies T10's dynamical damage is NOT primarily a window/lumping artifact -- consistent
with this session's own analytic W_tet result (the lumping defect is tiny, <0.2%, in the science
band). The proposed mechanism: tessellation's own source is smoother (removes real small-scale
power along with shot noise), so the FORCE it sources is systematically weaker at high k, so
structure grows less at every step, compounding over N_P steps into the observed coherent,
monotonic-in-k deficit.

Since the elliptic solve is LINEAR in the source (phi_k = delta_k / lambda_disc(k), a purely
k-diagonal, method-independent operator), the FORCE power ratio between two deposit methods at
FIXED positions is IDENTICAL to their density power ratio at those same positions (the isotropic
k^2-type division cancels in the ratio) -- so tracking the density power ratio tess/CIC at the
REAL, self-consistently-evolving x_mid of the ACTUAL tessellation-driven trajectory, at EVERY
step (not just the dynamics-free a_ini snapshot already measured), is exactly the k-resolved
force-RMS comparison asked for, without needing a second, separately-run CIC trajectory.

Runs the REAL T10 config (res_pm=512, RES_PARTICLE=512 matched, n_q=1, N_P=16, real Quijote whole
box) with one addition: at every step's own x_mid, ALSO compute the CIC deposit and the k-binned
P_ratio(tess/CIC) + r(k), saved per step.
"""
import gc
import json
import time
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp

from hyppm import driver as hyppm_driver
from hyppm import forcesplit

from abacus_realphase_wholebox_vs_abacus_res768 import (
    kick_drift_batched, scatter_batched, deconvolve_full, power_and_cross,
)
from tessellation_deposit import tessellation_deposit
from quijote_realphase_wholebox_compare import (
    QUIJOTE_COSMO_KWARGS, BOXSIZE_SUPER, RES_PM as RES_PARTICLE, A_INI, A_END, N_P, CS,
    CACHE_DIR as WHOLEBOX_CACHE_DIR,
)
from discodj import DiscoDJ
from hyppm import hyperbolic

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RES_PM = RES_PARTICLE
N_Q = 1
DTYPE_NUM = 32


def per_step_ratio(delta_tess, delta_cic):
    dt = deconvolve_full(onp.asarray(delta_tess), BOXSIZE_SUPER, worder=2)
    dc = deconvolve_full(onp.asarray(delta_cic), BOXSIZE_SUPER, worder=2)
    k, Pt, Pc, r, nm = power_and_cross(dt.astype(onp.float64), dc.astype(onp.float64),
                                       BOXSIZE_SUPER, n_bins=RES_PARTICLE // 2)
    ratio = onp.where(Pc > 0, Pt / Pc, onp.nan)
    out = {}
    for kmax in (0.1, 0.3, 0.5, 1.0):
        band = (nm > 0) & (k <= kmax)
        mean_ratio = float(onp.nanmean(ratio[band]))
        out[f"k<={kmax}"] = mean_ratio
    # a few representative k bins for the full shape
    band_all = nm > 0
    out["k_grid"] = k[band_all].tolist()[:60]
    out["ratio_grid"] = ratio[band_all].tolist()[:60]
    return out


def main():
    t0 = time.time()
    q_grid = onp.load(WHOLEBOX_CACHE_DIR / "q_grid_512.npy")
    gp_grid = onp.load(WHOLEBOX_CACHE_DIR / "gp_grid_512.npy")
    dtype = jnp.float32
    q = jnp.asarray(q_grid.reshape(-1, 3), dtype=dtype)
    grad_phi_ini = jnp.asarray(gp_grid.reshape(-1, 3), dtype=dtype)
    n_part_tot = q.shape[0]

    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables().cosmo)
    tau = float(hyperbolic.critical_damping(CS, 2 * onp.pi / BOXSIZE_SUPER))
    dx = BOXSIZE_SUPER / RES_PM

    schedule = hyppm_driver.bullfrog_schedule(cosmo, A_INI, A_END, N_P, dtype_num=DTYPE_NUM)
    m_n, deta_n = hyppm_driver.subcycle_counts(cosmo, schedule["all_a"], dx, CS, safety=0.9)
    deta_n = [float(d) for d in deta_n]

    D_i = float(forcesplit.growth_D(cosmo, A_INI))
    x = (q + D_i * grad_phi_ini).astype(dtype)
    pi = grad_phi_ini.astype(dtype)
    del q, grad_phi_ini
    gc.collect()

    x_grid0 = x.reshape(RES_PARTICLE, RES_PARTICLE, RES_PARTICLE, 3)
    delta0, _ = tessellation_deposit(x_grid0, BOXSIZE_SUPER, RES_PM, n_q=N_Q,
                                     dtype_num=DTYPE_NUM, batch_size=n_part_tot)
    phi = hyppm_driver.fft_poisson_solve(delta0, BOXSIZE_SUPER).astype(dtype)
    phi_prev = phi
    del delta0
    gc.collect()

    per_step = {}
    for n in range(N_P):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        jax.clear_caches()
        x_mid = x + ddrift1_n * pi
        del x

        x_grid = x_mid.reshape(RES_PARTICLE, RES_PARTICLE, RES_PARTICLE, 3)
        delta_tess, _ = tessellation_deposit(x_grid, BOXSIZE_SUPER, RES_PM, n_q=N_Q,
                                             dtype_num=DTYPE_NUM, batch_size=n_part_tot)
        delta_cic = scatter_batched(x_mid, n_part_tot, RES_PM, BOXSIZE_SUPER, DTYPE_NUM, 2,
                                    n_part_tot)

        ratios = per_step_ratio(delta_tess, delta_cic)
        per_step[n] = ratios
        print(f"  step {n+1}/{N_P}: mean P_ratio(tess/cic) k<=0.1={ratios['k<=0.1']:.4f} "
             f"k<=0.3={ratios['k<=0.3']:.4f} k<=0.5={ratios['k<=0.5']:.4f} "
             f"k<=1.0={ratios['k<=1.0']:.4f}", flush=True)

        phi, phi_prev = hyppm_driver.field_subcycle(phi, phi_prev, delta_tess, dx, deta_n[n],
                                                    CS, tau, m_n[n])
        del delta_tess, delta_cic

        x1, pi1, _ = kick_drift_batched(phi, x_mid, pi, dx, BOXSIZE_SUPER, RES_PM, DTYPE_NUM, 2,
                                        n_part_tot, alpha_n, beta_n, ddrift2_n,
                                        compute_momentum_stats=False)
        del x_mid, pi
        x, pi = x1, pi1
        jax.block_until_ready((x, pi, phi, phi_prev))
        gc.collect()

    with open(RESULTS_DIR / "tessellation_force_rms_per_step.json", "w") as f:
        json.dump(per_step, f, indent=2)
    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
