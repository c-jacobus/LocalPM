"""Clean a_end (amount of nonlinear evolution) scan using the elliptic-limit ablation.

Four independent structural axes have now been ruled out as the cause of the high-k P(k)/r(k)
mismatch vs the DISCO-DJ FFT reference: hyperbolic solver dynamics (probe_elliptic_limit.py),
residual-channel discretization (probe_fully_spectral_split.py), the 2LPT force's quadratic
coefficient (probe_split_coefficient.py), and BullFrog step count / time resolution
(probe_np_scan_elliptic.py, flat from N_p=6 to 96). This script re-runs the earlier a_end scan
(previously done with the real finite-cs solver, where early times were confounded by shot noise
interacting with the solver's own subcycle-count floor) using the fast, confound-free elliptic-limit
ablation instead, to get a clean picture of how the mismatch actually grows with the amount of
nonlinear evolution.
"""
import json
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter

from hyppm import forcesplit, diagnostics
from probe_elliptic_limit import run_instantaneous

RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/ksplit_probe")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RES = 256
BOXSIZE = 1000.0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
RES_PM = 192
N_P = 6
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)
SEED = 0


def summarize(delta_ours, delta_fft):
    k_r, r_k, n_modes_r = diagnostics.cross_correlation_coefficient(delta_ours, delta_fft, BOXSIZE)
    k_t, p_ours, n_modes_t = diagnostics.power_spectrum(delta_ours, BOXSIZE)
    _, p_fft, _ = diagnostics.power_spectrum(delta_fft, BOXSIZE)
    with onp.errstate(divide="ignore", invalid="ignore"):
        t_k = p_ours / p_fft
    out = {}
    for kt in [0.1, 0.3, 0.5, 0.75, 1.0]:
        mask_r = (n_modes_r > 0) & (k_r <= kt)
        mask_t = (n_modes_t > 0) & (k_t <= kt)
        out[f"k<{kt}"] = {
            "max_1-r(k)": float(onp.max(1 - r_k[mask_r])) if onp.any(mask_r) else None,
            "max_|P_ratio-1|": float(onp.max(onp.abs(t_k[mask_t] - 1))) if onp.any(mask_t) else None,
        }
    return out


def main():
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables()
            .with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=False)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
    cosmo = dj.cosmo
    q = jnp.asarray(dj.q, dtype=jnp.float64).reshape(-1, 3)
    grad_phi_ini_mesh, grad_inv_mu2_mesh = forcesplit.extract_kernels(dj._lpt.psi)
    grad_phi_ini = jnp.asarray(grad_phi_ini_mesh, dtype=jnp.float64).reshape(-1, 3)
    grad_inv_mu2 = jnp.asarray(grad_inv_mu2_mesh, dtype=jnp.float64).reshape(-1, 3)
    n_part_tot = q.shape[0]
    res_viz = RES
    mesh0 = jnp.zeros((res_viz,) * 3, dtype=jnp.float64)

    results = {}
    for a_end in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        t0 = time.time()
        print(f"=== a_end={a_end} ===")
        X_final, P_final, a_final = dj.run_nbody(
            a_ini=A_INI, a_end=a_end, n_steps=N_P, time_var="D", stepper="bullfrog", method="pm",
            res_pm=RES_PM, antialias=0, grad_kernel_order=4, laplace_kernel_order=0, worder=2,
            deconvolve=False, nlpt_order_ics=2, exact_growth=True, convert_to_numpy=False)
        pos_fft = jnp.asarray(X_final).reshape(-1, 3)
        delta_fft = onp.asarray(scatter(mesh0, pos_fft, n_part_tot, res_viz, BOXSIZE, dtype_num=64, worder=2))

        out_ours = run_instantaneous(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, a_end, N_P)
        pos_ours = jnp.asarray(out_ours["pos"]).reshape(-1, 3)
        delta_ours = onp.asarray(scatter(mesh0, pos_ours, n_part_tot, res_viz, BOXSIZE, dtype_num=64, worder=2))

        summary = summarize(delta_ours, delta_fft)
        results[f"a_end={a_end}"] = summary
        print(f"--- a_end={a_end} (wall_time={time.time()-t0:.1f}s) ---")
        for k, v in summary.items():
            print(f"  {k}: max_1-r(k)={v['max_1-r(k)']:.5f}  max_|P_ratio-1|={v['max_|P_ratio-1|']:.5f}")

    with open(RESULTS_DIR / "aend_scan_elliptic.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
