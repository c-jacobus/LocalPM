"""Real (not idealized) finite-cs scan: increase the hyperbolic solver's own wave speed across
~3 orders of magnitude and watch the mismatch vs the DISCO-DJ FFT reference. Complements
probe_elliptic_limit.py (which showed the cs->infinity, zero-lag IDEAL limit already matches the
finite fiducial cs=1/30 to 4 significant figures) by tracing the REAL solver's actual convergence
path -- confirms whether cs is already effectively "at infinity" from the solver's own point of
view at the fiducial setting, or whether there is still headroom.

Critical damping tau = 2 cs k_split is kept (k_split fixed at the design's default hint), so
increasing cs increases tau proportionally -- see field_subcycle: number of damping e-folds
achieved per BullFrog step is ~ Delta_eta_BF * cs * k_split, which grows with cs, so higher cs
should relax closer to steady state within each step even before appealing to smaller deta.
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

from hyppm import driver, forcesplit, diagnostics

RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/ksplit_probe")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RES = 256
BOXSIZE = 1000.0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
RES_PM = 192
N_P = 6
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)
SEED = 0
K_SPLIT_HINT = 0.15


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

    print("=== running DISCO-DJ FFT reference ===")
    X_final, P_final, a_final = dj.run_nbody(
        a_ini=A_INI, a_end=A_END, n_steps=N_P, time_var="D", stepper="bullfrog", method="pm",
        res_pm=RES_PM, antialias=0, grad_kernel_order=4, laplace_kernel_order=0, worder=2,
        deconvolve=False, nlpt_order_ics=2, exact_growth=True, convert_to_numpy=False)
    pos_fft = jnp.asarray(X_final).reshape(-1, 3)
    res_viz = RES
    mesh0 = jnp.zeros((res_viz,) * 3, dtype=jnp.float64)
    delta_fft = onp.asarray(scatter(mesh0, pos_fft, n_part_tot, res_viz, BOXSIZE, dtype_num=64, worder=2))

    results = {}
    for cs in [1.0 / 30, 1.0 / 10, 1.0 / 3, 1.0, 3.0]:
        t0 = time.time()
        print(f"=== running real solver, cs={cs:.5f} ===")
        try:
            out_ours = driver.run(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END, N_P,
                                  cs, k_split=K_SPLIT_HINT, safety=0.9, dtype_num=64, worder=2)
        except ValueError as e:
            print(f"  SKIPPED (cs={cs}): {e}")
            results[f"cs={cs}"] = {"error": str(e)}
            continue
        pos_ours = jnp.asarray(out_ours["pos"]).reshape(-1, 3)
        delta_ours = onp.asarray(scatter(mesh0, pos_ours, n_part_tot, res_viz, BOXSIZE, dtype_num=64, worder=2))
        summary = summarize(delta_ours, delta_fft)
        results[f"cs={cs}"] = summary
        print(f"--- cs={cs:.5f} (wall_time={time.time()-t0:.1f}s) ---")
        for k, v in summary.items():
            print(f"  {k}: max_1-r(k)={v['max_1-r(k)']:.5f}  max_|P_ratio-1|={v['max_|P_ratio-1|']:.5f}")

    with open(RESULTS_DIR / "cs_scan_real.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
