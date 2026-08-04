"""Test DISCO-DJ's OWN sensitivity to an internal numerical choice (grad_kernel_order 4 vs 2),
holding everything else fixed (same ICs, same N_p, same res_pm). If DISCO-DJ disagrees with ITSELF
by a similar amount (at the same k) as our split-force result disagrees with DISCO-DJ's fiducial
choice, that's strong evidence the residual discrepancy is the ordinary, expected sensitivity any
two slightly-different (but both valid) gravity solvers show at deeply nonlinear scales/z=0 --
not a defect specific to the split-force implementation.
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter

from hyppm import diagnostics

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


def main():
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables()
            .with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=False)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
    n_part_tot = RES ** 3

    results = {}
    for grad_order in [4, 2]:
        for worder in [2]:
            key = f"gko{grad_order}_w{worder}"
            print(f"=== DISCO-DJ reference, grad_kernel_order={grad_order}, worder={worder} ===")
            X_final, P_final, a_final = dj.run_nbody(
                a_ini=A_INI, a_end=A_END, n_steps=N_P, time_var="D", stepper="bullfrog", method="pm",
                res_pm=RES_PM, antialias=0, grad_kernel_order=grad_order, laplace_kernel_order=0,
                worder=worder, deconvolve=False, nlpt_order_ics=2, exact_growth=True,
                convert_to_numpy=False)
            pos = jnp.asarray(X_final).reshape(-1, 3)
            mesh0 = jnp.zeros((RES,) * 3, dtype=jnp.float64)
            delta = onp.asarray(scatter(mesh0, pos, n_part_tot, RES, BOXSIZE, dtype_num=64, worder=worder))
            results[key] = delta

    a, b = "gko4_w2", "gko2_w2"
    k_r, r_k, n_modes_r = diagnostics.cross_correlation_coefficient(results[a], results[b], BOXSIZE)
    k_t, p_a, n_modes_t = diagnostics.power_spectrum(results[a], BOXSIZE)
    _, p_b, _ = diagnostics.power_spectrum(results[b], BOXSIZE)
    with onp.errstate(divide="ignore", invalid="ignore"):
        t_k = p_a / p_b

    summary = {}
    for kt in [0.1, 0.3, 0.5, 0.75, 1.0]:
        mask_r = (n_modes_r > 0) & (k_r <= kt)
        mask_t = (n_modes_t > 0) & (k_t <= kt)
        summary[f"k<{kt}"] = {
            "max_1-r(k)": float(onp.max(1 - r_k[mask_r])) if onp.any(mask_r) else None,
            "max_|P_ratio-1|": float(onp.max(onp.abs(t_k[mask_t] - 1))) if onp.any(mask_t) else None,
        }
    print(f"--- DISCO-DJ grad_kernel_order=4 vs grad_kernel_order=2 (both its own reference, no hyppm) ---")
    for k, v in summary.items():
        print(f"  {k}: max_1-r(k)={v['max_1-r(k)']:.5f}  max_|P_ratio-1|={v['max_|P_ratio-1|']:.5f}")

    with open(RESULTS_DIR / "discodj_internal_sensitivity.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
