"""Ten-minute confirmation requested: does P(delta_res) climb toward 2/nbar (doubled shot noise)
at high k as a_end -> 1, consistent with the hypothesis that delta_res = delta_actual - delta_2lpt
subtracts two INDEPENDENTLY-scattered nonlinear fields whose caustics no longer coincide once shell
crossing has happened, so their shot-noise contributions stop cancelling and instead add?

delta_actual: the true nonlinear density from DISCO-DJ's own FFT reference at each a_end (the
best available proxy for "the actual nonlinear field" -- same role it plays in residual_density).
delta_2lpt: scatter of x_2lpt = q + psi_2lpt(D(a_end), E(a_end), ...), the same quantity
production code subtracts. Both deposited on the res_pm=192 force mesh (matches production).
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter

from hyppm import forcesplit, diagnostics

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

    n_bar = n_part_tot / BOXSIZE ** 3
    shot_floor = 1.0 / n_bar
    print(f"n_bar = {n_bar:.6e} (h/Mpc)^3, shot floor 1/n_bar = {shot_floor:.4f} (Mpc/h)^3")

    results = {}
    for a_end in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        X_final, P_final, a_final = dj.run_nbody(
            a_ini=A_INI, a_end=a_end, n_steps=N_P, time_var="D", stepper="bullfrog", method="pm",
            res_pm=RES_PM, antialias=0, grad_kernel_order=4, laplace_kernel_order=0, worder=2,
            deconvolve=False, nlpt_order_ics=2, exact_growth=True, convert_to_numpy=False)
        pos_actual = jnp.asarray(X_final).reshape(-1, 3)

        D = forcesplit.growth_D(cosmo, a_end)
        E = forcesplit.growth_E(cosmo, a_end)
        x_2lpt = q + forcesplit.psi_2lpt(D, E, grad_phi_ini, grad_inv_mu2)

        mesh0 = jnp.zeros((RES,) * 3, dtype=jnp.float64)
        delta_actual = scatter(mesh0, pos_actual, n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2)
        delta_2lpt = scatter(mesh0, x_2lpt, n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2)
        delta_res = onp.asarray(delta_actual - delta_2lpt)
        delta_actual_np = onp.asarray(delta_actual)

        k, p_res, n_modes = diagnostics.power_spectrum(delta_res, BOXSIZE)
        _, p_actual, _ = diagnostics.power_spectrum(delta_actual_np, BOXSIZE)

        # high-k = last few bins with n_modes > 0 (near this mesh's Nyquist, res_pm=192)
        valid = n_modes > 0
        k_v, p_res_v, p_act_v = k[valid], p_res[valid], p_actual[valid]
        n_hi = max(1, len(k_v) // 10)  # top 10% of resolved k bins
        hi_ratio_res = onp.mean(p_res_v[-n_hi:]) / shot_floor
        hi_ratio_act = onp.mean(p_act_v[-n_hi:]) / shot_floor
        k_hi_range = (k_v[-n_hi], k_v[-1])

        print(f"a_end={a_end}: high-k P(delta_res)/shot = {hi_ratio_res:.3f}  "
              f"P(delta_actual)/shot = {hi_ratio_act:.3f}  (k range {k_hi_range[0]:.3f}-{k_hi_range[1]:.3f})")
        results[f"a_end={a_end}"] = {
            "high_k_P_res_over_shot": float(hi_ratio_res),
            "high_k_P_actual_over_shot": float(hi_ratio_act),
            "k_hi_lo": float(k_hi_range[0]), "k_hi_hi": float(k_hi_range[1]),
        }

    with open(RESULTS_DIR / "shotnoise_mechanism.json", "w") as f:
        json.dump({"n_bar": n_bar, "shot_floor": shot_floor, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
