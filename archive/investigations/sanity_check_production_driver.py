"""Quick sanity gate before committing to the expensive 512^3 production run: does
`run_no_split_production` (jit-wrapped + refit composite correction) reproduce the ALREADY-KNOWN
refit accuracy result at the fiducial RES_PM=192 config (RESULTS.md, "the 1-r regression and the
S4 surprise, resolved" -- k<0.1 P_ratio dev should land near 0.025, matching `corrected_vs_
spectral.py`'s own REFIT row) before trusting it at a new resolution and scale?
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter

from hyppm import forcesplit, hyperbolic, diagnostics
from run_no_split_production import run_no_split_production

RES = 256
RES_PM = 192
BOXSIZE = 1000.0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
N_P = 6
SEED = 0
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)
CS = 1.0
K_F = 2 * onp.pi / BOXSIZE
K_NYQ = onp.pi * RES_PM / BOXSIZE
TAU = float(hyperbolic.critical_damping(CS, K_F))


def main():
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=False)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
    cosmo = dj.cosmo
    q = jnp.asarray(dj.q, dtype=jnp.float64).reshape(-1, 3)
    grad_phi_ini_mesh, grad_inv_mu2_mesh = forcesplit.extract_kernels(dj._lpt.psi)
    grad_phi_ini = jnp.asarray(grad_phi_ini_mesh, dtype=jnp.float64).reshape(-1, 3)
    grad_inv_mu2 = jnp.asarray(grad_inv_mu2_mesh, dtype=jnp.float64).reshape(-1, 3)
    n_part_tot = q.shape[0]

    print("=== DISCO-DJ spectral reference ===")
    X_final, P_final, a_final = dj.run_nbody(
        a_ini=A_INI, a_end=A_END, n_steps=N_P, time_var="D", stepper="bullfrog", method="pm",
        res_pm=RES_PM, antialias=0, grad_kernel_order=4, laplace_kernel_order=0, worder=2,
        deconvolve=False, nlpt_order_ics=2, exact_growth=True, convert_to_numpy=False)
    pos_fft = onp.asarray(jnp.asarray(X_final).reshape(-1, 3))

    print("=== run_no_split_production, apply_correction=True (refit coefficients) ===")
    out = run_no_split_production(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM,
                                  A_INI, A_END, N_P, cs=CS, tau=TAU, apply_correction=True)
    pos_prod = onp.asarray(jnp.asarray(out["pos"]).reshape(-1, 3))

    mesh0 = jnp.zeros((RES_PM,) * 3, dtype=jnp.float64)
    delta_prod = onp.asarray(scatter(mesh0, jnp.asarray(pos_prod), n_part_tot, RES_PM, BOXSIZE, dtype_num=64, worder=2))
    delta_fft = onp.asarray(scatter(mesh0, jnp.asarray(pos_fft), n_part_tot, RES_PM, BOXSIZE, dtype_num=64, worder=2))

    k_r, r_k, n_modes_r = diagnostics.cross_correlation_coefficient(delta_prod, delta_fft, BOXSIZE)
    k_t, p_prod, n_modes_t = diagnostics.power_spectrum(delta_prod, BOXSIZE)
    _, p_fft, _ = diagnostics.power_spectrum(delta_fft, BOXSIZE)
    with onp.errstate(divide="ignore", invalid="ignore"):
        t_k = p_prod / p_fft

    for kt_label, kt in [("k<0.1", 0.1), ("k<=k_Nyq/2", K_NYQ / 2)]:
        mr = (n_modes_r > 0) & (k_r <= kt)
        mt = (n_modes_t > 0) & (k_t <= kt)
        max_1mr = float(onp.max(1 - r_k[mr])) if onp.any(mr) else None
        max_pdev = float(onp.max(onp.abs(t_k[mt] - 1))) if onp.any(mt) else None
        print(f"  {kt_label}: max(1-r)={max_1mr:.5f}  max|P_ratio-1|={max_pdev:.5f}")

    print("\nExpected (from corrected_vs_spectral.py's REFIT row, RESULTS.md): "
         "k<0.1 max|P_ratio-1|~0.025, k<=k_Nyq/2 max|P_ratio-1|~0.049")
    print("PASS if the numbers above are close to these (same physics, now jit-wrapped -- should "
         "match to floating-point ordering noise, not be identical bit-for-bit since jit changes "
         "op fusion/order).")


if __name__ == "__main__":
    main()
