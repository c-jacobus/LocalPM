"""Direct, non-mesh, non-k-space confirmation of the chaos hypothesis: compare our split-force
trajectory and DISCO-DJ's FFT-reference trajectory PARTICLE BY PARTICLE (both start from the same
Lagrangian grid q, same IDs, same ICs) at z=0, and ask how large the RMS position difference is
relative to (a) the mean interparticle spacing and (b) the RMS of the actual displacement itself.

Every previous diagnostic in this investigation has been mesh/k-space (r(k), P(k) ratio), which
leaves open a nagging possibility that CIC deposition or Fourier binning is somehow responsible for
the apparent mismatch. This test sidesteps the mesh entirely: if particles have genuinely wandered
apart in real space by an O(1) fraction of their own motion, that is direct, intuitive, mesh-free
evidence of true trajectory-level chaos, not a diagnostic artifact.
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ

from hyppm import driver, forcesplit

BOXSIZE = 1000.0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
RES = 256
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

    print("=== running our split-force solver ===")
    out_ours = driver.run(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END, N_P,
                          cs=1.0 / 30, k_split=0.15, safety=0.9, dtype_num=64, worder=2)
    pos_ours = onp.asarray(out_ours["pos"]).reshape(-1, 3)

    print("=== running DISCO-DJ FFT reference ===")
    X_final, P_final, a_final = dj.run_nbody(
        a_ini=A_INI, a_end=A_END, n_steps=N_P, time_var="D", stepper="bullfrog", method="pm",
        res_pm=RES_PM, antialias=0, grad_kernel_order=4, laplace_kernel_order=0, worder=2,
        deconvolve=False, nlpt_order_ics=2, exact_growth=True, convert_to_numpy=False)
    pos_fft = onp.asarray(X_final).reshape(-1, 3)

    def wrap(d):
        return d - BOXSIZE * onp.round(d / BOXSIZE)

    q_np = onp.asarray(q)
    dx_ours = wrap(pos_ours - q_np)
    dx_fft = wrap(pos_fft - q_np)
    diff = wrap(pos_ours - pos_fft)

    mean_spacing = BOXSIZE / RES
    rms_diff = onp.sqrt(onp.mean(onp.sum(diff ** 2, axis=-1)))
    rms_disp_ours = onp.sqrt(onp.mean(onp.sum(dx_ours ** 2, axis=-1)))
    rms_disp_fft = onp.sqrt(onp.mean(onp.sum(dx_fft ** 2, axis=-1)))

    print(f"\nmean interparticle spacing: {mean_spacing:.4f} Mpc/h")
    print(f"RMS displacement (ours):        {rms_disp_ours:.4f} Mpc/h")
    print(f"RMS displacement (reference):    {rms_disp_fft:.4f} Mpc/h")
    print(f"RMS position DIFFERENCE (ours vs reference): {rms_diff:.4f} Mpc/h")
    print(f"  as fraction of mean interparticle spacing: {rms_diff / mean_spacing:.4f}")
    print(f"  as fraction of RMS displacement itself:    {rms_diff / rms_disp_fft:.4f}")

    # distribution: what fraction of particles have moved apart by more than 1 grid cell / 0.5 cell?
    diff_mag = onp.sqrt(onp.sum(diff ** 2, axis=-1))
    for frac in [0.1, 0.25, 0.5, 1.0, 2.0]:
        thresh = frac * mean_spacing
        pct = 100.0 * onp.mean(diff_mag > thresh)
        print(f"  fraction of particles with |ours - ref| > {frac} x cell: {pct:.2f}%")


if __name__ == "__main__":
    main()
