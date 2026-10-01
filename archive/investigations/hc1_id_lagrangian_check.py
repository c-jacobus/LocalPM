"""HC1 -- Quijote ID -> Lagrangian index verification, BLOCKING per DIFFERENTIABLE_HALO_
COLLAPSE.md. Not assumed: Quijote's own `disp_IC.npy` (KALEIDO's own pipeline, re-indexed from
Gadget's block-structured particle IDs back onto the standard (i,j,k) Lagrangian grid) is
independently verified here by reconstructing the pure Zel'dovich displacement field and checking
two REAL physical properties that a scrambled/transposed index convention would break even though
bulk statistics (RMS, P(k)) would not:

1. curl(psi) ~ 0 -- psi=grad(phi) at 1LPT is curl-free BY CONSTRUCTION. This is only visible in a
   FINITE-DIFFERENCE curl if array-adjacent entries correspond to PHYSICALLY-adjacent particles,
   which is exactly the guarantee a correct ID->Lagrangian-index mapping provides and a scrambled
   one would violate -- a wrong convention "produces a transposed field that looks statistically
   plausible" (design brief's own words) but would NOT pass this check.
2. RMS(psi) matches the analytic linear-theory prediction at z_ic=127, computed independently via
   DiscoDJ's own `evaluate_linear_ps` (Eisenstein-Hu already validated elsewhere this project).
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from pathlib import Path

from discodj import DiscoDJ

QUIJOTE_DIR = Path("/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/0")
BOXSIZE = 1000.0
RES = 512
DX = BOXSIZE / RES
Z_IC = 127.0
A_IC = 1.0 / (1.0 + Z_IC)

QUIJOTE_COSMO_KWARGS = dict(Omega_c=0.3175 - 0.049, Omega_b=0.049, h=0.6711, n_s=0.9624,
                            sigma8=0.834)


def wrap_pm(d, boxsize):
    return d - boxsize * onp.round(d / boxsize)


def central_diff_component(field_component, axis, dx):
    """d(field_component)/d(q_axis) via central differences with minimum-image wrap, periodic."""
    plus = onp.roll(field_component, -1, axis=axis)
    minus = onp.roll(field_component, 1, axis=axis)
    diff = wrap_pm(plus - minus, BOXSIZE)
    return diff / (2 * dx)


def main():
    print("=== HC1: Quijote ID -> Lagrangian index verification ===", flush=True)
    psi = onp.load(QUIJOTE_DIR / "disp_IC.npy")  # (512,512,512,3), claimed dense (i,j,k) order
    print(f"psi.shape={psi.shape}, dtype={psi.dtype}", flush=True)

    max_abs_psi = onp.abs(psi).max()
    print(f"max|psi component| = {max_abs_psi:.4f} Mpc/h (L/2={BOXSIZE/2})", flush=True)
    assert max_abs_psi < BOXSIZE / 2, "psi already exceeds L/2 -- minimum-image wrap needed before use"

    rms_psi_measured = float(onp.sqrt(onp.mean(psi ** 2)))
    rms_per_component = [float(onp.sqrt(onp.mean(psi[..., i] ** 2))) for i in range(3)]
    print(f"RMS(psi) [all components combined] = {rms_psi_measured:.6f} Mpc/h", flush=True)
    print(f"RMS per component (x,y,z) = {rms_per_component}", flush=True)

    # curl(psi) via central differences, minimum-image wrapped
    psi_x, psi_y, psi_z = psi[..., 0], psi[..., 1], psi[..., 2]
    dpsiz_dy = central_diff_component(psi_z, axis=1, dx=DX)
    dpsiy_dz = central_diff_component(psi_y, axis=2, dx=DX)
    dpsix_dz = central_diff_component(psi_x, axis=2, dx=DX)
    dpsiz_dx = central_diff_component(psi_z, axis=0, dx=DX)
    dpsiy_dx = central_diff_component(psi_y, axis=0, dx=DX)
    dpsix_dy = central_diff_component(psi_x, axis=1, dx=DX)

    curl_x = dpsiz_dy - dpsiy_dz
    curl_y = dpsix_dz - dpsiz_dx
    curl_z = dpsiy_dx - dpsix_dy
    curl_mag = onp.sqrt(curl_x ** 2 + curl_y ** 2 + curl_z ** 2)
    rms_curl = float(onp.sqrt(onp.mean(curl_mag ** 2)))

    # compare against the RMS of a genuine gradient-magnitude quantity for scale: |grad psi_x|
    # component (same finite-difference operator, so directly comparable units)
    grad_scale = float(onp.sqrt(onp.mean(dpsix_dy ** 2 + dpsix_dz ** 2 + dpsiy_dx ** 2)))
    print(f"RMS(curl psi) = {rms_curl:.6e} (dimensionless: 1/Mpc*h... same units as d(psi)/dq)",
         flush=True)
    print(f"RMS(individual off-diagonal strain component) for scale = {grad_scale:.6e}", flush=True)
    print(f"ratio RMS(curl)/RMS(strain component) = {rms_curl/grad_scale:.4f} "
         f"(should be << 1 if curl-free / ID convention correct)", flush=True)

    # analytic linear-theory RMS(psi) prediction, independent of the measured field
    dj = DiscoDJ(dim=3, res=4, boxsize=BOXSIZE, cosmo=QUIJOTE_COSMO_KWARGS, precision="double")
    dj = dj.with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu")

    # <|psi|^2> = (1/(2pi)^3) * integral d^3k P_lin(k)/k^2  (Zel'dovich: psi_hat = i k/k^2 delta_hat)
    # numerically: sum over the actual FFT grid modes, matching the discreteness of the real field.
    from discodj.core.grids import get_fourier_grid
    grid = get_fourier_grid((RES, RES, RES), boxsize=BOXSIZE, sparse_k_vecs=False, full=False,
                            relative=False, dtype_num=64, with_jax=False)
    kx, ky, kz = onp.broadcast_arrays(*grid["k_vecs"])
    kmag2 = kx ** 2 + ky ** 2 + kz ** 2
    kmag = onp.sqrt(kmag2)
    kmag_flat = kmag.reshape(-1)
    kmag_flat = kmag_flat[kmag_flat > 0]
    # batch the linear PS evaluation (dj.evaluate_linear_ps is elementwise over k)
    Plin_flat = onp.asarray(dj.evaluate_linear_ps(A_IC, jnp.asarray(kmag_flat)))
    # sum P_lin(k)/k^2 over all nonzero modes, normalize by N^3 (real-space variance <-> discrete
    # Parseval convention consistent with this project's own `power_and_cross` normalization)
    sum_psi_power_per_axis = onp.sum(Plin_flat / kmag_flat ** 2) / (BOXSIZE ** 3)
    rms_psi_predicted_per_axis = float(onp.sqrt(sum_psi_power_per_axis))
    print(f"\nRMS(psi) per component, LINEAR-THEORY PREDICTION (independent) = "
         f"{rms_psi_predicted_per_axis:.6f} Mpc/h", flush=True)
    print(f"RMS(psi) per component, MEASURED (mean of 3 components) = "
         f"{onp.mean(rms_per_component):.6f} Mpc/h", flush=True)
    ratio = onp.mean(rms_per_component) / rms_psi_predicted_per_axis
    print(f"ratio measured/predicted = {ratio:.4f}", flush=True)

    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
