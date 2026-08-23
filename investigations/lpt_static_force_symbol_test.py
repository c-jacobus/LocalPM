"""SMOOTHED_LPT_MESH.md sec 2.3: is the non-monotonic ~15% `P_ours/P_discodj` dip (measured at
RES=64 AND RES=128, same fractional k/k_Nyquist location) a pure OPERATOR-PAIR effect, or a
DYNAMICAL one? This computes both composite symbols ANALYTICALLY (no simulation) and compares
their predicted ratio, shell-averaged over the actual 3D FFT k-grid, against the measured curve.

Ours: `hyperbolic.step`'s relaxation converges to `apply_laplacian(phi)=delta` (OUR OWN discrete
7-point-stencil Laplacian, `kernelsplit.lambda_disc`), then force = `-operators.gradient(phi)`
(2nd-order central difference, `kernelsplit.D1_symbol`). Composite (per-axis):
    force_ours_hat_i(k) = -D1_symbol(k_i) / lambda_disc(k) * delta_hat(k)

DiscoDJ's own `evaluate_acceleration(method="pm", grad_kernel_order=4, laplace_kernel_order=0)`
(read directly from `discodj.core.kernels.gradient_kernel`/`inv_laplace_kernel`, not guessed):
`laplace_kernel_order=0` is the EXACT spectral inverse Laplacian (`-1/k^2`); `grad_kernel_order=4`
is a 4th-order finite-difference gradient SYMBOL (not a real-space stencil -- applied
multiplicatively in Fourier space, mathematically equivalent to a real-space 5-point stencil).
Composite (per-axis, w=k_i*dx):
    force_discodj_hat_i(k) = [i/6/dx*(8 sin(w) - sin(2w))] / k^2 * delta_hat(k)

True force: force_hat_i(k) = i*k_i/|k|^2 * delta_hat(k).

Shell-averaged prediction: P_ratio_predicted(k) = <|force_ours|^2>_shell / <|force_discodj|^2>_shell
(aggregate-then-ratio, per this project's own standing rule), compared directly against the
measured `discodj_pm_baseline_compare{,_res128}.json` curve.
"""
import json

import numpy as onp

RESULTS_DIR = "/global/u1/c/cjacobus/LocalPM/results/p_suite"


def predict_ratio(res, boxsize, n_bins=10):
    dx = boxsize / res
    # Full 3D rfft k-grid, matching this project's own FFT convention.
    k1d = 2 * onp.pi * onp.fft.fftfreq(res, d=dx)
    k1d_r = 2 * onp.pi * onp.fft.rfftfreq(res, d=dx)
    kx, ky, kz = onp.meshgrid(k1d, k1d, k1d_r, indexing="ij")
    kmag = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    kmag_safe = onp.where(kmag > 0, kmag, 1.0)

    # Ours: lambda_disc (3D discrete Laplacian) + D1_symbol per axis (2nd-order central diff).
    lambda_disc = -(4.0 / dx ** 2) * (onp.sin(kx * dx / 2) ** 2 + onp.sin(ky * dx / 2) ** 2
                                      + onp.sin(kz * dx / 2) ** 2)
    lambda_disc_safe = onp.where(lambda_disc != 0, lambda_disc, 1.0)
    D1_x = 1j * onp.sin(kx * dx) / dx
    D1_y = 1j * onp.sin(ky * dx) / dx
    D1_z = 1j * onp.sin(kz * dx) / dx
    force_ours_sq = (onp.abs(D1_x) ** 2 + onp.abs(D1_y) ** 2 + onp.abs(D1_z) ** 2) / lambda_disc_safe ** 2

    # DiscoDJ: exact spectral Laplacian (-1/k^2) + grad_kernel_order=4 per axis.
    def d1_4(k):
        w = k * dx
        return 1j / dx * (8 * onp.sin(w) - onp.sin(2 * w)) / 6.0

    D1_4x, D1_4y, D1_4z = d1_4(kx), d1_4(ky), d1_4(kz)
    force_discodj_sq = (onp.abs(D1_4x) ** 2 + onp.abs(D1_4y) ** 2 + onp.abs(D1_4z) ** 2) / kmag_safe ** 4

    # True force: |k|^2/|k|^4 = 1/|k|^2 (not needed for the RATIO, cancels, but kept for clarity).
    # P_ratio_predicted(k) = <force_ours_sq>_shell / <force_discodj_sq>_shell (aggregate first).
    k_nyq = onp.pi / dx
    bins = onp.linspace(0, k_nyq, n_bins + 1)
    bins[0] = 1e-10
    k_centers, ratios = [], []
    for i in range(n_bins):
        mask = (kmag >= bins[i]) & (kmag < bins[i + 1]) & (kmag > 0)
        if not onp.any(mask):
            continue
        num = onp.mean(force_ours_sq[mask])
        den = onp.mean(force_discodj_sq[mask])
        k_centers.append(onp.mean(kmag[mask]))
        ratios.append(num / den)
    return onp.array(k_centers), onp.array(ratios), k_nyq


def main():
    for res, boxsize, tag in [(64, 2000.0, ""), (128, 2000.0, "_res128")]:
        k_pred, ratio_pred, k_nyq = predict_ratio(res, boxsize)
        print(f"\n=== RES={res}, BOXSIZE={boxsize}, k_Nyq={k_nyq:.4f} ===")
        print(f"{'k':>8} {'k/k_Nyq':>8} {'P_ratio_predicted':>18}")
        for k, r in zip(k_pred, ratio_pred):
            print(f"{k:8.4f} {k / k_nyq:8.4f} {r:18.4f}")

        try:
            with open(f"{RESULTS_DIR}/discodj_pm_baseline_compare{tag}.json") as f:
                measured = json.load(f)
            r1 = measured["delta_true_vs_discodj"]
            k_m, P_a, P_b = onp.array(r1["k"]), onp.array(r1["P_a"]), onp.array(r1["P_b"])
            ratio_m = P_a / P_b
            print(f"\nmeasured (from delta_true dynamics, same config):")
            print(f"{'k':>8} {'k/k_Nyq':>8} {'P_ratio_measured':>18}")
            for k, r in zip(k_m, ratio_m):
                print(f"{k:8.4f} {k / k_nyq:8.4f} {r:18.4f}")
        except FileNotFoundError:
            print(f"  (no measured comparison file for tag={tag})")


if __name__ == "__main__":
    main()
