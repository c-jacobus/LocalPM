"""LOCAL_PRIOR_PHASE0_CLOSURE.md P1/P1b -- blocking, do first.

The original LOCAL_PRIOR_IMPLEMENTATION.md sec 2.5 impulse-response measurement is invalid for a
non-translation-invariant operator (the closure spec sec 2.1): R=S H (H a separable symmetric FIR,
translation-invariant on the FINE mesh; S=decimation by F) gives, for a level's contribution
L_l = R_l^T Q_l R_l:

    <k'|L_l|k> = H(k') * Q_l(k_c) * H(k)   for k'=k+G, G a coarse reciprocal lattice vector

Setting Q_l=1 isolates the restriction/prolongation's own transfer:
- Diagonal transfer   M_l(k)   = H(k)^2           (G=0)
- Alias leakage       A_l(k)   = max_G |H(k+G)/H(k)|   (G != 0, the F^3-1 nonzero coarse
                                                          reciprocal lattice vectors)
which is exactly the filter's own stopband, evaluated where it matters (in-band), not assumed from
a generic "30-40 dB" budget (sec 2.2's correction: the tightest tolerance sets the requirement --
1e-3 needs >=60 dB, not 30-40).

H is the SAME `windowed_sinc_kernel` already validated in `hyppm/attic/telescoped_long_channel.py`
(Hann-windowed sinc, `local_restrict`/`prolongate`'s own filter) -- reused unmodified, not
reimplemented. H_3D(kx,ky,kz) = h_hat(kx)*h_hat(ky)*h_hat(kz) (separable, applied per-axis via
`_apply_fir_1d`). h_hat(k) = sum_x h[x]*cos(k*x*dx_fine) (real, since h is symmetric) -- evaluated
via the EXPLICIT finite cosine sum (valid at any real k, not just fine-grid modes), matching this
whole investigation's "fit/measure the continuum, not the grid" lesson.

Fine level (F=1): no restriction at all, M_fine=1 identically, A_fine=0 -- not measured, asserted.
"""
import numpy as onp

import prior_symbol_fit as P
from hyppm.attic.telescoped_long_channel import windowed_sinc_kernel

K_SPLIT = 0.04


def h_hat_1d(k, factor, half_width, dx_fine):
    """Fourier symbol of the 1D windowed-sinc restriction filter, evaluated at ANY real k (not
    just fine-grid modes) via the explicit finite cosine sum -- h is real & symmetric (h[x]=h[-x])
    so h_hat(k) = sum_x h[x]*cos(k*x*dx_fine), no imaginary part."""
    h = onp.asarray(windowed_sinc_kernel(factor, half_width))
    x = onp.arange(-half_width, half_width + 1)
    # k can be an array; broadcast over taps
    k = onp.atleast_1d(k)
    phase = k[:, None] * x[None, :] * dx_fine
    return (h[None, :] * onp.cos(phase)).sum(axis=1)


def H3D(kx, ky, kz, factor, half_width, dx_fine):
    return (h_hat_1d(kx, factor, half_width, dx_fine) *
           h_hat_1d(ky, factor, half_width, dx_fine) *
           h_hat_1d(kz, factor, half_width, dx_fine))


def measure_M_and_A(kx, ky, kz, factor, half_width, dx_fine):
    """M_l(k) = H(k)^2 (diagonal, G=0); A_l(k) = max over the factor^3-1 nonzero coarse
    reciprocal-lattice aliases G of |H(k+G)|/|H(k)|. G = (2*pi/(factor*dx_fine)) * (m1,m2,m3),
    m_i in a representative period of `factor` consecutive integers centered near 0."""
    H0 = H3D(kx, ky, kz, factor, half_width, dx_fine)
    Gc = 2.0 * onp.pi / (factor * dx_fine)
    lo = -(factor // 2)
    ms = onp.arange(lo, lo + factor)
    worst = onp.zeros_like(kx)
    for m1 in ms:
        for m2 in ms:
            for m3 in ms:
                if m1 == 0 and m2 == 0 and m3 == 0:
                    continue
                Hg = H3D(kx + m1 * Gc, ky + m2 * Gc, kz + m3 * Gc, factor, half_width, dx_fine)
                ratio = onp.abs(Hg) / onp.abs(H0)
                worst = onp.maximum(worst, ratio)
    return H0 ** 2, worst


def sample_shell_directions(kmag, n_dir=40, seed=0):
    """A modest set of directions per |k| shell for a stopband CHECK (not the fit's own sample --
    just enough directions, including axis/face/body rays, to catch a normalization bug or an
    under-designed filter)."""
    rng = onp.random.default_rng(seed)
    dirs = [
        (1.0, 0.0, 0.0), (1 / onp.sqrt(2), 1 / onp.sqrt(2), 0.0),
        (1 / onp.sqrt(3), 1 / onp.sqrt(3), 1 / onp.sqrt(3)),
    ]
    for _ in range(n_dir - len(dirs)):
        v = rng.normal(size=3)
        v = onp.abs(v) / onp.linalg.norm(v)
        dirs.append(tuple(v))
    dirs = onp.array(dirs)
    kx = kmag * dirs[:, 0]
    ky = kmag * dirs[:, 1]
    kz = kmag * dirs[:, 2]
    return kx, ky, kz


def report_level(name, factor, half_width, dx_fine, k_lo, k_hi, tol_diag):
    kmags = onp.linspace(max(k_lo, 1e-4), k_hi, 15)
    max_M_dev = 0.0
    max_A = 0.0
    for km in kmags:
        kx, ky, kz = sample_shell_directions(km, n_dir=40)
        M, A = measure_M_and_A(kx, ky, kz, factor, half_width, dx_fine)
        max_M_dev = max(max_M_dev, onp.max(onp.abs(1.0 - M)))  # deviation of M from 1 (informational)
        max_A = max(max_A, onp.max(A))
    # M -> 1 as k -> 0 check
    M0, _ = measure_M_and_A(onp.array([1e-5]), onp.array([0.0]), onp.array([0.0]), factor,
                            half_width, dx_fine)
    pass_A = max_A < tol_diag
    print(f"{name}: factor={factor} half_width={half_width}  M(k->0)={M0[0]:.10f}  "
         f"max|1-M| over band=[{k_lo},{k_hi}]: {max_M_dev:.4e}  "
         f"max A_l (alias leakage) over band: {max_A:.4e}  "
         f"req(P1b)={tol_diag:.1e}  pass={pass_A}", flush=True)
    return max_A, pass_A


def main():
    dx_fine = P.DX
    print(f"dx_fine={dx_fine:.6f}\n", flush=True)

    print("=== P1: M_l(k->0) should be 1 to 1e-6; M_fine=1 identically (no restriction) ===",
         flush=True)
    print("fine (F=1): M_fine = 1 identically, A_fine = 0 (no restriction) -- not measured.\n",
         flush=True)

    print("=== P1b: alias leakage / stopband, sweeping half_width until each level passes ===",
         flush=True)
    results = {}
    for hw in [8, 12, 16, 20, 24, 32]:
        a, passed = report_level("medium (F=2)", 2, hw, dx_fine, 0.3, 0.6, 1e-2)
        results[("medium", hw)] = (a, passed)
        if passed:
            break
    print()
    for hw in [12, 16, 20, 24, 32, 40, 48]:
        a, passed = report_level("coarse (F=4)", 4, hw, dx_fine, K_SPLIT, 0.3, 1e-3)
        results[("coarse", hw)] = (a, passed)
        if passed:
            break

    print("\nDONE", flush=True)
    return results


if __name__ == "__main__":
    main()
