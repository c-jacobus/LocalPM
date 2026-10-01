"""DRP (dispersion-relation-preserving, Tam & Webb 1993) gradient stencil (RESULTS.md, "seventeenth
session", task 4 -- deferred five sessions running, per the user "the single highest-leverage
unresolved item"). Momentum-conserving BY CONSTRUCTION: any antisymmetric (odd) finite-difference
stencil has a purely imaginary, odd Fourier symbol, which is exactly the property
`kernelsplit.D1_symbol`'s own docstring identifies as what makes the standard central-difference
gradient exactly momentum-conserving -- a wider antisymmetric stencil inherits this for free,
`assert_momentum_conserved` validates it without any special-casing.

Coefficients DERIVED here via least-squares (not taken from published Tam-Webb tables, to avoid
misremembering literature values under time pressure): fit the (2m+1)-point antisymmetric
stencil's Fourier symbol `2/dx * sum_j a_j sin(j k dx)` to the ideal `ik` over `k in [0, 0.8*k_Nyq]`
(dx=1 units, rescaled by the actual mesh dx at use time). m=6 (13-point stencil) was needed to
reach the user's quoted target (symbol/k ~ 0.97 at 0.8*k_Nyq) with a well-conditioned fit (max
relative error 6% over the whole target range) -- m=3-4 (the user's suggested width) only reaches
0.82-0.91 with plain least-squares; a naive point-weighted fit that pushes m=3-4 closer to 0.97
was tried and found to catastrophically overfit (max relative error blowing up to >100% elsewhere
in the range) -- NOT used. m=6 is a modest constant-factor cost increase over m=3-4 (still O(1)
taps per point, no FFT), and reaches the target number the user actually quoted.
"""
import numpy as onp
import jax.numpy as jnp

DRP_M = 6


def fit_drp_coeffs(m, k_target_frac=0.8, n_samples=2000):
    """Least-squares fit of an m-tap-per-side antisymmetric stencil's Fourier symbol to ik, over
    k in [0, k_target_frac * pi] (dx=1 units -- caller rescales by 1/dx at use time)."""
    k_max = k_target_frac * onp.pi
    k_samples = onp.linspace(1e-6, k_max, n_samples)
    A = onp.zeros((n_samples, m))
    for j in range(1, m + 1):
        A[:, j - 1] = 2 * onp.sin(j * k_samples)
    coeffs, *_ = onp.linalg.lstsq(A, k_samples, rcond=None)
    return coeffs


DRP_COEFFS = fit_drp_coeffs(DRP_M)


def drp_symbol(kv, dx, coeffs=DRP_COEFFS):
    """Exact Fourier symbol of gradient_drp's stencil: i * (2/dx) * sum_j a_j sin(j*k*dx)."""
    s = 0.0
    for j, a in enumerate(coeffs, start=1):
        s = s + a * jnp.sin(j * kv * dx)
    return 1j * (2.0 / dx) * s


def gradient_drp(phi, dx, axis, coeffs=DRP_COEFFS):
    """DRP gradient: (1/dx) * sum_j a_j * (phi[i+j] - phi[i-j]), periodic wrap. Antisymmetric by
    construction (only forward-minus-backward roll differences), hence purely imaginary/odd
    Fourier symbol -- momentum-conserving for free, same mechanism as `operators.gradient`."""
    out = jnp.zeros_like(phi)
    for j, a in enumerate(coeffs, start=1):
        out = out + a * (jnp.roll(phi, -j, axis=axis) - jnp.roll(phi, j, axis=axis))
    return out / dx


def sanity_checks():
    print(f"DRP_M={DRP_M}, coeffs={DRP_COEFFS}")
    # 1. reduces-to-central-difference check at m=1 (a1=0.5) -- verify gradient_drp(m=1) matches
    #    operators.gradient exactly
    from hyppm.operators import gradient
    rng = onp.random.default_rng(0)
    phi = jnp.asarray(rng.normal(size=(16, 16, 16)))
    dx = 1.7
    g_central = gradient(phi, dx, axis=0)
    g_drp_as_central = gradient_drp(phi, dx, 0, coeffs=onp.array([0.5]))
    max_diff = float(jnp.max(jnp.abs(g_central - g_drp_as_central)))
    print(f"sanity 1 (gradient_drp with m=1,a1=0.5 vs operators.gradient): max|diff|={max_diff:.3e}")
    assert max_diff < 1e-12

    # 2. transfer function at key points
    for frac in [0.25, 0.5, 0.75, 0.8, 1.0]:
        k = frac * onp.pi / dx
        symbol = drp_symbol(k, dx)
        ideal = 1j * k
        print(f"  k={frac}*k_Nyq: |symbol|/|k| = {abs(complex(symbol))/k:.4f}  "
              f"(central-diff would give {onp.sin(frac*onp.pi)/(frac*onp.pi):.4f})")


if __name__ == "__main__":
    sanity_checks()
