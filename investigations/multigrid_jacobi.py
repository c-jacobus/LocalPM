"""Per the user's explicit next step ("If not we will try Jacobi Relaxation"): the exhaustive
tau/half_width exploration (multigrid_smoothing_sweep{,2,3}.py, multigrid_halfwidth_sweep2.py)
found the damped-leapfrog "smoother" this project's V-cycle inherited from `hyperbolic.step` has no
tuning that beats plain no-correction relaxation -- its best-case coarse-correction limit is
mathematically equivalent to applying no correction at all. Jacobi relaxation is the textbook
multigrid smoother specifically BECAUSE weighted Jacobi's own per-mode damping factor is well
understood and tunable via a single scalar weight `omega`, unlike a 2nd-order time-stepper whose
damping is entangled with wave propagation.

SCOPE: Jacobi replaces ONLY the coarse-level CORRECTION solve (`L*e_c = r_coarse`, a genuine
static elliptic problem -- exactly what Jacobi is built for), not the fine level's own field
evolution (which stays `hyperbolic.step`, already confirmed near-optimal at this project's
existing tau convention in the smoothing sweeps). This means the V-cycle's reversibility mechanism
(the correction `e_fine` is carried as an explicit auxiliary state element, never recomputed by
inverting the mechanism that built it) carries over UNCHANGED -- `mg_vcycle_step_inverse` never
needs to invert Jacobi's own iteration, only subtract the stored `e_fine`, exactly as before.

Standard weighted Jacobi for `L*phi=delta` (7-point stencil, `L*phi = (sum of 6 neighbors -
6*phi)/dx^2`, diagonal D=-6/dx^2): `phi_new = phi + omega*D^-1*(delta - L*phi)`. Verified below
against a KNOWN analytic solution (a single low-k Fourier mode, `phi_k = -delta_k/k^2` in the
continuum limit) before trusting it in the V-cycle.
"""
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

from hyppm.operators import apply_laplacian


def jacobi_relax(e0, source, dx, omega, k_iters):
    """k_iters weighted-Jacobi sweeps solving L*e = source (periodic, 7-point stencil), starting
    from e0. Returns the final e."""
    d_inv = -dx ** 2 / 6.0

    def body(e, _):
        Le = apply_laplacian(e, dx)
        e_next = e + omega * d_inv * (source - Le)
        return e_next, None

    e, _ = jax.lax.scan(body, e0, None, length=k_iters)
    return e


if __name__ == "__main__":
    print("=== Standalone correctness check: does Jacobi converge to the RIGHT analytic answer? ===")
    n = 32
    dx = 1.0
    boxsize = n * dx
    kx = onp.fft.fftfreq(n, d=dx) * 2 * onp.pi
    K1, K2, K3 = onp.meshgrid(kx, kx, kx, indexing="ij")

    rng = onp.random.default_rng(0)
    source = jnp.asarray(rng.normal(size=(n, n, n)))
    source = source - jnp.mean(source)   # periodic Poisson needs a zero-mean source

    # Exact solution via FFT (reference only, not a candidate mechanism -- see CLAUDE.md's own FFT
    # non-negotiable notes; used HERE purely to validate Jacobi's correctness before trusting it).
    fsource = jnp.fft.fftn(source)
    k2 = jnp.asarray(K1 ** 2 + K2 ** 2 + K3 ** 2)
    # discrete Laplacian's own Fourier symbol (not the continuum -k^2) for a fair comparison
    lam_disc = jnp.asarray(2 * (onp.cos(K1 * dx) + onp.cos(K2 * dx) + onp.cos(K3 * dx) - 3) / dx ** 2)
    inv_lam = jnp.where(jnp.abs(lam_disc) > 1e-300, 1.0 / lam_disc, 0.0)
    phi_exact = jnp.real(jnp.fft.ifftn(inv_lam * fsource))

    for omega in [0.3, 0.5, 2.0 / 3.0, 0.8, 1.0, 6.0 / 7.0]:
        e0 = jnp.zeros_like(source)
        for k_iters in [10, 50, 200, 1000]:
            e = jacobi_relax(e0, source, dx, omega, k_iters)
            rel_err = float(jnp.linalg.norm(e - phi_exact) / jnp.linalg.norm(phi_exact))
            print(f"  omega={omega:.4f}  k_iters={k_iters:>5}  rel_err vs exact = {rel_err:.4e}")
        print()
