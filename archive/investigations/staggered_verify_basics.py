"""Step 1 (continued) + step 2's reversibility half of the staggered vector-field task: verify,
numerically, that (a) L'(g) := D_bwd(D_fwd(g)) == D_fwd(D_bwd(g)) == operators.apply_laplacian(g,
dx) in full 3D (jnp.roll operators, not just the 1D dense check in staggered_adjoint_check.py),
and (b) hyperbolic.step / step_inverse remain EXACT algebraic inverses of each other when reused
unmodified on a face-registered field + a staggered source (D_fwd(delta_res)) -- to the same
~1e-16 floor Gate D uses for the co-located case, verified directly rather than assumed just
because "the recursion structure is the same".
"""
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm import hyperbolic
from staggered_field_solver import D_fwd, verify_L_prime_matches_laplacian, field_subcycle_stagg


def main():
    print("=== (a) L'(g) == apply_laplacian(g, dx), 3D jnp.roll check ===")
    max_err = verify_L_prime_matches_laplacian(shape=(10, 10, 10), dx=1.37, seed=0)
    print(f"  max abs error over both compositions, all 3 axes, and the full 3D sum: {max_err:.3e}")
    assert max_err < 1e-12, "L' should equal apply_laplacian to machine precision"
    print("  PASS.")

    print("\n=== (b) Reversibility of hyperbolic.step/step_inverse reused on a staggered field ===")
    key = jax.random.PRNGKey(1)
    shape = (12, 12, 12)
    dx, deta, cs, tau = 1.4, 0.31, 1.0, 0.6
    k1, k2, k3 = jax.random.split(key, 3)
    delta_res = jax.random.normal(k1, shape, dtype=jnp.float64) * 0.3
    g0 = jax.random.normal(k2, shape, dtype=jnp.float64) * 0.1
    g_prev0 = jax.random.normal(k3, shape, dtype=jnp.float64) * 0.1

    source = D_fwd(delta_res, dx, axis=0)  # Design A source for the x-component

    # single-step forward then inverse
    g1, g0_out = hyperbolic.step(g0, g_prev0, source, dx, deta, cs, tau)
    g0_rec, g_prev0_rec = hyperbolic.step_inverse(g1, g0_out, source, dx, deta, cs, tau)
    err_g0 = float(jnp.abs(g0_rec - g0).max() / (jnp.abs(g0).max() + 1e-300))
    err_gprev0 = float(jnp.abs(g_prev0_rec - g_prev0).max() / (jnp.abs(g_prev0).max() + 1e-300))
    print(f"  single-step round trip: max rel err (g)={err_g0:.3e}, (g_prev)={err_gprev0:.3e}")
    assert err_g0 < 1e-14 and err_gprev0 < 1e-14

    # multi-substep (field_subcycle-style scan) round trip, m=37 substeps
    m = 37
    g_fwd, g_prev_fwd = field_subcycle_stagg(g0, g_prev0, source, dx, deta, cs, tau, m)

    def body_inv(carry, _):
        a, b = carry
        return hyperbolic.step_inverse(a, b, source, dx, deta, cs, tau), None
    (g_back, g_prev_back), _ = jax.lax.scan(body_inv, (g_fwd, g_prev_fwd), None, length=m)
    err_g_multi = float(jnp.abs(g_back - g0).max() / (jnp.abs(g0).max() + 1e-300))
    err_gprev_multi = float(jnp.abs(g_prev_back - g_prev0).max() / (jnp.abs(g_prev0).max() + 1e-300))
    print(f"  {m}-substep round trip: max rel err (g)={err_g_multi:.3e}, (g_prev)={err_gprev_multi:.3e}")
    assert err_g_multi < 1e-12 and err_gprev_multi < 1e-12
    print("  PASS: reversibility carries over exactly, unmodified, to the staggered usage.")


if __name__ == "__main__":
    main()
