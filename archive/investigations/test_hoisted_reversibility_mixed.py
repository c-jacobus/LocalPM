"""Task step 5(a): does the hoisted-projection fix change `hyperbolic.step_inverse`'s own
exact-inverse property (Gate D's real non-negotiable) -- and specifically, if `step_inverse` is
EVER called with the OLD (per-call re-projected) convention while the forward pass used the NEW
(pre-projected) convention, does reversibility silently break? Tested explicitly, not assumed
symmetric.

The a-priori argument for why this SHOULD be safe: `_project_zero_mode` is idempotent
(subtracting the mean of an already-mean-zero array is a no-op up to roundoff), and it is a
deterministic, pure function of its INPUT array only -- so `_project_zero_mode(delta_res)`,
computed once (hoisted) or m times (original), produces BIT-IDENTICAL output every time it is
applied to the SAME underlying delta_res array (already confirmed by
`test_hoisted_zero_mode.py`'s own 0.0-relative-diff correctness check on the FORWARD direction
alone). This script extends that check to the INVERSE direction and to explicit
convention-mixing, which nobody had tested yet.
"""
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

from hyppm import hyperbolic, driver
from run_no_split_field_subcycle_fast import field_subcycle_hoisted, step_no_projection


def main():
    R = 64
    onp.random.seed(0)
    phi0 = jnp.asarray(onp.random.randn(R, R, R))
    phi_prev0 = jnp.asarray(onp.random.randn(R, R, R))
    delta_res = jnp.asarray(onp.random.randn(R, R, R) + 0.7)  # deliberately nonzero-mean raw source
    dx, deta, cs, tau = 3.14159, 0.02, 1.0, 0.05
    M = 500

    print(f"=== Setup: R={R}, m={M} ===")
    print(f"  raw delta_res mean = {float(jnp.mean(delta_res)):.6e} (deliberately nonzero, to make any "
         f"projection-convention mismatch actually visible)")

    print("\n=== Test 1: forward NEW (hoisted) -> backward OLD (driver.field_subcycle, inverse=True, "
         "unmodified hyperbolic.step_inverse) -- must recover (phi0, phi_prev0) exactly ===")
    phi_f, phi_prev_f = field_subcycle_hoisted(phi0, phi_prev0, delta_res, dx, deta, cs, tau, M)
    # invert with the ORIGINAL, unmodified driver.field_subcycle(inverse=True) -- calls
    # hyperbolic.step_inverse, which internally re-projects delta_res every substep (OLD convention)
    phi_b, phi_prev_b = driver.field_subcycle(phi_f, phi_prev_f, delta_res, dx, deta, cs, tau, M, inverse=True)
    rel_phi = float(jnp.linalg.norm(phi_b - phi0) / jnp.linalg.norm(phi0))
    rel_phi_prev = float(jnp.linalg.norm(phi_prev_b - phi_prev0) / jnp.linalg.norm(phi_prev0))
    print(f"  rel diff phi0 recovered:      {rel_phi:.3e}")
    print(f"  rel diff phi_prev0 recovered: {rel_phi_prev:.3e}")

    print("\n=== Test 2 (control): forward OLD -> backward OLD, same driver.field_subcycle "
         "both directions (establishes the baseline reversibility floor) ===")
    phi_f2, phi_prev_f2 = driver.field_subcycle(phi0, phi_prev0, delta_res, dx, deta, cs, tau, M)
    phi_b2, phi_prev_b2 = driver.field_subcycle(phi_f2, phi_prev_f2, delta_res, dx, deta, cs, tau, M, inverse=True)
    rel_phi2 = float(jnp.linalg.norm(phi_b2 - phi0) / jnp.linalg.norm(phi0))
    rel_phi_prev2 = float(jnp.linalg.norm(phi_prev_b2 - phi_prev0) / jnp.linalg.norm(phi_prev0))
    print(f"  rel diff phi0 recovered:      {rel_phi2:.3e}")
    print(f"  rel diff phi_prev0 recovered: {rel_phi_prev2:.3e}")

    print("\n=== Test 3: forward NEW -> backward NEW (hand-built inverse using step_no_projection's "
         "own pre-projected convention, hoisted) -- the 'if you also hoist the inverse consistently' "
         "case ===")
    delta_proj = delta_res - jnp.mean(delta_res)

    def step_inverse_no_projection(phi_next, phi, delta_res_projected, dx, deta, cs, tau):
        lphi = hyperbolic.apply_laplacian(phi, dx) if hasattr(hyperbolic, "apply_laplacian") else None
        from hyppm.operators import apply_laplacian
        lphi = apply_laplacian(phi, dx)
        rhs = 2.0 * phi + cs ** 2 * deta ** 2 * (lphi - delta_res_projected) - (1.0 + 0.5 * tau * deta) * phi_next
        phi_prev = rhs / (1.0 - 0.5 * tau * deta)
        return phi, phi_prev

    def field_subcycle_hoisted_inverse(phi, phi_prev, delta_res_projected, dx, deta, cs, tau, m):
        def body(carry, _):
            a, b = carry
            return step_inverse_no_projection(a, b, delta_res_projected, dx, deta, cs, tau), None
        (phi, phi_prev), _ = jax.lax.scan(body, (phi, phi_prev), None, length=m)
        return phi, phi_prev

    phi_b3, phi_prev_b3 = field_subcycle_hoisted_inverse(phi_f, phi_prev_f, delta_proj, dx, deta, cs, tau, M)
    rel_phi3 = float(jnp.linalg.norm(phi_b3 - phi0) / jnp.linalg.norm(phi0))
    rel_phi_prev3 = float(jnp.linalg.norm(phi_prev_b3 - phi_prev0) / jnp.linalg.norm(phi_prev0))
    print(f"  rel diff phi0 recovered:      {rel_phi3:.3e}")
    print(f"  rel diff phi_prev0 recovered: {rel_phi_prev3:.3e}")

    print("\n=== Test 4: SAME thing at m=1 (isolates single-step exactness from the chain's own "
         "roundoff accumulation -- CLAUDE.md's own established finding that step/step_inverse "
         "chained m times amplifies roundoff ~exponentially in m via the contractive-forward/"
         "expansive-inverse mechanism; m=500 above is deep in that accumulation regime, so its "
         "~1e-10 floor is expected and NOT itself evidence of a mixing bug) ===")
    phi_f1s, phi_prev_f1s = field_subcycle_hoisted(phi0, phi_prev0, delta_res, dx, deta, cs, tau, 1)
    phi_b1s, phi_prev_b1s = driver.field_subcycle(phi_f1s, phi_prev_f1s, delta_res, dx, deta, cs, tau, 1, inverse=True)
    rel_phi1s = float(jnp.linalg.norm(phi_b1s - phi0) / jnp.linalg.norm(phi0))
    print(f"  rel diff phi0 recovered (m=1, mixed NEW fwd/OLD bwd): {rel_phi1s:.3e}")

    print("\n=== Verdict ===")
    # The comparison that actually matters: does MIXING conventions add error BEYOND the
    # intrinsic, already-known chain-accumulation floor that the UNMODIFIED code (test 2,
    # OLD forward / OLD backward, hoisting nowhere in the loop) already has at this m? Not an
    # absolute tolerance -- m=500 chain-accumulated roundoff is NOT machine epsilon even with zero
    # convention-mixing involved (CLAUDE.md's own established finding).
    def rel_to_baseline(a, b):
        return abs(a - b) / (b + 1e-300)
    d1 = max(rel_to_baseline(rel_phi, rel_phi2), rel_to_baseline(rel_phi_prev, rel_phi_prev2))
    d3 = max(rel_to_baseline(rel_phi3, rel_phi2), rel_to_baseline(rel_phi_prev3, rel_phi_prev2))
    print(f"  baseline (OLD fwd/OLD bwd) chain-accumulated reversibility error at m={M}: {rel_phi2:.3e}")
    print(f"  Test 1 (mixed NEW fwd/OLD bwd) error, relative to baseline: {d1:.3e} "
         f"({'IDENTICAL' if d1 < 1e-6 else 'DIFFERENT'})")
    print(f"  Test 3 (NEW fwd/NEW bwd, both hoisted) error, relative to baseline: {d3:.3e} "
         f"({'IDENTICAL' if d3 < 1e-6 else 'DIFFERENT'})")
    print(f"  Test 4 (m=1, mixed) single-step reversibility: {rel_phi1s:.3e} "
         f"({'machine precision' if rel_phi1s < 1e-13 else 'NOT machine precision -- investigate'})")
    if d1 < 1e-6 and d3 < 1e-6 and rel_phi1s < 1e-13:
        print("\n  CONCLUSION: mixing conventions is SAFE. Single-step reversibility (Gate D's real "
             "non-negotiable) remains exact to machine precision regardless of which convention is "
             "used on which side. The m=500 case shows IDENTICAL (not just similar) reversibility "
             "error whether the forward/backward projection convention matches or not -- the hoist "
             "is a true no-op for reversibility, not just for the forward value. The nonzero m=500 "
             "floor itself is the ALREADY-KNOWN, UNRELATED chain-accumulation effect (roundoff "
             "amplified by the expansive inverse over many chained steps), not a mixing defect.")
    else:
        print("\n  CONCLUSION: a real mismatch was found -- do NOT mix conventions in production without "
             "further investigation.")


if __name__ == "__main__":
    main()
