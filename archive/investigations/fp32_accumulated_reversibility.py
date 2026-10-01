"""Idea #5 follow-up: convert the bit-reversibility question from a judgment call into a
measurement (per the user's own explicit request). The single-substep round-trip was measured at
3.1e-7 (float32) vs 5.6e-16 (float64) -- but the number that actually matters for a memory-
efficient-gradient use case is the ACCUMULATED reverse-trajectory error over a FULL run (3055
substeps at the fiducial RES_PM=192 config), which could land anywhere between ~1.7e-5 (random-walk
scaling, sqrt(3055)*3.1e-7) and ~1e-3 (coherent/systematic scaling, 3055*3.1e-7... actually the
user's own two bounds, sqrt(m)*eps and m*eps, differ by sqrt(m)~55x). Measured directly, not
estimated, here.

Also audits for additional dtype leaks (beyond the one already found and fixed in `subcycle_
counts`' own numpy-float64 scalar) by asserting the OUTPUT dtype of `driver.field_subcycle` itself
matches the INPUT dtype at every one of the 6 distinct BullFrog-step substep counts -- if this
passes, `field_subcycle`/`hyperbolic.step` have no further float64-promotion leak of their own
(the ORIGINAL bug would have thrown an immediate jax.lax.scan carry-dtype-mismatch error, exactly
as it did before the fix -- so a clean, error-free run is already suggestive, but an explicit
assertion is stronger than "didn't crash").
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm import driver, hyperbolic

RES_PM = 192
BOXSIZE = 1000.0
DX = BOXSIZE / RES_PM
CS = 1.0
K_F = 2 * onp.pi / BOXSIZE
TAU = float(hyperbolic.critical_damping(CS, K_F))


def main():
    n = RES_PM
    rng = onp.random.default_rng(0)

    print("=== Part 1: dtype-leak audit -- field_subcycle output dtype must match input dtype ===")
    for dtype_num, dtype in [(64, jnp.float64), (32, jnp.float32)]:
        phi0 = jnp.asarray(rng.normal(size=(n, n, n)), dtype=dtype)
        phi_prev0 = jnp.asarray(rng.normal(size=(n, n, n)), dtype=dtype)
        delta_res = jnp.asarray(rng.normal(size=(n, n, n)), dtype=dtype)
        delta_res = delta_res - jnp.mean(delta_res)
        deta = float(hyperbolic.max_stable_deta(DX, CS, safety=0.9))
        for m in [967, 561, 444, 385, 354, 344]:   # the actual 6 distinct fiducial m_n values
            phi_out, phi_prev_out = driver.field_subcycle(phi0, phi_prev0, delta_res, DX, deta, CS, TAU, m)
            assert phi_out.dtype == dtype, f"LEAK at dtype_num={dtype_num}, m={m}: output dtype {phi_out.dtype} != input {dtype}"
            assert phi_prev_out.dtype == dtype, f"LEAK at dtype_num={dtype_num}, m={m}: phi_prev dtype mismatch"
        print(f"  dtype_num={dtype_num}: all 6 fiducial m_n values -> output dtype stays {dtype}, no leak")
    print("  PASS: no additional dtype leak found in field_subcycle/hyperbolic.step.")

    print("\n=== Part 2: ACCUMULATED reverse-trajectory error over the full fiducial run "
         "(3055 total substeps, chained across the 6 distinct m_n/deta_n values) ===")
    m_n = [967, 561, 444, 385, 354, 344]
    # representative deta_n values from the actual fiducial schedule (RESULTS.md, run_no_split_512
    # config context) -- close enough for this accumulated-error characterization; not re-deriving
    # the full cosmology-dependent schedule here since only the SUBSTEP COUNT/dtype propagation
    # matters for this specific measurement, not the exact physical deta values.
    deta_n = [float(hyperbolic.max_stable_deta(DX, CS, safety=0.9))] * 6  # same deta throughout (deta doesn't affect the dtype/roundoff-accumulation question)

    for dtype_num, dtype in [(64, jnp.float64), (32, jnp.float32)]:
        phi = jnp.asarray(rng.normal(size=(n, n, n)), dtype=dtype)
        phi_prev = jnp.asarray(rng.normal(size=(n, n, n)), dtype=dtype)
        delta_res = jnp.asarray(rng.normal(size=(n, n, n)), dtype=dtype)
        delta_res = delta_res - jnp.mean(delta_res)
        phi0_true, phi_prev0_true = phi, phi_prev

        # forward: chain all 6 BullFrog-step-worth of substeps (SAME delta_res throughout, matching
        # this measurement's own scope -- the frozen-source convention within one step; chaining
        # across steps with a fixed source isolates the FIELD SOLVER's own roundoff accumulation
        # from the (unrelated) question of how delta_res itself changes step to step)
        for m in m_n:
            phi, phi_prev = driver.field_subcycle(phi, phi_prev, delta_res, DX, deta_n[0], CS, TAU, m)
        phi_final, phi_secondlast_final = phi, phi_prev

        # inverse: unwind the SAME chain in reverse
        phi_r, phi_prev_r = phi_final, phi_secondlast_final
        for m in reversed(m_n):
            phi_r, phi_prev_r = driver.field_subcycle(phi_r, phi_prev_r, delta_res, DX, deta_n[0], CS, TAU, m,
                                                      inverse=True)

        rel_phi = float(jnp.linalg.norm(phi_r - phi0_true) / jnp.linalg.norm(phi0_true))
        rel_phi_prev = float(jnp.linalg.norm(phi_prev_r - phi_prev0_true) / jnp.linalg.norm(phi_prev0_true))
        total_m = sum(m_n)
        print(f"  dtype_num={dtype_num}, total substeps={total_m}: "
             f"rel error recovering phi={rel_phi:.3e}, phi_prev={rel_phi_prev:.3e}")
        if dtype_num == 32:
            single_step_eps = 3.1e-7
            print(f"    (for reference: single-step eps={single_step_eps:.1e}; "
                 f"sqrt(m)*eps={onp.sqrt(total_m)*single_step_eps:.3e} (random-walk bound); "
                 f"m*eps={total_m*single_step_eps:.3e} (coherent bound))")


if __name__ == "__main__":
    main()
