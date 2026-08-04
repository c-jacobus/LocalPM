"""Two-chunk causality test (RESULTS.md, "fourteenth session"): the finite-domain-of-dependence
claim. No elliptic/FFT solver can satisfy this -- a global solve couples every point to every
other point instantaneously, at any cost. A genuinely local hyperbolic solver has a finite
propagation speed (cs) and should NOT: split a periodic box into two spatial chunks along one
axis; evolve each chunk INDEPENDENTLY as its own (smaller) periodic sub-array -- i.e. with a
DELIBERATELY WRONG boundary condition at the cut (`operators.apply_laplacian`'s periodic wrap
makes each chunk's own two edges adjacent to EACH OTHER, not to the true neighboring chunk) --
using its own choice of time-stepping schedule (different substep count/step size from the other
chunk, to test that asynchronous, unsynchronized evolution doesn't corrupt the interior). Compare
against a MONOLITHIC (single, full, correctly-connected box) reference evolved for the same
elapsed conformal time.

If cs * eta_elapsed is much smaller than half the chunk width, no information from the wrong
boundary (or from the other chunk) can have propagated to a chunk's own DEEP INTERIOR (the region
far from its own periodic-wrap seam) within the test's elapsed time -- so deep-interior points
should agree with the monolithic reference to floating-point ROUNDOFF. Points close to the wrap
seam should show a real, visible, non-roundoff defect -- confirming this is a meaningful test, not
one that trivially passes everywhere regardless of physics.

This is a DECOUPLED FIELD-SOLVE-ONLY test (no particles, no BullFrog, no growth) -- deliberately,
to isolate the pure causal-propagation-speed question from any other machinery. A cold start
(phi=phi_prev=0 against a frozen, already-present density source) is used so a real, nontrivial
disturbance actually builds outward from t=0 -- starting from the elliptic solution (as production
does) would show no propagation at all for a frozen source, defeating the point of this test.
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm import operators, hyperbolic

RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BOXSIZE = 1000.0
RES_PM = 192
RES_HALF = RES_PM // 2  # 96
DX = BOXSIZE / RES_PM
CS = 1.0
TAU = 0.0
ETA_ELAPSED = 60.0  # cs*eta_elapsed ~ 60, vs half-chunk-width (RES_HALF/2)*dx ~ 250 -- large margin
SEED = 0
INTERIOR_MARGIN = 24  # cells excluded from each end of a 96-wide chunk (~2x the light-crossing distance)


def main():
    deta_max = float(hyperbolic.max_stable_deta(DX, CS, safety=0.9))
    m_mono = int(onp.ceil(ETA_ELAPSED / deta_max))
    deta_mono = ETA_ELAPSED / m_mono
    m_a = m_mono  # chunk A: same schedule as monolithic
    deta_a = ETA_ELAPSED / m_a
    m_b = 2 * m_mono  # chunk B: a DIFFERENT schedule (half the step size, twice the substeps)
    deta_b = ETA_ELAPSED / m_b

    print(f"cs={CS}, eta_elapsed={ETA_ELAPSED}, light-crossing distance = cs*eta = {CS*ETA_ELAPSED}")
    print(f"half chunk width (physical) = {RES_HALF*DX/2:.2f}, interior margin (physical) = {INTERIOR_MARGIN*DX:.2f}")
    print(f"monolithic: m={m_mono}, deta={deta_mono:.4f}")
    print(f"chunk A:    m={m_a}, deta={deta_a:.4f} (same schedule as monolithic)")
    print(f"chunk B:    m={m_b}, deta={deta_b:.4f} (DIFFERENT schedule: half the step size)")

    # hyperbolic.step's own _project_zero_mode subtracts the CURRENT array's mean every substep
    # (removes unphysical CIC-shot-noise DC drift -- see hyperbolic.py's docstring). If delta_a's
    # own local mean isn't already zero, chunk A's evolution subtracts a DIFFERENT constant than
    # the monolithic run does (which subtracts the FULL box's mean) -- a real difference in the
    # driving source's DC level, uniform over the whole chunk, that has NOTHING to do with
    # causality (first version of this script hit exactly this: a flat, non-decaying ~9e-2
    # interior offset that turned out to be this gauge artifact, not a causality violation).
    # Fixed by zeroing each chunk's OWN local mean before constructing delta_full, so
    # _project_zero_mode is a no-op in all three evolutions (monolithic, chunk A, chunk B).
    rng = onp.random.default_rng(SEED)
    delta_a0 = rng.normal(size=(RES_HALF, RES_PM, RES_PM))
    delta_b0 = rng.normal(size=(RES_HALF, RES_PM, RES_PM))
    delta_a0 = delta_a0 - delta_a0.mean()
    delta_b0 = delta_b0 - delta_b0.mean()
    delta_full = jnp.asarray(onp.concatenate([delta_a0, delta_b0], axis=0))

    def evolve(delta, m, deta):
        shape = delta.shape
        phi = jnp.zeros(shape, dtype=jnp.float64)
        phi_prev = jnp.zeros(shape, dtype=jnp.float64)

        def body(carry, _):
            a, b = carry
            return hyperbolic.step(a, b, delta, DX, deta, CS, TAU), None

        (phi, phi_prev), _ = jax.lax.scan(body, (phi, phi_prev), None, length=m)
        return phi

    # IMPORTANT: compare each chunk against a monolithic reference using THAT chunk's OWN
    # schedule, not one shared reference. A cold start (phi=phi_prev=0 against a suddenly-present
    # full-amplitude source) is a stiff transient that converges slowly with substep count -- a
    # first version of this test compared chunk B (m=46) against a single m=23 monolithic
    # reference and found an O(1) "interior" mismatch that looked like a causality violation, but
    # was actually just m=23 not being converged relative to m=46 (confirmed directly: monolithic
    # m=23 vs m=46 alone differ by ~29, m=46 vs m=92 by ~9.4, m=92 vs m=184 by ~2.8 -- genuine,
    # expected discretization-error convergence of a stiff transient, not a bug). The claim this
    # test actually needs to check is "a chunk running its OWN schedule reproduces what a
    # correctly-connected calculation using THAT SAME schedule would give, in the chunk's deep
    # interior" -- not "different schedules agree with each other," which no consistent PDE
    # discretization would guarantee for an under-resolved transient.
    phi_mono_a_full = evolve(delta_full, m_a, ETA_ELAPSED / m_a)
    phi_mono_b_full = evolve(delta_full, m_b, ETA_ELAPSED / m_b)

    delta_a = delta_full[:RES_HALF, :, :]
    delta_b = delta_full[RES_HALF:, :, :]
    phi_a = evolve(delta_a, m_a, deta_a)
    phi_b = evolve(delta_b, m_b, deta_b)

    phi_mono_a = phi_mono_a_full[:RES_HALF, :, :]
    phi_mono_b = phi_mono_b_full[RES_HALF:, :, :]

    diff_a = onp.asarray(jnp.abs(phi_a - phi_mono_a))
    diff_b = onp.asarray(jnp.abs(phi_b - phi_mono_b))
    scale = float(jnp.std(phi_mono_a_full))

    lo, hi = INTERIOR_MARGIN, RES_HALF - INTERIOR_MARGIN
    interior_max_a = float(diff_a[lo:hi, :, :].max())
    interior_max_b = float(diff_b[lo:hi, :, :].max())
    boundary_max_a = float(diff_a[:INTERIOR_MARGIN, :, :].max())
    boundary_max_b = float(diff_b[:INTERIOR_MARGIN, :, :].max())
    overall_max_a = float(diff_a.max())
    overall_max_b = float(diff_b.max())

    print(f"\nfield scale (std of phi_mono): {scale:.6e}")
    print(f"chunk A: interior max|diff|={interior_max_a:.3e}  near-seam max|diff|={boundary_max_a:.3e}  overall max|diff|={overall_max_a:.3e}")
    print(f"chunk B: interior max|diff|={interior_max_b:.3e}  near-seam max|diff|={boundary_max_b:.3e}  overall max|diff|={overall_max_b:.3e}")
    print(f"chunk A: interior/scale={interior_max_a/scale:.3e}  near-seam/scale={boundary_max_a/scale:.3e}")
    print(f"chunk B: interior/scale={interior_max_b/scale:.3e}  near-seam/scale={boundary_max_b/scale:.3e}")

    # profile of |diff| vs distance from the wrap seam (x=0 edge), to see the causal front directly
    profile_a = onp.asarray(diff_a.max(axis=(1, 2)))
    print("\nchunk A: max|diff| profile vs x-index (distance from seam at x=0):")
    for i in range(0, RES_HALF, 4):
        print(f"  x={i:3d} (phys dist from seam={min(i, RES_HALF-i)*DX:7.2f}): max|diff|={profile_a[i]:.3e}")

    with open(RESULTS_DIR / "two_chunk_causality_test.json", "w") as f:
        json.dump({
            "config": {"res_pm": RES_PM, "cs": CS, "tau": TAU, "eta_elapsed": ETA_ELAPSED,
                      "m_mono": m_mono, "m_a": m_a, "m_b": m_b, "interior_margin_cells": INTERIOR_MARGIN},
            "field_scale": scale,
            "chunk_a": {"interior_max_diff": interior_max_a, "near_seam_max_diff": boundary_max_a, "overall_max_diff": overall_max_a},
            "chunk_b": {"interior_max_diff": interior_max_b, "near_seam_max_diff": boundary_max_b, "overall_max_diff": overall_max_b},
            "profile_a": profile_a.tolist(),
        }, f, indent=2)


if __name__ == "__main__":
    main()
