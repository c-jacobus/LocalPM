"""Non-periodicity / fundamental-mode demonstration (RESULTS.md, "fifteenth session", task 4 --
the user's own "actual scientific payoff"). Design per the user's spec: generate ICs on a periodic
SUPER-box; evolve (A) the full super-box (reference), (B) a central sub-region as its own PERIODIC
box (what any FFT/elliptic code must do -- has IDENTICALLY ZERO power below its own fundamental by
construction), (C) that same sub-region NON-PERIODICALLY, using ghost values from the super-box's
own IC field at the boundary (frozen at their initial value, per the user's literal spec -- not
dynamically updated). Compare against the reference at k < 2*pi/L_sub -- the regime an FFT-based
sub-box CANNOT represent AT ALL (B's power there is exactly zero by construction), and where a
correctly-ghosted local hyperbolic solver should still track the true field.

Deliberately scaled down from the user's own suggested 512^3/L=2000 to keep this tractable as a
single-session, decoupled field-only test (no particles, no BullFrog -- same style as
`two_chunk_causality_test.py` and `cs_equals_c_retardation_test.py`): RES_SUPER=256, BOXSIZE_SUPER
=2000 (matching the user's L), sub-box RES=128 at BOXSIZE_SUB=1000 (matching the user's octant
size exactly). Split along ONE axis only (a slab, not a true 3D octant) -- simpler, and equally
valid for demonstrating the fundamental-mode claim along that axis; periodic in the other two axes
(matching the super-box's own periodicity there, same convention as the two-chunk causality test).

NOT a change to any production file -- the open-boundary Laplacian is defined locally here, kept
out of `operators.py` until this result is validated enough to promote.
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm import hyperbolic, diagnostics

RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BOXSIZE_SUPER = 2000.0
RES_SUPER = 256
DX = BOXSIZE_SUPER / RES_SUPER  # = 7.8125, SAME dx for the sub-box (it's a sub-region, same mesh)
RES_SUB = 128
BOXSIZE_SUB = RES_SUB * DX  # = 1000.0, matches the user's spec exactly
X_LO = (RES_SUPER - RES_SUB) // 2  # 64: sub-box spans x in [64:192)
X_HI = X_LO + RES_SUB              # 192

CS = 1.0
TAU = 0.0
ETA_ELAPSED = 60.0
SEED = 0


def apply_laplacian_open_x(phi, dx, ghost_lo, ghost_hi):
    """7-point Laplacian: OPEN (non-periodic) along axis 0 using externally supplied ghost values,
    periodic (as usual) along axes 1,2. ghost_lo/ghost_hi: (ny,nz) arrays, the phi values JUST
    OUTSIDE the x=0 and x=nx-1 faces respectively. Reduces to the standard periodic 7-point
    stencil algebraically if ghost_lo=phi[-1] and ghost_hi=phi[0] (verified below)."""
    phi_xm1 = jnp.concatenate([ghost_lo[None, :, :], phi[:-1]], axis=0)
    phi_xp1 = jnp.concatenate([phi[1:], ghost_hi[None, :, :]], axis=0)
    lap = -6.0 * phi + phi_xm1 + phi_xp1
    lap = lap + jnp.roll(phi, 1, axis=1) + jnp.roll(phi, -1, axis=1)
    lap = lap + jnp.roll(phi, 1, axis=2) + jnp.roll(phi, -1, axis=2)
    return lap / dx ** 2


def step_open_x(phi, phi_prev, delta_res, dx, deta, cs, tau, ghost_lo, ghost_hi):
    """Same damped-leapfrog update as hyperbolic.step, but with the open-boundary Laplacian."""
    delta_res = delta_res - jnp.mean(delta_res)
    lphi = apply_laplacian_open_x(phi, dx, ghost_lo, ghost_hi)
    num = 2.0 * phi - (1.0 - 0.5 * tau * deta) * phi_prev + cs ** 2 * deta ** 2 * (lphi - delta_res)
    phi_next = num / (1.0 + 0.5 * tau * deta)
    return phi_next, phi


def sanity_check_open_matches_periodic():
    """apply_laplacian_open_x with ghosts taken FROM THE SAME ARRAY's own wraparound must exactly
    reproduce operators.apply_laplacian (the standard periodic stencil) -- a correctness check on
    the open-boundary implementation itself before trusting it for anything else."""
    from hyppm.operators import apply_laplacian
    rng = onp.random.default_rng(0)
    phi = jnp.asarray(rng.normal(size=(16, 16, 16)))
    lap_periodic = apply_laplacian(phi, 1.0)
    lap_open_as_periodic = apply_laplacian_open_x(phi, 1.0, phi[-1], phi[0])
    max_diff = float(jnp.max(jnp.abs(lap_periodic - lap_open_as_periodic)))
    print(f"sanity check (open-as-periodic vs true periodic): max|diff| = {max_diff:.3e}")
    assert max_diff < 1e-12, "open-boundary Laplacian does not reduce to periodic correctly"


def main():
    sanity_check_open_matches_periodic()

    m = int(onp.ceil(ETA_ELAPSED / float(hyperbolic.max_stable_deta(DX, CS, safety=0.9))))
    deta = ETA_ELAPSED / m
    print(f"cs={CS}, eta_elapsed={ETA_ELAPSED}, m={m}, deta={deta:.4f}")
    print(f"super-box: res={RES_SUPER}, boxsize={BOXSIZE_SUPER}, dx={DX:.4f}")
    print(f"sub-box:   res={RES_SUB}, boxsize={BOXSIZE_SUB}, x in [{X_LO}:{X_HI})")
    print(f"sub-box fundamental k_F_sub = {2*onp.pi/BOXSIZE_SUB:.5f}")

    rng = onp.random.default_rng(SEED)
    delta_full0 = jnp.asarray(rng.normal(size=(RES_SUPER,) * 3))
    delta_full0 = delta_full0 - jnp.mean(delta_full0)

    # --- (A) reference: evolve the FULL super-box, periodic, cold start ---
    def evolve_periodic(delta, m, deta, shape):
        phi = jnp.zeros(shape, dtype=jnp.float64)
        phi_prev = jnp.zeros(shape, dtype=jnp.float64)

        def body(carry, _):
            a, b = carry
            return hyperbolic.step(a, b, delta, DX, deta, CS, TAU), None

        (phi, phi_prev), _ = jax.lax.scan(body, (phi, phi_prev), None, length=m)
        return phi

    phi_super = evolve_periodic(delta_full0, m, deta, (RES_SUPER,) * 3)

    from hyppm.operators import apply_laplacian
    delta_eff_super = apply_laplacian(phi_super, DX)
    delta_eff_ref_sub = delta_eff_super[X_LO:X_HI, :, :]  # (A) reference, restricted to the sub-region

    # --- (B) sub-box evolved as its OWN periodic box (what any FFT/elliptic code must do) ---
    delta_sub0 = delta_full0[X_LO:X_HI, :, :]
    delta_sub0_zeromean = delta_sub0 - jnp.mean(delta_sub0)  # matches _project_zero_mode's own convention
    phi_sub_periodic = evolve_periodic(delta_sub0, m, deta, (RES_SUB, RES_SUPER, RES_SUPER))
    delta_eff_sub_periodic = apply_laplacian(phi_sub_periodic, DX)

    # --- (C) sub-box evolved NON-PERIODICALLY, ghosts frozen from the super-box's own IC field ---
    # Ghosts must be PHI values (the field the Laplacian stencil needs), not delta. Since phi starts
    # at 0 everywhere (cold start) and the super-box's boundary phi evolves identically to the
    # reference for AT LEAST as long as causality allows (same argument as the two-chunk test), we
    # use phi=0 ghosts for a cold start (matches the TRUE super-box's own initial phi there exactly,
    # not an approximation) -- consistent with the user's "ghosts from the super-box IC field" for a
    # cold-start test where the IC field for phi is exactly zero everywhere.
    zeros_face = jnp.zeros((RES_SUPER, RES_SUPER), dtype=jnp.float64)

    def evolve_open_x(delta, m, deta, ghost_lo, ghost_hi):
        shape = delta.shape
        phi = jnp.zeros(shape, dtype=jnp.float64)
        phi_prev = jnp.zeros(shape, dtype=jnp.float64)

        def body(carry, _):
            a, b = carry
            return step_open_x(a, b, delta, DX, deta, CS, TAU, ghost_lo, ghost_hi), None

        (phi, phi_prev), _ = jax.lax.scan(body, (phi, phi_prev), None, length=m)
        return phi

    phi_sub_open = evolve_open_x(delta_sub0, m, deta, zeros_face, zeros_face)
    delta_eff_sub_open = apply_laplacian(phi_sub_open, DX)

    # --- compare (B) and (C) against (A), k-binned, focused on k < k_F_sub (the sub-box's own
    # fundamental) -- exactly the regime a periodic sub-box CANNOT represent at all ---
    def compare(field_test, field_ref, boxsize):
        k_r, r_k, nm_r = diagnostics.cross_correlation_coefficient(
            onp.asarray(field_test), onp.asarray(field_ref), boxsize)
        k_t, p_test, nm_t = diagnostics.power_spectrum(onp.asarray(field_test), boxsize)
        _, p_ref, _ = diagnostics.power_spectrum(onp.asarray(field_ref), boxsize)
        return k_r, r_k, nm_r, k_t, p_test, p_ref, nm_t

    k_F_sub = 2 * onp.pi / BOXSIZE_SUB
    print(f"\n--- (B) sub-box as its OWN periodic box vs reference ---")
    kb_r, rb_k, nmb_r, kb_t, pb, pref_b, nmb_t = compare(delta_eff_sub_periodic, delta_eff_ref_sub, BOXSIZE_SUB)
    print(f"{'k':>8} {'1-r(k)':>10} {'P_test':>12} {'P_ref':>12}")
    for i in range(min(6, len(kb_r))):
        if nmb_r[i] == 0:
            continue
        print(f"{kb_r[i]:8.4f} {1 - rb_k[i]:10.5f} {pb[i]:12.4e} {pref_b[i]:12.4e}")

    print(f"\n--- (C) sub-box NON-PERIODIC (frozen IC ghosts) vs reference ---")
    kc_r, rc_k, nmc_r, kc_t, pc, pref_c, nmc_t = compare(delta_eff_sub_open, delta_eff_ref_sub, BOXSIZE_SUB)
    print(f"{'k':>8} {'1-r(k)':>10} {'P_test':>12} {'P_ref':>12}")
    for i in range(min(6, len(kc_r))):
        if nmc_r[i] == 0:
            continue
        print(f"{kc_r[i]:8.4f} {1 - rc_k[i]:10.5f} {pc[i]:12.4e} {pref_c[i]:12.4e}")

    with open(RESULTS_DIR / "nonperiodicity_test.json", "w") as f:
        json.dump({
            "config": {"res_super": RES_SUPER, "boxsize_super": BOXSIZE_SUPER, "res_sub": RES_SUB,
                      "boxsize_sub": BOXSIZE_SUB, "cs": CS, "tau": TAU, "eta_elapsed": ETA_ELAPSED,
                      "m": m, "k_f_sub": k_F_sub},
            "B_periodic": {"k": kb_r.tolist(), "one_minus_r": (1 - rb_k).tolist(),
                          "P_test": pb.tolist(), "P_ref": pref_b.tolist(), "n_modes": nmb_r.tolist()},
            "C_open": {"k": kc_r.tolist(), "one_minus_r": (1 - rc_k).tolist(),
                      "P_test": pc.tolist(), "P_ref": pref_c.tolist(), "n_modes": nmc_r.tolist()},
        }, f, indent=2)


if __name__ == "__main__":
    main()
