"""Item 7 (Turn 3 ordering): the eta_rep sweep flagged in MOVING_MESH_RESULTS.md sec 4 as "a cheap,
concrete next step" -- the C5 freeze persists at EVERY kappa tested (0.001 to 8.0) even after both
suggested fixes (C2 clip, C3 anisotropy guard, monotone C5), and `frac_repulsive_triggered` stays
high (0.45-0.84) across the WHOLE kappa range including where the nominal source is tiny. The
leading, not-yet-confirmed candidate: the repulsive correction's own strength (`eta_rep=1.0`, a
FIXED constant, never scaled by kappa or dtau) is pushing the triad into anisotropy violation
regardless of how gently the main source is scaled. This sweeps `eta_rep` toward 0 at a fixed,
representative kappa and checks directly whether the freeze (persistent hard_rescale_s=0) goes
away -- the falsifying/confirming test named in that section.
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from test_mesh_motion import build_real_density_field, BOXSIZE, RES
from mm_mesh_motion import mesh_motion_step

N_STEPS = 15
DTAU = 0.02
KAPPA = 1.0  # representative mid-range value; the freeze was already confirmed kappa-independent
ETA_REPS = (1.0, 0.5, 0.1, 0.01, 0.001, 0.0)


def main():
    print(f"=== eta_rep sweep at fixed kappa={KAPPA}, RES={RES}, n_steps={N_STEPS} ===", flush=True)
    delta = build_real_density_field()
    m_field = jnp.asarray(1.0 + delta, dtype=jnp.float64)
    m_field = jnp.clip(m_field, 1e-3, None)
    dx = BOXSIZE / RES

    for eta_rep in ETA_REPS:
        psi = jnp.zeros((RES, RES, RES), dtype=jnp.float64)
        history = []
        for step in range(N_STEPS):
            psi_prev = psi
            psi, diag = mesh_motion_step(psi, m_field, dx, KAPPA, DTAU, eta_rep=eta_rep)
            diag["max_dpsi_over_dx"] = float(jnp.max(jnp.abs(psi - psi_prev)) / dx)
            history.append(diag)
        last = history[-1]
        n_frozen = sum(1 for h in history[1:] if h["hard_rescale_s"] == 0.0)
        max_dpsi_over_dx_all = max(h["max_dpsi_over_dx"] for h in history)
        s_star_trace = [f"{h['hard_rescale_s']:.2f}" for h in history]
        print(f"\neta_rep={eta_rep:.3f}:", flush=True)
        print(f"  hard_rescale_s trace: {s_star_trace}", flush=True)
        print(f"  n_steps_frozen(s=0, excl. step0)={n_frozen}/{N_STEPS - 1}  "
             f"frac_repulsive_triggered(final)={last['frac_repulsive_triggered']:.4f}  "
             f"max|dpsi|/dx over all steps={max_dpsi_over_dx_all:.4f}  "
             f"sqrt_g_min(final)={last['sqrt_g_min']:.4f}  "
             f"lambda_min_positive(final)={last['lambda_min_positive']}", flush=True)

    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
