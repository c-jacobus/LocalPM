"""Per user critique: MM2 (operator symmetry) was only tested at a MILD deformation
(Gershgorin lambda_min=0.992, essentially undeformed) -- re-run at the paper's own strong-
deformation operating point (sqrt(g)_min ~ 0.15), since that's what actually sets the solver's
pass count and determines whether the two-solves-per-step cost is tolerable."""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from lpt_mesh_viability import DEFAULT_COSMO_KWARGS, build_delta_ini_fiducial
from mm_mesh_motion import mesh_motion_step
from mm_hessian_operator import mm2_operator_symmetry, triad_to_Js_K, build_triad

RES = 16
BOXSIZE = 500.0 * RES / 48  # keep dx comparable to the RES=48 kappa-sweep test


def main():
    delta = onp.asarray(build_delta_ini_fiducial(RES, BOXSIZE, DEFAULT_COSMO_KWARGS, seed=0))
    m_field = jnp.asarray(1.0 + delta, dtype=jnp.float64)
    m_field = jnp.clip(m_field, 1e-3, None)
    dx = BOXSIZE / RES

    psi = jnp.zeros((RES, RES, RES), dtype=jnp.float64)
    kappa = 6.0
    dtau = 0.02
    diag = None
    for step in range(20):
        psi, diag = mesh_motion_step(psi, m_field, dx, kappa, dtau)
        if step % 5 == 0 or step == 19:
            print(f"  step {step}: sqrt_g_min={diag['sqrt_g_min']:.4f} "
                 f"lambda_min_min={diag['lambda_min_min']:.4f}", flush=True)

    print(f"\nFinal state: sqrt_g_min={diag['sqrt_g_min']:.4f} "
         f"(target ~0.15), lambda_min_min={diag['lambda_min_min']:.4f}", flush=True)

    print("\n=== MM2 at this STRONGLY-DEFORMED state ===", flush=True)
    r2 = mm2_operator_symmetry(RES, psi, dx)
    for k, v in r2.items():
        print(f"  {k} = {v:.6e}", flush=True)
    status = "PASS" if (r2["asym"] < 1e-13 and r2["eig_max"] <= 1e-10) else "FAIL"
    print(f"  --> {status}", flush=True)
    print(f"  cond number (proxy for CG pass count): {r2['cond']:.6e}", flush=True)


if __name__ == "__main__":
    main()
