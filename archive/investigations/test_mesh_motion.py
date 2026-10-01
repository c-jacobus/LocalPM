"""MM3a (static mass conservation) + standalone mesh-motion iteration with a small kappa sweep,
frozen real particles/density (per user critique, item 5). Explicitly preliminary/exploratory --
per MOVING_MESH_IMPLEMENTATION.md sec 12, a direct conversation with the paper's author about
(kappa, c_max, s_max) and the annealing schedule is recommended before any extensive sweep; this is
a mechanism/plumbing check, not a tuned recommendation.
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from lpt_mesh_viability import DEFAULT_COSMO_KWARGS, build_delta_ini_fiducial
from hyppm.ic.local_2lpt import fft_2lpt

from mm_mesh_motion import mesh_motion_step, mass_conservation_check
from mm_hessian_operator import build_triad, triad_to_Js_K

BOXSIZE = 500.0
RES = 48


def build_real_density_field(res=RES, boxsize=BOXSIZE, seed=0):
    """A real, nonlinear-ish density field (2LPT-evolved at z_init, then a crude single
    "kick" toward more contrast isn't needed -- 2LPT alone already has real, non-uniform
    structure) -- used as m(xi) proxy: m = 1+delta in computational coordinates."""
    delta_ini = build_delta_ini_fiducial(res, boxsize, DEFAULT_COSMO_KWARGS, seed=seed)
    return onp.asarray(delta_ini)


def test_mm3a_static():
    print("=== MM3a: mass conservation on a STATIC deformed mesh ===", flush=True)
    res = 24
    dx = 1.0
    key = jax.random.PRNGKey(0)
    idx = onp.arange(res)
    xx, yy, zz = onp.meshgrid(idx, idx, idx, indexing="ij")
    psi = 0.3 * (jnp.sin(2 * onp.pi * xx / res) * jnp.cos(2 * onp.pi * yy / res)
                + jnp.sin(2 * onp.pi * zz / res))
    m_field = 1.0 + 0.5 * jax.random.normal(key, (res, res, res), dtype=jnp.float64)
    m_field = jnp.abs(m_field)  # mass must be positive

    result = mass_conservation_check(psi, m_field, dx)
    print(f"  sum(rho*sqrt_g)={result['total_rho_sqrtg']:.10e}  sum(m)={result['total_m']:.10e}  "
         f"rel_diff={result['rel_diff']:.3e}", flush=True)
    status = "PASS" if result["rel_diff"] < 1e-13 else "FAIL"
    print(f"  --> {status} (rel_diff<1e-13 required)", flush=True)


def kappa_sweep(n_steps=15, dtau=0.02, kappas=(0.0, 0.5, 1.0, 2.0, 4.0, 8.0)):
    """Per user critique (item 4): with the C2/C3/C5 fixes, verify this is now a GENUINE
    n_steps-iteration sweep (psi actually evolves every step, not freezing after step 1 the way
    the pre-fix hard_rescale_s=0 bug made it), and that max|dpsi|/dx stays ~<=1 per step (the
    paper's own "about one cell per step" displacement guarantee, which the pre-fix C2 clip
    saturation was violating in spirit even though it never actually triggered a freeze on its
    own -- C5's own freeze was the visible symptom of a DIFFERENT bound (anisotropy) being hit)."""
    print(f"\n=== Mesh-motion kappa sweep, frozen real density (RES={RES}), n_steps={n_steps} ===",
         flush=True)
    delta = build_real_density_field()
    m_field = jnp.asarray(1.0 + delta, dtype=jnp.float64)
    m_field = jnp.clip(m_field, 1e-3, None)  # mass must stay positive
    dx = BOXSIZE / RES

    results = {}
    for kappa in kappas:
        psi = jnp.zeros((RES, RES, RES), dtype=jnp.float64)
        history = []
        for step in range(n_steps):
            psi_prev = psi
            psi, diag = mesh_motion_step(psi, m_field, dx, kappa, dtau)
            diag["max_dpsi_over_dx"] = float(jnp.max(jnp.abs(psi - psi_prev)) / dx)
            history.append(diag)
            print(f"  kappa={kappa:5.2f} step={step:2d}: sqrt_g_min={diag['sqrt_g_min']:.4f}  "
                 f"lambda_min_min={diag['lambda_min_min']:.4f}  "
                 f"hard_rescale_s={diag['hard_rescale_s']:.3f}  "
                 f"max|dpsi|/dx={diag['max_dpsi_over_dx']:.4f}", flush=True)
        results[kappa] = history
        last = history[-1]
        n_frozen = sum(1 for h in history[1:] if h["hard_rescale_s"] == 0.0)
        max_dpsi_over_dx_all = max(h["max_dpsi_over_dx"] for h in history)
        print(f"kappa={kappa:5.2f} SUMMARY: sqrt_g_min={last['sqrt_g_min']:.4f}  "
             f"sqrt_g_p50={last['sqrt_g_p50']:.4f}  sqrt_g_max={last['sqrt_g_max']:.4f}  "
             f"lambda_min_min={last['lambda_min_min']:.4f}  "
             f"lambda_min_positive={last['lambda_min_positive']}  "
             f"n_steps_frozen(s=0, excl. step0)={n_frozen}/{n_steps - 1}  "
             f"max|dpsi|/dx over all steps={max_dpsi_over_dx_all:.4f}  "
             f"frac_near_collapse={last['frac_near_collapse']:.4f}  "
             f"frac_over_expanded={last['frac_over_expanded']:.4f}  "
             f"frac_repulsive={last['frac_repulsive_triggered']:.4f}  "
             f"hard_rescale_s={last['hard_rescale_s']:.4f}", flush=True)
    return results


if __name__ == "__main__":
    test_mm3a_static()
    kappa_sweep()
    print("\nDONE", flush=True)
