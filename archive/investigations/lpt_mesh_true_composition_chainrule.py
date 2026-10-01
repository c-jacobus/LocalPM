"""Follow-up to lpt_mesh_true_composition.py: is the geometry-only test's own finite-difference
`min_J` (a naive central difference of the FULL composite displacement field, sampled only at the
ORIGINAL q-grid spacing dx) a reliable estimate of the TRUE composite Jacobian, or does it break
down once the composed map has developed sub-grid-scale structure through repeated compounding?

Computes the LITERAL chain-rule product the composition mechanism's own mathematical argument
describes: J_composite(q) = Prod_n J_n(X_{n-1}(q)) -- each per-step Jacobian J_n (computed directly
from that step's own RAW/unsmoothed increment, on its own native q-grid) gathered (interpolated,
worder=2, matching V1's own convention) at the ACTUAL intermediate deformed position X_{n-1}(q),
then multiplied in. This is a different computation from lpt_mesh_true_composition.py's own
finite-difference estimate, and lets us check whether the two agree (validating the naive estimate)
or diverge (revealing where the naive estimate becomes numerically unreliable, typically in the
extreme/collapsing tail once structure develops below the original grid's own resolution).
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import gather as discodj_gather
from hyppm import forcesplit
from hyppm.driver import bullfrog_schedule
from hyppm.ic.local_2lpt import fft_2lpt

from lpt_mesh_viability import DEFAULT_COSMO_KWARGS, Z_INIT_DEFAULT, build_delta_ini_fiducial
from lpt_mesh_dynamics import RES, BOXSIZE, DX, N_P, build_q_grid
from lpt_mesh_true_composition import gather_vector_field, jacobian_of


def run_check(order, seed=0):
    dj_cosmo = DiscoDJ(dim=3, res=4, boxsize=BOXSIZE, cosmo=DEFAULT_COSMO_KWARGS, precision="double").with_timetables()
    delta_ini = build_delta_ini_fiducial(RES, BOXSIZE, DEFAULT_COSMO_KWARGS, seed=seed)
    psi_1, psi_2_ex = fft_2lpt(delta_ini, BOXSIZE)
    q_grid = build_q_grid(RES, BOXSIZE)
    res = RES; n_part = res ** 3
    schedule = bullfrog_schedule(dj_cosmo.cosmo, 1.0 / (1.0 + Z_INIT_DEFAULT), 1.0, N_P)
    all_a = schedule["all_a"]; all_D = schedule["all_D"]

    Psi_composite = jnp.zeros_like(q_grid)
    J_chain_product = jnp.ones((res, res, res), dtype=jnp.float64)
    for n in range(N_P):
        D_n = float(all_D[n]); D_np1 = float(all_D[n + 1])
        a_n = float(all_a[n]); a_np1 = float(all_a[n + 1])
        E_n = float(forcesplit.growth_E(dj_cosmo.cosmo, a_n))
        E_np1 = float(forcesplit.growth_E(dj_cosmo.cosmo, a_np1))
        dD = D_np1 - D_n
        dE = (E_np1 - E_n) if order == "2lpt" else 0.0
        Delta_Psi_n_grid = dD * psi_1 + (dE * psi_2_ex if order == "2lpt" else 0.0 * psi_2_ex)
        J_n_grid, _ = jacobian_of(Delta_Psi_n_grid, DX)

        X_prev = jnp.mod((q_grid + Psi_composite).reshape(-1, 3), BOXSIZE)
        J_n_gathered = discodj_gather(J_n_grid, X_prev, n_part_tot=n_part, res=res, boxsize=BOXSIZE,
                                      dtype_num=64, worder=2).reshape(res, res, res)
        J_chain_product = J_chain_product * J_n_gathered

        Delta_gathered = gather_vector_field(Delta_Psi_n_grid, X_prev, n_part, res, BOXSIZE).reshape(res, res, res, 3)
        Psi_composite = Psi_composite + Delta_gathered
        print(f"  order={order} step {n+1}: min(J_n_grid alone)={float(J_n_grid.min()):.4f}  "
             f"min(J_chain_product so far)={float(J_chain_product.min()):.6e}", flush=True)

    J_fd, _ = jacobian_of(Psi_composite, DX)
    corr = float(jnp.corrcoef(J_chain_product.ravel(), J_fd.ravel())[0, 1])
    print(f"order={order}: FINAL min(J_chain_product)={float(J_chain_product.min()):.6e}  "
         f"FINAL min(J_finite_difference)={float(J_fd.min()):.6e}  "
         f"correlation across all cells={corr:.4f}", flush=True)
    return dict(order=order, J_chain_product_min=float(J_chain_product.min()),
               J_finite_difference_min=float(J_fd.min()), correlation=corr)


if __name__ == "__main__":
    run_check("za")
    print()
    run_check("2lpt")
