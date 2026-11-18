"""Split force: analytic 2LPT long-range term + hyperbolic residual (DESIGN.md sec 1, 4).

    A_total(x, D) = A_2lpt(q, D)      -- analytic, per particle, no FFT, no mesh
                  + A_hyp(x, D)       -- local CIC-gathered force from the hyperbolic residual solve

BullFrog's weight derivation assumes the exact instantaneous elliptic
relation grad.A|_x_mis = -delta(x_mis) (Rampf, List & Hahn 2025 Eq. 4.9).
Splitting the force is mandatory, not optional (DESIGN.md sec 1): a retarded
solver alone would make alpha + beta != 1 (broken Zel'dovich consistency).
The fix (their Eq. 3.13) is to supply the perturbative long-range part
analytically, using two TIME-INDEPENDENT spatial kernels evaluated with two
scalar multiplies at any D, and let the hyperbolic solver supply only the
higher-order-than-2LPT residual it was never meant to match.

Growth-factor convention (see DESIGN.md sec 3 and the DISCO-DJ nLPT module):
    Psi^(1) = -D grad_q phi_ini        =: D * grad_phi_ini
    Psi^(2) =  E grad_q^-1 mu2         =:  E * grad_inv_mu2
with D = cosmo.Dplus(a) (normalized, D(a=1)=1) and E = cosmo.get_interpolated_property(a, "a", "D2plus")
the exact (non-EdS-approximated) 2LPT growth function. DISCO-DJ's
`with_lpt(n_order=2, exact_growth=True)` exposes these bare, time-independent
kernels directly as `psi["psi_1"]` and `psi["psi_2_ex"]` -- no dividing out
of growth factors is needed, unlike when starting from an evaluated Psi(a).

IMPORTANT: `grad_phi_ini` here is DISCO-DJ's own `psi["psi_1"]` kernel, which
ALREADY equals `-grad_q phi_ini` internally (see `NLPT3.compute_core`,
`psi_1 = -grad_q(phi_ini)` before any growth factor is applied). It is NOT
literally `grad_q phi_ini` as the bare paper notation would suggest -- so the
formulas below combine it with a PLUS sign (D * grad_phi_ini), not the minus
sign the paper's `-D grad_q phi_ini` notation implies. Verified empirically:
using the paper's literal minus sign here reproduces DISCO-DJ's own
`evaluate_lpt_psi_at_a` displacement with the WRONG overall sign on the
Psi^(1) term (confirmed by direct comparison; the sign-flipped 2LPT term is
what a first version of this module shipped with, and it made Gate C's
residual come out ~275x too large -- the "2LPT" reference and the actual
displacement were pointing in opposite directions on the linear part).
"""
from hyppm._optional import optional as _optional  # DISCO-DJ is optional: legacy paths only (hyppm/_optional.py)
import jax.numpy as jnp

scatter, gather = _optional('discodj.core.scatter_and_gather', 'scatter', 'gather')

from .operators import gradient

__all__ = [
    "extract_kernels", "growth_D", "growth_E", "a_of_D",
    "psi_2lpt", "acc_2lpt", "residual_density", "hyperbolic_acceleration", "total_acceleration",
]


def extract_kernels(lpt_psi):
    """Pull the two time-independent 2LPT kernels out of a DISCO-DJ NLPT3.psi dict.

    Requires `dj.with_lpt(n_order=2, exact_growth=True)` to have been called
    first, so that `psi["psi_2_ex"]` is the bare grad_q^-1 mu2 kernel (no
    -3/7 EdS coefficient folded in, DESIGN.md sec 3).

    :param lpt_psi: dj._lpt.psi dict
    :return: (grad_phi_ini, grad_inv_mu2), each mesh-shaped (res, res, res, 3).
        Flatten with .reshape(-1, 3) to match particle ordering -- DISCO-DJ
        particles sit exactly on the Lagrangian grid q.
    """
    return lpt_psi["psi_1"], lpt_psi["psi_2_ex"]


def growth_D(cosmo, a):
    """Normalized linear growth factor D(a); D(a=1) = 1."""
    return cosmo.Dplus(a)


def growth_E(cosmo, a):
    """Exact 2LPT growth factor E(a) (-3/7 D(a)^2 only in the exact-EdS limit)."""
    return cosmo.get_interpolated_property(a, "a", "D2plus")


def a_of_D(cosmo, D):
    """Invert the normalized growth factor D back to a scale factor."""
    return cosmo.Dplus_to_a(D)


def psi_2lpt(D, E, grad_phi_ini, grad_inv_mu2):
    """2LPT Lagrangian displacement Psi^(1) + Psi^(2) = D * grad_phi_ini + E * grad_inv_mu2.

    grad_phi_ini is DISCO-DJ's psi_1 kernel, which already carries the sign
    of -grad_q(phi_ini) internally -- see module docstring. Do not add
    another minus sign here.
    """
    return D * grad_phi_ini + E * grad_inv_mu2


def acc_2lpt(D, E, grad_phi_ini, grad_inv_mu2):
    """Analytic long-range force (Rampf, List & Hahn 2025 Eq. 3.13, DESIGN.md sec 1):

        A^2LPT = D * grad_phi_ini + (E - D^2) * grad_inv_mu2

    Same two spatial kernels as psi_2lpt, but NOT the displacement: this is
    the vector field entering BullFrog's exact elliptic relation grad.A = -delta,
    whose second-order coefficient differs from the displacement's by -D^2
    (the quadratic-in-Psi^(1) piece of the Jacobian's density contribution).
    """
    return D * grad_phi_ini + (E - D ** 2) * grad_inv_mu2


def residual_density(pos, q, D, E, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, dtype_num=64, worder=2):
    """Residual source delta_res = CIC(x_actual) - CIC(q + Psi_2lpt(q, D)).

    COLA-standard explicit subtraction (DESIGN.md sec 4): unambiguous, costs
    one extra CIC deposit per BullFrog step.

    :param pos: actual particle positions, flat (n_part_tot, dim)
    :param q: Lagrangian grid, flat (n_part_tot, dim), same ordering as pos
    :param D, E: growth factors at the current step (scalars)
    :param grad_phi_ini, grad_inv_mu2: time-independent kernels, flat (n_part_tot, dim)
    :param boxsize: box size (Mpc/h)
    :param res_pm: mesh resolution per dimension
    :param dtype_num: 32 or 64
    :param worder: mass-assignment order (2 = CIC)
    :return: delta_res, shape (res_pm,) * dim
    """
    dim = pos.shape[-1]
    n_part_tot = pos.shape[0]
    dtype = getattr(jnp, f"float{dtype_num}")
    mesh0 = jnp.zeros((res_pm,) * dim, dtype=dtype)

    x_2lpt = q + psi_2lpt(D, E, grad_phi_ini, grad_inv_mu2)
    delta_actual = scatter(mesh0, pos, n_part_tot, res_pm, boxsize, dtype_num=dtype_num, worder=worder)
    delta_2lpt = scatter(mesh0, x_2lpt, n_part_tot, res_pm, boxsize, dtype_num=dtype_num, worder=worder)
    return delta_actual - delta_2lpt


def hyperbolic_acceleration(phi_res, pos, dx, boxsize, res_pm, dtype_num=64, worder=2):
    """A^hyp at particle positions: local central-difference grad of phi_res, CIC-gathered.

    Deliberately NOT an FFT gradient: the entire premise under test is that a
    strictly local force suffices for the residual channel (DESIGN.md sec 0,
    1). The only sanctioned FFT solve anywhere in this pipeline is the
    one-off initial warm start (DESIGN.md sec 5); DISCO-DJ's FFT Poisson
    solve is otherwise used only as an offline reference in Gates C and E.

    :param phi_res: solved residual potential, shape (res_pm,) * dim
    :param pos: particle positions to gather the force at, flat (n_part_tot, dim)
    :param dx: mesh spacing
    :param boxsize: box size (Mpc/h)
    :param res_pm: mesh resolution per dimension
    :param dtype_num: 32 or 64
    :param worder: mass-assignment order (2 = CIC)
    :return: A^hyp at each particle, shape (n_part_tot, dim)
    """
    dim = phi_res.ndim
    n_part_tot = pos.shape[0]
    acc_grid = [-gradient(phi_res, dx, axis=ax) for ax in range(dim)]
    return jnp.stack([
        gather(acc_grid[ax], pos, n_part_tot=n_part_tot, res=res_pm, boxsize=boxsize,
               dtype_num=dtype_num, worder=worder)
        for ax in range(dim)
    ], axis=-1)


def total_acceleration(pos, q, D, E, grad_phi_ini, grad_inv_mu2, phi_res, dx, boxsize, res_pm,
                       dtype_num=64, worder=2):
    """Total force at the actual particle positions: analytic 2LPT + hyperbolic residual.

    :param pos: actual particle positions, flat (n_part_tot, dim)
    :param q: Lagrangian grid, flat (n_part_tot, dim)
    :param D, E: growth factors at the current step
    :param grad_phi_ini, grad_inv_mu2: time-independent kernels, flat (n_part_tot, dim)
    :param phi_res: solved residual potential, shape (res_pm,) * dim
    :param dx: mesh spacing (= boxsize / res_pm)
    :param boxsize: box size (Mpc/h)
    :param res_pm: mesh resolution per dimension
    :param dtype_num: 32 or 64
    :param worder: mass-assignment order (2 = CIC)
    :return: total acceleration at each particle, shape (n_part_tot, dim)
    """
    a2 = acc_2lpt(D, E, grad_phi_ini, grad_inv_mu2)
    ahyp = hyperbolic_acceleration(phi_res, pos, dx, boxsize, res_pm, dtype_num=dtype_num, worder=worder)
    return a2 + ahyp
