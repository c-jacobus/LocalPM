"""The DESIGN_ladder_and_painting.md forward model: HEFT operators advected by full nonlinear PM
displacement INCLUDING the redshift-space shift, deposited with a per-particle line-of-sight
dispersion kernel (Part II sec 6). Resolution and step count are arguments, not module globals,
because the ladder (Part I) varies both.

Three differences from `heft_diff_forward.make_forward`, each required by the design:

  1. `RES` and `N_BULLFROG_STEPS` are module globals there; here they are per-call, since the
     ladder's whole mechanism is varying them. `N_g` sets the force mesh, the particle grid AND
     the deposit mesh together -- sec 2.2's "N_p tied to N_g".

  2. `LAM` (the sharp-k scale defining the HEFT operators) is `pi*RES/BOXSIZE` there -- i.e.
     SLAVED TO dx. sec 2.2 names that as the single easiest thing to get wrong: if the operator
     smoothing tracks the mesh, the operators change DEFINITION between rungs, the bias
     coefficients drift for reasons unrelated to the continuation, and Gate L4 fails in a way
     that looks like basin-hopping but is not. Here `lam` is passed in, fixed in h/Mpc, derived
     once from the FINAL rung as `lam = pi/R_L`, `R_L = 2 dx(N_g_final)`.

  3. positions are shifted to redshift space before deposit, and the deposit carries the
     dispersion kernel.

sec 2.2 also requires `eps_soft` fixed in Mpc/h. THIS ARCHITECTURE HAS NO eps_soft KNOB: the
force is a mesh PM force whose softening is implicit in `dx`, so the small-scale force law
genuinely does change between rungs and there is nothing to hold fixed. That is a real deviation
from the design's assumptions, not an oversight -- and it is precisely what the `R_nyq = 4`
slaving exists to contain: the active band is held at `k_Nyq/4`, where the mesh's own force
resolution is not the limiting error. Gate L3's physical arm is the measurement of whether that
containment actually works here.

A cost note that matters for the ladder's economics: the composite field is LINEAR in the
operators and the deposit is linear in its weight, so at FIXED bias the five operator fields can
be combined into ONE Lagrangian weight before depositing -- `n_q` scatters per forward instead of
`5 n_q`. The five-field version is built only at rung entry, for sec 3.4's closed-form bias
refit. At `n_q = 7` the inner loop therefore does 7 scatters against the scalar model's 5, i.e.
the redshift-space deposit costs ~1.4x the real-space one, not 7x.
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm import hyperbolic
from hyppm.run_no_split_jitted import run_no_split_jitted
from hyppm.ic.local_2lpt import fft_2lpt, fft_2lpt_psi1
from hyppm.inference.heft_operators_jax import build_operators_jax, OPERATOR_NAMES
from hyppm.inference.heft_common import wrap_pm_diff
from hyppm.paint import deposit_los_dispersion
from hyppm.dispersion import sigma_v_lagrangian, kms_to_mpch, rsd_shift_from_pi

WORDER = 3
CS = 1.0
LOS = jnp.asarray([0.0, 0.0, 1.0])


def build_q_grid(res, boxsize):
    dx = boxsize / res
    idx = onp.arange(res) * dx
    qx, qy, qz = onp.meshgrid(idx, idx, idx, indexing="ij")
    return jnp.asarray(onp.stack([qx, qy, qz], axis=-1))


def make_rsd_forward(cosmo, res, boxsize, a_ini, a_end, n_steps, lam, n_q=7, los_hat=LOS,
                     worder=WORDER):
    """Returns `(composite, operators)`.

    composite(s_hat, bias_vec, disp) -> d_g^s on the (res,res,res) mesh
    operators(s_hat, disp)           -> dict of the 5 separately-deposited fields

    `los_hat` is a constant axis here. A periodic box has no observer, so plane-parallel is the
    only defensible choice for THIS geometry -- but it enters `deposit_los_dispersion` through
    the same per-particle argument a lightcone would use, so the wide-angle path (sec 6.4) is
    the same code with an `(n,3)` array, not a different implementation.
    """
    q_grid = build_q_grid(res, boxsize)
    q_flat = q_grid.reshape(-1, 3)
    k_f_box = 2 * onp.pi / boxsize
    tau = float(hyperbolic.critical_damping(CS, 2 * k_f_box))
    growth_fac = float(a_end * cosmo.Dplusda(a_end))     # see paint_dispersion.rsd_shift_from_pi
    aH = a_end * 100.0 * float(cosmo.E(a_end))

    def _state(s_hat, disp):
        delta_L = jnp.fft.irfftn(s_hat, s=(res, res, res))
        psi_1 = fft_2lpt_psi1(delta_L, boxsize)
        out = run_no_split_jitted(cosmo, q_flat, psi_1.reshape(-1, 3), 0.0, boxsize, res,
                                  a_ini, a_end, n_steps, cs=CS, tau=tau, dtype_num=64,
                                  worder=worder, check_momentum=False)
        psi_tot = wrap_pm_diff(out["pos"] - q_flat, boxsize)
        v_par = jnp.sum(out["pi"] * los_hat, axis=-1, keepdims=True) * growth_fac
        pos_s = q_flat + psi_tot + v_par * los_hat        # redshift-space Eulerian position
        ops = build_operators_jax(delta_L, boxsize, lam)
        sigma_x = (sigma_v_lagrangian(ops, **disp) / aH).reshape(-1)
        return pos_s, ops, sigma_x

    def composite(s_hat, bias_vec, disp):
        pos_s, ops, sigma_x = _state(s_hat, disp)
        w = sum(bias_vec[n] * ops[n] for n in OPERATOR_NAMES).reshape(-1, 1)
        return deposit_los_dispersion(pos_s, w, los_hat, sigma_x, res, boxsize, n_q=n_q,
                                      worder=worder)

    def operators(s_hat, disp):
        pos_s, ops, sigma_x = _state(s_hat, disp)
        return {n: deposit_los_dispersion(pos_s, ops[n].reshape(-1, 1), los_hat, sigma_x,
                                          res, boxsize, n_q=n_q, worder=worder)
                for n in OPERATOR_NAMES}

    def diagnostics(s_hat, disp):
        """Raw state, for Gates L1/L2 -- the velocity criterion needs `v_par` itself, and
        re-deriving it in the gate is exactly the sibling-script convention drift this project
        keeps paying for."""
        pos_s, ops, sigma_x = _state(s_hat, disp)
        out = run_no_split_jitted(cosmo, q_flat, fft_2lpt(
            jnp.fft.irfftn(s_hat, s=(res,) * 3), boxsize)[0].reshape(-1, 3), 0.0, boxsize, res,
            a_ini, a_end, n_steps, cs=CS, tau=tau, dtype_num=64, worder=worder,
            check_momentum=False)
        v_par_kms = jnp.sum(out["pi"] * los_hat, axis=-1) * (a_end ** 2 * 100.0
                                                             * float(cosmo.E(a_end))
                                                             * float(cosmo.Dplusda(a_end)))
        return dict(pos_s=pos_s, v_par_kms=v_par_kms, sigma_x=sigma_x,
                    psi=wrap_pm_diff(out["pos"] - q_flat, boxsize))

    return composite, operators, diagnostics
