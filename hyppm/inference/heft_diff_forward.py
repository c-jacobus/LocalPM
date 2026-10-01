"""PHASE_INFERENCE.md P1: the first end-to-end DIFFERENTIABLE HEFT forward model, assembled from
already-validated pieces (none built from scratch except the composite/likelihood glue):

  s_hat (rfft coeffs) --irfft--> delta_L --fft_2lpt--> psi_1 (Zel'dovich, grad_inv_mu2=0)
    --run_no_split_jitted--> x_final, pi
    --(x_final - q)--> psi_total
  delta_L --build_operators_jax--> 5 Lagrangian bias operator fields
  (ops, psi_total) --advect_operators_jax--> 5 deposited Eulerian fields
    --composite (fixed b_i)--> d_g
    --Gaussian log-likelihood (fixed noise)--> lnL

Deliberately SMALL scale (RES_SMALL, not the production RES_PARTICLE=512/RES_PM=768) -- this is a
CORRECTNESS check (P1.1's finite-difference gate), not a production run. Uses `investigations.
run_no_split_jitted.run_no_split_jitted` (an exact, jit-compiled, `functools.lru_cache`-cached
duplicate of `hyppm.driver.run_no_split`, already verified elsewhere in this project to match to
`2e-16` relative and give a real ~3.8x repeated-call speedup), NOT the plain `hyppm.driver.
run_no_split` P1.1/P2.x originally used -- swapped in for P3.1 (see PHASE_RESULTS.md): repeated,
UNCOMPILED `jax.grad` calls through the plain version across many optimizer iterations caused a
genuine host "Cannot allocate memory" LLVM crash after ~50 iterations (fresh XLA/LLVM compilation
accumulating every call, never reused) -- also NOT `run_no_split_lowmem_fp32safe` (heft_forward_
run.py's own production-scale choice, a memory-engineered variant carrying `jax.block_until_ready`
/`gc.collect()`/assert-based instrumentation that would need stripping before it could be
differentiated at all). `check_momentum=False` throughout (matches `heft_forward_run.py`'s own
established practice: a Python-level `assert` on a traced momentum ratio is not grad-safe, and
momentum-conservation is already validated elsewhere in this project for this exact function, not
re-litigated here).

CHEFT (halo collapse, PHASE_INFERENCE.md sec9) is explicitly OUT of scope -- this uses the raw
Eulerian bias-operator fields directly (R1's "no collapse" route), never any FoF/halo machinery.

Displacements are minimum-image wrapped via `heft_common.wrap_pm_diff` (a `stop_gradient`-based,
exact-value/exact-gradient differentiable wrap -- plain `round()` is not differentiable, but the
wrap itself is a piecewise-constant shift, so stopping the gradient through the shift count alone
is exact everywhere except a measure-zero set). At THIS small test config displacements never
approach +/-boxsize/2 so the wrap is a verified no-op here; it is applied unconditionally anyway
so this exact `make_forward`/`make_forward_deposited` can be reused at production scale (where
displacements DO exceed it) without a silent correctness gap.
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm import hyperbolic
from hyppm.forcesplit import growth_D
from hyppm.run_no_split_jitted import run_no_split_jitted
from hyppm.ic.local_2lpt import fft_2lpt
from hyppm.inference.heft_operators_jax import build_operators_jax, advect_operators_jax, OPERATOR_NAMES
from hyppm.inference.heft_common import wrap_pm_diff

import os

# Configurable via environment so the whole P1/P2/P3 script family can be re-pointed at a new
# resolution without editing every caller (they all import RES/BOXSIZE from here).
# Defaults are the original correctness-test config (RES=16, BOXSIZE=200 -> dx=12.5 Mpc/h), which
# is NEARLY LINEAR: measured RMS displacement there is 0.333 of a cell, so advection does almost no
# work and the quadratic bias operators are perturbative (see PHASE_RESULTS.md).
# NOTE on cost when changing these: this architecture's CFL substep count is `cs*Delta_eta/dx` with
# `Delta_eta ~ 8270 Mpc/h` set by cosmology, NOT by box size -- so total substeps scale as 1/dx,
# independent of how small the box is. Halving dx doubles the field-solve work per cell AND the
# cell count grows as res^3.
RES = int(os.environ.get("HEFT_RES", "16"))
BOXSIZE = float(os.environ.get("HEFT_BOXSIZE", "200.0"))
LAM = onp.pi * RES / BOXSIZE   # sharp-k filter at this mesh's own Nyquist (no filtering)
N_BULLFROG_STEPS = 2
# B.3 truncated-pass budget: scales the field-solve substep COUNT while leaving `deta` at its
# CFL-safe value, so the solve is under-relaxed rather than unstable. 1.0 = unchanged (default),
# and the regression gate checks that 1.0 is bit-identical to the pre-change code.
BUDGET_FRAC = float(os.environ.get("HEFT_BUDGET_FRAC", "1.0"))
WORDER = 3
CS = 1.0


def build_q_grid(res, boxsize):
    dx = boxsize / res
    idx = onp.arange(res) * dx
    qx, qy, qz = onp.meshgrid(idx, idx, idx, indexing="ij")
    return jnp.asarray(onp.stack([qx, qy, qz], axis=-1))


def make_forward_deposited(cosmo, q_grid, a_ini, a_end):
    """Like `make_forward`, but stops BEFORE the fixed-bias composite step -- returns the dict of
    5 deposited per-operator fields directly, for `heft_bias_profile.profile_bias_and_loglik`
    (P2.1's analytic bias profiling) to consume. No `bias_vec` argument: b_i are profiled, not
    fixed, downstream of this function."""
    boxsize = BOXSIZE
    res = RES
    k_f_box = 2 * onp.pi / boxsize
    tau = float(hyperbolic.critical_damping(CS, 2 * k_f_box))
    q_flat = q_grid.reshape(-1, 3)

    def forward_deposited(s_hat):
        delta_L = jnp.fft.irfftn(s_hat, s=(res, res, res))
        psi_1, _psi_2_ex = fft_2lpt(delta_L, boxsize)
        psi_1_flat = psi_1.reshape(-1, 3)
        out = run_no_split_jitted(cosmo, q_flat, psi_1_flat, 0.0, boxsize, res,
                                        a_ini, a_end, N_BULLFROG_STEPS, cs=CS, tau=tau,
                                        dtype_num=64, worder=WORDER, check_momentum=False,
                                        budget_frac=BUDGET_FRAC)
        x_final = out["pos"]
        psi_total = wrap_pm_diff(x_final - q_flat, boxsize).reshape(res, res, res, 3)
        ops = build_operators_jax(delta_L, boxsize, LAM)
        return advect_operators_jax(ops, psi_total, q_grid, boxsize, res, worder=WORDER)

    return forward_deposited


def make_forward(cosmo, q_grid, a_ini, a_end, bias_vec):
    """Returns a function s_hat -> d_g (composite deposited field), closing over the fixed
    cosmology/grid/bias so the returned function's only argument is the thing P1.1 perturbs."""
    boxsize = BOXSIZE
    res = RES
    k_f_box = 2 * onp.pi / boxsize
    tau = float(hyperbolic.critical_damping(CS, 2 * k_f_box))
    q_flat = q_grid.reshape(-1, 3)

    def forward(s_hat):
        delta_L = jnp.fft.irfftn(s_hat, s=(res, res, res))

        psi_1, _psi_2_ex = fft_2lpt(delta_L, boxsize)   # Zel'dovich-only: psi_2_ex unused
        psi_1_flat = psi_1.reshape(-1, 3)

        out = run_no_split_jitted(cosmo, q_flat, psi_1_flat, 0.0, boxsize, res,
                                        a_ini, a_end, N_BULLFROG_STEPS, cs=CS, tau=tau,
                                        dtype_num=64, worder=WORDER, check_momentum=False,
                                        budget_frac=BUDGET_FRAC)
        x_final = out["pos"]
        psi_total = wrap_pm_diff(x_final - q_flat, boxsize).reshape(res, res, res, 3)   # min-
        # image wrap, differentiable (heft_common.wrap_pm_diff: exact in value, exact in gradient
        # except on a measure-zero set -- see that function's own docstring). At THIS small test
        # config displacements never approach +/-L/2 so this is a no-op here (verified: applying
        # it changes nothing at this scale), but it removes a real blocker for any future
        # PRODUCTION-scale reuse of this same `make_forward`, where they can.

        ops = build_operators_jax(delta_L, boxsize, LAM)
        deposited = advect_operators_jax(ops, psi_total, q_grid, boxsize, res, worder=WORDER)

        d_g = sum(bias_vec[name] * deposited[name] for name in OPERATOR_NAMES)
        return d_g

    return forward


def make_loglik(forward, d_target, noise_var):
    def loglik(s_hat):
        d_g = forward(s_hat)
        resid = d_g - d_target
        return -0.5 * jnp.sum(resid ** 2) / noise_var
    return loglik
