"""DESIGN_ladder_and_painting.md sec 3.4: the closed-form bias refit at rung entry.

At FIXED field the HEFT model is linear in the `b_i`, so this is a 5x5 normal-equations solve on
the newly active band -- no optimizer, no forward-model re-evaluation beyond the one pass that
builds the five deposited operator fields.

sec 3.4's own warning, restated because it is easy to lose: this is a WARM-START CONVENIENCE
INSIDE the MAP loop, not an estimator. The Neyman-Scott result already on this project's record
(field-MAP profiling biases bias parameters by 50-113 sigma at 262,144 nuisance dimensions
against 5 parameters) is untouched by it; production inference marginalizes over the field.
"""
import numpy as onp
import jax.numpy as jnp

from hyppm.inference.heft_operators_jax import OPERATOR_NAMES


def refit_bias(dep_ops, d_data_hat, W, w_H, b_warm, rcond=1e-6):
    """Least squares for `b` minimising `sum_k w_H W^2 |sum_i b_i O_i,k - D_k|^2`, solved for the
    CORRECTION to a warm start in the well-conditioned subspace only.

    Returns `(bias_dict, cond, n_kept)`. The weight `w_H W^2` is the SAME one the likelihood
    uses, so the refit is the exact conditional minimiser of the rung's own objective at frozen
    field -- which is what makes `f_entry` after it a meaningful input to sec 3.3's backtracking
    test rather than an arbitrary number.

    TRUNCATION IS NOT OPTIONAL, and this is a measured statement. sec 3.4 specifies a plain
    closed-form solve; run that way at rung 0 of this problem it returns `O_lap = -91.2` against
    a true `+0.10`, with `cond(A) = 8.5e5`. The mechanism is structural, not numerical noise:
    inside a narrow active band the `nabla^2 delta_L` operator has almost no support (its power
    is concentrated at high k, which the taper has just removed), so its coefficient is simply
    not determined by the data the rung is allowed to see. A plain solve answers an
    underdetermined question with a large number. Truncating at `rcond` leaves the undetermined
    directions AT THE WARM START instead, which is both the numerically stable choice and the
    honest one -- the band carries no information about them, so they should not move.
    """
    wk = onp.asarray(w_H * W ** 2).ravel()
    O = onp.stack([onp.asarray(jnp.fft.rfftn(dep_ops[n])).ravel() for n in OPERATOR_NAMES])
    D = onp.asarray(d_data_hat).ravel()
    A = onp.real(onp.einsum("ik,k,jk->ij", O, wk, onp.conj(O)))
    c = onp.real(onp.einsum("ik,k,k->i", O, wk, onp.conj(D)))
    b0 = onp.asarray([b_warm[n] for n in OPERATOR_NAMES], dtype=float)
    u, sv, vt = onp.linalg.svd(A)
    keep = sv > rcond * sv[0]
    A_pinv = (vt[keep].T * (1.0 / sv[keep])) @ u[:, keep].T
    b = b0 + A_pinv @ (c - A @ b0)
    return ({n: float(v) for n, v in zip(OPERATOR_NAMES, b)},
            float(sv[0] / sv[-1]), int(keep.sum()))
