"""Follow-up to heft_p1_1_fd_gate.py: the gate FAILED (max_rel_err=6.5e-3 vs a 1e-4 tolerance),
but every failure was concentrated at SMALL-magnitude (mode, part) probes (|FD| ~ 1e-4 to 3e-3),
while every LARGE-magnitude probe passed the gate by 2-6 orders of margin (down to 1e-7-1e-8).
That pattern is the classic signature of finite-difference NOISE FLOOR (roundoff/cancellation, or
genuine chaotic amplification through the nonlinear BullFrog dynamics -- this project's own
already-documented phenomenon elsewhere), not necessarily a broken analytic gradient. This script
re-probes the WORST-offending (mode, part) pairs from that run at a range of eps values: if the
discrepancy traces the classic V-shaped FD error curve (shrinks as eps shrinks from 1e-4 toward an
optimum, then grows again from float64 cancellation at very small eps), that confirms noise floor,
not a bug.
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_diff_forward import RES, BOXSIZE, build_q_grid, make_forward, make_loglik

EPS_LIST = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7]


def main():
    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)
    bias_vec = {"O_1": 1.0, "O_delta": 0.8, "O_delta2": 0.3, "O_s2": 0.2, "O_lap": 0.1}
    forward = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, bias_vec)

    rng = onp.random.default_rng(0)
    delta_L_true = rng.normal(scale=0.05, size=(RES, RES, RES))
    s_hat_true = jnp.asarray(onp.fft.rfftn(delta_L_true))
    d_target = jax.lax.stop_gradient(forward(s_hat_true))
    noise_var = float(jnp.var(d_target)) * 0.05 + 1e-6
    loglik = make_loglik(forward, d_target, noise_var)

    delta_L_start = rng.normal(scale=0.05, size=(RES, RES, RES))
    s_hat_start = jnp.asarray(onp.fft.rfftn(delta_L_start))
    _, grad_val = jax.value_and_grad(loglik)(s_hat_start)

    # the 3 worst offenders from the prior run, reproduced with the SAME seeds so indices match
    rng2 = onp.random.default_rng(1)
    k_shape = s_hat_start.shape
    flat_idx = rng2.choice(onp.prod(k_shape), size=20, replace=False)
    idxs = [onp.unravel_index(fi, k_shape) for fi in flat_idx]

    # 3 worst offenders from the prior run's own printed table (0-indexed by print order):
    # pos11 re (k=0.2591, rel_err=6.5e-3, worst overall), pos8 re (k=0.2980, 3.9e-3),
    # pos5 im (k=0.2980, 1.0e-3).
    worst = [(idxs[11], "re"), (idxs[8], "re"), (idxs[5], "im")]

    for (i, j, k), part in worst:
        an = float(jnp.real(grad_val[i, j, k])) if part == "re" else -float(jnp.imag(grad_val[i, j, k]))
        unit = 1.0 if part == "re" else 1.0j
        print(f"\n--- mode idx=({i},{j},{k}) part={part}  analytic={an:.8e} ---", flush=True)
        print(f"{'eps':>10} {'FD':>16} {'abs_diff':>14} {'rel_err':>12}", flush=True)
        for eps in EPS_LIST:
            s_plus = s_hat_start.at[i, j, k].add(eps * unit)
            s_minus = s_hat_start.at[i, j, k].add(-eps * unit)
            fd = (float(loglik(s_plus)) - float(loglik(s_minus))) / (2 * eps)
            abs_diff = abs(fd - an)
            rel_err = abs_diff / max(abs(fd), abs(an), 1e-12)
            print(f"{eps:10.1e} {fd:16.8e} {abs_diff:14.4e} {rel_err:12.3e}", flush=True)

    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
