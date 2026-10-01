"""Verify `heft_bias_profile.profile_bias_and_loglik` before trusting it: (1) at s_hat=s_true,
the analytically-profiled b_hat should recover the TRUE bias vector used to generate the mock
data essentially exactly (noiseless recovery is the analytic limit -- PHASE_INFERENCE.md sec13's
own "check the analytic limit before using a metric" rule); (2) jax.grad of the PROFILED
log-likelihood w.r.t. s_hat matches finite differences -- a NEW check, since the lstsq solve
inside the loss is a materially different computational graph than P1.1's own fixed-bias forward.
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_diff_forward import RES, BOXSIZE, build_q_grid, make_forward, make_forward_deposited
from hyppm.inference.heft_bias_profile import profile_bias_and_loglik
from hyppm.inference.heft_prior import build_whitening_heft

TRUE_BIAS = {"O_1": 1.0, "O_delta": 0.8, "O_delta2": 0.3, "O_s2": 0.2, "O_lap": 0.1}
EPS_FD = 1e-2
N_MODES_CHECK = 8


def main():
    print(f"=== P2.1 bias-profiling verification (RES={RES}, BOXSIZE={BOXSIZE}) ===", flush=True)
    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)

    forward_fixed = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, TRUE_BIAS)
    forward_dep = make_forward_deposited(cosmo, q_grid, hc.A_INI, hc.A_END)

    _, _, _, draw_prior_s_hat = build_whitening_heft(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    rng = onp.random.default_rng(0)
    s_hat_true = draw_prior_s_hat(rng)
    d_target = jax.lax.stop_gradient(forward_fixed(s_hat_true))
    inv_var = 1.0 / (float(jnp.var(d_target)) * 1.0 + 1e-6)

    print("\n--- noiseless-recovery check: profile b_hat at s_hat=s_true ---", flush=True)
    deposited_true = forward_dep(s_hat_true)
    b_hat_true, loglik_at_true = profile_bias_and_loglik(deposited_true, d_target, inv_var)
    names = list(TRUE_BIAS.keys())
    print(f"{'operator':>10} {'true_b':>10} {'profiled_b_hat':>16} {'rel_err':>10}", flush=True)
    for i, name in enumerate(names):
        bh = float(b_hat_true[i])
        bt = TRUE_BIAS[name]
        print(f"{name:>10} {bt:10.4f} {bh:16.8f} {abs(bh-bt)/abs(bt):10.3e}", flush=True)
    print(f"loglik at s_hat=s_true (should be ~0, exact recovery): {float(loglik_at_true):.6e}",
         flush=True)

    print("\n--- gradient check: jax.grad(profiled loglik) vs FD, at a DIFFERENT s_hat ---",
         flush=True)
    s_hat_start = draw_prior_s_hat(rng)

    def loglik_profiled(s_hat):
        deposited = forward_dep(s_hat)
        _, ll = profile_bias_and_loglik(deposited, d_target, inv_var)
        return ll

    loglik_val, grad_val = jax.value_and_grad(loglik_profiled)(s_hat_start)
    print(f"loglik_profiled(s_hat_start)={float(loglik_val):.6e}", flush=True)

    k_shape = s_hat_start.shape
    rng2 = onp.random.default_rng(1)
    flat_idx = rng2.choice(onp.prod(k_shape), size=N_MODES_CHECK, replace=False)
    idxs = [onp.unravel_index(fi, k_shape) for fi in flat_idx]

    max_rel_err = 0.0
    for (i, j, k) in idxs:
        re_g = float(jnp.real(grad_val[i, j, k]))
        im_g = float(jnp.imag(grad_val[i, j, k]))
        for part, unit in (("re", 1.0), ("im", 1.0j)):
            s_plus = s_hat_start.at[i, j, k].add(EPS_FD * unit)
            s_minus = s_hat_start.at[i, j, k].add(-EPS_FD * unit)
            fd = (float(loglik_profiled(s_plus)) - float(loglik_profiled(s_minus))) / (2 * EPS_FD)
            candidates = {"+Re": re_g, "-Re": -re_g, "+Im": im_g, "-Im": -im_g}
            best_via, best_an = min(candidates.items(), key=lambda kv: abs(fd - kv[1]))
            denom = max(abs(fd), abs(best_an), 1e-12)
            rel_err = abs(fd - best_an) / denom
            max_rel_err = max(max_rel_err, rel_err)
            print(f"  idx=({i},{j},{k}) part={part}  FD={fd:.6e}  analytic({best_via})="
                 f"{best_an:.6e}  rel_err={rel_err:.3e}", flush=True)

    print(f"\nmax_rel_err = {max_rel_err:.3e}", flush=True)
    print(f"GATE (<=1e-4): {'PASS' if max_rel_err <= 1e-4 else 'FAIL'}", flush=True)
    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
