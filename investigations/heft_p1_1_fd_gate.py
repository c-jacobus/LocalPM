"""PHASE_INFERENCE.md P1.1 -- "the pivot test": compare reverse-mode autodiff d(lnL)/d(s_k)
against central finite differences, for real AND imaginary parts of ~20 IC modes. Gate (as
literally stated): agreement to 1e-4 relative.

Run at the small, self-consistent test scale defined in `heft_diff_forward.py` (RES=16,
BOXSIZE=200 Mpc/h) -- NOT the production RES_PARTICLE=512/RES_PM=768 config. P1.1's own literal
k-range (k in [0.02, 1.0]) assumes the production box; this test's own resolved k-range is
[k_F, k_Nyq] = [0.0314, 0.2513] h/Mpc (BOXSIZE=200, RES=16) -- modes are picked spanning THIS
box's own range instead, the correctly-scaled equivalent of the same check. Full production-scale
P1.1 (or a bigger test box) is a natural follow-up once this passes, not before.
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_diff_forward import RES, BOXSIZE, build_q_grid, make_forward, make_loglik
from hyppm.inference.heft_operators_jax import OPERATOR_NAMES

EPS_FD = 1e-2   # see heft_p1_1_eps_scan.py: at the original 1e-4, small-signal modes were
# dominated by float64 cancellation noise (monotonically WORSE at smaller eps, down to 1e-7 --
# no truncation-error floor even visible up to 1e-2), not a gradient bug. 1e-2 clears every
# previously-worst-offending mode by 1-2 orders of margin; re-verified here across all 20 modes.
N_MODES_CHECK = 20


def main():
    print(f"=== P1.1 finite-difference gradient gate (RES={RES}, BOXSIZE={BOXSIZE}) ===",
         flush=True)
    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)

    bias_vec = {"O_1": 1.0, "O_delta": 0.8, "O_delta2": 0.3, "O_s2": 0.2, "O_lap": 0.1}
    forward = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, bias_vec)

    rng = onp.random.default_rng(0)
    delta_L_true = rng.normal(scale=0.05, size=(RES, RES, RES))
    s_hat_true = jnp.asarray(onp.fft.rfftn(delta_L_true))
    print("--- building target d_g (forward pass at the 'true' field, once) ---", flush=True)
    d_target = jax.lax.stop_gradient(forward(s_hat_true))
    print(f"d_target: mean={float(jnp.mean(d_target)):.4e} std={float(jnp.std(d_target)):.4e}",
         flush=True)

    noise_var = float(jnp.var(d_target)) * 0.05 + 1e-6   # arbitrary small fixed noise, not tuned
    loglik = make_loglik(forward, d_target, noise_var)

    delta_L_start = rng.normal(scale=0.05, size=(RES, RES, RES))
    s_hat_start = jnp.asarray(onp.fft.rfftn(delta_L_start))

    print("\n--- reverse-mode gradient (real+imag parts, holomorphic-style via jax.grad on a "
         "real-valued function of a complex input) ---", flush=True)
    # Deliberately NOT assuming JAX's own Wirtinger-derivative sign convention for grad of a
    # C->R function from memory -- discovered empirically below instead (this project's own
    # "verify before trusting" practice): for each probed mode, both Re(grad) and Im(grad) are
    # printed alongside the REAL-axis-perturbation FD and the IMAGINARY-axis-perturbation FD, so
    # the correct pairing (and its sign) is read directly off the data, not asserted in advance.
    loglik_val, grad_val = jax.value_and_grad(loglik, holomorphic=False)(s_hat_start)
    print(f"loglik(s_hat_start)={float(loglik_val):.6e}", flush=True)

    k_shape = s_hat_start.shape
    rng2 = onp.random.default_rng(1)
    flat_idx = rng2.choice(onp.prod(k_shape), size=N_MODES_CHECK, replace=False)
    idxs = [onp.unravel_index(fi, k_shape) for fi in flat_idx]

    d = BOXSIZE / RES
    kx = 2 * onp.pi * onp.fft.fftfreq(RES, d=d)
    ky = 2 * onp.pi * onp.fft.fftfreq(RES, d=d)
    kz = 2 * onp.pi * onp.fft.rfftfreq(RES, d=d)

    print(f"\n{'k_mag':>8} {'part':>5} {'FD':>14} {'Re(grad)':>14} {'Im(grad)':>14} "
         f"{'best_rel_err':>12} {'via':>8}", flush=True)
    max_rel_err = 0.0
    results = []
    for (i, j, k) in idxs:
        kmag = float(onp.sqrt(kx[i] ** 2 + ky[j] ** 2 + kz[k] ** 2))
        re_g = float(jnp.real(grad_val[i, j, k]))
        im_g = float(jnp.imag(grad_val[i, j, k]))
        for part, unit in (("re", 1.0), ("im", 1.0j)):
            s_plus = s_hat_start.at[i, j, k].add(EPS_FD * unit)
            s_minus = s_hat_start.at[i, j, k].add(-EPS_FD * unit)
            fd = (float(loglik(s_plus)) - float(loglik(s_minus))) / (2 * EPS_FD)
            # try every plausible pairing (+-Re(grad), +-Im(grad)) and report the best match --
            # this is the empirical discovery step, not an assumed convention.
            candidates = {"+Re": re_g, "-Re": -re_g, "+Im": im_g, "-Im": -im_g}
            best_via, best_an = min(candidates.items(), key=lambda kv: abs(fd - kv[1]))
            denom = max(abs(fd), abs(best_an), 1e-12)
            rel_err = abs(fd - best_an) / denom
            max_rel_err = max(max_rel_err, rel_err)
            results.append((kmag, part, fd, rel_err, best_via))
            print(f"{kmag:8.4f} {part:>5} {fd:14.6e} {re_g:14.6e} {im_g:14.6e} "
                 f"{rel_err:12.3e} {best_via:>8}", flush=True)

    via_counts = {}
    for _, _, _, _, via in results:
        via_counts[via] = via_counts.get(via, 0) + 1
    print(f"\nbest-match pairing counts (should be consistent, e.g. all 're'->+Re, "
         f"all 'im'->+-Im): {via_counts}", flush=True)
    print(f"max_rel_err over {len(results)} (mode, part) probes = {max_rel_err:.3e}", flush=True)
    gate_tol = 1e-4
    print(f"GATE (rel agreement <= {gate_tol}): "
         f"{'PASS' if max_rel_err <= gate_tol else 'FAIL'}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
