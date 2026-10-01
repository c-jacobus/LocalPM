"""PHASE_INFERENCE.md P2.3: T(k)-amplitude separability -- "Inject a known T_inj(k) = 1 - c*k^2,
run MAP, and check that the recovered T matches T_inj while A(k) stays at 1. If they are not
separable, T(k) must be fixed at its independently measured value rather than fit."

Simplified verification here (full MAP over s is P3's own job): at FIXED s_hat=s_true, grid-search
the single-parameter `c1` (c2=0, matching the literal `T_inj(k)=1-c*k^2` injection) and confirm the
profiled log-likelihood peaks at c1=c_inj, with the profiled bias vector staying close to the true
(un-transferred) bias at that peak -- i.e. T and b/amplitude are separately recoverable, not
degenerate, at least at the true field. A full joint (s, b, c) MAP recovery test is P3/P4's job.
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_diff_forward import RES, BOXSIZE, build_q_grid, make_forward, make_forward_deposited
from heft_bias_profile_fourier import profile_bias_and_loglik_fourier, transfer_T
from hyppm.inference.heft_prior import build_whitening_heft

TRUE_BIAS = {"O_1": 1.0, "O_delta": 0.8, "O_delta2": 0.3, "O_s2": 0.2, "O_lap": 0.1}
C_INJ = 3.0   # T_inj(k) = 1 - 3*k^2 -- at this test's own k~0.03-0.25 range, T_inj ranges
             # from ~0.997 (low k) down to ~0.81 (near Nyquist), a real, non-trivial deficit


def main():
    print(f"=== P2.3 T(k)-amplitude separability (RES={RES}, BOXSIZE={BOXSIZE}, "
         f"C_INJ={C_INJ}) ===", flush=True)
    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)

    d = BOXSIZE / RES
    k_vecs = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = jnp.asarray(onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs))))

    forward_fixed = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, TRUE_BIAS)
    forward_dep = make_forward_deposited(cosmo, q_grid, hc.A_INI, hc.A_END)

    _, _, _, draw_prior_s_hat = build_whitening_heft(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    rng = onp.random.default_rng(0)
    s_hat_true = draw_prior_s_hat(rng)

    print("--- building T_inj-transferred mock target ---", flush=True)
    d_model_true = jax.lax.stop_gradient(forward_fixed(s_hat_true))
    T_inj = transfer_T(kmag, C_INJ, 0.0)
    d_target = jnp.fft.irfftn(jnp.fft.rfftn(d_model_true) * T_inj, s=(RES, RES, RES))
    inv_var_k = 1.0 / (float(jnp.var(d_target)) * 1.0 + 1e-6)

    deposited_true = forward_dep(s_hat_true)

    print("\n--- grid search over c1 (c2=0 fixed), profiling b_i at each point ---", flush=True)
    c1_grid = onp.linspace(0.0, 6.0, 13)
    logliks = []
    b_hats = []
    for c1 in c1_grid:
        b_hat, ll = profile_bias_and_loglik_fourier(deposited_true, d_target, kmag, inv_var_k,
                                                     float(c1), 0.0)
        logliks.append(float(ll))
        b_hats.append(onp.asarray(b_hat))
        print(f"  c1={c1:6.3f}  loglik={float(ll):14.6e}  b_hat[O_1]={float(b_hat[0]):.4f}",
             flush=True)

    best_i = int(onp.argmax(logliks))
    best_c1 = c1_grid[best_i]
    best_b = b_hats[best_i]
    print(f"\nbest c1 = {best_c1:.4f} (injected: {C_INJ}), loglik={logliks[best_i]:.6e}",
         flush=True)
    print(f"profiled bias vector at best c1: {dict(zip(TRUE_BIAS.keys(), best_b.round(4)))}",
         flush=True)
    print(f"true bias vector:                {TRUE_BIAS}", flush=True)

    c1_err = abs(best_c1 - C_INJ) / C_INJ
    b1_err = abs(best_b[0] - TRUE_BIAS["O_1"]) / TRUE_BIAS["O_1"]
    print(f"\nc1 recovery rel_err (grid resolution-limited) = {c1_err:.3f}", flush=True)
    print(f"b_hat[O_1] rel_err at recovered c1 = {b1_err:.3e}", flush=True)
    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
