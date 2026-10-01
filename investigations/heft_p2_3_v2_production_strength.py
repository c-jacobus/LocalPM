"""PHASE_INFERENCE.md P2.3, v2 -- re-run the T(k)/amplitude separability test at a REALISTIC,
PRODUCTION-STRENGTH transfer deficit, per the critique of the original test: `T_inj(k)=1-3*k^2`
only reaches `T=0.81` at this small test's own Nyquist (`k~0.25`) -- a mild regime. This project's
own already-measured quasi-N-body force/step-count deficit (CLAUDE.md, Abacus track: a 2-parameter
fit `T(k)^2 = 1/(1+(k/0.284)^2.26)` against the real `res_pm=384/z=0.1` deficit vs Abacus ground
truth) is a genuinely production-strength, NON-polynomial reference -- injected here directly (not
approximated by the fitting model's own `1-c1*k^2-c2*k^4` family) as `T_prod(k) =
sqrt(1/(1+(k/0.284)^2.26))`, then fit with the EXISTING 2-parameter polynomial model via a 2D grid
over `(c1,c2)` (both "live" this time, not `c2=0` fixed as the original test used) -- an honest
model-MISSPECIFIED test, since the injected T is not in the fitting family at all, closer to what
a real production likelihood would actually face.

Same small RES=16/BOXSIZE=200 test config, same TRUE_BIAS, same noiseless-at-s_true setup as the
original `heft_p2_3_verify_T_separability.py` (kept, not modified, for direct before/after
comparison).
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_diff_forward import RES, BOXSIZE, build_q_grid, make_forward, make_forward_deposited
from heft_bias_profile_fourier import profile_bias_and_loglik_fourier
from hyppm.inference.heft_prior import build_whitening_heft

TRUE_BIAS = {"O_1": 1.0, "O_delta": 0.8, "O_delta2": 0.3, "O_s2": 0.2, "O_lap": 0.1}


def T_prod(k):
    """This project's own already-established production quasi-N-body deficit fit (CLAUDE.md,
    Abacus track: `T(k)^2=1/(1+(k/0.284)^2.26)`, fit against a REAL res_pm=384/z=0.1 vs ground-
    truth measurement) -- injected directly as the TRUE transfer function, NOT approximated by
    the c1,c2 polynomial fitting family (that's the point: an honest, non-polynomial, realistic
    deficit, not a repeat of the original test's own toy `1-3k^2`)."""
    return onp.sqrt(1.0 / (1.0 + (k / 0.284) ** 2.26))


def main():
    print(f"=== P2.3 v2: T(k)-separability at PRODUCTION-STRENGTH deficit (RES={RES}, "
         f"BOXSIZE={BOXSIZE}) ===", flush=True)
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

    print("--- building T_prod-transferred mock target (production-strength, non-polynomial) ---",
         flush=True)
    d_model_true = jax.lax.stop_gradient(forward_fixed(s_hat_true))
    T_inj_vals = T_prod(kmag)
    k_nyq = onp.pi * RES / BOXSIZE
    print(f"  T_prod(k) at this box's own k range: T(k_F)={float(T_inj_vals.flatten()[1]):.4f} "
         f"(approx), T(k_nyq={k_nyq:.4f})={float(T_prod(k_nyq)):.4f}", flush=True)
    d_target = jnp.fft.irfftn(jnp.fft.rfftn(d_model_true) * T_inj_vals, s=(RES, RES, RES))
    inv_var_k = 1.0 / (float(jnp.var(d_target)) * 1.0 + 1e-6)

    deposited_true = forward_dep(s_hat_true)

    print("\n--- 2D grid search over (c1,c2), profiling b_i at each point ---", flush=True)
    c1_grid = onp.linspace(0.0, 10.0, 11)
    c2_grid = onp.linspace(-100.0, 100.0, 11)
    best_ll = -onp.inf
    best_c1c2 = None
    best_b = None
    ll_grid = onp.zeros((len(c1_grid), len(c2_grid)))
    for i, c1 in enumerate(c1_grid):
        for j, c2 in enumerate(c2_grid):
            b_hat, ll = profile_bias_and_loglik_fourier(deposited_true, d_target, kmag, inv_var_k,
                                                        float(c1), float(c2))
            ll_grid[i, j] = float(ll)
            if float(ll) > best_ll:
                best_ll = float(ll)
                best_c1c2 = (c1, c2)
                best_b = onp.asarray(b_hat)

    print(f"\nbest (c1,c2) = {best_c1c2}, loglik={best_ll:.6e}", flush=True)
    print(f"profiled bias vector at best (c1,c2): "
         f"{dict(zip(TRUE_BIAS.keys(), best_b.round(4)))}", flush=True)
    print(f"true bias vector:                     {TRUE_BIAS}", flush=True)

    # how good is the effective T(k;c1,c2) fit to the true T_prod(k) at the recovered point?
    k_1d = onp.linspace(float(kmag.min()), float(k_nyq), 20)
    T_fit_1d = 1.0 - best_c1c2[0] * k_1d ** 2 - best_c1c2[1] * k_1d ** 4
    T_true_1d = T_prod(k_1d)
    max_T_err = float(onp.max(onp.abs(T_fit_1d - T_true_1d)))
    print(f"\nmax|T_fit(k)-T_prod(k)| over k in [{k_1d[0]:.4f},{k_1d[-1]:.4f}]: {max_T_err:.4f}",
         flush=True)

    b1_err = abs(best_b[0] - TRUE_BIAS["O_1"]) / TRUE_BIAS["O_1"]
    print(f"b_hat[O_1] rel_err at recovered (c1,c2) = {b1_err:.3e}", flush=True)

    # separability check: loglik cost of moving away from the peak with b_i still free at each pt
    print("\n--- separability slice: loglik along c1 at c2=best_c2 (b_i free at each point) ---",
         flush=True)
    for c1 in [0.0, best_c1c2[0] * 0.5, best_c1c2[0], best_c1c2[0] * 1.5, best_c1c2[0] * 2.0]:
        _, ll = profile_bias_and_loglik_fourier(deposited_true, d_target, kmag, inv_var_k,
                                                float(c1), float(best_c1c2[1]))
        print(f"  c1={c1:8.3f}  loglik={float(ll):14.6e}", flush=True)

    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
