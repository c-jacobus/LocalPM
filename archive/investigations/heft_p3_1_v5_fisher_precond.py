"""PHASE_INFERENCE.md P3.1, v5 -- cheap first-attempt fix for the v1-v4 Adam stall diagnosed in
PHASE_RESULTS.md: P1.3 already measured the likelihood/prior gradient-power ratio in 8 k-shells,
a ~6000x range (1.05e4 at low k to 1.68 at high k). A single scalar Adam step cannot be
simultaneously stable at the stiff end and fast at the soft end -- and Adam's own per-coordinate
1/sqrt(v) adaptation makes this WORSE near a minimum (gradient shrinks in converged directions
while curvature stays high, so Adam's own moment estimate decays and the effective step size in
that direction grows right when it should shrink -- the "bottoms out then rises monotonically"
signature seen 3 times in v1-v4).

Fix tested here: a diagonal, k-dependent PRECONDITIONER built directly from P1.3's own already-
measured ratio(k) table, `mass(k) = 1 + ratio(k)` (the whitened prior already contributes mass=1;
`ratio(k)` stands in for the likelihood's own Fisher information, exactly the quantity
`fisher_mass_matrix_lib.build_mass_hat` was built to turn into a Fourier-diagonal mass array for
the OTHER (Abacus HMC) investigation track this session -- reused unmodified, not re-derived,
just fed the P1.3 table's 8 (k_shell_center, ratio) points instead of a fresh Fisher probe).
Applied as plain NEWTON-style preconditioned gradient descent (`x -= lr * grad / mass(k)`), NOT
Adam -- deliberately, since Adam's OWN adaptive scaling is the mechanism diagnosed as making things
worse; testing the preconditioner cleanly means removing the confound of a second adaptive
mechanism stacked on top of it.

This is the "free" test PHASE_RESULTS.md's own critique-response names first: if it clears the
stall, the more expensive shell-wise Fisher probe (coherent per-k-shell perturbations, adapted
from `fisher_mass_matrix_lib.diagonal_mode` to this program's complex rfft `x_hat` -- NOT a
per-voxel probe) is not needed; if it only partially works, the shape is confirmed right and only
the normalization needs the real probe.
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_diff_forward import RES, BOXSIZE, build_q_grid, make_forward, make_loglik
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.fisher_mass_matrix_lib import build_mass_hat

N_ITERS = 300
LR = 1.0   # a preconditioned (Newton-style) step: with mass(k) approximating the true diagonal
          # curvature, lr~1 is the natural scale (a true Newton step converges a quadratic exactly
          # at lr=1) -- NOT the same LR as v1-v4's own raw (unpreconditioned) Adam steps, which is
          # why this is not "the same 3e-3 that already failed."
TRUE_BIAS = {"O_1": 1.0, "O_delta": 0.8, "O_delta2": 0.3, "O_s2": 0.2, "O_lap": 0.1}

# P1.3's own already-measured table (heft_p1_3_gradient_norm_sanity.py, rerun this session to
# confirm exact values match PHASE_RESULTS.md's rounded ones -- they do, to the digits printed
# there). Shell centers taken as the geometric mean of each bin's own edges (consistent with the
# geomspace bin construction both scripts share).
_P13_K_EDGES = onp.array([0.0314, 0.0407, 0.0528, 0.0685, 0.0889, 0.1153, 0.1496, 0.1940, 0.2516])
_P13_RATIOS = onp.array([1.0544e4, 1.1436e4, 2.1468e3, 1.3425e3, 2.5248e2, 4.6768e1, 6.9078e0,
                        1.6810e0])
_P13_K_CENTERS = onp.sqrt(_P13_K_EDGES[:-1] * _P13_K_EDGES[1:])   # geometric mean per shell


def rAcosdphi_by_kshell(s_hat, s_true, kmag, k_edges):
    out = []
    kmag_np = onp.asarray(kmag)
    s_hat_np = onp.asarray(s_hat)
    s_true_np = onp.asarray(s_true)
    for i in range(len(k_edges) - 1):
        lo, hi = k_edges[i], k_edges[i + 1]
        mask = (kmag_np >= lo) & (kmag_np < hi)
        if mask.sum() == 0:
            continue
        sh, st = s_hat_np[mask], s_true_np[mask]
        num_r = onp.sum(onp.real(sh * onp.conj(st)))
        den_r = onp.sqrt(onp.sum(onp.abs(sh) ** 2) * onp.sum(onp.abs(st) ** 2))
        r = num_r / den_r if den_r > 0 else onp.nan
        A = onp.sqrt(onp.sum(onp.abs(sh) ** 2) / onp.sum(onp.abs(st) ** 2))
        num_c = onp.sum(onp.abs(sh) * onp.abs(st) * onp.cos(onp.angle(sh) - onp.angle(st)))
        den_c = onp.sum(onp.abs(sh) * onp.abs(st))
        cosdphi = num_c / den_c if den_c > 0 else onp.nan
        out.append((lo, hi, int(mask.sum()), r, A, cosdphi))
    return out


def clip_global_norm(g, max_norm):
    """Complex-safe global-norm clip (optax's own `clip_by_global_norm` was not trusted to handle
    a complex pytree leaf correctly without checking -- this is a 3-line, unambiguous substitute)."""
    norm = jnp.sqrt(jnp.sum(jnp.abs(g) ** 2))
    scale = jnp.minimum(1.0, max_norm / (norm + 1e-12))
    return g * scale


def main():
    print(f"=== P3.1 v5: P1.3-ratio-table Fisher preconditioner (RES={RES}, BOXSIZE={BOXSIZE}, "
         f"N_ITERS={N_ITERS}, LR={LR}) ===", flush=True)
    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)
    forward = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, TRUE_BIAS)

    s_hat_to_x_hat, x_hat_to_s_hat, log_prior_whitened, draw_prior_s_hat = build_whitening_heft(
        RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)

    rng = onp.random.default_rng(0)
    s_hat_true = draw_prior_s_hat(rng)
    d_target = jax.lax.stop_gradient(forward(s_hat_true))
    noise_var = float(jnp.var(d_target)) * 1.0 + 1e-6
    log_likelihood = make_loglik(forward, d_target, noise_var)

    def log_post_x(x_hat):
        s_hat = x_hat_to_s_hat(x_hat)
        return log_prior_whitened(x_hat) + log_likelihood(s_hat)

    def neg_log_post_x(x_hat):
        return -log_post_x(x_hat)

    x_hat_start = s_hat_to_x_hat(draw_prior_s_hat(rng))

    print("--- building mass(k) = 1 + ratio(k) preconditioner from P1.3's own table ---",
         flush=True)
    mass_hat = build_mass_hat(_P13_K_CENTERS, _P13_RATIOS, RES, BOXSIZE)
    print(f"  mass(k) range: [{float(jnp.min(mass_hat)):.4e}, {float(jnp.max(mass_hat)):.4e}]",
         flush=True)

    val_and_grad = jax.value_and_grad(neg_log_post_x)

    d = BOXSIZE / RES
    k_vecs = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    k_f = 2 * onp.pi / BOXSIZE
    k_nyq = onp.pi * RES / BOXSIZE
    k_edges = onp.geomspace(k_f, k_nyq * 1.001, 6)

    print("\n--- preconditioned-GD trace (loss + r(k) summary every 10 iters) ---", flush=True)
    x_hat = x_hat_start
    t0 = time.time()
    for it in range(N_ITERS):
        loss, grad = val_and_grad(x_hat)
        grad_pc = clip_global_norm(grad / mass_hat, 5.0)
        x_hat = x_hat - LR * grad_pc
        if it % 5 == 0 or it == N_ITERS - 1:
            s_hat_cur = x_hat_to_s_hat(x_hat)
            table = rAcosdphi_by_kshell(s_hat_cur, s_hat_true, kmag, k_edges)
            r_mean = onp.mean([row[3] for row in table])
            print(f"  it={it:4d}  loss={float(loss):14.6e}  mean_r(k)={r_mean:.6f}  "
                 f"({time.time()-t0:.1f}s)", flush=True)

    print("\n--- final per-k-shell r(k), A(k), cosdphi(k) ---", flush=True)
    s_hat_final = x_hat_to_s_hat(x_hat)
    table = rAcosdphi_by_kshell(s_hat_final, s_hat_true, kmag, k_edges)
    print(f"{'k_lo':>8} {'k_hi':>8} {'n_modes':>9} {'r(k)':>10} {'A(k)':>10} {'cosdphi(k)':>12}",
         flush=True)
    all_pass = True
    for (lo, hi, n, r, A, cosdphi) in table:
        ok_r = r > 0.999
        ok_A = abs(A - 1.0) < 1e-3
        ok_c = abs(cosdphi - 1.0) < 1e-3
        all_pass = all_pass and ok_r and ok_A and ok_c
        flag = "OK" if (ok_r and ok_A and ok_c) else "FAIL"
        print(f"{lo:8.4f} {hi:8.4f} {n:9d} {r:10.6f} {A:10.6f} {cosdphi:12.6f}  {flag}", flush=True)

    print(f"\nGATE (r>0.999, |A-1|<1e-3, |cosdphi-1|<1e-3 across full band): "
         f"{'PASS' if all_pass else 'FAIL'}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
