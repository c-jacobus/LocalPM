"""PHASE_INFERENCE.md P3.1, v6 -- the real shell-wise Fisher probe, per the critique's own
predicted fallback: v5's cheap "mass(k) = 1 + P1.3's own gradient-ratio(k)" preconditioner was
tested first (free, already measured) and did NOT clear the stall -- a single Newton-scaled step
barely moved any k-shell's r(k) at all (raw grad norm 512 -> preconditioned norm 29, but r(k)
before/after within noise), and 20 unclipped steps at a modest lr=0.2 diverged to NaN. Diagnosis:
P1.3's own ratio(k) was measured at `s_hat_start`, a FRESH prior draw FAR from the truth/optimum --
gradient MAGNITUDE there conflates true curvature with distance-from-optimum (exactly the
mechanism the critique named: "the gradient magnitude at a mode reflects both the curvature and
how far that mode is from its optimum... early on those are correlated"). A real curvature
(Hessian-vector-product) measurement is invariant to that confound.

This builds the genuine per-k-shell Fisher probe, adapted from `fisher_mass_matrix_lib.
measure_fisher_diagonal` (built for a different investigation track's REAL-valued
`(res,res,res)` field) to this program's COMPLEX rfft `x_hat` parametrization, per the critique's
own explicit instruction: "the probing direction needs to be a shell, not a voxel: perturb all
modes in a k-shell coherently, measure the curvature, and you get one number per shell -- which is
what P1.3 already does for gradient power, so the machinery is half-built." Perturbation direction
per shell: a REAL, unit-norm vector supported only on that shell's own modes (`1/sqrt(n_shell)` on
the mask, 0 elsewhere, 0 imaginary part) -- a coherent, shell-localized probe, not a per-voxel
axis-aligned one. Measured via central finite difference of `grad(log_likelihood)` at `s_hat=
s_hat_true` (the noiseless optimum -- the point where curvature actually matters for MAP
convergence, unlike P1.3's own far-from-optimum probe point), using the SAME real-part convention
this program's own gradient checks already established (`+Re(grad)` for a real perturbation).
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import optax

from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_diff_forward import RES, BOXSIZE, build_q_grid, make_forward, make_loglik
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.fisher_mass_matrix_lib import build_mass_hat

N_ITERS = 300
LR = 0.3
EPS_FD = 1e-2   # per this program's own established P1.1 lesson: this small test's own float64
               # cancellation noise makes eps=1e-4-scale probes unreliable; eps=1e-2 already
               # verified reliable at this exact config in heft_p1_1_fd_gate.py.
TRUE_BIAS = {"O_1": 1.0, "O_delta": 0.8, "O_delta2": 0.3, "O_s2": 0.2, "O_lap": 0.1}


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
    norm = jnp.sqrt(jnp.sum(jnp.abs(g) ** 2))
    scale = jnp.minimum(1.0, max_norm / (norm + 1e-12))
    return g * scale


def measure_shell_fisher(grad_ll_x, x_hat_true, kmag_np, k_edges, eps_fd=EPS_FD):
    """Coherent per-shell probe: v_shell = mask/sqrt(n_shell) (real, unit-norm), central-FD HVP
    of grad(log_likelihood) projected onto v_shell via the REAL-perturbation convention
    (`+Re(grad)`, this program's own established sign convention for a real-valued x_hat
    perturbation). Returns (k_centers, fisher_vals) for `fisher_mass_matrix_lib.build_mass_hat`."""
    k_centers, fisher_vals = [], []
    for i in range(len(k_edges) - 1):
        lo, hi = k_edges[i], k_edges[i + 1]
        mask = (kmag_np >= lo) & (kmag_np < hi)
        n = int(mask.sum())
        if n == 0:
            continue
        v = jnp.asarray(onp.where(mask, 1.0 / onp.sqrt(n), 0.0), dtype=jnp.float64)   # REAL --
        # adding this to complex x_hat_true perturbs only the real part (jax/numpy auto-promotes
        # real+complex=complex), matching the "+Re(grad)" real-perturbation convention below.
        t0 = time.time()
        g_plus = grad_ll_x(x_hat_true + eps_fd * v)
        g_minus = grad_ll_x(x_hat_true - eps_fd * v)
        fisher_k = -float(jnp.sum(v * jnp.real(g_plus - g_minus))) / (2 * eps_fd)
        k_center = float(onp.sqrt(lo * hi))
        k_centers.append(k_center)
        fisher_vals.append(fisher_k)
        print(f"  shell k=[{lo:.4f},{hi:.4f}) n={n:4d}  Fisher_lik={fisher_k:12.4e}  "
             f"({time.time()-t0:.1f}s)", flush=True)
    return onp.asarray(k_centers), onp.asarray(fisher_vals)


def main():
    print(f"=== P3.1 v6: shell-wise Fisher probe (RES={RES}, BOXSIZE={BOXSIZE}, "
         f"N_ITERS={N_ITERS}, LR={LR}, EPS_FD={EPS_FD}) ===", flush=True)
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

    def log_likelihood_x(x_hat):
        return log_likelihood(x_hat_to_s_hat(x_hat))

    def log_post_x(x_hat):
        return log_prior_whitened(x_hat) + log_likelihood_x(x_hat)

    def neg_log_post_x(x_hat):
        return -log_post_x(x_hat)

    x_hat_true = s_hat_to_x_hat(s_hat_true)
    x_hat_start = s_hat_to_x_hat(draw_prior_s_hat(rng))

    d = BOXSIZE / RES
    k_vecs = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    k_f = 2 * onp.pi / BOXSIZE
    k_nyq = onp.pi * RES / BOXSIZE
    k_edges_fisher = onp.geomspace(k_f, k_nyq * 1.001, 9)   # 8 shells, matches P1.3's own binning
    k_edges_report = onp.geomspace(k_f, k_nyq * 1.001, 6)   # 5 shells for the final r/A/cosdphi table

    print("\n--- measuring shell-wise Fisher_lik(k) at s_hat=s_hat_true (coherent per-shell "
         "probes, central FD) ---", flush=True)
    grad_ll_x = jax.grad(log_likelihood_x)
    k_centers, fisher_vals = measure_shell_fisher(grad_ll_x, x_hat_true, kmag, k_edges_fisher)

    mass_hat = build_mass_hat(k_centers, fisher_vals, RES, BOXSIZE)
    print(f"\nmass(k) range: [{float(jnp.min(mass_hat)):.4e}, {float(jnp.max(mass_hat)):.4e}]",
         flush=True)

    val_and_grad = jax.value_and_grad(neg_log_post_x)

    print("\n--- preconditioned-GD trace (loss + r(k) summary every 10 iters) ---", flush=True)
    x_hat = x_hat_start
    t0 = time.time()
    for it in range(N_ITERS):
        loss, grad = val_and_grad(x_hat)
        grad_pc = clip_global_norm(grad / mass_hat, 5.0)
        x_hat = x_hat - LR * grad_pc
        if it % 5 == 0 or it == N_ITERS - 1:
            s_hat_cur = x_hat_to_s_hat(x_hat)
            table = rAcosdphi_by_kshell(s_hat_cur, s_hat_true, kmag, k_edges_report)
            r_mean = onp.mean([row[3] for row in table])
            if not onp.isfinite(float(loss)) or not onp.isfinite(r_mean):
                print(f"  it={it:4d}  NON-FINITE (loss={float(loss)}, r_mean={r_mean}) -- "
                     f"STOPPING", flush=True)
                break
            print(f"  it={it:4d}  loss={float(loss):14.6e}  mean_r(k)={r_mean:.6f}  "
                 f"({time.time()-t0:.1f}s)", flush=True)

    print("\n--- final per-k-shell r(k), A(k), cosdphi(k) ---", flush=True)
    s_hat_final = x_hat_to_s_hat(x_hat)
    table = rAcosdphi_by_kshell(s_hat_final, s_hat_true, kmag, k_edges_report)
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
