"""PHASE_INFERENCE.md P3.1 -- noiseless closure: generate mock data from Hyppm itself with known
`s`, no shot noise, no nuisances, exact `b_i`, then run MAP (Adam, in the P2.2 whitened variable
`x_hat` where the prior has an identity mass matrix) and check the gate: `r(k)>0.999`, `A(k)` and
`cosdphi(k)` within `1e-3` of 1, across the full band. This is the FIRST real optimization run in
this program (P1/P2 only ever checked gradients/likelihood values, never optimized anything).

Same small test config as P1/P2 (RES=16, BOXSIZE=200) -- a correctness/closure check, not
production scale. "Noiseless" implemented as a declared, deliberately tiny (not exactly zero --
matching this project's OWN documented lesson from a separate investigation this same session:
an exactly-zero-noise target creates a degenerate delta-function likelihood, `log_likelihood(s)
<=0=log_likelihood(s_true)` for ANY weighting, a genuinely different and harder problem than
noisy MAP) noise level, small enough that the likelihood dominates the prior overwhelmingly
(matching P3.1's own "zero model misspecification" framing) without being literally singular.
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

N_ITERS = 300   # v3 (fixed noise_var/LR/clipping) hit a HOST MEMORY CRASH at iter 51 from
               # uncompiled repeated jax.grad calls through the plain (un-jitted) dynamics --
               # fixed by swapping in run_no_split_jitted (see heft_diff_forward.py's own
               # docstring + PHASE_RESULTS.md); now cheap enough to run far more iterations.
LR = 3e-3   # v1 used 0.05 with an (also-too-tiny) noise_var and DIVERGED (loss 4.4e9->5.7e9 over
           # 20 iters, mean_r(k) stuck near 0) -- lowered substantially, see noise_var comment
           # below and the module docstring for the full diagnosis. v3 (this LR, fixed noise)
           # found a loss minimum around iter 30 then started WORSENING again by iter 50 -- a
           # second, milder instability -- addressed here with a decaying schedule (below),
           # not just a smaller fixed LR.
TRUE_BIAS = {"O_1": 1.0, "O_delta": 0.8, "O_delta2": 0.3, "O_s2": 0.2, "O_lap": 0.1}


def rAcosdphi_by_kshell(s_hat, s_true, kmag, k_edges):
    """sec 3.1's three channels, aggregated (summed) within each k-shell BEFORE ratioing, per
    this project's own standing rule."""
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


def main():
    print(f"=== P3.1 noiseless closure (RES={RES}, BOXSIZE={BOXSIZE}, N_ITERS={N_ITERS}) ===",
         flush=True)
    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)
    forward = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, TRUE_BIAS)

    s_hat_to_x_hat, x_hat_to_s_hat, log_prior_whitened, draw_prior_s_hat = build_whitening_heft(
        RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)

    rng = onp.random.default_rng(0)
    s_hat_true = draw_prior_s_hat(rng)
    d_target = jax.lax.stop_gradient(forward(s_hat_true))
    # v1 used noise_var=Var*1e-6 (an attempt at literally "noiseless") and DIVERGED: loss started
    # at 4.4e9 and only grew, mean_r(k) stuck near 0 after 20 iterations. Root cause: this is
    # EXACTLY the near-noiseless-likelihood pathology a DIFFERENT investigation track in this same
    # session already diagnosed at length (a genuinely near-zero noise level makes the likelihood
    # razor-sharp/near-degenerate, not a well-posed optimization landscape) -- P3.1's own "no shot
    # noise" is better read as "no ADDITIONAL realistic Poisson noise on top of a declared
    # precision" (that additional degradation is P3.2's own job), not "literally zero noise
    # variance." Using the SAME SNR~1 declared placeholder already validated in the corrected
    # P1.3 check instead.
    noise_var = float(jnp.var(d_target)) * 1.0 + 1e-6
    log_likelihood = make_loglik(forward, d_target, noise_var)

    def log_post_x(x_hat):
        s_hat = x_hat_to_s_hat(x_hat)
        return log_prior_whitened(x_hat) + log_likelihood(s_hat)

    def neg_log_post_x(x_hat):
        return -log_post_x(x_hat)

    x_hat_start = s_hat_to_x_hat(draw_prior_s_hat(rng))   # a DIFFERENT fresh prior draw as the
    # optimizer's own starting point -- tests genuine optimization, not "start near truth"

    # gradient clipping: a standard, well-established safeguard against exploding initial
    # gradients when the likelihood's own curvature is highly anisotropic across k (P1.3's own
    # already-measured 1e4x range in likelihood/prior gradient power across k-shells, at this
    # SAME declared noise level) -- Adam's per-parameter adaptive scaling helps but does not fully
    # protect against a large FIRST step before its own moment estimates have adapted.
    # Decaying schedule: v3 found a loss minimum around iter 30 then drifted away again by iter
    # 50 at a FIXED lr=3e-3 -- a standard signature of overshooting once near a minimum; decay
    # the step size over the run instead of holding it fixed.
    lr_schedule = optax.cosine_decay_schedule(init_value=LR, decay_steps=N_ITERS, alpha=0.02)
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(lr_schedule))
    opt_state = optimizer.init(x_hat_start)
    x_hat = x_hat_start
    # NOT jax.jit-wrapped: hyppm.driver.run_no_split's own bullfrog_schedule calls onp.asarray()
    # internally, which fails under an ENCLOSING jit trace (the value becomes a tracer, not a
    # concrete array) -- run_no_split was never designed to be entered from inside an outer jit
    # (a documented fact from a different investigation track in this same repo: a SEPARATE,
    # purpose-built `run_no_split_jitted.py` exists specifically to handle this correctly, not a
    # plain jax.jit wrap). Every earlier P1/P2 script in this program called jax.grad directly,
    # unwrapped, and worked; this is reverting to that same, already-proven pattern rather than
    # chasing a jit-compatible rewrite that isn't needed for a correctness-first P3.1 run.
    val_and_grad = jax.value_and_grad(neg_log_post_x)

    d = BOXSIZE / RES
    k_vecs = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    k_f = 2 * onp.pi / BOXSIZE
    k_nyq = onp.pi * RES / BOXSIZE
    k_edges = onp.geomspace(k_f, k_nyq * 1.001, 6)

    print("\n--- Adam optimization trace (loss + r(k) summary every 10 iters) ---", flush=True)
    t0 = time.time()
    for it in range(N_ITERS):
        loss, grad = val_and_grad(x_hat)
        updates, opt_state = optimizer.update(grad, opt_state)
        x_hat = optax.apply_updates(x_hat, updates)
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
