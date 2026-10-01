"""Does the POSTERIOR contain the truth's phases, even though its MODE does not?

Everything in the barrier/annealing analysis (PHASE_RESULTS.md) measures where DESCENT goes, and
concludes that the loose-noise mode has `r[worst]=0.787` and the truth is uphill from it. But that
may be answering a question inference does not ask. `s_true` is a TYPICAL PRIOR DRAW, and in high
dimensions a typical draw is not the mode of a Gaussian -- the mode is at zero, and a typical draw
sits at `-ln P ~ d_eff/2`. So "the MAP is more shrunk than the truth" is the ORDINARY high-
dimensional statement, not a pathology, and `f(truth)=2055 > f(mode)=687` is exactly what should
happen.

The question inference actually asks is whether the POSTERIOR CONCENTRATES on fields with high `r`
to the truth. That is a sampling question, and it needs no barrier crossing at all: run HMC from
the converged mode and look at the TYPICAL SET.

  - If typical-set samples have `r[worst]` well ABOVE the mode's `0.787`, then the mode being
    "wrong" is irrelevant -- MAP was simply the wrong estimator, and the whole barrier analysis,
    while correct, does not bear on what inference can recover.
  - If samples cluster AT `~0.787`, the posterior genuinely lacks the truth's phases at this noise,
    and a better INITIALIZER (or more information) is the only lever.

Implementation notes that matter:
  * The step uses the TRUE gradient `conj(g)` (see PHASE_RESULTS.md's root-cause section) -- the
    same convention bug that invalidated eight optimizers would silently break HMC's dynamics too.
  * Diagonal mass `M(k) = 1 + F(k)` (prior contributes unit curvature per real dof in the whitened
    variable; `F(k)` is the measured likelihood Fisher, rescaled exactly as `1/noise_var`).
  * All inner products are the REAL one, `Re(sum(conj(u)*v))`.
  * UNIDENTIFIED DOFS ARE CONSTRAINED OUT -- and the FIRST attempt at this was WRONG, caught by a
    loss anomaly. In this rfft parametrization the `kz in {0, Nyquist}` planes carry `weight=1` in
    the prior, and the first version read that as "these are self-conjugate, so their imaginary
    parts are unphysical" and zeroed all `2*16*16=512` of them. That is false: those planes contain
    Hermitian PAIRS (`k` and `-k` are BOTH stored there, which is exactly why weight=1 counts each
    physical mode once), and only the 8 corner modes are genuinely self-conjugate. Zeroing the
    whole plane therefore destroys real information -- detected because it RAISED `-lnP` from
    `695.0` to `718.4`, which removing genuinely-unidentified dofs can never do.
    The correct projection onto the physical (Hermitian) subspace is simply
    `rfftn(irfftn(x))`, which discards exactly the anti-Hermitian part that `irfftn` ignores and
    nothing else. Applied to both position and momentum at every step, so the dynamics stay on the
    subspace and remain reversible/volume-preserving there.
  * Pilot step size grows geometrically until acceptance falls below target, then takes the LARGEST
    still-viable step -- never a "closest to target" tie-break, which this project has already been
    burned by (it silently degenerates to the smallest candidate when all land on one side).
"""
import sys
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_diff_forward import RES, BOXSIZE, build_q_grid, make_forward, make_loglik
from hyppm.inference.heft_prior import build_whitening_heft, build_p_lin_grid
from hyppm.inference.fisher_mass_matrix_lib import build_mass_hat
from heft_p3_1_r_decomposition import decompose, report
from hyppm.inference.heft_p3_1_map import (TRUE_BIAS, _FISHER_K_CENTERS, _FISHER_VALS_REF, NOISE_FRAC_REF,
                           rAcosdphi_by_kshell, run_map_lbfgs, summarize_r, _ip)
from hyppm.inference.heft_p3_1_wf_warmstart import calibrate_response, shell_to_grid
from heft_p3_1_barrier_test import build_wf_start


def main():
    noise_frac = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-1
    n_samples = int(sys.argv[2]) if len(sys.argv) > 2 else 120
    n_leap = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    n_to_mode = int(sys.argv[4]) if len(sys.argv) > 4 else 120

    print(f"=== P3.1 typical-set test: HMC at noise_frac={noise_frac:.1e} from the converged mode "
          f"(n_samples={n_samples}, n_leap={n_leap}) ===", flush=True)
    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)
    forward = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, TRUE_BIAS)
    s2x, x2s, log_prior_whitened, draw = build_whitening_heft(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    rng = onp.random.default_rng(0)
    s_true = draw(rng)
    d_target = jax.lax.stop_gradient(forward(s_true))
    var_d = float(jnp.var(d_target))
    nv = var_d * noise_frac + 1e-12
    ll = make_loglik(forward, d_target, nv)

    def U(x):                       # potential energy = -ln P(x|d)
        return -(log_prior_whitened(x) + ll(x2s(x)))

    vg = jax.value_and_grad(U)

    k_vecs = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    k_f, k_nyq = 2 * onp.pi / BOXSIZE, onp.pi * RES / BOXSIZE
    k_edges = onp.geomspace(k_f, k_nyq * 1.001, 6)
    k_edges_cal = onp.geomspace(k_f, k_nyq * 1.001, 9)

    def project(z):
        """Project onto the physical (Hermitian-consistent) subspace: `irfftn` discards the
        anti-Hermitian part, and `rfftn` returns the Hermitian representative. Verified below to
        LOWER (never raise) `-lnP`, unlike the incorrect zero-the-weight-1-planes version."""
        return jnp.fft.rfftn(jnp.fft.irfftn(z, s=(RES, RES, RES)))

    mass = build_mass_hat(_FISHER_K_CENTERS,
                          _FISHER_VALS_REF * (var_d * NOISE_FRAC_REF + 1e-6) / nv, RES, BOXSIZE)

    # ---- get the converged mode (same route the barrier test used) ----
    x_wf = build_wf_start(forward, draw, s2x, kmag, k_edges_cal, d_target)
    print(f"--- L-BFGS from WF start to the mode ({n_to_mode} iters) ---", flush=True)
    x_raw = run_map_lbfgs(U, vg, x_wf, mass, s_true, x2s, kmag, k_edges, n_to_mode, label="mode")
    x_mode = project(x_raw)
    # sanity: the projection must NOT raise -lnP (it only removes dofs the likelihood cannot see)
    print(f"  projection check: -lnP before={float(U(x_raw)):.6e}  after={float(U(x_mode)):.6e}  "
          f"{'OK' if float(U(x_mode)) <= float(U(x_raw)) * (1 + 1e-9) else 'FAIL (projection is '
          'discarding real information)'}", flush=True)
    tbl_mode = rAcosdphi_by_kshell(x2s(x_mode), s_true, kmag, k_edges)
    r_mode = summarize_r(tbl_mode)
    A_mode = float(onp.mean([row[4] for row in tbl_mode]))
    print(f"\nMODE: -lnP={float(U(x_mode)):.6e}  r[unw]={r_mode[0]:.6f} r[modew]={r_mode[1]:.6f} "
          f"r[worst]={r_mode[2]:.6f}  A[unw]={A_mode:.6f}", flush=True)
    tbl_true = rAcosdphi_by_kshell(s_true, s_true, kmag, k_edges)
    print(f"TRUTH: -lnP={float(U(s2x(s_true))):.6e}  (r=1 by construction)", flush=True)

    # ---- HMC ----
    def draw_p(key):
        z = jax.random.normal(key, kmag.shape, dtype=jnp.float64) + \
            1j * jax.random.normal(jax.random.fold_in(key, 1), kmag.shape, dtype=jnp.float64)
        return project(z * jnp.sqrt(mass))

    def kinetic(p):
        return 0.5 * _ip(p, p / mass)

    def leapfrog(x, p, eps, L):
        G = project(jnp.conj(vg(x)[1]))
        p = p - 0.5 * eps * G
        for i in range(L):
            x = project(x + eps * (p / mass))
            G = project(jnp.conj(vg(x)[1]))
            p = p - (eps if i < L - 1 else 0.5 * eps) * G
        return x, p

    def hmc_step(x, eps, key):
        kp, ku = jax.random.split(key)
        p0 = draw_p(kp)
        H0 = float(U(x)) + kinetic(p0)
        xn, pn = leapfrog(x, p0, eps, n_leap)
        Hn = float(U(xn)) + kinetic(pn)
        if not onp.isfinite(Hn):
            return x, False, H0
        acc = float(jax.random.uniform(ku)) < onp.exp(min(0.0, H0 - Hn))
        return (xn, True, Hn) if acc else (x, False, H0)

    # pilot: grow geometrically until acceptance falls below the floor, take the LARGEST viable
    # BIDIRECTIONAL pilot. The original version always started at 1e-3 and doubled, which at this
    # config wasted ~10 full HMC evaluations climbing to the viable range (acceptance stayed at
    # 1.00 all the way to 3.2e-2) -- minutes of GPU time per run, every run. Start from a supplied
    # estimate instead and search in whichever direction is needed. The tie-break is unchanged and
    # deliberate: take the LARGEST still-viable step, never "closest to target", which this project
    # has been burned by (it silently degenerates to the smallest candidate when every candidate
    # lands on one side of the band).
    eps_init = float(sys.argv[5]) if len(sys.argv) > 5 else 3.2e-2
    print(f"\n--- pilot step-size search (bidirectional from eps={eps_init:.3e}; "
          f"take largest viable) ---", flush=True)
    key = jax.random.PRNGKey(0)

    def accept_rate(e, n=6):
        nonlocal key
        a_sum = 0
        for _ in range(n):
            key, sk = jax.random.split(key)
            _, a, _ = hmc_step(x_mode, e, sk)
            a_sum += int(a)
        return a_sum / n

    eps = eps_init
    r0 = accept_rate(eps)
    print(f"  eps={eps:9.3e}  accept={r0:.2f}", flush=True)
    best_eps = eps if r0 >= 0.6 else None
    if r0 >= 0.6:                       # viable -> grow while it stays viable
        for _ in range(8):
            eps *= 2.0
            rate = accept_rate(eps)
            print(f"  eps={eps:9.3e}  accept={rate:.2f}", flush=True)
            if rate >= 0.6:
                best_eps = eps
            else:
                break
    else:                               # too big -> shrink until viable
        for _ in range(8):
            eps *= 0.5
            rate = accept_rate(eps)
            print(f"  eps={eps:9.3e}  accept={rate:.2f}", flush=True)
            if rate >= 0.6:
                best_eps = eps
                break
    eps = best_eps if best_eps is not None else eps_init * 0.5 ** 8
    print(f"  -> using eps={eps:.3e}", flush=True)

    print(f"\n--- HMC chain ({n_samples} samples) ---", flush=True)
    x = x_mode
    rows, n_acc = [], 0
    x_sum = jnp.zeros_like(x)
    t0 = time.time()
    for it in range(n_samples):
        key, sk = jax.random.split(key)
        x, acc, Hcur = hmc_step(x, eps, sk)
        n_acc += int(acc)
        tbl = rAcosdphi_by_kshell(x2s(x), s_true, kmag, k_edges)
        ru, rm, rw = summarize_r(tbl)
        Au = float(onp.mean([row[4] for row in tbl]))
        # PHASE statistics, reported because shell-aggregated `r` was RETIRED in this same
        # document (it conflates phase with within-shell amplitude dispersion and is bounded below
        # 1 by shell width alone). If med|dphi| IMPROVES across the typical set while r[worst]
        # falls, the conclusion drawn from `r` alone would be wrong.
        dec = decompose(x2s(x), s_true, kmag, k_edges)
        cd_worst = float(min(d[5] for d in dec))
        md_worst = float(max(d[8] for d in dec))
        rows.append((float(U(x)), ru, rm, rw, Au, cd_worst, md_worst))
        x_sum = x_sum + x
        if it % 10 == 0 or it == n_samples - 1:
            print(f"  it={it:4d}  -lnP={rows[-1][0]:11.5e}  r[unw]={ru:.6f} r[modew]={rm:.6f} "
                  f"r[worst]={rw:.6f}  A[unw]={Au:.6f}  acc={n_acc/(it+1):.2f}  "
                  f"({time.time()-t0:.0f}s)", flush=True)

    arr = onp.asarray(rows)
    burn = len(arr) // 3
    post = arr[burn:]
    print(f"\n=== TYPICAL SET (after discarding first {burn} as burn-in) ===", flush=True)
    print(f"acceptance = {n_acc/n_samples:.3f}", flush=True)
    for j, nm in [(1, "r[unw]"), (2, "r[modew]"), (3, "r[worst]"), (4, "A[unw]"),
                  (5, "cos(dphi) worst"), (6, "med|dphi| worst")]:
        c = post[:, j]
        print(f"  {nm:9s} mean={c.mean():.6f}  std={c.std():.6f}  min={c.min():.6f}  "
              f"max={c.max():.6f}", flush=True)
    print(f"  -lnP      mean={post[:,0].mean():.6e}  (mode {float(U(x_mode)):.6e}, "
          f"truth {float(U(s2x(s_true))):.6e})", flush=True)

    x_mean = project(x_sum / n_samples)
    tbl_pm = rAcosdphi_by_kshell(x2s(x_mean), s_true, kmag, k_edges)
    r_pm = summarize_r(tbl_pm)
    print(f"\nPOSTERIOR MEAN: r[unw]={r_pm[0]:.6f} r[modew]={r_pm[1]:.6f} r[worst]={r_pm[2]:.6f}",
          flush=True)

    dec_mode = decompose(x2s(x_mode), s_true, kmag, k_edges)
    print(f"\nMODE for comparison: cos(dphi) worst={min(d[5] for d in dec_mode):.6f}  "
          f"med|dphi| worst={max(d[8] for d in dec_mode):.6f}", flush=True)
    print(f">>> PHASE verdict (the statistic that survived the r-retirement): typical-set "
          f"med|dphi| worst mean={post[:,6].mean():.6f} vs MODE's "
          f"{max(d[8] for d in dec_mode):.6f} -- "
          f"{'typical set has BETTER phase' if post[:,6].mean() < max(d[8] for d in dec_mode) else 'typical set does NOT have better phase'}",
          flush=True)
    print(f"\n>>> VERDICT: typical-set r[worst] mean = {post[:,3].mean():.6f} vs MODE's "
          f"{r_mode[2]:.6f}", flush=True)
    if post[:, 3].mean() > r_mode[2] + 3 * post[:, 3].std():
        print(">>> Typical set has HIGHER r than the mode: MAP was the wrong estimator, and the "
              "barrier analysis does not bound what inference recovers.")
    else:
        print(">>> Typical set clusters AT the mode's r: the posterior genuinely lacks the truth's "
              "phases at this noise -- the initializer (or more information) is the only lever.")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
