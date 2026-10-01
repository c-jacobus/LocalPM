"""HMC at REALISTIC tracer noise -- the pivot from MAP to sampling, with the flat direction as the test.

WHY THIS SUPERSEDES THE MAP WORK. At realistic LRG noise the truth-start and recon-start MAPs land
`0.037%` apart in `-lnP` and `27` percentage points apart in shell-1 `cos(dphi)`: the posterior has
near-flat directions along which the quantity this programme exists to infer varies substantially.
No optimizer budget, preconditioner or initializer fixes a flat direction -- the information is not
in the mode. So the estimator must be the posterior MEAN, with the SPREAD as the uncertainty, which
is what one would report anyway. Every obstacle that previously blocked HMC here has been removed:
`kappa` is down `30x` at LRG density, the barrier/multimodality is a placeholder-noise artefact,
the complex-gradient sign bug is fixed, and a measured Fisher mass matrix exists.

WHAT MAKES THIS A TEST AND NOT JUST A CHAIN. Two chains are started from the TWO MAP ENDPOINTS that
are `27` phase-points apart (loaded from `heft_p3_1_flat_direction.py`'s saved solutions, so they
are the exact same points that produced the gap). Then:

  * if both chains' posteriors AGREE on per-shell phase, the sampler explores the flat direction,
    the posterior mean is well defined, and the gap is a property of the mode rather than of the
    inference -- the pivot is justified and the deliverable is that mean;
  * if the two chains do NOT mix (their phase posteriors stay separated, i.e. each stays near its
    own start), then the sampler is stuck and the honest report is that this is unresolved -- NOT
    that the posterior mean is meaningful. This is a between-chain / within-chain comparison on the
    statistic that matters, i.e. an R-hat in `cos(dphi)` rather than in `-lnP`.

REPORTING. `cos(dphi)` and `med|dphi|` per shell -- NOT `r[worst]`, which this same document
retired as a phase statistic (shell-aggregated `r` is bounded below 1 by shell width alone via
Cauchy-Schwarz, and conflates amplitude dispersion with phase). The existing typical-set script is
still written in the retired statistic; that is one of the two things this file changes. The other
is the mass matrix: that script builds it from `_FISHER_VALS_REF`, a table hardcoded for
RES=16/BOXSIZE=200 which is silently meaningless at any other config -- this uses the MEASURED
`build_mass_for_config` at the live noise level instead.

Conventions that are load-bearing (the same ones that invalidated eight optimizers when wrong):
the leapfrog force is `conj(jax.grad(U))`; every inner product is the real `Re(sum(conj(u)*v))`;
and the physical-subspace projection is `rfftn(irfftn(.))`, never zeroing the `weight=1` planes
(those hold Hermitian PAIRS, not self-conjugate modes -- an earlier hand-rolled version of that
projection RAISED `-lnP`, which is how the bug was caught).
"""
import os
import sys
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_diff_forward import RES, BOXSIZE, build_q_grid, make_forward, make_loglik
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_map import build_mass_for_config, _ip, TRUE_BIAS
from heft_p3_1_r_decomposition import decompose
from heft_p3_1_kmax_ladder import make_loglik_taper

LOGD = os.environ.get("FLATDIR_OUT",
                      "/pscratch/sd/c/cjacobus/hyppm_runs/heft_p3_1_logs")


def main():
    nbar = float(os.environ.get("HMC_NBAR", "3e-4"))
    noise_seed = int(os.environ.get("HMC_NOISE_SEED", "0"))
    n_samples = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    n_leap = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    burn = int(sys.argv[3]) if len(sys.argv) > 3 else 50
    which = sys.argv[4] if len(sys.argv) > 4 else "TRUTH"

    dx = BOXSIZE / RES
    print(f"=== HMC at realistic noise: RES={RES}, BOX={BOXSIZE}, n_bar={nbar:.1e}, "
          f"noise_seed={noise_seed}, chain from {which}, {n_samples} samples, L={n_leap} ===",
          flush=True)
    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)
    forward = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, TRUE_BIAS)
    s2x, x2s, lpw, draw = build_whitening_heft(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    s_true = draw(onp.random.default_rng(int(os.environ.get("HEFT_TRUTH_SEED", "0"))))
    d_clean = jax.lax.stop_gradient(forward(s_true))
    nv = 1.0 / (nbar * dx ** 3)
    d_target = d_clean + jnp.asarray(
        onp.random.default_rng(1000 + noise_seed).normal(scale=onp.sqrt(nv), size=(RES,) * 3))
    kv = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*kv)))
    k_edges = onp.geomspace(2 * onp.pi / BOXSIZE, (onp.pi / dx) * 1.001, 6)
    # BAND-LIMIT the likelihood at the measured F(k)=1 ceiling, with the same smooth taper the
    # ladder uses. This is not an efficiency measure: the Laplace basin-mass comparison showed that
    # including modes ABOVE the ceiling contributes ~666 nats of pure VOLUME and misranks the
    # basins, because the posterior rewards leaving uninformative modes near the prior. So the
    # band limit is part of the ESTIMATOR. `HMC_KMAX=0` recovers the full-k likelihood.
    k_max = float(os.environ.get("HMC_KMAX", "0"))
    taper = float(os.environ.get("HMC_TAPER", "6.0"))
    if k_max > 0:
        n_in = int((kmag <= k_max).sum())
        print(f"  BAND-LIMITED likelihood: k_max={k_max} (taper x{taper}), {n_in:,} of "
              f"{kmag.size:,} modes inside ({100*n_in/kmag.size:.2f}%)", flush=True)
        ll = make_loglik_taper(forward, d_target, nv, kmag, k_max, width=taper)
    else:
        ll = make_loglik(forward, d_target, nv)

    def loglik_x(x):
        return ll(x2s(x))

    def U(x):
        return -(lpw(x) + loglik_x(x))

    # JIT_NOTE_B: jitting the chain gradient is a 33x steady-state speedup at RES=64
    # (3.995 s -> 0.1219 s) at ZERO accuracy cost -- value bit-identical, gradient matching the
    # un-jitted result to 3.46e-14. It became possible only after `build_operators_jax` stopped
    # doing a concrete-value read (`float(jnp.mean(mask))`) for a diagnostic. This is larger than
    # every accuracy-trading lever in the acceleration plan COMBINED, so it is applied first and
    # unconditionally: an 8000-gradient chain goes from 8.88 h to 0.27 h.
    vg = jax.jit(jax.value_and_grad(U))
    x_true = s2x(s_true)

    def project(z):
        return jnp.fft.rfftn(jnp.fft.irfftn(z, s=(RES, RES, RES)))

    print("\n--- measuring the Fisher mass matrix AT THIS NOISE LEVEL ---", flush=True)
    mass = build_mass_for_config(loglik_x, x_true, kmag, k_edges, RES, BOXSIZE)

    # ---- start: a converged MAP endpoint saved by the flat-direction test ------------------
    path = os.environ.get("HMC_START_FILE",
                          os.path.join(LOGD, f"flatdir_x_{which}_s{noise_seed}.npy"))
    if os.path.exists(path):
        x = project(jnp.asarray(onp.load(path)))
        print(f"\nstart: loaded converged MAP '{which}' from {path}", flush=True)
    else:
        print(f"\nstart: {path} not found -> starting from the TRUTH (diagnostic only)",
              flush=True)
        x = project(x_true)
    print(f"  -lnP(start) = {float(U(x)):.6e}", flush=True)

    def show(xx, tag):
        rows = decompose(x2s(xx), s_true, kmag, k_edges)
        print(f"  {tag:>22} cos(dphi) " + " ".join(f"{r[5]:7.4f}" for r in rows) +
              "  med|dphi| " + " ".join(f"{r[8]:6.3f}" for r in rows) +
              "  <a> " + " ".join(f"{r[6]:6.3f}" for r in rows), flush=True)
        return rows

    show(x, "START")

    # ---- HMC ------------------------------------------------------------------------------
    def draw_p(key):
        z = (jax.random.normal(key, kmag.shape, dtype=jnp.float64)
             + 1j * jax.random.normal(jax.random.fold_in(key, 1), kmag.shape, dtype=jnp.float64))
        return project(z * jnp.sqrt(mass))

    def kinetic(p):
        return 0.5 * _ip(p, p / mass)

    def leapfrog(x0, p0, eps, L):
        xx, pp = x0, p0
        G = project(jnp.conj(vg(xx)[1]))
        pp = pp - 0.5 * eps * G
        for i in range(L):
            xx = project(xx + eps * (pp / mass))
            G = project(jnp.conj(vg(xx)[1]))
            pp = pp - (eps if i < L - 1 else 0.5 * eps) * G
        return xx, pp

    def hmc_step(xx, eps, key):
        kp, ku = jax.random.split(key)
        p0 = draw_p(kp)
        H0 = float(U(xx)) + kinetic(p0)
        xn, pn = leapfrog(xx, p0, eps, n_leap)
        Hn = float(U(xn)) + kinetic(pn)
        if not onp.isfinite(Hn):
            return xx, False
        return (xn, True) if float(jax.random.uniform(ku)) < onp.exp(min(0.0, H0 - Hn)) \
            else (xx, False)

    # pilot: grow geometrically until acceptance drops below the floor, take the largest viable
    key = jax.random.PRNGKey(11 + noise_seed)

    def accept_rate(e, n=6):
        k = key
        xx, acc = x, 0
        for i in range(n):
            k = jax.random.fold_in(k, i)
            xx, a = hmc_step(xx, e, k)
            acc += int(a)
        return acc / n

    print("\n--- pilot step size (grow until acceptance < 0.5, take the largest viable) ---",
          flush=True)
    # Seed the pilot from a known-good scale rather than climbing from 1e-4: the earlier
    # realistic-noise chains found eps=2.56e-2 viable at L=8, and each pilot point costs
    # `6 * n_leap` gradients, so starting six doublings too low wastes ~30 min per chain for zero
    # information. The ladder still walks UP from the seed and takes the largest viable value, and
    # if the seed is ALREADY too large it now walks DOWN rather than falling back to an arbitrary
    # constant -- the older version's `eps = 1e-5` fallback would have silently run a chain at a
    # step size 3 orders of magnitude too small, which is exactly the failure mode that froze the
    # Abacus bias chains (a pilot that degenerates to its smallest candidate).
    eps, best_eps = float(os.environ.get("HMC_EPS0", "1e-4")), None
    for _ in range(14):
        rate = accept_rate(eps)
        print(f"  eps={eps:9.3e}  accept={rate:.2f}", flush=True)
        if rate >= 0.5:
            best_eps = eps
            eps *= 2.0
        else:
            break
    if best_eps is None:
        eps = float(os.environ.get("HMC_EPS0", "1e-4"))
        for _ in range(10):
            eps /= 2.0
            rate = accept_rate(eps)
            print(f"  (down) eps={eps:9.3e}  accept={rate:.2f}", flush=True)
            if rate >= 0.5:
                best_eps = eps
                break
    if best_eps is None:
        print("  >>> PILOT FAILED: no viable step size found in either direction. Aborting rather "
              "than running a chain at an arbitrary step.", flush=True)
        return
    eps = best_eps
    print(f"  chosen eps={eps:.4e}", flush=True)

    print(f"\n--- chain ({n_samples} samples, burn-in {burn}) ---", flush=True)
    t0, n_acc, keep = time.time(), 0, []
    for it in range(n_samples):
        key = jax.random.fold_in(key, 1000 + it)
        x, a = hmc_step(x, eps, key)
        n_acc += int(a)
        if it >= burn:
            keep.append(onp.asarray(x))
        if it % 20 == 0 or it == n_samples - 1:
            rows = decompose(x2s(x), s_true, kmag, k_edges)
            print(f"  it={it:4d}  -lnP={float(U(x)):.6e}  acc={n_acc/(it+1):.2f}  "
                  f"cos(dphi)=" + ",".join(f"{r[5]:.3f}" for r in rows) +
                  f"  ({time.time()-t0:.0f}s)", flush=True)
    print(f"\nacceptance = {n_acc/n_samples:.3f}   kept {len(keep)} samples", flush=True)

    # ---- posterior mean and per-shell spread ---------------------------------------------
    S = onp.array(keep)
    x_mean = jnp.asarray(S.mean(axis=0))
    print(f"\n=== ESTIMATORS ===", flush=True)
    show(jnp.asarray(S[-1]), "last sample")
    rows_pm = show(x_mean, "POSTERIOR MEAN")
    print(f"  -lnP(posterior mean) = {float(U(x_mean)):.6e}", flush=True)
    show(x_true, "TRUTH (r=1 by def)")

    cd = onp.array([[r[5] for r in decompose(x2s(jnp.asarray(s)), s_true, kmag, k_edges)]
                    for s in S[::max(1, len(S)//40)]])
    print(f"\n  per-shell cos(dphi) ACROSS THE POSTERIOR ({cd.shape[0]} thinned samples):",
          flush=True)
    print(f"  {'shell':>18} {'mean':>8} {'sd':>8} {'2.5%':>8} {'97.5%':>8} {'post.mean field':>16}",
          flush=True)
    for i in range(cd.shape[1]):
        lo, hi = onp.percentile(cd[:, i], [2.5, 97.5])
        print(f"  [{k_edges[i]:7.4f},{k_edges[i+1]:7.4f}) {cd[:,i].mean():8.4f} "
              f"{cd[:,i].std():8.4f} {lo:8.4f} {hi:8.4f} {rows_pm[i][5]:16.4f}", flush=True)

    onp.save(os.path.join(LOGD, f"hmc_mean_{which}_s{noise_seed}.npy"), onp.asarray(x_mean))
    onp.save(os.path.join(LOGD, f"hmc_cosdphi_{which}_s{noise_seed}.npy"), cd)
    print(f"\n  (posterior mean and per-sample cos(dphi) saved for the between-chain comparison:\n"
          f"   run this again with the OTHER MAP endpoint and compare -- if the two chains' phase\n"
          f"   posteriors overlap, the flat direction is explored and the mean is meaningful; if\n"
          f"   each stays near its own start, the chains are stuck and that is the honest report.)",
          flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
