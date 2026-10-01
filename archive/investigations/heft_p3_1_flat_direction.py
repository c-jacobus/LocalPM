"""Is the 27-point shell-1 phase gap a FLAT DIRECTION, or are both runs under-converged?

At realistic LRG noise with a real noise realization, the truth-start and recon-start MAPs land
`0.037%` apart in `-lnP` and `27` percentage points apart in shell-1 `cos(dphi)`. Two readings:

  (A) FLAT DIRECTION. The posterior genuinely does not distinguish them, so MAP is the WRONG
      ESTIMATOR for phase -- no optimizer budget or preconditioner fixes a flat direction, and the
      deliverable has to move to sampling (posterior mean + spread).
  (B) UNDER-CONVERGENCE. Both runs stopped early along a stiff direction, and the gap is a budget
      artefact that more iterations would close.

There is a THIRD possibility that makes this test sharper than a binary, and it is the a-priori
likely one: the shell-1 MEAN curvature measured by this track's own Rademacher probe is
`F = 2.1176e3` at LRG density -- 2000x the prior floor, i.e. shell 1 is very well constrained ON
AVERAGE. That is only compatible with (A) if the connecting direction lies in a SOFT SUBSPACE of a
shell whose MEAN is stiff, which is exactly the mean-versus-smallest-eigenvalue problem this
document already flagged once (a Hutchinson probe measures the MEAN eigenvalue while shrinkage is
governed by the SMALLEST -- the reason the `150-2920x` shrinkage discrepancy was withdrawn).

  (C) STIFF MEAN, SOFT DIRECTION. Shell 1 is well constrained in most directions but nearly flat
      along this one. Same practical consequence as (A) for the estimator, but it additionally says
      the shell-averaged `F(k)` this track uses everywhere CANNOT be read as "phase is recoverable
      here", and the `F(k)=1` ceiling is optimistic per-direction even where it is right on average.

THE MEASUREMENT. In whitened coordinates `U(x) = 0.5*sum|x|^2 - loglik(x)`, so the PRIOR contributes
exactly unit curvature along any unit-norm direction; any measured curvature is therefore directly
in "prior floor = 1" units and needs no separate normalization. Conventions, which this file must
get right because the whole track once turned on getting one of them wrong:

    real gradient   G = conj(g)          (`g = jax.grad(U)`, the CONJUGATE Wirtinger derivative)
    dU/dt along v   = _ip(G, v)          (`_ip(u,v) = Re(sum(conj(u)*v))`, the real inner product)
    H v             = (G(x+eps*v) - G(x-eps*v)) / (2*eps)
    curvature       = _ip(v, Hv)   with  _ip(v,v) = 1

Calibration gate: the PRIOR-ONLY objective has `G = x` hence `Hv = v` hence curvature `1.0` exactly.
That is checked numerically before any physical number is reported, so a convention slip cannot
masquerade as a flat direction.

Cross-checks that make the verdict falsifiable rather than a single number:
  * `_ip(G, d)` at BOTH endpoints -- if either run is not converged along `d`, its directional
    derivative there is not ~0, which detects (B) WITHOUT needing the Hessian at all.
  * the curvature IMPLIED by the energy gap, `c_implied = 2*dU / |dx|^2`. For two points on a
    common quadratic valley floor this must agree with the measured HVP; a large mismatch means
    they are not on one valley (separate basins, or non-quadratic).
  * an `eps` scan on the HVP (this project's standing rule before trusting any FD number).
  * curvature along RANDOM directions, globally and confined to shell 1, for the reference scale --
    this is what separates (A) from (C).
  * per-shell decomposition of `|d|^2`, so "the gap is in shell 1" is verified rather than assumed.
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
from hyppm.inference.heft_diff_forward import RES, BOXSIZE, WORDER, build_q_grid, make_forward, make_loglik
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_map import (build_mass_for_config, run_map_lbfgs, assert_descent_direction, _ip,
                           TRUE_BIAS)
from heft_p3_1_r_decomposition import decompose, report
from heft_p3_1_lpt_recon import zeldovich_displacement, deposit_undisplaced

OUT = os.environ.get("FLATDIR_OUT", os.path.expanduser("~/../../pscratch/sd/c/cjacobus/"
                                                       "hyppm_runs/heft_p3_1_logs"))


def real_grad(vg, x):
    """The gradient in the (a,b) real parametrization: `conj(jax.grad(U))`."""
    _, g = vg(x)
    return jnp.conj(g)


def hvp(vg, x, v, eps):
    """`H v` by central differences on the REAL gradient."""
    return (real_grad(vg, x + eps * v) - real_grad(vg, x - eps * v)) / (2.0 * eps)


def curv(vg, x, v, eps):
    """`v^T H v` for a unit-norm `v` -- in units where the whitened prior contributes exactly 1."""
    return _ip(v, hvp(vg, x, v, eps))


def unit(v):
    n = onp.sqrt(_ip(v, v))
    return v / n, float(n)


def main():
    nbar = float(os.environ.get("FLATDIR_NBAR", "3e-4"))
    n_iters = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    noise_seed = int(os.environ.get("FLATDIR_NOISE_SEED", "0"))
    R, alpha = 6.25, 0.4

    dx = BOXSIZE / RES
    print(f"=== FLAT-DIRECTION test: RES={RES}, BOXSIZE={BOXSIZE} (dx={dx:.4f}), "
          f"n_bar={nbar:.1e}, noise_seed={noise_seed}, {n_iters} iters/arm ===", flush=True)
    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)
    forward = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, TRUE_BIAS)
    s2x, x2s, lpw, draw = build_whitening_heft(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    s_true = draw(onp.random.default_rng(int(os.environ.get("HEFT_TRUTH_SEED", "0"))))
    d_clean = jax.lax.stop_gradient(forward(s_true))
    nv = 1.0 / (nbar * dx ** 3)
    d_target = d_clean + jnp.asarray(
        onp.random.default_rng(1000 + noise_seed).normal(scale=onp.sqrt(nv), size=(RES,) * 3))
    print(f"  noise_var={nv:.6e}, Var(signal)={float(jnp.var(d_clean)):.4f}  -> per-voxel "
          f"SNR={float(jnp.var(d_clean))/nv:.4f}", flush=True)
    ll = make_loglik(forward, d_target, nv)

    def loglik_x(x):
        return ll(x2s(x))

    def U(x):
        return -(lpw(x) + loglik_x(x))

    def U_prior(x):
        return -lpw(x)

    vg = jax.value_and_grad(U)
    vg_prior = jax.value_and_grad(U_prior)
    x_true = s2x(s_true)

    kv = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*kv)))
    k_f, k_nyq = 2 * onp.pi / BOXSIZE, onp.pi / dx
    k_edges = onp.geomspace(k_f, k_nyq * 1.001, 6)

    # ---- CALIBRATION GATE: the prior alone must give curvature exactly 1 -------------------
    rng = onp.random.default_rng(77)
    v_cal, _ = unit(jnp.asarray(rng.normal(size=x_true.shape)
                                + 1j * rng.normal(size=x_true.shape)))
    c_prior = curv(vg_prior, x_true, v_cal, 1e-3)
    print(f"\n  [calibration] prior-only curvature along a random unit direction = "
          f"{c_prior:.10f}   (must be 1.0)", flush=True)
    if abs(c_prior - 1.0) > 1e-6:
        print("  >>> CALIBRATION FAILED -- convention error; every number below is meaningless.",
              flush=True)
        return

    print("\n--- measuring preconditioner Fisher at this config ---", flush=True)
    mass = build_mass_for_config(loglik_x, x_true, kmag, k_edges, RES, BOXSIZE)

    # ---- the two arms that produced the 27-point gap ----------------------------------------
    psi_hat = zeldovich_displacement(onp.asarray(d_target), BOXSIZE, RES, R)
    rec = deposit_undisplaced(alpha * psi_hat, onp.asarray(d_target), BOXSIZE, RES, WORDER)
    x_rec0 = s2x(jnp.fft.rfftn(jnp.asarray(rec)))
    best = None
    for c in onp.geomspace(1e-3, 3.0, 19):
        u = float(U(c * x_rec0))
        if best is None or u < best[0]:
            best = (u, c)
    x_rec0 = best[1] * x_rec0
    print(f"  recon start scale c={best[1]:.5f}", flush=True)

    sols = {}
    for nm, x0 in (("TRUTH", x_true), ("RECON", x_rec0)):
        print(f"\n===== arm {nm} =====", flush=True)
        _, g0 = vg(x0)
        assert_descent_direction(U, x0, g0, mass, label=f", {nm}")
        t0 = time.time()
        x = run_map_lbfgs(U, vg, x0, mass, s_true, x2s, kmag, k_edges, n_iters, label=nm)
        print(f"  ({time.time()-t0:.0f}s)  final -lnP = {float(U(x)):.6e}", flush=True)
        report(decompose(x2s(x), s_true, kmag, k_edges), f"{nm} FINAL")
        sols[nm] = x
        onp.save(os.path.join(OUT, f"flatdir_x_{nm}_s{noise_seed}.npy"), onp.asarray(x))

    xa, xb = sols["TRUTH"], sols["RECON"]
    Ua, Ub = float(U(xa)), float(U(xb))
    d, dnorm = unit(xb - xa)
    print(f"\n=== the connecting direction ===", flush=True)
    print(f"  -lnP(TRUTH)={Ua:.8e}   -lnP(RECON)={Ub:.8e}   dU={Ub-Ua:+.6e} "
          f"({100*(Ub-Ua)/abs(Ua):+.5f}%)", flush=True)
    print(f"  |dx| = {dnorm:.6e}   (whitened, real norm)", flush=True)

    # per-shell decomposition of the connecting direction
    kn = onp.asarray(kmag)
    dd = onp.asarray(d)
    print(f"\n  {'shell':>18} {'|d|^2 frac':>11} {'F(k) mean':>11}", flush=True)
    Fsh = []
    for i in range(len(k_edges) - 1):
        m = (kn >= k_edges[i]) & (kn < k_edges[i + 1])
        frac = float((onp.abs(dd[m]) ** 2).sum())
        Fsh.append((i, m, frac))
        print(f"  [{k_edges[i]:7.4f},{k_edges[i+1]:7.4f}) {frac:11.4f}", flush=True)

    # ---- (B) test: is either endpoint actually converged ALONG d? ---------------------------
    print(f"\n=== (B) under-convergence test: directional derivative along d ===", flush=True)
    for nm, x in (("TRUTH", xa), ("RECON", xb)):
        G = real_grad(vg, x)
        gnorm = onp.sqrt(_ip(G, G))
        dderiv = _ip(G, d)
        print(f"  {nm:>6}: |G| = {gnorm:.6e}   G.d = {dderiv:+.6e}   "
              f"|G.d|/|G| = {abs(dderiv)/gnorm:.6e}", flush=True)
    print("  (a converged minimum has G.d ~ 0; a large |G.d| means that arm simply stopped early)",
          flush=True)

    # ---- (A)/(C) test: curvature along d, with an eps scan ---------------------------------
    print(f"\n=== (A)/(C) curvature along d  [prior floor = 1.0] ===", flush=True)
    xm = 0.5 * (xa + xb)
    print(f"  {'eps':>10} {'at TRUTH':>14} {'at midpoint':>14} {'at RECON':>14}", flush=True)
    for eps in (1e-1, 1e-2, 1e-3, 1e-4):
        row = [curv(vg, x, d, eps) for x in (xa, xm, xb)]
        print(f"  {eps:10.1e} {row[0]:14.6e} {row[1]:14.6e} {row[2]:14.6e}", flush=True)

    c_implied = 2.0 * abs(Ub - Ua) / dnorm ** 2
    print(f"\n  curvature IMPLIED by the energy gap (2*dU/|dx|^2) = {c_implied:.6e}", flush=True)
    print(f"  (for two points on one quadratic valley floor this should match the HVP above;\n"
          f"   a large mismatch means they are not on a common valley)", flush=True)

    # ---- reference scale: random directions, global and shell-confined ---------------------
    print(f"\n=== reference curvature scale (same units) ===", flush=True)
    eps = 1e-2
    rng2 = onp.random.default_rng(31415)
    cs = []
    for t in range(3):
        vr, _ = unit(jnp.asarray(rng2.normal(size=x_true.shape)
                                 + 1j * rng2.normal(size=x_true.shape)))
        cs.append(curv(vg, xa, vr, eps))
    print(f"  random GLOBAL direction: {['%.4e' % c for c in cs]}", flush=True)
    for i, m, frac in Fsh:
        cs = []
        for t in range(2):
            z = onp.zeros(x_true.shape, dtype=complex)
            z[m] = rng2.normal(size=int(m.sum())) + 1j * rng2.normal(size=int(m.sum()))
            vr, _ = unit(jnp.asarray(z))
            cs.append(curv(vg, xa, vr, eps))
        # and the connecting direction RESTRICTED to this shell
        z = onp.zeros(x_true.shape, dtype=complex)
        z[m] = dd[m]
        if (onp.abs(z) ** 2).sum() > 0:
            vd, _ = unit(jnp.asarray(z))
            cd = curv(vg, xa, vd, eps)
        else:
            cd = float("nan")
        print(f"  shell {i+1} [{k_edges[i]:7.4f},{k_edges[i+1]:7.4f}): random "
              f"{['%.4e' % c for c in cs]}   ALONG d {cd:.4e}", flush=True)

    print(f"\n=== VERDICT GUIDE ===", flush=True)
    print(f"  curvature along d ~ 1        -> (A) genuine flat direction; MAP is the wrong "
          f"estimator, move to sampling.", flush=True)
    print(f"  curvature along d >> 1 AND |G.d| large -> (B) under-converged; the gap is a budget "
          f"artefact.", flush=True)
    print(f"  curvature along d ~ 1 BUT shell-1 random directions >> 1 -> (C) stiff mean, soft "
          f"direction: same estimator consequence as (A), and the shell-averaged F(k) used "
          f"throughout this track CANNOT be read per-direction.", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
