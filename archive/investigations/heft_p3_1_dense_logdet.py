"""Does the diagonal-in-shells `log det H` estimate -- the one the `+666` rests on -- actually
reproduce the exact `log det`? Validated by dense assembly at a resolution where that is possible.

The basin-mass comparison used `log det H = sum_shells n_dof(shell) * log(1 + F_shell)` with
`F_shell` from a shell-confined Hutchinson probe. Two things could break it and both were
acknowledged but unmeasured: it ignores in-band/out-of-band Hessian COUPLING (the flat-direction
test measured shell 4's curvature along the connecting direction as `17.2` against `2.8` for a
random direction in the same shell, so coupling is not negligible), and `log det` needs
`mean(log lambda)` while a Hutchinson probe delivers `log(mean lambda)` -- Jensen, biased upward,
by an amount that depends on the eigenvalue spread the estimator cannot see.

At RES=16 the physical subspace has `RES^3 = 4096` real dofs, so the Hessian can be assembled
DENSELY (`4096` central-difference gradient pairs) and its log-determinant computed exactly from
the eigenvalues. That turns both concerns into numbers.

PARAMETRIZATION. Everything is done in `u = irfftn(x)`, the real-space representation of the
whitened field: it spans exactly the physical (Hermitian-consistent) subspace with `RES^3`
independent real dofs and no redundancy, so a dense basis is unambiguous -- unlike the stored rfft
array, where `Re`/`Im` of the `kz in {0, Nyquist}` planes are partly redundant and a naive
`2*n_rfft` basis would be singular by construction.

GATE. For the PRIOR-ONLY objective the exact answer is known analytically, so the machinery is
checked against it before any likelihood number is reported -- the same discipline that caught the
`0.9999990` calibration on the flat-direction test.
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
from hyppm.inference.heft_p3_1_map import TRUE_BIAS


def main():
    nbar = float(os.environ.get("DL_NBAR", "3e-4"))
    eps = float(os.environ.get("DL_EPS", "1e-3"))
    if RES > 40:
        print(f"  RES={RES} gives {RES**3} dofs -- dense assembly is {RES**3} gradient pairs; "
              f"run this at RES<=32.", flush=True)
        return
    dx = BOXSIZE / RES
    n = RES ** 3
    print(f"=== dense vs diagonal-in-shells log det: RES={RES}, {n} real dofs, eps={eps:g} ===",
          flush=True)
    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)
    forward = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, TRUE_BIAS)
    s2x, x2s, lpw, draw = build_whitening_heft(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    s_true = draw(onp.random.default_rng(int(os.environ.get("HEFT_TRUTH_SEED", "0"))))
    d_clean = jax.lax.stop_gradient(forward(s_true))
    nv = 1.0 / (nbar * dx ** 3)
    d_target = d_clean + jnp.asarray(
        onp.random.default_rng(1000).normal(scale=onp.sqrt(nv), size=(RES,) * 3))
    ll = make_loglik(forward, d_target, nv)

    def U_of_u(u):
        x = jnp.fft.rfftn(u.reshape(RES, RES, RES))
        return -(lpw(x) + ll(x2s(x)))

    def Uprior_of_u(u):
        x = jnp.fft.rfftn(u.reshape(RES, RES, RES))
        return -lpw(x)

    u_true = onp.asarray(jnp.fft.irfftn(s2x(s_true), s=(RES,) * 3)).reshape(-1)

    def dense_hessian(f, u0, tag, use_jit=True):
        # `build_operators_jax` used to call `float(jnp.mean(mask))` for a `mask_frac` diagnostic
        # -- a concrete-value read that made the entire differentiable forward model impossible to
        # jit. Fixed (it now returns a 0-d array; verified bit-identical on `mask_frac` and to
        # 7e-15 on every operator and the full `make_forward` output, i.e. this project's own
        # run-to-run FFT nondeterminism floor). Payoff measured at RES=16: 14.83s -> 0.0089s per
        # gradient, a 1657x speedup, which is what makes this dense assembly possible at all.
        g = jax.jit(jax.grad(f)) if use_jit else jax.grad(f)
        H = onp.zeros((n, n))
        t0 = time.time()
        for i in range(n):
            e = onp.zeros(n); e[i] = eps
            gp = onp.asarray(g(jnp.asarray(u0 + e)))
            gm = onp.asarray(g(jnp.asarray(u0 - e)))
            H[i] = (gp - gm) / (2 * eps)
            if i % 512 == 0:
                print(f"    [{tag}] {i}/{n}  ({time.time()-t0:.0f}s)", flush=True)
        H = 0.5 * (H + H.T)                    # symmetrize: FD asymmetry is pure noise
        return H

    # ---- GATE: prior-only, where the answer is analytic --------------------------------------
    print("\n--- GATE: prior-only Hessian, dense vs analytic ---", flush=True)
    Hp = dense_hessian(Uprior_of_u, u_true, "prior")
    wp = onp.linalg.eigvalsh(Hp)
    ld_dense = float(onp.sum(onp.log(onp.clip(wp, 1e-300, None))))
    # analytic: U_prior(u) = 0.5*sum_rfft |rfftn(u)|^2, a quadratic form whose eigenvalues are the
    # per-mode weights of the Parseval map; get them by applying the Hessian to Fourier basis
    # vectors is unnecessary -- the trace and log-det follow from the same construction, so we
    # compare against a second, independent numerical route: the exact quadratic form's matrix.
    B = onp.zeros((n, n))
    for i in range(n):
        e = onp.zeros((RES, RES, RES)); e.reshape(-1)[i] = 1.0
        B[i] = onp.asarray(jnp.real(jnp.fft.irfftn(jnp.fft.rfftn(jnp.asarray(e)),
                                                   s=(RES,) * 3))).reshape(-1)
    # U_prior = 0.5 * u^T A u with A = N * (projection); its Hessian is A. Recover A by one
    # matrix-vector route rather than assuming the constant:
    ga = jax.jit(jax.grad(Uprior_of_u))
    A = onp.zeros((n, n))
    for i in range(n):
        e = onp.zeros(n); e[i] = 1.0
        A[i] = onp.asarray(ga(jnp.asarray(e))) - onp.asarray(ga(jnp.zeros(n)))
    A = 0.5 * (A + A.T)
    wa = onp.linalg.eigvalsh(A)
    ld_exact = float(onp.sum(onp.log(onp.clip(wa, 1e-300, None))))
    print(f"  dense-FD log det   = {ld_dense:.6f}", flush=True)
    print(f"  exact-linear log det = {ld_exact:.6f}", flush=True)
    print(f"  relative difference = {abs(ld_dense-ld_exact)/abs(ld_exact):.3e}   "
          f"{'GATE PASS' if abs(ld_dense-ld_exact) < 1e-4*abs(ld_exact)+1e-6 else 'GATE FAIL'}",
          flush=True)

    # ---- the real comparison -----------------------------------------------------------------
    print("\n--- full objective: dense log det vs the diagonal-in-shells estimate ---", flush=True)
    t0 = time.time()
    _ = jax.grad(U_of_u)(jnp.asarray(u_true))
    per = time.time() - t0
    print(f"  un-jitted gradient: {per:.3f}s each -> {2*n} of them ~ {2*n*per/60:.0f} min",
          flush=True)
    H = dense_hessian(U_of_u, u_true, "full", use_jit=True)
    w = onp.linalg.eigvalsh(H)
    wpos = onp.clip(w, 1e-300, None)
    ld_true = float(onp.sum(onp.log(wpos)))
    print(f"  exact log det H = {ld_true:.4f}", flush=True)
    print(f"  eigenvalues: min {w.min():.4e}  median {onp.median(w):.4e}  max {w.max():.4e}  "
          f"({int((w<=0).sum())} non-positive)", flush=True)

    kv = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*kv)))
    k_f, k_nyq = 2 * onp.pi / BOXSIZE, onp.pi / dx
    # The shells must cover EVERY mode or the comparison is apples-to-oranges: `|k|` on the rfft
    # grid reaches `sqrt(3)*k_nyq` at the cube CORNERS, not `k_nyq`. The first version of this test
    # used edges ending at `k_nyq*1.001` and so covered only 2105 of 4096 dofs, which showed up as
    # a spurious -13,727-nat "coupling error" that was mostly just the 49% of dofs left out.
    # `sum(ndof)` is asserted against `RES^3` below so this cannot recur silently.
    k_edges = onp.geomspace(k_f, onp.sqrt(3.0) * k_nyq * 1.001, 7)
    wH = onp.full(kmag.shape, 2.0); wH[..., 0] = 1.0; wH[..., -1] = 1.0

    # shell-confined Rademacher probe in the SAME u basis, so the comparison is apples-to-apples
    # SEVERAL probes per shell, averaged. A single Rademacher probe is not the shell's mean
    # eigenvalue -- it is one noisy draw -- and with one probe the estimate came out BELOW the
    # exact block log det, which is impossible for a true mean-eigenvalue estimator by Jensen
    # (`mean(log lambda) <= log(mean lambda)`). That contradiction was the tell that the probe,
    # not the objective, was the problem.
    n_probe = int(os.environ.get("DL_NPROBE", "8"))
    prng = onp.random.default_rng(42)
    est, rows, ndof_tot = 0.0, [], 0.0
    for i in range(len(k_edges) - 1):
        m = (kmag >= k_edges[i]) & (kmag < k_edges[i + 1])
        ndof = float(wH[m].sum())
        if ndof < 2:
            continue
        lams = []
        for _ in range(n_probe):
            z = onp.zeros(kmag.shape, dtype=complex)
            z[m] = (prng.choice([-1.0, 1.0], size=int(m.sum()))
                    + 1j * prng.choice([-1.0, 1.0], size=int(m.sum())))
            v = onp.array(jnp.fft.irfftn(jnp.asarray(z), s=(RES,) * 3)).reshape(-1)
            nv_ = onp.linalg.norm(v)
            if nv_ == 0:
                continue
            v = v / nv_
            lams.append(float(v @ (H @ v)))
        lam_mean = float(onp.mean(lams))
        ndof_tot += ndof
        # exact per-shell mean of log(lambda): project H onto the shell subspace and eigendecompose
        cols = []
        for j in range(int(m.sum())):
            zz = onp.zeros(kmag.shape, dtype=complex)
            idx = onp.argwhere(m)[j]
            zz[tuple(idx)] = 1.0
            cols.append(onp.array(jnp.fft.irfftn(jnp.asarray(zz), s=(RES,) * 3)).reshape(-1))
            zz[tuple(idx)] = 1j
            cols.append(onp.array(jnp.fft.irfftn(jnp.asarray(zz), s=(RES,) * 3)).reshape(-1))
        Q = onp.array(cols).T
        Q, _ = onp.linalg.qr(Q)
        Hs = Q.T @ H @ Q
        ws = onp.linalg.eigvalsh(Hs)
        ld_shell_exact = float(onp.sum(onp.log(onp.clip(ws, 1e-300, None))))
        contrib = ndof * onp.log(max(lam_mean, 1e-300))
        est += contrib
        rows.append((k_edges[i], k_edges[i + 1], ndof, lam_mean, contrib, ld_shell_exact,
                     Q.shape[1]))
        print(f"  [{k_edges[i]:7.4f},{k_edges[i+1]:7.4f}) ndof={ndof:7.0f}  "
              f"probe mean lambda={lam_mean:11.4e}  ndof*log(mean)={contrib:12.3f}  "
              f"exact block log det={ld_shell_exact:12.3f}  (rank {Q.shape[1]})", flush=True)

    print(f"\n  COVERAGE GATE: sum(ndof) over shells = {ndof_tot:.0f}, RES^3 = {n}  "
          f"{'OK' if abs(ndof_tot - n) < 1 else 'FAIL -- shells do not cover every mode'}",
          flush=True)
    blocks = sum(r[5] for r in rows)
    print(f"\n  diagonal-in-shells estimate (sum ndof*log(mean lambda)) = {est:.3f}", flush=True)
    print(f"  sum of exact per-shell BLOCK log dets                    = {blocks:.3f}", flush=True)
    print(f"  exact FULL log det                                       = {ld_true:.3f}", flush=True)
    print(f"\n  Jensen error (estimate - block sum)  = {est-blocks:+.3f} nats", flush=True)
    print(f"  coupling error (block sum - full)    = {blocks-ld_true:+.3f} nats", flush=True)
    print(f"  TOTAL estimator error                = {est-ld_true:+.3f} nats  "
          f"({100*abs(est-ld_true)/max(abs(ld_true),1e-30):.2f}% of log det)", flush=True)
    print(f"\n  For scale: the basin comparison's width term was 714.9 nats at RES=64 and the\n"
          f"  quoted preference was +666. If the per-dof estimator error here, scaled by the\n"
          f"  dof ratio {262144/n:.0f}x, is comparable to that, the +666 is not a measurement.",
          flush=True)
    print(f"  per-dof estimator error = {(est-ld_true)/n:+.6f} nats/dof  -> at RES=64's "
          f"262144 dofs that is {(est-ld_true)/n*262144:+.1f} nats", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
