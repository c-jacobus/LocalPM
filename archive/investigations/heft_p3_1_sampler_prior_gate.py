"""Does the joint sampler actually target the distribution it is supposed to?

Every fix made to this sampler so far has been PERIPHERAL -- the mass matrix reference point, the
step-size pilot and its adaptation, the start point, the displacement coefficient, the reported
error bar. None of them would have caught an error in the core: the leapfrog integrator, the
complex-gradient convention (`jax.grad` returns the CONJUGATE Wirtinger derivative, so descent is
`-conj(g)` and a missing conjugation is a silent, plausible-looking bug), the `rfftn(irfftn(.))`
projection, the mass-matrix application, or the accept/reject. A sampler can be wrong in all of
those ways and still produce chains that equilibrate, pass a drift test, and report sensible-looking
posteriors -- which is exactly the situation this track has been in.

`JS_PRIOR_ONLY=1` drops `log_Z_b` from the target, leaving

    p(x, c1, c2)  ~  exp(lpw(x)) * N(c1; 0, sigma_c^2) * N(c2; 0, sigma_c^2)

which is known in closed form. The forward model is untouched and every other line of the sampler
runs exactly as it does in production, so this validates the REAL code path rather than a
reimplementation of it. Three checks, in increasing sharpness:

  1. `(c1, c2)` must be `N(0, sigma_c^2)`, independent. Tests the nuisance block, its SoftAbs mass
     matrix, and the joint leapfrog -- and it is the one check whose answer is a round number.
  2. Total field prior power: `-2 lpw(x)/RES^3` must match what INDEPENDENT projected prior draws
     give. Tests the field block's overall normalization.
  3. Per-shell per-dof power must match the projected-prior reference SHELL BY SHELL. This is the
     sharpest of the three: a sampler with a mis-scaled mass matrix, a wrong gradient convention in
     part of k-space, or a projection error can still land the TOTAL power correctly while getting
     its distribution across scales wrong -- and the field mass in production is explicitly
     k-dependent, so a k-dependent error is the failure mode most likely to exist and least likely
     to be caught by a scalar.

Reference values are measured from independent projected prior draws rather than derived, for the
reason established elsewhere in this track: `project` is idempotent but not the identity, and the
projected subspace's own per-dof prior power is `~0.984`, not `1.000`, so an analytic target would
be the wrong number.
"""
import os
import sys

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_diff_forward import RES, BOXSIZE, build_q_grid
from hyppm.inference.heft_prior import build_whitening_heft

LOGD = os.environ.get("FLATDIR_OUT", "/pscratch/sd/c/cjacobus/hyppm_runs/heft_p3_1_logs")


def tau_int(x):
    x = onp.asarray(x, float) - onp.mean(x)
    n = len(x)
    if n < 8 or x.std() == 0:
        return 1.0
    nf = 1
    while nf < 2 * n:
        nf *= 2
    f = onp.fft.rfft(x, nf)
    ac = onp.fft.irfft(f * onp.conj(f), nf)[:n].real
    ac /= ac[0]
    t = 1.0
    for k in range(1, n):
        if ac[k] <= 0:
            break
        t += 2 * ac[k]
    return max(float(t), 1.0)


def main():
    tag = os.environ.get("JS_TAG", "") or "prioronly"
    sigma_c = float(os.environ.get("JS_SIGMA_C", "1.0"))
    dx = BOXSIZE / RES
    need = [f"prior_c_{tag}.npy", f"prior_u_{tag}.npy", f"prior_shell_{tag}.npy"]
    paths = [os.path.join(LOGD, f) for f in need]
    if not all(os.path.exists(q) for q in paths):
        print("missing prior-only traces; run first:\n"
              "  JS_PRIOR_ONLY=1 JS_TAG=%s python heft_p3_1_joint_sampler.py <n> 8 <burn>" % tag)
        return 1
    cs, us, sh = (onp.load(q) for q in paths)
    n = len(cs)
    print(f"=== sampler correctness gate: prior-only target, {n} kept samples ===", flush=True)

    # ---- reference: independent projected prior draws ------------------------------------
    s2x, x2s, lpw, draw = build_whitening_heft(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    project = lambda z: jnp.fft.rfftn(jnp.fft.irfftn(z, s=(RES,) * 3))
    kv = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*kv)))
    wH = onp.full(kmag.shape, 2.0); wH[..., 0] = 1.0; wH[..., -1] = 1.0
    k_edges = onp.geomspace(2 * onp.pi / BOXSIZE, (onp.pi / dx) * 1.001, 6)
    masks = [(kmag >= (0.0 if i == 0 else k_edges[i])) & (kmag < k_edges[i + 1])
             for i in range(len(k_edges) - 1)]
    masks.append((kmag >= k_edges[-1]) & (kmag < (onp.pi / dx) * onp.sqrt(3) * 1.0001))
    nds = [max(wH[mm].sum(), 1.0) for mm in masks]

    n_ref = int(os.environ.get("PG_NREF", "24"))
    ref_tot, ref_sh = [], []
    for q in range(n_ref):
        d = project(s2x(draw(onp.random.default_rng(9000 + q))))
        ref_tot.append(-2.0 * float(lpw(d)) / RES ** 3)
        da = onp.asarray(d)
        ref_sh.append([float((wH[mm] * onp.abs(da[mm]) ** 2).sum() / nd)
                       for mm, nd in zip(masks, nds)])
    ref_tot = onp.array(ref_tot); ref_sh = onp.array(ref_sh)

    ok = True

    # ---- CHECK 1: the nuisance block ------------------------------------------------------
    print(f"\n--- CHECK 1: (c1,c2) must be N(0, {sigma_c:g}^2), independent ---", flush=True)
    print(f"  {'param':>6} {'mean':>9} {'sd':>9} {'tau_int':>8} {'n_eff':>8} "
          f"{'se(mean)':>9} {'se(sd)':>8} {'z_mean':>8} {'z_sd':>7}", flush=True)
    for i, nm in enumerate(("c1", "c2")):
        t = tau_int(cs[:, i]); ne = max(n / t, 1.0)
        m_, s_ = float(cs[:, i].mean()), float(cs[:, i].std(ddof=1))
        se_m = sigma_c / onp.sqrt(ne); se_s = sigma_c / onp.sqrt(2 * ne)
        zm, zs = m_ / se_m, (s_ - sigma_c) / se_s
        if abs(zm) > 3 or abs(zs) > 3:
            ok = False
        print(f"  {nm:>6} {m_:+9.4f} {s_:9.4f} {t:8.2f} {ne:8.1f} {se_m:9.4f} {se_s:8.4f} "
              f"{zm:+8.2f} {zs:+7.2f}", flush=True)
    r12 = float(onp.corrcoef(cs[:, 0], cs[:, 1])[0, 1])
    t12 = max(tau_int(cs[:, 0]), tau_int(cs[:, 1])); ne12 = max(n / t12, 1.0)
    z12 = r12 * onp.sqrt(ne12)
    if abs(z12) > 3:
        ok = False
    print(f"  corr(c1,c2) = {r12:+.4f}   z = {z12:+.2f}  (must be 0: the prior is separable, and a"
          f" nonzero\n    value would indicate the SoftAbs mass block is leaking correlation into"
          f" the target)", flush=True)

    # ---- CHECK 2: total field prior power -------------------------------------------------
    print(f"\n--- CHECK 2: total field prior power vs independent projected draws ---", flush=True)
    # reconstruct -2 lpw from U and c: U = -lpw + 0.5(c1^2+c2^2)/sigma_c^2
    lpw_chain = -(us - 0.5 * (cs[:, 0] ** 2 + cs[:, 1] ** 2) / sigma_c ** 2)
    tot = -2.0 * lpw_chain / RES ** 3
    t = tau_int(tot); ne = max(n / t, 1.0)
    se = float(tot.std(ddof=1)) / onp.sqrt(ne)
    se_ref = float(ref_tot.std(ddof=1)) / onp.sqrt(n_ref)
    z = (tot.mean() - ref_tot.mean()) / onp.sqrt(se ** 2 + se_ref ** 2)
    if abs(z) > 3:
        ok = False
    print(f"  chain: {tot.mean():.6f} +/- {se:.6f} (tau_int {t:.1f}, n_eff {ne:.0f})", flush=True)
    print(f"  {n_ref} projected prior draws: {ref_tot.mean():.6f} +/- {se_ref:.6f}", flush=True)
    print(f"  z = {z:+.2f}  -> {'PASS' if abs(z) <= 3 else 'FAIL'}", flush=True)

    # ---- CHECK 3: per-shell power, the sharp one ------------------------------------------
    print(f"\n--- CHECK 3: per-shell per-dof power, shell by shell (the sharp check) ---",
          flush=True)
    print(f"  {'shell':>7} {'ndof':>8} {'chain':>10} {'se':>9} {'reference':>10} {'se':>9} "
          f"{'z':>7}", flush=True)
    worst = 0.0
    for i in range(sh.shape[1]):
        t = tau_int(sh[:, i]); ne = max(n / t, 1.0)
        se_c = float(sh[:, i].std(ddof=1)) / onp.sqrt(ne)
        se_r = float(ref_sh[:, i].std(ddof=1)) / onp.sqrt(n_ref)
        z = (sh[:, i].mean() - ref_sh[:, i].mean()) / onp.sqrt(se_c ** 2 + se_r ** 2 + 1e-300)
        worst = max(worst, abs(z))
        lab = f"{i+1}" if i < sh.shape[1] - 1 else "corner"
        print(f"  {lab:>7} {nds[i]:8.0f} {sh[:, i].mean():10.5f} {se_c:9.5f} "
              f"{ref_sh[:, i].mean():10.5f} {se_r:9.5f} {z:+7.2f}", flush=True)
    if worst > 3:
        ok = False
    print(f"  worst |z| across shells = {worst:.2f} -> {'PASS' if worst <= 3 else 'FAIL'}",
          flush=True)

    print(f"\n  >>> SAMPLER CORRECTNESS GATE: {'PASS' if ok else 'FAIL'}", flush=True)
    if ok:
        print(f"      The leapfrog, the complex-gradient convention, the projection, both mass\n"
              f"      blocks and the accept/reject reproduce a target known in closed form. This\n"
              f"      does NOT validate `log_Z_b` (the likelihood is switched off here) -- what it\n"
              f"      rules out is an error in the sampling machinery shared by every result in\n"
              f"      this track.", flush=True)
    else:
        print(f"      A failure here would invalidate the sampled results in this document, not\n"
              f"      merely qualify them. Check the failing block above before reading further.",
              flush=True)
    print("DONE", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
