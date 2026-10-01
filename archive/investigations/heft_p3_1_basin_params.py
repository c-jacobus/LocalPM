"""Do the two basins give the SAME profiled parameters? If so, the field-level multimodality is
invisible in the deliverable and the whole issue is a diagnostic curiosity rather than a problem.

THE REFRAME THIS TESTS. Phase recovery is a diagnostic of forward-model fidelity; the deliverable
for a survey is a PARAMETER posterior marginalized over the initial field. Multimodality in the
field matters only insofar as it biases that -- a far weaker requirement than getting the field's
phases right. Both basins are converged solutions of the same objective on the same data, so
profiling the bias coefficients `b_i` (analytically, via the weighted normal equations) and the
transfer nuisance `(c1, c2)` at each costs two forward evaluations and a small linear solve.

  * if `b_i` and `(c1, c2)` agree within their own uncertainties -> the field-level basin
    difference does not propagate to the parameters, and the `+666` / `27`-phase-point business is
    a statement about a nuisance field rather than about the science;
  * if they disagree by many sigma -> the multimodality DOES bias the deliverable, and it has to be
    solved rather than marginalized.

ERROR BARS. The profiled `b_i` come from `Re(X^H W X) b = Re(X^H W y)`, so their covariance is
`[Re(X^H W X)]^-1` provided `W` is the TRUE inverse noise covariance -- which means the weight
cannot be an arbitrary scalar here, unlike for the point estimate (`b_hat` is invariant to a global
rescaling of `W`, its covariance is not). So `inv_var_k` is built exactly:
`-2 lnL = sum_x resid^2/nv` and, by Parseval with the Hermitian weight `w_H in {1,2}`,
`= (1/(N*nv)) sum_rfft w_H |resid_k|^2`, giving `inv_var_k = w_H/(RES^3 * nv)`. `w_H` is 2 except
on the `kz in {0, Nyquist}` planes, matching `heft_prior.build_p_lin_grid` -- the same convention
that, mis-set, made every shell of the prior-calibration table read 0.972 instead of 1.000.
"""
import os
import sys

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_diff_forward import RES, BOXSIZE, build_q_grid, make_forward, make_forward_deposited
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_operators_jax import OPERATOR_NAMES
from heft_bias_profile_fourier import profile_bias_and_loglik_fourier, transfer_T
from hyppm.inference.heft_p3_1_map import TRUE_BIAS

LOGD = os.environ.get("FLATDIR_OUT", "/pscratch/sd/c/cjacobus/hyppm_runs/heft_p3_1_logs")


def profile_with_cov(deposited, d_data, kmag, inv_var_k, c1, c2):
    """`profile_bias_and_loglik_fourier` plus the parameter covariance `[Re(X^H W X)]^-1`."""
    T_k = transfer_T(kmag, c1, c2)
    d_hat = jnp.stack([jnp.fft.rfftn(deposited[n]) for n in OPERATOR_NAMES], axis=-1)
    X = (d_hat * T_k[..., None]).reshape(-1, len(OPERATOR_NAMES))
    y = jnp.fft.rfftn(d_data).reshape(-1)
    w = inv_var_k.reshape(-1)
    Xw = X * w[:, None]
    AtA = jnp.real(jnp.conj(Xw).T @ X)
    b = jnp.linalg.solve(AtA, jnp.real(jnp.conj(Xw).T @ y))
    resid = X @ b.astype(X.dtype) - y
    ll = -0.5 * jnp.sum(w * jnp.abs(resid) ** 2)
    cov = jnp.linalg.inv(AtA)
    return onp.asarray(b), float(ll), onp.asarray(cov)


def main():
    nbar = float(os.environ.get("BP_NBAR", "3e-4"))
    noise_seed = int(os.environ.get("BP_NOISE_SEED", "0"))
    dx = BOXSIZE / RES
    print(f"=== profiled parameters in each basin: RES={RES}, n_bar={nbar:.1e} ===", flush=True)
    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)
    forward = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, TRUE_BIAS)
    fwd_dep = make_forward_deposited(cosmo, q_grid, hc.A_INI, hc.A_END)
    s2x, x2s, lpw, draw = build_whitening_heft(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    s_true = draw(onp.random.default_rng(int(os.environ.get("HEFT_TRUTH_SEED", "0"))))
    d_clean = jax.lax.stop_gradient(forward(s_true))
    nv = 1.0 / (nbar * dx ** 3)
    d_target = d_clean + jnp.asarray(
        onp.random.default_rng(1000 + noise_seed).normal(scale=onp.sqrt(nv), size=(RES,) * 3))

    kv = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*kv)))
    wH = onp.full(kmag.shape, 2.0)
    wH[..., 0] = 1.0
    wH[..., -1] = 1.0
    inv_var_k = jnp.asarray(wH / (RES ** 3 * nv))
    kj = jnp.asarray(kmag)

    fields = {}
    for nm in ("TRUTH", "RECON"):
        p = os.path.join(LOGD, f"flatdir_x_{nm}_s{noise_seed}.npy")
        if not os.path.exists(p):
            print(f"  missing {p}", flush=True)
            return
        fields[nm] = jnp.asarray(onp.load(p))
    fields["s_true"] = s2x(s_true)
    # §A.0: extra field files, e.g. the LADDER basin -- the deepest known solution AND the one a
    # truth-free pipeline actually reaches, so its parameter bias is the number a real analysis
    # would suffer. Item 2 profiled at `s_true` and the two MAPs and left this row blank.
    # `BP_EXTRA` is a comma-separated list of `label=path` entries.
    for spec in [t for t in os.environ.get("BP_EXTRA", "").split(",") if t.strip()]:
        lab, _, path = spec.partition("=")
        if not os.path.exists(path):
            print(f"  BP_EXTRA: missing {path}", flush=True)
            continue
        fields[lab] = jnp.asarray(onp.load(path))

    # TWO-SIDED c1 grid, and c2 scanned. The first version of this file used a ONE-SIDED grid
    # `{0, 0.05, ..., 0.4}` and every arm selected `c1 = 0` -- the grid EDGE -- which means a
    # negative `c1` may have been preferred and could not be reached. That matters because
    # `T(k) = 1 - c1 k^2` and the `O_lap` operator are DEGENERATE (both are k^2-shaped
    # corrections; this program's own P2.4 degeneracy audit flagged the pair), so a grid that
    # cannot supply the k^2 freedom forces it into `b_lap` -- which is exactly the shape of the
    # `b_lap = -27` excursion the one-sided run reported against a true value of `0.1`. Scanning
    # both signs is the difference between measuring a parameter and measuring a grid boundary.
    c_grid = [float(x) for x in os.environ.get(
        "BP_C1", "-0.4,-0.2,-0.1,-0.05,-0.02,0,0.02,0.05,0.1,0.2,0.4").split(",")]
    c2_grid = [float(x) for x in os.environ.get("BP_C2", "-0.1,-0.02,0,0.02,0.1").split(",")]
    res = {}
    for nm, x in fields.items():
        dep = fwd_dep(x2s(x))
        best = None
        for c1 in c_grid:
            for c2 in c2_grid:
                b, ll, cov = profile_with_cov(dep, d_target, kj, inv_var_k, c1, c2)
                if best is None or ll > best[1]:
                    best = (b, ll, cov, c1, c2)
        b, ll, cov, c1, c2 = best
        sig = onp.sqrt(onp.diag(cov))
        res[nm] = (b, sig, ll, c1, c2)
        edge = ("  <-- AT THE GRID EDGE, extend the scan"
                if c1 in (c_grid[0], c_grid[-1]) or c2 in (c2_grid[0], c2_grid[-1]) else "")
        print(f"\n  {nm}:  loglik={ll:.6e}   best c1={c1:g}, c2={c2:g}{edge}", flush=True)
        for i, n in enumerate(OPERATOR_NAMES):
            print(f"    {n:>10}  b = {b[i]:+.5f} +/- {sig[i]:.5f}   (true {TRUE_BIAS[n]:+.3f}, "
                  f"{(b[i]-TRUE_BIAS[n])/sig[i]:+.1f} sigma from true)", flush=True)

    print(f"\n=== do the two basins agree on the parameters? ===", flush=True)
    ref_a = os.environ.get("BP_CMP_A", "TRUTH")
    ref_b = os.environ.get("BP_CMP_B", "RECON")
    bT, sT = res[ref_a][0], res[ref_a][1]
    bR, sR = res[ref_b][0], res[ref_b][1]
    comb = onp.sqrt(sT ** 2 + sR ** 2)
    print(f"  comparing {ref_a} vs {ref_b}", flush=True)
    print(f"  {'operator':>10} {'b('+ref_a[:6]+')':>12} {'b('+ref_b[:6]+')':>12} {'difference':>12} "
          f"{'comb sigma':>11} {'n sigma':>9}", flush=True)
    nsig = onp.abs(bT - bR) / comb
    for i, n in enumerate(OPERATOR_NAMES):
        print(f"  {n:>10} {bT[i]:+12.5f} {bR[i]:+12.5f} {bT[i]-bR[i]:+12.5f} "
              f"{comb[i]:11.5f} {nsig[i]:9.1f}", flush=True)
    print(f"\n  worst discrepancy: {nsig.max():.1f} sigma on "
          f"{OPERATOR_NAMES[int(nsig.argmax())]}", flush=True)
    print(f"  best-fit c1: TRUTH {res['TRUTH'][3]:g}, RECON {res['RECON'][3]:g}", flush=True)

    print(f"\n=== VERDICT ===", flush=True)
    if nsig.max() < 3.0:
        print(f"  The basins AGREE on every profiled parameter to <3 sigma. The field-level\n"
              f"  multimodality is INVISIBLE in the deliverable: the field is a nuisance to be\n"
              f"  marginalized, and the +666 / 27-phase-point results are diagnostics of\n"
              f"  forward-model fidelity rather than a bias on the science.", flush=True)
    else:
        print(f"  The basins DISAGREE by up to {nsig.max():.1f} sigma. The multimodality DOES\n"
              f"  propagate to the parameters, so it has to be solved rather than marginalized --\n"
              f"  which makes basin selection a science requirement, not a diagnostic nicety.",
              flush=True)
    print(f"\n  (caveat: these are PROFILED, not marginalized, parameter estimates at a FIXED\n"
          f"   field -- the honest version marginalizes the field, which the sampling machinery\n"
          f"   can now do. This is the cheap screen, and it is decisive only if it fails.)",
          flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
