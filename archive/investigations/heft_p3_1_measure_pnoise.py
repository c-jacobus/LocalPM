"""Measure the tracer stochasticity `P_eps(k)` from OUR OWN mock, rather than importing values.

Why measure. The `F(k) = 1` crossing is now the binding constraint on this programme's reach, and
it is set entirely by the noise. Importing fitted `P_eps` values from an external pipeline would
import them for THAT pipeline's tracer definition, not for the sample we actually run on -- and the
estimator below is a few lines against fields this repo has already reduced and gated. So we
measure.

TWO ESTIMATORS, because the standard one answers a slightly different question than the likelihood
asks.

  ARM A -- `P_err(k) = P_hh - |P_hm|^2 / P_mm`, shell-averaged. This is the standard estimator: the
    power in the halo field that is NOT linearly predictable from the matter field, with a
    per-shell (hence implicitly scale-dependent) linear response divided out. It is an UPPER BOUND
    on the EFT `P_eps`, because any HIGHER-ORDER bias contribution (`b2 delta^2`, `b_s2 s^2`, ...)
    is also not linearly predictable from `delta_m` and therefore leaks into it.

  ARM B -- the same residual after projecting out a full operator basis `{1, delta, delta^2, s^2}`
    per shell by least squares, using the cross-power matrix of the operators. This bounds how much
    of arm A is nonlinear-bias leakage rather than genuine stochasticity. Caveat stated plainly:
    these are EULERIAN operators built from the nonlinear `delta_m`, whereas this project's HEFT
    forward model builds its operators from the LINEAR field and advects them -- so arm B is a
    leakage diagnostic, not a drop-in noise model for that likelihood.

Conventions this file has to respect, all of them previously-earned lessons in this repo:
  * `x_L2com` in `halo_info` is in UNIT-BOX `[-0.5, 0.5]` coordinates, NOT physical Mpc/h.
  * `scatter()` without an explicit `weight` returns density CONTRAST using THAT CALL's own
    `n_part_tot`, so accumulating across the 34 slab files requires an explicit `weight`.
  * shell-average the powers FIRST, then form ratios -- never a per-mode ratio then a mean.
  * the CIC assignment window must be deconvolved from the halo field before it is compared to the
    already-deconvolved matter field, or the "stochasticity" picks up a pure window artefact.
  * every field is compared on its OWN native mesh resolution; the matter field is brought down
    from its cached res=512 by exact Fourier truncation, never by oversampling the coarser field.

One pass over the halo files fills every mass cut simultaneously, so the mass scan costs one read.
"""
import glob
import os
import sys
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import asdf

from discodj.core.grids import get_fourier_grid
from discodj.core.scatter_and_gather import scatter

from abacus_bias_layer import BOX_DIR, CACHE_DIR, Z_LABEL, load_true_matter_field

BOXSIZE = 2000.0
M_PART = 2109081520.453063          # ParticleMassHMsun for AbacusSummit_base_c000
WORDER = 2                          # CIC, so the window is prod sinc(k_i dx/2)^2


def cic_window(res, boxsize):
    """`W(k) = prod_i sinc(k_i dx / 2)` for CIC mass assignment (the FIELD-level window; the POWER
    picks up `W^2`). Built on the rfft grid."""
    kv = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    dx = boxsize / res
    W = onp.ones(onp.broadcast_shapes(*[k.shape for k in kv]))
    for k in kv:
        u = k * dx / 2.0
        W = W * onp.where(onp.abs(u) < 1e-12, 1.0, onp.sinc(u / onp.pi))
    return W


def build_halo_fields(res, boxsize, cuts_hmsun):
    """One pass over `halo_info`, filling one mesh per mass cut. Returns (delta_h dict, n_bar dict)."""
    tag = "_".join(f"{c:.2e}" for c in cuts_hmsun)
    cache = CACHE_DIR / f"pnoise_halo_res{res}_{Z_LABEL}_{len(cuts_hmsun)}cuts.npz"
    if cache.exists():
        d = onp.load(cache)
        if str(d.get("tag", "")) == tag:
            return ({c: onp.asarray(d[f"d{i}"], dtype=onp.float64)
                     for i, c in enumerate(cuts_hmsun)},
                    {c: float(d[f"n{i}"]) for i, c in enumerate(cuts_hmsun)})
    files = sorted(glob.glob(f"{BOX_DIR}/halos/{Z_LABEL}/halo_info/halo_info_*.asdf"))
    print(f"  {len(files)} halo_info files; {len(cuts_hmsun)} mass cuts in one pass", flush=True)
    meshes = {c: jnp.zeros((res,) * 3, dtype=jnp.float64) for c in cuts_hmsun}
    counts = {c: 0 for c in cuts_hmsun}
    t0 = time.time()
    for i, fn in enumerate(files):
        with asdf.open(fn, lazy_load=True) as af:
            data = af.tree["data"]
            N = onp.asarray(data["N"])
            mass = N.astype(onp.float64) * M_PART
            pos_all = (onp.asarray(data["x_L2com"], dtype=onp.float64) + 0.5) * boxsize
        for c in cuts_hmsun:
            keep = mass >= c
            n = int(keep.sum())
            if n == 0:
                continue
            counts[c] += n
            meshes[c] = scatter(meshes[c], jnp.asarray(pos_all[keep]), n, res, boxsize,
                                dtype_num=64, worder=WORDER,
                                weight=jnp.ones((n, 1), dtype=jnp.float64))
        if i % 8 == 0 or i == len(files) - 1:
            print(f"    [{i+1}/{len(files)}] {time.time()-t0:.0f}s  "
                  + " ".join(f"{c:.1e}:{counts[c]}" for c in cuts_hmsun), flush=True)
    dh, nb = {}, {}
    for c in cuts_hmsun:
        m = onp.asarray(meshes[c])
        rho = m.mean()
        dh[c] = m / max(rho, 1e-30) - 1.0
        nb[c] = counts[c] / boxsize ** 3
    onp.savez(cache, tag=tag, **{f"d{i}": dh[c].astype(onp.float32)
                                 for i, c in enumerate(cuts_hmsun)},
              **{f"n{i}": nb[c] for i, c in enumerate(cuts_hmsun)})
    return dh, nb


def shell_powers(fields, res, boxsize, k_edges):
    """Shell-averaged auto/cross powers for a list of real fields. Aggregation happens BEFORE any
    ratio is taken (this repo's standing rule). Returns `P[i][j][shell]` and mode counts."""
    kv = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*kv)))
    hats = [onp.fft.rfftn(f) for f in fields]
    vol = boxsize ** 3
    norm = vol / res ** 6
    nf = len(fields)
    ns = len(k_edges) - 1
    P = onp.zeros((nf, nf, ns))
    cnt = onp.zeros(ns, dtype=int)
    kc = onp.zeros(ns)
    for s in range(ns):
        m = (kmag >= k_edges[s]) & (kmag < k_edges[s + 1])
        cnt[s] = int(m.sum())
        if cnt[s] == 0:
            continue
        kc[s] = float(kmag[m].mean())
        for i in range(nf):
            for j in range(i, nf):
                v = float(onp.sum(onp.real(hats[i][m] * onp.conj(hats[j][m])))) / cnt[s] * norm
                P[i, j, s] = P[j, i, s] = v
    return P, cnt, kc


def build_operators(delta_m, res, boxsize):
    """Eulerian `delta^2` and `s^2` from the nonlinear matter field, both mean-subtracted.
    `s^2 = s_ij s_ij` with `s_ij = (k_i k_j / k^2 - delta_ij/3) delta`."""
    kv = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kx, ky, kz = onp.broadcast_arrays(*kv)
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    inv = onp.where(k2 > 0, 1.0 / onp.where(k2 > 0, k2, 1.0), 0.0)
    dh = onp.fft.rfftn(delta_m)
    comp = (kx, ky, kz)
    s2 = onp.zeros((res,) * 3)
    for a in range(3):
        for b in range(3):
            fac = comp[a] * comp[b] * inv - (1.0 / 3.0 if a == b else 0.0)
            sab = onp.fft.irfftn(dh * fac, s=(res,) * 3)
            s2 += sab * sab
    d2 = delta_m ** 2
    return d2 - d2.mean(), s2 - s2.mean()


def fit_p_eps(kc, perr, nbar, k_fit_max):
    """Fit `P_err = P0 + P2 k^2` over `k < k_fit_max`; report in POISSON units (`alpha0 = P0*nbar`,
    `p_eps2 = P2*nbar` at `k_ref = 1 h/Mpc`), plus the `k` at which the fit goes NEGATIVE.

    `k_fit_max` must cover the ENTIRE range the fit will be evaluated on -- this project's standing
    rule, and it bit here: fitting only `k < 0.5 k_Nyq` gave `p_eps2 = -4.54` which sends
    `P_eps` through zero at `k = 0.388`, essentially exactly where the `F(k)=1` ceiling sits.
    Fitted over the full measured range the slope halves (`-2.10`) and positivity holds to
    `k = 0.56`. The measured `P_err(k)` FLATTENS above `k ~ 0.25` and a single `k^2` term cannot
    represent both the decline and the flattening, so `k_zero` is reported on every fit and the
    per-shell table -- not the fit -- is what should be used near the ceiling."""
    m = (kc > 0) & (kc < k_fit_max) & onp.isfinite(perr)
    if m.sum() < 3:
        return None
    A = onp.vstack([onp.ones(m.sum()), kc[m] ** 2]).T
    coef, *_ = onp.linalg.lstsq(A, perr[m], rcond=None)
    pred = A @ coef
    rms = float(onp.sqrt(onp.mean((perr[m] - pred) ** 2)) / onp.mean(onp.abs(perr[m])))
    kzero = float(onp.sqrt(-coef[0] / coef[1])) if coef[1] < 0 else float("inf")
    return dict(P0=float(coef[0]), P2=float(coef[1]), alpha0=float(coef[0] * nbar),
                p_eps2=float(coef[1] * nbar), n_fit=int(m.sum()), rel_rms=rms, k_zero=kzero)


def main():
    res = int(os.environ.get("PN_RES", "256"))
    cuts = [float(x) for x in os.environ.get(
        "PN_CUTS", "4.22e10,1e12,3e12,1e13,3e13").split(",")]
    print(f"=== measuring P_eps(k) from Abacus {Z_LABEL}: RES={res}, BOX={BOXSIZE} "
          f"(dx={BOXSIZE/res:.3f}, k_Nyq={onp.pi*res/BOXSIZE:.4f}) ===", flush=True)

    print("\n--- halo fields (one pass, all mass cuts) ---", flush=True)
    dh, nb = build_halo_fields(res, BOXSIZE, cuts)
    print("\n--- matter field (cached res=512 deconvolved, Fourier-truncated) ---", flush=True)
    dm = load_true_matter_field(res)
    print(f"  delta_m: std={dm.std():.4f} mean={dm.mean():+.2e}", flush=True)

    # deconvolve the CIC window from every halo field; the matter field is already deconvolved
    W = cic_window(res, BOXSIZE)
    for c in cuts:
        h = onp.fft.rfftn(dh[c]) / onp.where(W > 1e-6, W, 1.0)
        dh[c] = onp.fft.irfftn(h, s=(res,) * 3)

    k_f, k_nyq = 2 * onp.pi / BOXSIZE, onp.pi * res / BOXSIZE
    k_edges = onp.geomspace(4 * k_f, k_nyq * 0.999, 17)
    # fit over the FULL measured range, not a sub-range -- see `fit_p_eps`'s docstring
    k_fit_max = float(os.environ.get('PN_KFITMAX', str(0.95 * k_nyq)))

    d2, s2 = build_operators(dm, res, BOXSIZE)

    print(f"\n{'mass cut':>10} {'n_bar':>11} {'1/n_bar':>11} {'alpha0(A)':>10} "
          f"{'p_eps2(A)':>10} {'alpha0(B)':>10} {'p_eps2(B)':>10} {'fit rms':>8}", flush=True)
    results = {}
    for c in cuts:
        P, cnt, kc = shell_powers([dh[c], dm, d2, s2], res, BOXSIZE, k_edges)
        Phh, Phm, Pmm = P[0, 0], P[0, 1], P[1, 1]
        perr_A = Phh - onp.where(Pmm > 0, Phm ** 2 / onp.where(Pmm > 0, Pmm, 1.0), 0.0)
        # ARM B: per-shell least squares of delta_h onto {delta_m, delta^2, s^2}
        perr_B = onp.zeros_like(perr_A)
        for s in range(len(kc)):
            M = P[1:, 1:, s]
            b = P[0, 1:, s]
            try:
                coef = onp.linalg.solve(M + 1e-12 * onp.trace(M) * onp.eye(3), b)
            except onp.linalg.LinAlgError:
                coef = onp.zeros(3)
            perr_B[s] = Phh[s] - coef @ b
        fA = fit_p_eps(kc, perr_A, nb[c], k_fit_max)
        fB = fit_p_eps(kc, perr_B, nb[c], k_fit_max)
        results[c] = (kc, cnt, Phh, Phm, Pmm, perr_A, perr_B, fA, fB, nb[c])
        print(f"  {c:.2e} {nb[c]:11.4e} {1.0/nb[c]:11.4e} {fA['alpha0']:10.4f} "
              f"{fA['p_eps2']:10.4f} {fB['alpha0']:10.4f} {fB['p_eps2']:10.4f} "
              f"{fA['rel_rms']:8.4f}", flush=True)

    # detail for the cut closest to the DESI-LRG-like density
    target = 3e-4
    cbest = min(cuts, key=lambda c: abs(onp.log(nb[c] / target)))
    kc, cnt, Phh, Phm, Pmm, pA, pB, fA, fB, nbar = results[cbest]
    print(f"\n=== detail: mass cut {cbest:.2e} Msun/h, n_bar={nbar:.4e} "
          f"(closest to the LRG-like {target:.0e}) ===", flush=True)
    print(f"  {'k':>9} {'modes':>9} {'P_hh':>12} {'b1_eff':>9} {'P_err(A)':>12} "
          f"{'/(1/nbar)':>10} {'P_err(B)':>12} {'/(1/nbar)':>10}", flush=True)
    for s in range(len(kc)):
        if cnt[s] == 0:
            continue
        b1 = onp.sqrt(max(Phh[s], 0) / Pmm[s]) if Pmm[s] > 0 else onp.nan
        print(f"  {kc[s]:9.4f} {cnt[s]:9d} {Phh[s]:12.4e} {b1:9.4f} {pA[s]:12.4e} "
              f"{pA[s]*nbar:10.4f} {pB[s]:12.4e} {pB[s]*nbar:10.4f}", flush=True)
    for nm, f in (("A (linear response removed)", fA), ("B (+ delta^2, s^2 removed)", fB)):
        print(f"\n  fit {nm}: P_eps(k) = {f['P0']:.4e} + {f['P2']:.4e} k^2  (Mpc/h)^3", flush=True)
        print(f"      in Poisson units: alpha0 = {f['alpha0']:.4f}, p_eps2 = {f['p_eps2']:.4f} "
              f"at k_ref=1 h/Mpc   ({f['n_fit']} shells, rel rms {f['rel_rms']:.4f})", flush=True)
        print(f"      positivity: the fit reaches P_eps=0 at k = {f['k_zero']:.3f} h/Mpc"
              + ("  <-- INSIDE the intended evaluation range, do not extrapolate"
                 if f['k_zero'] < 0.5 else ""), flush=True)
    onp.savez(CACHE_DIR / f"pnoise_measured_res{res}.npz",
              cuts=onp.array(cuts), nbar=onp.array([nb[c] for c in cuts]),
              alpha0_A=onp.array([results[c][7]['alpha0'] for c in cuts]),
              p_eps2_A=onp.array([results[c][7]['p_eps2'] for c in cuts]),
              alpha0_B=onp.array([results[c][8]['alpha0'] for c in cuts]),
              p_eps2_B=onp.array([results[c][8]['p_eps2'] for c in cuts]),
              kc=kc, perr_A=pA, perr_B=pB, nbar_best=nbar, cut_best=cbest)
    print(f"\n  saved to {CACHE_DIR}/pnoise_measured_res{res}.npz", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
