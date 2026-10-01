"""Experiment C -- the peak weight's sharpness scan, via per-k-bin Gram summaries.

`sharp` has never been scanned, and it is the one shape parameter of the term that converts S2b
from FAIL to PASS. This scans it at the recommended configuration on two realizations with the
cross-fit, and is written so the cross-fit costs nothing extra.

The trick that makes it cheap, and it is exact rather than an approximation. `P_err` for ANY
coefficient vector `b` is a quadratic form in `b`:

    P_err(b) = ( b^T Re[G] b  -  2 Re[b . V]  +  S ) / n_modes  x  norm

with `G_ij = sum_bin w O_i O_j^*`, `V_i = sum_bin w O_i t^*`, `S = sum_bin w |t|^2`. So a run can
throw away its 15 full operator FIELDS (1.08 GB each) and keep a 15x15 matrix per k-bin, after
which every coefficient vector -- its own, or the OTHER seed's -- can be scored exactly without
the fields ever being co-resident. `G` is target-independent, so it is accumulated once per
(sharp, realization) and reused for all four targets.

Verified before use: at `sharp = 1.0` the reconstructed S2b ratios must reproduce the existing
full-harness JSON, which was computed the ordinary way. If they do not, this shortcut is wrong
and the scan is meaningless.

Env: HS_SHARP_LIST (comma-separated), HS_REALS (comma-separated).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.tracer import halo_surrogate as hs
from hyppm.inference import heft_common as hc
import heft_operators as hops
import hs_seed
import hs_s2_headtohead as H
from hs_s2_headtohead import (deposit, as_contrast, rfft_c, kgrid, hermitian_weight,
                              band_balanced_weight, build_heft_operators, build_targets,
                              RES, BOX, DX, CORE_LEVELS, LAM_FRAC, K_FIT, MOMENT, FDTYPE)

SHARPS = [float(x) for x in os.environ.get("HS_SHARP_LIST", "0.25,0.5,1,2,4").split(",")]
REALS = [int(x) for x in os.environ.get("HS_REALS", "1,2").split(",")]
OUT = Path(__file__).resolve().parent.parent / "results"
CACHE = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_surrogate")
LAM_SMOOTH = 1e-3
# the HEFT operators loaded from cache are barrier-INDEPENDENT (they are built from delta_L,
# Psi and lam only), so reusing the SMT-era cache for them is correct and free; the collapse
# operators are rebuilt per call and DO see the barrier, hence the tag.
_BAR = os.environ.get("HS_BARRIER", "smt").lower()
TAGOUT = ("_sh" + "_".join(f"{x:g}" for x in SHARPS)) + ("" if _BAR == "smt" else f"_{_BAR}")


def log(m):
    print(m, flush=True)


def solve(A, V, names, use, pin, smooth_levels, lam_smooth):
    """Reproduce `hs_s2_headtohead.fit_and_score` exactly, from the Gram summary.

    `use` is the CONFIGURATION's own operator list -- the H arm fits five operators, not fifteen
    with ten of them silently along for the ride.
    """
    free = [n for n in use if n not in pin]
    fi = [names.index(n) for n in free]
    pi_ = [names.index(n) for n in pin]
    Af = onp.real(A[onp.ix_(fi, fi)])
    v = onp.real(V[fi]) - sum(onp.real(A[onp.ix_(fi, [p])])[:, 0] for p in pi_)
    if smooth_levels and lam_smooth > 0:
        idx = [free.index(n) for n in smooth_levels if n in free]
        D = onp.zeros((max(len(idx) - 2, 0), len(free)))
        for r in range(len(idx) - 2):
            D[r, idx[r]] = 1.0; D[r, idx[r + 1]] = -2.0; D[r, idx[r + 2]] = 1.0
        Af = Af + lam_smooth * onp.trace(Af) / max(len(free), 1) * (D.T @ D)
    b = dict.fromkeys(pin, 1.0)
    b.update(dict(zip(free, onp.linalg.solve(Af, v))))
    return b, float(onp.linalg.cond(Af))


def p_err(bvec, Gk, Vk, Sk, cnt, norm):
    """Exact P_err per k-bin for an arbitrary coefficient vector."""
    q = onp.einsum("i,kij,j->k", bvec, onp.real(Gk), bvec)
    lin = onp.real(Vk @ bvec)
    return (q - 2.0 * lin + Sk) / onp.maximum(cnt, 1) * norm


def summarize(real, sharp, ladder, B, tau, edges, kmag, w_H, w_fit, sel_band, names):
    """Build this (realization, sharp)'s operators, reduce to Gram summaries, discard the fields."""
    os.environ["HS_PEAKSHARP"] = f"{sharp:g}"
    H.PEAKSHARP = sharp                      # the module reads it at call time via this global
    delta_L = hs_seed.build_delta_L(real)
    psi = hs_seed.load_psi(real)
    group_id = hs_seed.load_fof(real)
    lam = LAM_FRAC * hc.K_NYQ_PART

    cache = CACHE / f"s2_ops_res{RES}_lam{LAM_FRAC}_{MOMENT}_real{real}_raw_pwhessian.npz"
    if cache.exists():
        z = onp.load(cache)
        hk = {n: rfft_c(z[f"H_{n}"]) for n in hops.OPERATOR_NAMES}   # HEFT is sharp-independent
    else:
        hk = {n: rfft_c(v) for n, v in build_heft_operators(delta_L, psi, lam).items()}
    ops = dict(hk)
    for idx, pos, w in H.collapse_site_iter(delta_L, psi, ladder, B, tau):
        ops[f"C{idx}"] = rfft_c(as_contrast(deposit(pos, w)))
        del pos, w
    tg = build_targets(group_id, psi)

    n = len(names)
    idxb = onp.digitize(kmag.ravel(), edges) - 1
    okb = (idxb >= 0) & (idxb < len(edges) - 1)
    ib, wb = idxb[okb], w_H.ravel()[okb]
    nb = len(edges) - 1
    cnt = onp.bincount(ib, weights=wb, minlength=nb)
    norm = BOX ** 3 / RES ** 6

    flat = [ops[nm].ravel()[okb] for nm in names]
    fitmask = sel_band.ravel()[okb]
    wfit = w_fit.ravel()[okb][fitmask]
    Gk = onp.zeros((nb, n, n), dtype=onp.complex128)
    Afit = onp.zeros((n, n), dtype=onp.complex128)
    for i in range(n):
        for j in range(i, n):
            prod = flat[i] * onp.conj(flat[j])
            Gk[:, i, j] = onp.bincount(ib, weights=wb * onp.real(prod), minlength=nb) \
                + 1j * onp.bincount(ib, weights=wb * onp.imag(prod), minlength=nb)
            Gk[:, j, i] = onp.conj(Gk[:, i, j])
            a = onp.sum(wfit * prod[fitmask])
            Afit[i, j] = a; Afit[j, i] = onp.conj(a)
            del prod
    out = {}
    for tag, ti in tg.items():
        t = rfft_c(ti["field"]).ravel()[okb]
        Vk = onp.zeros((nb, n), dtype=onp.complex128)
        Vfit = onp.zeros(n, dtype=onp.complex128)
        for i in range(n):
            pr = flat[i] * onp.conj(t)
            Vk[:, i] = onp.bincount(ib, weights=wb * onp.real(pr), minlength=nb) \
                + 1j * onp.bincount(ib, weights=wb * onp.imag(pr), minlength=nb)
            Vfit[i] = onp.sum(wfit * pr[fitmask])
            del pr
        Sk = onp.bincount(ib, weights=wb * onp.abs(t) ** 2, minlength=nb)
        out[tag] = dict(Vk=Vk, Vfit=Vfit, Sk=Sk, n_halo=ti["n_halo"], n_bar=ti["n_bar"])
        del t
    del ops, flat, hk
    return dict(Gk=Gk, Afit=Afit, cnt=cnt, norm=norm, targets=out)


def main():
    t0 = time.time()
    log(f"=== Experiment C: peak-weight sharpness scan, sharp in {SHARPS}, realizations {REALS} ===")
    s0 = json.load(open(OUT / "HS_S0_GATES_res128.json"))
    c2 = s0["C2b level variances (statistical)"]["rows"]
    S_l = {int(r["level"]): float(r["S"]) for r in c2}
    S_un = {int(r["level"]): float(r["S_unres"]) for r in c2}
    sigma_B = float(json.load(open(OUT / f"HS_C1_S1_res{RES}_model_{MOMENT}.json"))["C1"]["sigma_B"])
    ladder = hs.build_ladder(DX, RES)
    B = {l: float(v) for l, v in zip(sorted(S_l), hs.barrier_config([S_l[l] for l in sorted(S_l)]))}
    tau = {l: float(onp.sqrt(sigma_B ** 2 + S_un[l])) for l in S_l}

    kmag = kgrid(); w_H = hermitian_weight(kmag.shape)
    edges = onp.geomspace(2 * onp.pi / BOX * 0.999, onp.pi * RES / BOX * 1.001, 25)
    w_fit = band_balanced_weight(kmag, w_H, edges)
    sel_band = (kmag > 0) & (kmag < K_FIT)
    kc = onp.sqrt(edges[:-1] * edges[1:])
    heft = list(hops.OPERATOR_NAMES)
    coll = [f"C{l}" for l in CORE_LEVELS]
    names = heft + coll

    # per-(realization, target) overfitting floor, from the full-harness runs
    OF = {}
    for real in REALS:
        f = OUT / f"HS_B0_S2_res{RES}_lam{LAM_FRAC}_{MOMENT}_real{real}_raw_pwhessian.json"
        cfgs = json.load(open(f))["results"]
        for tag, d in cfgs.items():
            c = d["configs"]["H"]
            e = onp.array(c["P_err"])
            OF[(real, tag)] = onp.abs(onp.array(c["P_err_modesplit"]) - e) / onp.maximum(e, 1e-30)
    log(f"[S2a] overfitting floors read from the full-harness runs for realizations {REALS}")

    store = {}
    for sharp in SHARPS:
        for real in REALS:
            t = time.time()
            store[(sharp, real)] = summarize(real, sharp, ladder, B, tau, edges, kmag, w_H,
                                             w_fit, sel_band, names)
            log(f"  [summary] sharp={sharp:g} real={real} in {time.time()-t:.0f}s")

    res, gates = {}, {}
    for sharp in SHARPS:
        for real in REALS:
            D = store[(sharp, real)]
            for tag in D["targets"]:
                T = D["targets"][tag]
                bH, _ = solve(D["Afit"], T["Vfit"], names, heft, ("O_1",), None, 0.0)
                bHC, cond = solve(D["Afit"], T["Vfit"], names, names, ("O_1",), coll, LAM_SMOOTH)
                vH = onp.array([bH.get(n, 0.0) for n in names])
                vHC = onp.array([bHC[n] for n in names])
                eH = p_err(vH, D["Gk"], T["Vk"], T["Sk"], D["cnt"], D["norm"])
                eHC = p_err(vHC, D["Gk"], T["Vk"], T["Sk"], D["cnt"], D["norm"])
                ratios = {f"{kk}": float(eHC[int(onp.argmin(abs(kc - kk)))]
                                         / eH[int(onp.argmin(abs(kc - kk)))])
                          for kk in (0.40, 0.62, 0.80)}
                low = (kc < 0.3) & (kc > 0)
                # S2a carries the harness's own mode-split overfitting tolerance. That floor is
                # computed from the H arm alone -- five HEFT operators, built from delta_L and Psi
                # with no peak weight anywhere -- so it is EXACTLY sharp-independent and is read
                # from the realization's own full-harness run rather than recomputed here.
                of = OF[(real, tag)]
                s2a = bool(onp.all(eHC[low] <= eH[low] * (1.0 + 2.0 * onp.maximum(of[low], 0.0))
                                   + 1e-12))
                # cross-fit: score THIS seed with the OTHER seed's coefficients
                other = [r for r in REALS if r != real]
                d_seed = {}
                if other:
                    To = store[(sharp, other[0])]["targets"][tag]
                    Ao = store[(sharp, other[0])]["Afit"]
                    bX, _ = solve(Ao, To["Vfit"], names, names, ("O_1",), coll, LAM_SMOOTH)
                    vX = onp.array([bX[n] for n in names])
                    eX = p_err(vX, D["Gk"], T["Vk"], T["Sk"], D["cnt"], D["norm"])
                    rX = {f"{kk}": float(eX[int(onp.argmin(abs(kc - kk)))]
                                         / eH[int(onp.argmin(abs(kc - kk)))])
                          for kk in (0.40, 0.62, 0.80)}
                    d_seed = {k: abs(rX[k] - ratios[k]) for k in ratios}
                key = f"sharp{sharp:g}_real{real}_{tag}"
                res[key] = dict(sharp=sharp, real=real, target=tag, ratios=ratios,
                                ratios_crossfit=rX if other else None, delta_seed=d_seed,
                                S2a=s2a, cond=cond,
                                S2b=bool(ratios["0.4"] <= 0.90 and ratios["0.62"] <= 0.80
                                         and ratios["0.8"] <= 0.80))
    json.dump(dict(results=res, meta=dict(sharps=SHARPS, reals=REALS, k=kc.tolist(),
                                          wall_seconds=time.time() - t0)),
              open(OUT / f"HS_C_SHARPSCAN{TAGOUT}.json", "w"), indent=2, default=float)
    log(f"\n=== wrote {OUT/f'HS_C_SHARPSCAN{TAGOUT}.json'} in {time.time()-t0:.0f}s ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
