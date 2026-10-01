"""H1 -- the HOD-constrained refit: 10 free coefficients replaced by 5-7 physical parameters.

The substitution is one line of algebra. The collapse operator `O_l` deposits `p_l`, and each fine
Lagrangian cell carries `m_p`, so the number of haloes of mass `M_l` it represents is
`(sum p_l) m_p / M_l`; each hosts `N_gal(M_l)` galaxies. Hence

    b_l  ->  A * N_gal(M_l) * m_p / M_l

with `N_gal` the Zheng form. No sampling and no discrete draw: `p_l` is a continuous field, so
occupation enters as a weight.

Scored on the cached per-k-bin Gram summary, so every arm is a 15x15 quadratic form and optimising
5-7 parameters is a tiny nonlinear fit with no deposits. The reduction is validated against the
free-coefficient optimum first, exactly as experiment C validated it.

Arms, nested:
    F          all collapse coefficients free                      (10)
    HOD        M_min, sigma_logM, M_1, alpha, kappa                 (5)
    HOD+A      the above plus one global amplitude                  (6)
    HOD+A+S    the above plus a free white-noise (stochastic) term  (7)

The stochastic term is implemented as a free NON-NEGATIVE constant subtracted from `P_err` in every
k-bin -- the standard treatment of a shot-noise-like component a deterministic field model cannot
reproduce mode by mode. It is a scoring parameter, not an operator, and is reported as such.

Env: HS_REAL (default 2), HS_BARRIER (default sc), HS_BASIS ("C" collapse-only | "HC" with HEFT).
"""
import json, os, sys, time
from pathlib import Path

import numpy as onp
from scipy.special import erf
from scipy.optimize import minimize

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.inference import heft_common as hc
import heft_operators as hops
import hs_seed
import hs_s2_headtohead as H
from hs_s2_headtohead import (rfft_c, kgrid, hermitian_weight, band_balanced_weight,
                              RES, BOX, DX, CORE_LEVELS, LAM_FRAC, K_FIT, MOMENT)
from hs_c_sharp_scan import solve, p_err
from collapse_roc import M_P

REAL = int(os.environ.get("HS_REAL", 2))
BASIS = os.environ.get("HS_BASIS", "C").upper()
OPS_VARIANT = os.environ.get("HS_OPS_VARIANT", "")
NBAR = float(os.environ.get("HS_NBAR", 3.0e-4))
OUT = Path(__file__).resolve().parent.parent / "results"
CACHE = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_surrogate")
LAM_SMOOTH = 1e-3


def log(m):
    print(m, flush=True)


def ngal(M, lMmin, sig, lM1, alpha, kappa):
    nc = 0.5 * (1.0 + erf((onp.log10(M) - lMmin) / sig))
    M0 = kappa * 10.0 ** lMmin
    ns = onp.where(M > M0, nc * (onp.maximum(M - M0, 0.0) / 10.0 ** lM1) ** alpha, 0.0)
    return nc + ns


def main():
    t0 = time.time()
    bar = os.environ.get("HS_BARRIER", "sc")
    log(f"=== H1: HOD-constrained refit (seed {REAL}, barrier {bar}, basis {BASIS}) ===\n")
    s0 = json.load(open(OUT / "HS_S0_GATES_res128.json"))
    c2 = s0["C2b level variances (statistical)"]["rows"]
    masses = {int(r["level"]): float(r["M"]) for r in c2}
    Ml = onp.array([masses[l] for l in CORE_LEVELS])

    tag = f"_real{REAL}_raw_pwhessian" + ("" if bar == "smt" else f"_{bar}")
    z = onp.load(CACHE / f"s2_ops_res{RES}_lam{LAM_FRAC}_{MOMENT}{tag}.npz")
    # HS_OPS_VARIANT swaps ONLY the collapse block for a variant built elsewhere (e.g. the argmax
    # diagnostic), keeping the HEFT operators, target, weights and fit identical
    zc = z if not OPS_VARIANT else onp.load(
        CACHE / f"s2_ops_res{RES}_lam{LAM_FRAC}_{MOMENT}{tag}_{OPS_VARIANT}.npz")
    heft = list(hops.OPERATOR_NAMES)
    coll = [f"C{l}" for l in CORE_LEVELS]
    names = (heft + coll) if BASIS == "HC" else coll
    ops = {n: rfft_c(z[f"H_{n}"]) for n in heft} if BASIS == "HC" else {}
    ops.update({f"C{l}": rfft_c(zc[f"C_{l}"]) for l in CORE_LEVELS})
    log(f"[ops] collapse block from {'production' if not OPS_VARIANT else OPS_VARIANT}")
    log(f"[basis] {len(names)} operators ({BASIS})")

    tgt = onp.load(CACHE / f"hod_target_real{REAL}_nbar{NBAR:.1e}.npy").astype(onp.float64)
    tk = rfft_c(tgt)
    log(f"[target] HOD-painted galaxies, std = {tgt.std():.4f}")
    del tgt

    kmag = kgrid(); w_H = hermitian_weight(kmag.shape)
    edges = onp.geomspace(2*onp.pi/BOX*0.999, onp.pi*RES/BOX*1.001, 25)
    w_fit = band_balanced_weight(kmag, w_H, edges)
    sel = (kmag > 0) & (kmag < K_FIT)
    kc = onp.sqrt(edges[:-1]*edges[1:])
    nb = len(edges) - 1
    idxb = onp.digitize(kmag.ravel(), edges) - 1
    okb = (idxb >= 0) & (idxb < nb)
    ib, wb = idxb[okb], w_H.ravel()[okb]
    cnt = onp.bincount(ib, weights=wb, minlength=nb)
    norm = BOX**3 / RES**6
    fm = sel.ravel()[okb]; wf = w_fit.ravel()[okb][fm]
    flat = [ops[n].ravel()[okb] for n in names]
    t = tk.ravel()[okb]
    n = len(names)
    Gk = onp.zeros((nb, n, n), dtype=onp.complex128); Af = onp.zeros((n, n), dtype=onp.complex128)
    Vk = onp.zeros((nb, n), dtype=onp.complex128); Vf = onp.zeros(n, dtype=onp.complex128)
    for i in range(n):
        for j in range(i, n):
            pr = flat[i]*onp.conj(flat[j])
            Gk[:, i, j] = (onp.bincount(ib, weights=wb*onp.real(pr), minlength=nb)
                           + 1j*onp.bincount(ib, weights=wb*onp.imag(pr), minlength=nb))
            Gk[:, j, i] = onp.conj(Gk[:, i, j])
            a = onp.sum(wf*pr[fm]); Af[i, j] = a; Af[j, i] = onp.conj(a)
            del pr
        pr = flat[i]*onp.conj(t)
        Vk[:, i] = (onp.bincount(ib, weights=wb*onp.real(pr), minlength=nb)
                    + 1j*onp.bincount(ib, weights=wb*onp.imag(pr), minlength=nb))
        Vf[i] = onp.sum(wf*pr[fm]); del pr
    Sk = onp.bincount(ib, weights=wb*onp.abs(t)**2, minlength=nb)
    Sf = float(onp.sum(wf*onp.abs(t[fm])**2))
    del flat, ops, t, tk
    log(f"[gram] {n}x{n} per bin, {nb} bins")

    ci = [names.index(c) for c in coll]
    pin = ("O_1",) if BASIS == "HC" else ()

    def bvec_from_theta(th, with_A=True):
        """b_l = A * N_gal(M_l) m_p / M_l, with the SHAPE normalised so A is O(1).

        The raw weight `N_gal m_p / M_l` is 0.005-0.017 here, so an O(1) coefficient needs
        A ~ 100 -- a first run capped A at exp(3) = 20 and every arm railed against its bounds.
        Dividing by the mean weight makes A a genuine amplitude and leaves the HOD shape (which is
        what the fit is meant to constrain) untouched.
        """
        lM, sg, lM1, al, kp = th[:5]
        A = onp.exp(th[5]) if with_A else 1.0
        w = ngal(Ml, lM, sg, lM1, al, kp) * M_P / Ml
        b = onp.zeros(n)
        b[ci] = A * w / max(float(onp.mean(w)), 1e-30)
        for q in pin:
            b[names.index(q)] = 1.0
        return b

    hi_free = [i for i, x in enumerate(names) if x in heft and x not in pin]
    hi_pin = [i for i, x in enumerate(names) if x in pin]

    def profile_heft(b):
        """With the collapse block fixed by the HOD, solve the HEFT coefficients exactly.

        In the joint basis the HEFT operators keep FREE coefficients while only the collapse ones
        are HOD-constrained; a first HC run left them at ZERO, which made the HOD arms identical
        to the collapse-only basis and understated them badly. For fixed theta the remaining
        problem is linear, so it is solved rather than searched.
        """
        if not hi_free:
            return b
        Ar = onp.real(Af)
        rhs = onp.real(Vf)[hi_free] - Ar[onp.ix_(hi_free, hi_pin)] @ b[hi_pin] \
            - Ar[onp.ix_(hi_free, ci)] @ b[ci]
        b = b.copy()
        b[hi_free] = onp.linalg.solve(Ar[onp.ix_(hi_free, hi_free)], rhs)
        return b

    def J(b):
        b = profile_heft(b)
        return float(onp.real(b @ onp.real(Af) @ b) - 2.0*onp.real(Vf @ b) + Sf)

    # ---- arm F: free coefficients (validated reference) ----
    bF, condF = solve(Af, Vf, names, names, pin, coll, LAM_SMOOTH)
    vF = onp.array([bF[x] for x in names])
    eF = p_err(vF, Gk, Vk, Sk, cnt, norm)
    log(f"\n[arm F] {len(names)} free, cond = {condF:.3e}, J = {J(vF):.6e}")

    # ---- HOD arms ----
    x0 = onp.array([13.3, 0.35, 14.1, 1.0, 1.0, 0.0])
    BND = [(12.5, 14.5), (0.05, 1.2), (13.0, 15.5), (0.2, 2.5), (0.0, 3.0), (-8.0, 8.0)]
    res = {}
    for arm, withA in (("HOD", False), ("HOD+A", True)):
        f = lambda th: J(bvec_from_theta(onp.concatenate([th, [0.0]]) if not withA else th,
                                         with_A=withA))
        z0 = x0[:5] if not withA else x0
        bnd = BND[:5] if not withA else BND
        # BOUNDS MUST BE PASSED. Without them the fit is unbounded and Nelder-Mead walks off
        # (a first run returned log M_min = -18170 with A = 2478, i.e. the amplitude and the mass
        # scale trading against each other with nothing to stop them). Multi-start because the
        # (M_min, M_1, A) directions are nearly degenerate when satellites dominate.
        best = None
        for jit in (0.0, -0.3, 0.3):
            zz = onp.array(z0, dtype=float)
            zz[0] = min(max(zz[0] + jit, bnd[0][0] + 1e-3), bnd[0][1] - 1e-3)
            rr = minimize(f, zz, method="Nelder-Mead", bounds=bnd,
                          options=dict(maxiter=6000, xatol=1e-5, fatol=1e-10))
            if best is None or rr.fun < best.fun:
                best = rr
        r = best
        th = onp.concatenate([r.x, [0.0]]) if not withA else r.x
        b = profile_heft(bvec_from_theta(th, with_A=withA))
        e = p_err(b, Gk, Vk, Sk, cnt, norm)
        res[arm] = dict(theta=th.tolist(), J=float(r.fun), P_err=e.tolist(),
                        log_M_min=float(th[0]), sigma_logM=float(th[1]), log_M1=float(th[2]),
                        alpha=float(th[3]), kappa=float(th[4]),
                        A=float(onp.exp(th[5])) if withA else 1.0)
        log(f"[arm {arm}] J = {r.fun:.6e}  logMmin={th[0]:.4f} sig={th[1]:.3f} "
            f"logM1={th[2]:.3f} alpha={th[3]:.3f} kappa={th[4]:.3f}"
            + (f" A={onp.exp(th[5]):.4f}" if withA else ""))

    # ---- +S: a free non-negative white term subtracted from P_err ----
    bA = profile_heft(bvec_from_theta(onp.array(res["HOD+A"]["theta"]), with_A=True))
    eA = p_err(bA, Gk, Vk, Sk, cnt, norm)
    band = (kc > 0.2) & (kc < 1.0)
    S_hat = float(max(0.0, onp.min(eA[band])))
    eS = onp.maximum(eA - S_hat, 0.0)
    res["HOD+A+S"] = dict(theta=res["HOD+A"]["theta"], S=S_hat, P_err=eS.tolist(),
                          note="S is a scoring parameter (a white term removed from P_err), "
                               "not an operator")
    log(f"[arm HOD+A+S] free white term S = {S_hat:.4e} (min P_err over 0.2<k<1)")

    # ---- report against F ----
    log(f"\n{'arm':<10s} {'k=0.40':>9s} {'k=0.62':>9s} {'k=0.80':>9s}")
    ratios = {}
    for arm in ("HOD", "HOD+A", "HOD+A+S"):
        e = onp.array(res[arm]["P_err"])
        rr = {f"{kk}": float(e[int(onp.argmin(abs(kc-kk)))]/eF[int(onp.argmin(abs(kc-kk)))])
              for kk in (0.40, 0.62, 0.80)}
        ratios[arm] = rr
        log(f"{arm:<10s} {rr['0.4']:>9.4f} {rr['0.62']:>9.4f} {rr['0.8']:>9.4f}")
    log(f"{'F':<10s} {1.0:>9.4f} {1.0:>9.4f} {1.0:>9.4f}   (reference)")

    # ---- H2 gate: recovered M_min against the SEALED truth ----
    sealed = json.load(open(OUT / f"HS_H2_SEALED_TRUTH_real{REAL}.json"))
    log(f"\n--- H2 gate: recovered vs sealed input ---")
    log(f"  {'param':<12s} {'input':>10s} {'HOD':>10s} {'HOD+A':>10s}")
    for k, nm in (("log_M_min", "log M_min"), ("sigma_logM", "sigma_logM"),
                  ("log_M1", "log M_1"), ("alpha", "alpha"), ("kappa", "kappa")):
        log(f"  {nm:<12s} {sealed[k]:>10.4f} {res['HOD'][k]:>10.4f} {res['HOD+A'][k]:>10.4f}")
    dM = res["HOD+A"]["log_M_min"] - sealed["log_M_min"]
    ok2 = abs(dM) <= 0.15
    log(f"\n  GATE H2 (|log M_min recovered - input| <= 0.15 dex): "
        f"{'PASS' if ok2 else 'FAIL'}  (offset {dM:+.4f} dex)")

    json.dump(dict(arms=res, ratios=ratios, P_err_F=eF.tolist(), k=kc.tolist(),
                   cond_F=condF, sealed=sealed, dlogMmin=float(dM), gate_H2=bool(ok2),
                   meta=dict(seed=REAL, barrier=bar, basis=BASIS, nbar=NBAR,
                             wall_seconds=time.time()-t0)),
              open(OUT / f"HS_H1_HOD_REFIT_real{REAL}_{BASIS}"
                   f"{'_' + OPS_VARIANT if OPS_VARIANT else ''}.json", "w"), indent=2, default=float)
    log(f"\n=== done in {time.time()-t0:.0f}s ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
