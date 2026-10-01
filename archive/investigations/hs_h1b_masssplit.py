"""H1b -- is the HOD shape identifiable from TWO host-mass-split sub-samples?

Section 36.3 showed the HOD shape is not identifiable from a single galaxy sample: it maps into a
`b_l` shape, the collapse operators are collinear, and `P_err` cannot distinguish the shapes.

But `N_gal(M)` directly sets the RATIO of galaxy counts between host-mass bins, so splitting the
H2 catalogue by host halo mass and fitting ONE HOD jointly to both sub-samples gives the shape
direct leverage: it becomes the only thing that can set the relative amplitude. Same Gram
machinery, two targets instead of one, no new operator fields.

The model for sub-sample `s` uses the same `theta` with the occupation restricted to that host-mass
range -- which, because a collapse level IS a mass, means restricting the level sum:

    b_l^(s) = A * N_gal(M_l) * (m_p / M_l) * 1[M_l in bin s]

and the objective is `J_low + J_high` with `theta` and `A` shared. HEFT coefficients are profiled
out per sub-sample, as in section 37.1.

Registered prediction (the brief's): `log M_1` and `alpha` become constrained, because they set the
satellite ratio between bins; `sigma_logM` and `kappa` stay flat.

Env: HS_REAL (default 2), HS_BARRIER (default sc), HS_MSPLIT (default 1e14).
"""
import json, os, sys, time
from pathlib import Path

import numpy as onp
from scipy.special import erf
from scipy.optimize import minimize

import jax
jax.config.update("jax_enable_x64", True)

from hyppm.inference import heft_common as hc
import heft_operators as hops
import hs_seed
import hs_h2_hod_target as H2
from hs_s2_headtohead import (deposit, rfft_c, kgrid, hermitian_weight, band_balanced_weight,
                              RES, BOX, DX, CORE_LEVELS, LAM_FRAC, K_FIT, MOMENT)
from hs_c1_s1 import halo_table, periodic_mean
from collapse_roc import M_P

REAL = int(os.environ.get("HS_REAL", 2))
BAR = os.environ.get("HS_BARRIER", "sc").lower()
MSPLIT = float(os.environ.get("HS_MSPLIT", 1e14))
OUT = Path(__file__).resolve().parent.parent / "results"
CACHE = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_surrogate")
V = BOX ** 3


def log(m):
    print(m, flush=True)


def completeness_vector(lv, mode):
    """Per-level completeness `c_l = n_model/n_truth` (Push 2), for the Push-6 correction.

    `as_contrast` subtracts the mean but does NOT divide by the total, so an operator's amplitude
    is proportional to that level's own `sum p_l`. A model that under-produces level `l` by `c_l`
    therefore yields an operator `c_l` times too weak, and the HOD-constrained coefficient must
    carry `1/c_l`.

    `mode`:
      "off"    no correction (the section 38 baseline)
      "clamp"  measured `c_l` on levels 4-11, HELD at the level-11 value for 12-13. Those two
               levels hold 153 and 36 haloes (Poisson errors 0.078 and 0.227) and sit ~3 sigma
               above the well-measured trend, so they are neither trustworthy nor safely
               extrapolated -- clamping avoids both, per this file's standing rule about
               evaluating a fit outside its own domain.
      "raw"    measured `c_l` everywhere, including the two count-limited levels -- reported only
               to show the sensitivity to that choice.
    """
    d = json.load(open(OUT / f"HS_P23_TILT_SPAN_real{REAL}.json"))["push2_rows"]
    c = {int(r["level"]): float(r["completeness"]) for r in d}
    good = [int(r["level"]) for r in d if r["N_halo"] >= 300]
    hi = max(good)
    if mode == "off":
        return onp.ones(len(lv))
    if mode == "raw":
        return onp.array([c[l] for l in lv])
    return onp.array([c[l] if l in good else c[hi] for l in lv])


def ngal(M, lM, sg, lM1, al, kp):
    nc = 0.5 * (1.0 + erf((onp.log10(M) - lM) / sg))
    M0 = kp * 10.0 ** lM
    return nc + onp.where(M > M0, nc * (onp.maximum(M - M0, 0.0) / 10.0 ** lM1) ** al, 0.0)


def main():
    t0 = time.time()
    log(f"=== H1b: mass-split joint HOD fit (seed {REAL}, split at {MSPLIT:.1e}) ===\n")
    sealed = json.load(open(OUT / f"HS_H2_SEALED_TRUTH_real{REAL}.json"))
    s0 = json.load(open(OUT / "HS_S0_GATES_res128.json"))
    c2 = s0["C2b level variances (statistical)"]["rows"]
    masses = {int(r["level"]): float(r["M"]) for r in c2}
    # HS_LSTRIDE: use every Nth level. Section 42.2 measured each level's weight spreading over
    # 0.40-0.50 dex against a spacing of 0.214, so adjacent levels overlap by about 2x. A stride
    # of 2 gives 0.43 dex spacing and a stride of 3 gives 0.64 -- both wider than the mixing
    # width, which is the concrete option section 42.3 names for making the HOD measurable.
    STRIDE = int(os.environ.get("HS_LSTRIDE", "1"))
    lv = list(CORE_LEVELS)[::STRIDE]
    Ml = onp.array([masses[l] for l in lv])

    # ---- regenerate the H2 catalogue (same code path, same HOD seed) with host masses ----
    tbl = halo_table(hs_seed.load_fof(REAL), 30)
    M = tbl["mass"]
    nc, ns = H2.occupation(M, sealed["log_M_min"], sealed["sigma_logM"], sealed["log_M1"],
                           sealed["alpha"], sealed["kappa"])
    mem, off = tbl["members"], tbl["offsets"]
    qm = onp.stack(onp.unravel_index(mem, (RES, RES, RES)), axis=-1) * DX
    disp = onp.load(Path(f"/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/{REAL}")
                    / "disp_z0.0.npy").astype(onp.float64).reshape(-1, 3)
    x_com = periodic_mean((qm + disp[mem]) % BOX, onp.ones(mem.size), off, BOX)
    del qm, disp
    rng = onp.random.default_rng(sealed["hod_seed"])
    has_cen = rng.random(M.size) < nc
    n_sat = rng.poisson(ns)
    gpos = [x_com[has_cen]]; ghost = [M[has_cen]]
    idx = onp.repeat(onp.arange(M.size), n_sat)
    if idx.size:
        c = H2.duffy_c(M[idx])
        rr = H2.sample_nfw_radii(c, rng) * H2.virial_radius(M[idx])
        u, v = rng.random(idx.size), rng.random(idx.size)
        ct = 2*u - 1.0; st = onp.sqrt(onp.maximum(1-ct**2, 0)); ph = 2*onp.pi*v
        gpos.append((x_com[idx] + onp.stack([rr*st*onp.cos(ph), rr*st*onp.sin(ph), rr*ct],
                                            axis=-1)) % BOX)
        ghost.append(M[idx])
    gpos = onp.concatenate(gpos); ghost = onp.concatenate(ghost)
    log(f"[catalogue] {gpos.shape[0]} galaxies regenerated, n_bar = {gpos.shape[0]/V:.4e}")

    lo = ghost < MSPLIT
    log(f"[split] low-mass hosts (< {MSPLIT:.1e}): {int(lo.sum())} galaxies; "
        f"high: {int((~lo).sum())}")
    targets = {}
    for nm_, selg in (("low", lo), ("high", ~lo)):
        P = gpos[selg]
        raw = deposit(P, onp.ones(P.shape[0]))
        targets[nm_] = onp.asarray(raw)/(P.shape[0]/RES**3) - 1.0
        log(f"    {nm_}: std = {targets[nm_].std():.4f}")
    del gpos, ghost, x_com

    # ---- Gram summaries for both targets on the SAME operator basis ----
    tag = f"_real{REAL}_raw_pwhessian" + ("" if BAR == "smt" else f"_{BAR}")
    z = onp.load(CACHE / f"s2_ops_res{RES}_lam{LAM_FRAC}_{MOMENT}{tag}.npz")
    heft = list(hops.OPERATOR_NAMES); coll = [f"C{l}" for l in lv]
    names = heft + coll
    ops = {n: rfft_c(z[f"H_{n}"]) for n in heft}
    ops.update({f"C{l}": rfft_c(z[f"C_{l}"]) for l in lv})
    kmag = kgrid(); wH = hermitian_weight(kmag.shape)
    edges = onp.geomspace(2*onp.pi/BOX*0.999, onp.pi*RES/BOX*1.001, 25)
    wfit = band_balanced_weight(kmag, wH, edges)
    sel = (kmag > 0) & (kmag < K_FIT)
    f = sel.ravel(); wf = wfit.ravel()[f]
    F = [ops[n].ravel()[f] for n in names]
    N = len(names)
    A = onp.zeros((N, N))
    for i in range(N):
        for j in range(i, N):
            A[i, j] = A[j, i] = float(onp.sum(wf*onp.real(F[i]*onp.conj(F[j]))))
    Vs, Ss = {}, {}
    for nm_ in targets:
        t = rfft_c(targets[nm_]).ravel()[f]
        Vs[nm_] = onp.array([float(onp.sum(wf*onp.real(F[i]*onp.conj(t)))) for i in range(N)])
        Ss[nm_] = float(onp.sum(wf*onp.abs(t)**2)); del t
    del F, ops, targets
    ci = [names.index(c) for c in coll]
    # HS_SHARE=1 removes the per-sub-sample HEFT freedom. With 4 free HEFT coefficients PER
    # sub-sample the model can match each bin's amplitude independently, which absorbs exactly the
    # relative amplitude the mass split exists to expose -- so the split has to be run without it
    # to test the proposition at all.
    SHARE = bool(int(os.environ.get("HS_SHARE", "0")))
    hi_free = [] if SHARE else [i for i, x in enumerate(names) if x in heft and x != "O_1"]
    i_o1 = names.index("O_1")
    CCORR = os.environ.get("HS_CCORR", "off").lower()
    cvec = completeness_vector(lv, CCORR)
    log(f"[completeness] correction mode = {CCORR}; c_l = "
        + " ".join(f"{x:.3f}" for x in cvec))
    binmask = {"low": Ml < MSPLIT, "high": Ml >= MSPLIT}
    sp = onp.log10(Ml[1]/Ml[0]) if len(Ml) > 1 else float("nan")
    log(f"[levels] stride {STRIDE}: {len(lv)} levels {lv}, spacing {sp:.3f} dex "
        f"(mixing width ~0.42 dex); low bin {int(binmask['low'].sum())}, "
        f"high bin {int(binmask['high'].sum())}")

    def Jsub(nm_, th, A_amp):
        w = ngal(Ml, *th) * M_P / Ml / cvec
        w = w * binmask[nm_]
        s = max(float(onp.mean(w[binmask[nm_]])) if binmask[nm_].any() else 1.0, 1e-30)
        b = onp.zeros(N); b[ci] = A_amp * w / s; b[i_o1] = 1.0
        if hi_free:
            rhs = Vs[nm_][hi_free] - A[onp.ix_(hi_free, [i_o1])][:, 0] \
                - A[onp.ix_(hi_free, ci)] @ b[ci]
            b[hi_free] = onp.linalg.solve(A[onp.ix_(hi_free, hi_free)], rhs)
        return float(b @ A @ b - 2.0*Vs[nm_] @ b + Ss[nm_])

    def Jtot(x):
        th, a = x[:5], onp.exp(x[5])
        return Jsub("low", th, a) + Jsub("high", th, a)

    th_true = [sealed["log_M_min"], sealed["sigma_logM"], sealed["log_M1"],
               sealed["alpha"], sealed["kappa"]]
    # optimise the amplitude at the truth for a fair comparison
    from scipy.optimize import minimize_scalar
    rA = minimize_scalar(lambda la: Jsub("low", th_true, onp.exp(la))
                         + Jsub("high", th_true, onp.exp(la)), bounds=(-8, 8), method="bounded")
    J_true = rA.fun
    BND = [(12.5, 14.5), (0.05, 1.2), (13.0, 15.5), (0.2, 2.5), (0.0, 3.0), (-8.0, 8.0)]
    best = None
    for jit in (0.0, -0.3, 0.3):
        x0 = onp.array(th_true + [rA.x]); x0[0] = min(max(x0[0]+jit, 12.51), 14.49)
        r = minimize(Jtot, x0, method="Nelder-Mead", bounds=BND,
                     options=dict(maxiter=8000, xatol=1e-5, fatol=1e-10))
        if best is None or r.fun < best.fun:
            best = r
    log(f"\n  J at the SEALED TRUTH  = {J_true:.6e}   (A = {onp.exp(rA.x):.3f})")
    log(f"  J at the fitted optimum = {best.fun:.6e}")
    log(f"  J(truth)/J(fit) = {J_true/best.fun:.4f}")
    log(f"\n  {'param':<12s} {'input':>10s} {'recovered':>11s} {'offset':>10s}")
    nmv = ("log_M_min", "sigma_logM", "log_M1", "alpha", "kappa")
    for i, nm_ in enumerate(nmv):
        log(f"  {nm_:<12s} {th_true[i]:>10.4f} {best.x[i]:>11.4f} {best.x[i]-th_true[i]:>+10.4f}")

    log(f"\n  sensitivity: J when each parameter is moved off the truth (A re-optimised)")
    sens = {}
    for i, (nm_, a_, b_) in enumerate((("log_M_min", 13.0, 13.7), ("sigma_logM", 0.15, 0.7),
                                       ("log_M1", 13.7, 14.5), ("alpha", 0.6, 1.5),
                                       ("kappa", 0.3, 2.0))):
        vals = []
        for vv in (a_, b_):
            th = list(th_true); th[i] = vv
            rr = minimize_scalar(lambda la: Jsub("low", th, onp.exp(la))
                                 + Jsub("high", th, onp.exp(la)),
                                 bounds=(-8, 8), method="bounded")
            vals.append(rr.fun / J_true)
            log(f"    {nm_:<11s} {vv:>7.3f} -> J/J_truth = {rr.fun/J_true:.5f}")
        sens[nm_] = vals
    worst = {k: max(abs(v[0]-1), abs(v[1]-1)) for k, v in sens.items()}
    log(f"\n  parameters CONSTRAINED (J moves > 5% over the scan): "
        f"{[k for k, v in worst.items() if v > 0.05] or 'none'}")
    log(f"  parameters FLAT (< 1%):                               "
        f"{[k for k, v in worst.items() if v < 0.01] or 'none'}")

    json.dump(dict(J_true=J_true, J_fit=float(best.fun), ratio=float(J_true/best.fun),
                   recovered={n: float(best.x[i]) for i, n in enumerate(nmv)},
                   truth={n: float(th_true[i]) for i, n in enumerate(nmv)},
                   sensitivity=sens, worst=worst, m_split=MSPLIT, ccorr=CCORR,
                   stride=STRIDE, levels=lv, spacing_dex=float(sp),
                   c_l=cvec.tolist(),
                   meta=dict(seed=REAL, barrier=BAR, wall_seconds=time.time()-t0)),
              open(OUT / f"HS_H1B_MASSSPLIT_real{REAL}"
                   f"{'' if CCORR == 'off' else '_cc' + CCORR}"
                   f"{'' if STRIDE == 1 else f'_str{STRIDE}'}.json", "w"),
              indent=2, default=float)
    log(f"\n=== done in {time.time()-t0:.0f}s ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
