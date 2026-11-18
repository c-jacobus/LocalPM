"""SAMPLING_RESULTS 9.76: analysis of heft_virial_profile.py's cell sums (CPU only).

P(k) level (as 9.65-9.68, but on 9.74's corrected forward): per variant, (ln P0, P2) in 2 k_f bins of each box against the model
P0 = c^T Q0 c + a^2 P_e, P2 = 5 c^T Q2 c, HEFT in the mean-1 form (c_1 from <g> = 1; free x = c_delta, c_d2, c_s2, c_lap), (x, a) profiled
JOINTLY over the boxes; covariance diagonal, analytic for a Gaussian noise of power P_e on a fixed signal ((2 P_s N + N^2) / n_modes),
FIXED per box (data-based, the same for every variant), times one empirical factor fitted to the baseline's pulls.
Field level: the exact Gaussian likelihood of the data's Fourier modes on |k| <= k_max given the 5 channels, the coefficients x
marginalised analytically under the prior, the noise N(k) (iso: per shell; aniso: per shell x mu bin) MEASURED on the 5 TRAIN boxes
(3000 3002 3004 3007 3011) at the truth for each variant, evaluated on the 7 TEST boxes (3001 3003 3005 3009 3012 3013 3014): out of
sample. Reports -ln L per mode, residual power / shot, the residual's anisotropy a01, and theta profiles (sigma_8, Omega_m).
    python heft_virial_analyse.py grid  [kmax]        -> results/heft_virial_grid_k{kmax}.json
    python heft_virial_analyse.py theta [kmax]        -> results/heft_virial_theta_k{kmax}.json
"""
import glob
import json
import sys
from pathlib import Path
import numpy as onp
from scipy.optimize import minimize
import os as _o
HVT = _o.environ.get("HV_TAG", ""); RUN = Path("/pscratch/sd/c/cjacobus/hyppm_runs/heft_virial" + HVT); RES_D = Path(__file__).resolve().parents[1] / "results"
MODE = sys.argv[1]; KCUT = float(sys.argv[2]) if len(sys.argv) > 2 else 0.3
META = onp.load(RUN / "meta.npz"); ED, KC, CNT, MUC, NMU = META["ED"], META["KC"], META["CNT"], META["MUC"], int(META["NMU"]); IU = [tuple(v) for v in META["IU"]]; NB = len(KC)
TRAIN = ["3000", "3002", "3004", "3007", "3011"]; TEST = ["3001", "3003", "3005", "3009", "3012", "3013", "3014"]; ALL = sorted(TRAIN + TEST)
R_ = json.load(open(RES_D / "abacus_heft_fixed_a1.0177.json"))["hods"]["sat"]["mean1"]; PE = onp.asarray(R_["Pe"], float); X0 = onp.asarray(R_["x"], float)
SD = onp.array([0.5, 0.25, 0.25, 1.25]); SDA = 0.3; NBAR = 2.988e-4; PSHOT = 1.0 / NBAR
U_ = KC <= KCUT + 1e-12; NU = int(U_.sum()); CNTB = CNT.sum(1)
L2C = 0.5 * (3 * MUC - 1)                      # L2 at the cell's <mu^2> (only for the variance's <L2^2>)
S2B = (CNT * L2C ** 2).sum(1) / CNTB


def unpack(Qp, shape):
    out = onp.zeros(shape + (6, 6))
    for n, (i, j) in enumerate(IU):
        out[..., i, j] = Qp[n].reshape(shape); out[..., j, i] = Qp[n].reshape(shape)
    return out


import os
TSC = None                                             # HV_T=1: 9.74-9.75's matter transfer T0(k) (tk_c000_mf2_n18.npz, ln T^2 per 2 k_f shell) applied to the 5 model channels
if os.environ.get("HV_T") == "1":
    _t = onp.load("/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm/tk_c000_mf2_n18.npz"); TSC = onp.exp(0.5 * onp.interp(KC, _t["k"], _t["lnT2_0"]))
SFX = os.environ.get("HV_SFX", "") + os.environ.get("HV_TAG", "")


def load(pass_, nk, ph):
    extra = {"grid": ["refine"], "theta": ["theta2", "theta3"]}.get(pass_, [])
    fs = [RUN / f"{pass_}_{nk}_ph{ph}.npz"] + [RUN / f"{e}_{nk}_ph{ph}.npz" for e in extra if (RUN / f"{e}_{nk}_ph{ph}.npz").exists()]
    names, Q, Q2, m = [], [], [], []
    for f in fs:
        z = onp.load(f, allow_pickle=True); names += list(z["names"]); Q.append(onp.stack([unpack(q, (NB, NMU)) for q in z["Q"]])); Q2.append(onp.stack([unpack(q, (NB,)) for q in z["Q2"]])); m.append(z["m"])
    Q, Q2 = onp.concatenate(Q), onp.concatenate(Q2)
    if TSC is not None:
        w = onp.ones((NB, 6)); w[:, :5] = TSC[:, None]; Q = Q * (w[:, None, :, None] * w[:, None, None, :])[None]; Q2 = Q2 * (w[:, :, None] * w[:, None, :])[None]
    return names, Q, Q2, onp.concatenate(m)


def cvec(m, x):
    """c (5,) in the mean-1 form: c_1 = (1 - m_free . x) / m_1."""
    return onp.r_[(1.0 - m[1:] @ x) / m[0], x]


def pk_data(Q, Q2):
    Q0 = Q.sum(1); return Q0[:, 5, 5] / CNTB, 5 * Q2[:, 5, 5] / CNTB


def pk_model(Q, Q2, m, x, a):
    c = cvec(m, x); Q0 = Q.sum(1)[:, :5, :5]; return onp.einsum("i,bij,j->b", c, Q0, c) / CNTB + a * a * PE, 5 * onp.einsum("i,bij,j->b", c, Q2[:, :5, :5], c) / CNTB


def pk_var(P0d):
    N = PE; Ps = onp.maximum(P0d - N, 0.1 * P0d); nm = CNTB / 2; v0 = (2 * Ps * N + N * N) / nm; return v0 / P0d ** 2, 25 * S2B * v0


def pk_profile(boxes, VF=1.0, ret_x=False):
    """boxes: list of (Q, Q2, m, P0d, P2d, vlnP0, vP2); joint (x, a)."""
    def chi(q):
        x, a = q[:4], q[4]; t = 0.0
        if a <= 0:
            return 1e12
        for Q, Q2, m, P0d, P2d, v0, v2 in boxes:
            P0, P2 = pk_model(Q, Q2, m, x, a)
            if onp.any(P0[U_] <= 0):
                return 1e12
            t += (((onp.log(P0d) - onp.log(P0)) ** 2 / (VF * v0))[U_]).sum() + (((P2d - P2) ** 2 / (VF * v2))[U_]).sum()
        return t + (((x - X0) / SD) ** 2).sum() + ((a - 1.0) / SDA) ** 2
    best = None
    for st in (onp.r_[X0, 1.0], onp.r_[X0, 0.8]):
        r = minimize(chi, st, method="Nelder-Mead", options=dict(maxiter=8000, maxfev=8000, xatol=1e-6, fatol=1e-7))
        if best is None or r.fun < best.fun:
            best = r
    return (float(best.fun), best.x) if ret_x else float(best.fun)


def pk_pulls(boxes, q):
    out = []
    for Q, Q2, m, P0d, P2d, v0, v2 in boxes:
        P0, P2 = pk_model(Q, Q2, m, q[:4], q[4]); out.append(onp.r_[((onp.log(P0d) - onp.log(P0)) / onp.sqrt(v0))[U_], ((P2d - P2) / onp.sqrt(v2))[U_]])
    return onp.array(out)


# ---- field level --------------------------------------------------------------------------------------------------------
def field_parts(Q, m, Ncell):
    """A', B', C' (cells with KC <= KCUT) for the residual v = (-c, 1), c = e + E x."""
    e = onp.r_[1.0 / m[0], 0, 0, 0, 0]; E = onp.zeros((5, 4)); E[1:, :] = onp.eye(4); E[0, :] = -m[1:] / m[0]
    v0 = onp.r_[-e, 1.0]; V = onp.vstack([-E, onp.zeros((1, 4))]); Qs = Q[U_] / Ncell[U_][..., None, None]; Qs = Qs.sum((0, 1))
    return V.T @ Qs @ V, -(V.T @ Qs @ v0), float(v0 @ Qs @ v0)


def field_marg(parts, Ncell_list):
    A = sum(p[0] for p in parts); B = sum(p[1] for p in parts); C = sum(p[2] for p in parts); P = onp.diag(1 / SD ** 2)
    Ap = A + P; bp = B + P @ X0; xs = onp.linalg.solve(Ap, bp)
    U = 0.5 * (C + X0 @ P @ X0 - bp @ xs) + 0.5 * onp.linalg.slogdet(Ap)[1] - 0.5 * onp.linalg.slogdet(P)[1] + sum(0.5 * (CNT[U_] * onp.log(N[U_])).sum() for N in Ncell_list)
    return U, xs


def resid_cells(Q, m, x):
    c = cvec(m, x); v = onp.r_[-c, 1.0]; return onp.einsum("i,bjik,k->bj", v, Q, v)          # (NB, NMU) sum of w |r|^2 NORM


def noise_from_train(QM_train, aniso):
    """iterate: x from the train field likelihood at the current N, N = the train residual power per cell (aniso) or per shell (iso)."""
    N = onp.broadcast_to((PE * 1.0)[:, None], (NB, NMU)).copy()
    for _ in range(4):
        _, xs = field_marg([field_parts(Q, m, N) for Q, m in QM_train], [N] * 0)
        Rs = sum(resid_cells(Q, m, xs) for Q, m in QM_train); Cs = CNT * len(QM_train)
        Ni = onp.broadcast_to((Rs.sum(1) / Cs.sum(1))[:, None], (NB, NMU)).copy()
        N = onp.where(Cs > 0, Rs / onp.where(Cs > 0, Cs, 1.0), Ni) if aniso else Ni
    return N, xs


def a01_fit(Rcells, Ccells):
    """P_err(k, mu) / P_shot = rho(k) (1 + a01 (k mu)^2) by weighted least squares per cell over k 0.1-KCUT."""
    y = Rcells / Ccells / PSHOT; kk = KC[:, None] * onp.sqrt(MUC); sel = (KC[:, None] >= 0.1) & (KC[:, None] <= KCUT) & onp.ones((1, NMU), bool)
    rho = (y * Ccells).sum(1) / Ccells.sum(1); X_ = (rho[:, None] * kk ** 2)[sel]; Y_ = (y - rho[:, None])[sel]; w = Ccells[sel]
    a = float((w * X_ * Y_).sum() / (w * X_ * X_).sum()); return a, rho


def boxes_pk(pass_, nk, vn, bx):
    out = []
    for ph in bx:
        names, Q, Q2, m = load(pass_, nk, ph); i = names.index(vn); P0d, P2d = pk_data(Q[i], Q2[i]); v0, v2 = pk_var(P0d)
        out.append((Q[i], Q2[i], m[i], P0d, P2d, v0, v2))
    return out


if MODE == "grid":
    names = load("grid", "truth", ALL[0])[0]; res = {}
    # absolute check: the data's P0 from the cell sums against the record's box summaries (the same CIC deposit, binning)
    _, Q, Q2, _m = load("grid", "truth", "3001"); y = onp.load("/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat_fog6/boxes/ph3001.npz")["y"]; P0d, P2d = pk_data(Q[0], Q2[0])
    print(f"ABSOLUTE data check ph3001: P0 cells / record {onp.round(P0d / y[0], 4)[:8]} ...; P0 at k 0.1 {P0d[3]:.0f} (Mpc/h)^3, P_shot {PSHOT:.0f}")
    base = boxes_pk("grid", "truth", "mix_s10_f0.2", ALL); c2b, qb = pk_profile(base, ret_x=True); pl = pk_pulls(base, qb); VF = float((pl ** 2).mean())
    print(f"P(k) baseline (mixture s10 f0.2): chi2 {c2b:.1f} for {pl.size} bins; empirical variance factor VF = mean pull^2 = {VF:.3f} (P0 {float((pl[:, :NU] ** 2).mean()):.2f}, P2 {float((pl[:, NU:] ** 2).mean()):.2f}); used for every variant")
    QMtr = {vn: [] for vn in names}; QMte = {vn: [] for vn in names}
    for ph in ALL:
        nn, Q, Q2, m = load("grid", "truth", ph)
        for i, vn in enumerate(nn):
            (QMtr if ph in TRAIN else QMte)[vn].append((Q[i], m[i]))
    for vn in names:
        bxs = boxes_pk("grid", "truth", vn, ALL); c2, q = pk_profile(bxs, VF=VF, ret_x=True); nbin = len(ALL) * 2 * NU
        fr = {}
        for an in (False, True):
            N, xtr = noise_from_train(QMtr[vn], an)
            U, xs = field_marg([field_parts(Q, m, N) for Q, m in QMte[vn]], [N] * len(QMte[vn])); nmode = len(QMte[vn]) * CNT[U_].sum() / 2
            Rs = sum(resid_cells(Q, m, xs) for Q, m in QMte[vn]); Cs = CNT * len(QMte[vn]); a01, rho = a01_fit(Rs, Cs)
            fr["aniso" if an else "iso"] = dict(U=float(U), U_per_mode=float(U / nmode), x=xs.tolist(), rho=rho.tolist(), a01=a01)
        rho = onp.array(fr["iso"]["rho"]); b1 = (KC >= 0.1) & (KC < 0.2); b2 = (KC >= 0.2) & (KC <= 0.3)
        res[vn] = dict(pk_chi2=c2, pk_bins=nbin, pk_q=q.tolist(), field=fr, rho_12=float(rho[b1].mean()), rho_23=float(rho[b2].mean()))
    ref = res["mix_s10_f0.2"]
    print(f"\n{'variant':24s} {'Pk chi2/bin':>11s} {'dchi2':>7s} {'a':>6s} | {'field d(-lnL) iso':>17s} {'aniso':>8s} | {'Perr/Pshot .1-.2':>16s} {'.2-.3':>6s} {'a01':>6s}   (d = vs mix s10 f0.2; field on 7 test boxes, noise from 5 train)")
    for vn in sorted(res, key=lambda v: res[v]["field"]["iso"]["U"]):
        r = res[vn]; print(f"{vn:24s} {r['pk_chi2'] / r['pk_bins']:11.3f} {r['pk_chi2'] - ref['pk_chi2']:+7.1f} {r['pk_q'][4]:6.3f} | {r['field']['iso']['U'] - ref['field']['iso']['U']:+17.1f} {r['field']['aniso']['U'] - ref['field']['aniso']['U']:+8.1f} | {r['rho_12']:16.3f} {r['rho_23']:6.3f} {r['field']['iso']['a01']:+6.2f}")
    json.dump(dict(kcut=KCUT, VF=VF, train=TRAIN, test=TEST, prior_sd=SD.tolist(), variants=res), open(RES_D / f"heft_virial_grid_k{KCUT:g}{HVT}.json", "w"), indent=1)
    print(f"-> results/heft_virial_grid_k{KCUT:g}{HVT}.json")

if MODE == "theta":
    VFg = json.load(open(RES_D / f"heft_virial_grid_k{KCUT:g}{HVT}.json"))["VF"]
    TP = os.environ.get("HV_TPASS", "theta")             # "real": the real-space galaxy pass
    pts = sorted({Path(f).name.split("_ph")[0][len(TP) + 1:] for f in glob.glob(str(RUN / f"{TP}_*_ph3001.npz"))})
    names = load(TP, "truth", ALL[0])[0]; THV = {nk: onp.load(RUN / f"{TP}_{nk}_ph3001.npz")["theta"] for nk in pts}
    out = {}
    QMtr0 = {vn: [] for vn in names}
    for ph in TRAIN:
        nn, Q, Q2, m = load(TP, "truth", ph)
        for i, vn in enumerate(nn):
            QMtr0[vn].append((Q[i], m[i]))
    Nv = {}
    for vn in names:
        Nv[vn] = {"iso": noise_from_train(QMtr0[vn], False)[0], "aniso": noise_from_train(QMtr0[vn], True)[0]}
    for vn in names:
        rows = {}
        for nk in pts:
            bxs = boxes_pk(TP, nk, vn, ALL); c2 = pk_profile(bxs, VF=VFg)
            fl = {}
            for an in ("iso", "aniso"):
                parts = []
                for ph in TEST:
                    nn, Q, Q2, m = load(TP, nk, ph); i = nn.index(vn); parts.append(field_parts(Q[i], m[i], Nv[vn][an]))
                fl[an] = float(field_marg(parts, [Nv[vn][an]] * len(TEST))[0])
            rows[nk] = dict(theta=THV[nk].tolist(), pk=c2, field_iso=fl["iso"], field_aniso=fl["aniso"])
        out[vn] = rows

    def prof(rows, key, idx, tr, keys):
        x = onp.array([rows[k]["theta"][idx] for k in keys]); y = onp.array([rows[k][key] for k in keys]); o = onp.argsort(x); x, y = x[o], y[o]
        if key == "pk":
            y = 0.5 * y                                # chi2 -> -ln L
        jm = int(onp.argmin(y)); lo, hi = max(0, jm - 2), min(len(x), jm + 3)
        if hi - lo < 3:
            return None
        a, b, c = onp.polyfit(x[lo:hi], y[lo:hi], 2)
        if a <= 0:
            return None
        x0 = -b / (2 * a); s = 1 / onp.sqrt(2 * a); return dict(mean=float(x0), sd=float(s), pull=float((x0 - tr) / s), edge=bool(jm in (0, len(x) - 1)))
    S8K = [k for k in pts if k == "truth" or k.startswith("s8")]; OMK = [k for k in pts if k == "truth" or k.startswith("om")]
    summ = {}
    print(f"theta profiles, k_max {KCUT} (P(k): 12 boxes, VF {VFg:.2f}; field: 7 test boxes, noise from 5 train boxes); pull = (min - truth) / sd")
    print(f"{'variant':24s} {'Pk sigma_8':>26s} {'Pk Omega_m':>26s} {'field(iso) sigma_8':>28s} {'field(iso) Omega_m':>28s} {'field(aniso) sigma_8':>28s}")
    for vn, rows in out.items():
        r = {}
        for lab, key in (("pk", "pk"), ("fi", "field_iso"), ("fa", "field_aniso")):
            r[lab + "_s8"] = prof(rows, key, 1, 0.8079, S8K); r[lab + "_om"] = prof(rows, key, 0, 0.31522, OMK)
        summ[vn] = r
        f = lambda d: "n/a" if d is None else f"{d['mean']:.4f}+-{d['sd']:.4f} ({d['pull']:+.1f}){'*' if d['edge'] else ''}"
        print(f"{vn:24s} {f(r['pk_s8']):>26s} {f(r['pk_om']):>26s} {f(r['fi_s8']):>28s} {f(r['fi_om']):>28s} {f(r['fa_s8']):>28s}")
    json.dump(dict(kcut=KCUT, VF=VFg, rows=out, profiles=summ), open(RES_D / f"heft_virial_theta_k{KCUT:g}{SFX}.json", "w"), indent=1)
    print(f"-> results/heft_virial_theta_k{KCUT:g}{SFX}.json   (* = minimum at the grid edge)")

if MODE == "vf":                                       # 9.76: the RSD velocity factor scaled at the TRUE theta: which f do the P(k) and the field prefer?
    VFg = json.load(open(RES_D / f"heft_virial_grid_k{KCUT:g}{HVT}.json"))["VF"]
    pts = sorted({Path(f).name.split("_ph")[0][len("vf_"):] for f in glob.glob(str(RUN / "vf_*_ph3001.npz"))}); sc = {k: (1.0 if k == "truth" else float(k[2:])) for k in pts}
    names = load("vf", "truth", ALL[0])[0]; out = {}
    print(f"RSD velocity factor x s at the truth theta, k_max {KCUT}: preferred s (parabola), P(k) 12 boxes / field 7 test boxes (noise from 5 train at s = 1)")
    for vn in names:
        QMtr = []
        for ph in TRAIN:
            nn, Q, Q2, m = load("vf", "truth", ph); i = nn.index(vn); QMtr.append((Q[i], m[i]))
        N = noise_from_train(QMtr, False)[0]; xs_, pk_, fi_ = [], [], []
        for nk in pts:
            pk_.append(0.5 * pk_profile(boxes_pk("vf", nk, vn, ALL), VF=VFg)); parts = []
            for ph in TEST:
                nn, Q, Q2, m = load("vf", nk, ph); i = nn.index(vn); parts.append(field_parts(Q[i], m[i], N))
            fi_.append(field_marg(parts, [N] * len(TEST))[0]); xs_.append(sc[nk])
        o = onp.argsort(xs_); x = onp.array(xs_)[o]; r = {}
        for lab, y in (("pk", onp.array(pk_)[o]), ("field", onp.array(fi_)[o])):
            a, b, c = onp.polyfit(x, y, 2); x0 = -b / (2 * a) if a > 0 else onp.nan; r[lab] = (float(x0), float(1 / onp.sqrt(2 * a)) if a > 0 else onp.nan)
        out[vn] = r; print(f"  {vn:20s} P(k): s = {r['pk'][0]:.4f} +- {r['pk'][1]:.4f}   field: s = {r['field'][0]:.4f} +- {r['field'][1]:.4f}")
    json.dump(dict(kcut=KCUT, preferred=out), open(RES_D / f"heft_virial_vf_k{KCUT:g}.json", "w"), indent=1)

if MODE == "best":                                     # 9.83: best practice for the potential-boosted FoG, and its reliable k range (run once per k_max)
    import re
    TP = os.environ.get("HV_TPASS", "theta"); pts = sorted({Path(f).name.split("_ph")[0][len(TP) + 1:] for f in glob.glob(str(RUN / f"{TP}_*_ph3001.npz"))})
    names = load(TP, "truth", ALL[0])[0]
    fam_of = lambda v: "none" if v == "none" else v.split("_")[0]
    hyp = lambda v: (float(re.search(r"_d([0-9.]+)", v).group(1)) if "_d" in v else None, float(re.search(r"_a([0-9.]+)", v).group(1)) if "_a" in v else None)
    QM = {ph: load(TP, "truth", ph) for ph in ALL}
    def qm(vn, boxes):
        return [(QM[ph][1][QM[ph][0].index(vn)], QM[ph][3][QM[ph][0].index(vn)]) for ph in boxes]
    VFb = 1.0
    base = boxes_pk(TP, "truth", "mix_s10_f0.2" if "mix_s10_f0.2" in names else names[0], ALL); _, qb = pk_profile(base, ret_x=True); VFb = float((pk_pulls(base, qb) ** 2).mean())
    if os.environ.get("HV_VF"):                       # 9.85: a common variance factor across forwards (the g scan)
        VFb = float(os.environ["HV_VF"])
    cv, NA = {}, {}
    for vn in names:                                    # fold A: noise from TRAIN, scored on TEST; fold B: noise from TEST, scored on TRAIN
        NA[vn] = noise_from_train(qm(vn, TRAIN), False)[0]; NBn = noise_from_train(qm(vn, TEST), False)[0]
        UA, xA = field_marg([field_parts(Q, m, NA[vn]) for Q, m in qm(vn, TEST)], [NA[vn]] * len(TEST))
        UB, _ = field_marg([field_parts(Q, m, NBn) for Q, m in qm(vn, TRAIN)], [NBn] * len(TRAIN))
        Rs = sum(resid_cells(Q, m, xA) for Q, m in qm(vn, TEST)); Cs = CNT * len(TEST); a01, rho = a01_fit(Rs, Cs)
        bx = boxes_pk(TP, "truth", vn, ALL); c2, q = pk_profile(bx, VF=VFb, ret_x=True); pl = pk_pulls(bx, q)
        cv[vn] = dict(UA=float(UA), UB=float(UB), rho=rho.tolist(), a01=a01, pk_chi2=c2, pull_rms_P0=onp.sqrt((pl[:, :NU] ** 2).mean(0)).tolist(),
                      pull_rms_P2=onp.sqrt((pl[:, NU:] ** 2).mean(0)).tolist(), pull_mean_P0=pl[:, :NU].mean(0).tolist(), pull_mean_P2=pl[:, NU:].mean(0).tolist())
    fams = sorted({fam_of(v) for v in names}); refk = "mix_s10_f0.2" if "mix_s10_f0.2" in cv else names[0]; refA = cv[refk]["UA"]; refB = cv[refk]["UB"]
    pick = {f: min([v for v in names if fam_of(v) == f], key=lambda v: cv[v]["UB"]) for f in fams}
    oracle = {f: min([v for v in names if fam_of(v) == f], key=lambda v: cv[v]["UA"]) for f in fams}
    # cosmology profiles: every variant at every theta; then alpha profiled (quadratic per D0, min over D0) per family
    rows = {}
    for vn in names:
        r = {}
        for nk in pts:
            parts = []
            for ph in TEST:
                nn, Q, Q2, m = load(TP, nk, ph); i = nn.index(vn); parts.append(field_parts(Q[i], m[i], NA[vn]))
            r[nk] = dict(theta=load_theta(nk) if False else None, pk=0.5 * pk_profile(boxes_pk(TP, nk, vn, ALL), VF=VFb), field=float(field_marg(parts, [NA[vn]] * len(TEST))[0]))
        rows[vn] = r
    THV = {nk: onp.load(RUN / f"{TP}_{nk}_ph3001.npz")["theta"] for nk in pts}
    def prof_env(vs, key, idx, tr, pre):
        ks = [k for k in pts if k == "truth" or k.startswith(pre)]; x = onp.array([THV[k][idx] for k in ks]); env = []
        for k in ks:
            groups = {}
            for v in vs:
                groups.setdefault(hyp(v)[0], []).append(v)
            vals = []
            for d0, g in groups.items():
                al = onp.array([hyp(v)[1] if hyp(v)[1] is not None else 0.0 for v in g]); u = onp.array([rows[v][k][key] for v in g])
                if len(g) >= 3:
                    c = onp.polyfit(al, u, 2)
                    if c[0] > 0:
                        am = onp.clip(-c[1] / (2 * c[0]), al.min() - 0.1, al.max() + 0.1); vals.append(onp.polyval(c, am)); continue
                vals.append(u.min())
            env.append(min(vals))
        o = onp.argsort(x); x, y = x[o], onp.array(env)[o]; jm = int(onp.argmin(y)); lo, hi = max(0, jm - 2), min(len(x), jm + 3); a, b, c = onp.polyfit(x[lo:hi], y[lo:hi], 2)
        if a <= 0:
            return None
        x0 = -b / (2 * a); s = 1 / onp.sqrt(2 * a); return dict(mean=float(x0), sd=float(s), pull=float((x0 - tr) / s), edge=bool(jm in (0, len(x) - 1)))
    out = dict(kcut=KCUT, VF=VFb, families={})
    print(f"\n=== k_max {KCUT}: in-loop-PGD 1x forward, 12 boxes; field: noise from 5 train / scored on 7 test (fold A), selection on fold B; VF {VFb:.2f}")
    print(f"{'family':6s} {'CV pick':18s} {'dU_A held-out':>13s} {'(oracle)':>19s} {'rho .1-.2 .2-.3 .3-.4':>22s} {'a01':>6s} | {'P(k) s8':>17s} {'P(k) Om':>17s} | {'field s8':>17s} {'field Om':>17s}   (alpha profiled; pulls)")
    for f in fams:
        vs = [v for v in names if fam_of(v) == f]; p_ = pick[f]; c_ = cv[p_]; rho = onp.array(c_["rho"])
        rb = [rho[(KC >= a) & (KC < b) & U_].mean() if ((KC >= a) & (KC < b) & U_).any() else onp.nan for a, b in ((0.1, 0.2), (0.2, 0.3), (0.3, 0.41))]
        pr = {f"{key}_{par}": prof_env(vs, key, idx, tr, pre) for key in ("pk", "field") for par, idx, tr, pre in (("s8", 1, 0.8079, "s8"), ("om", 0, 0.31522, "om"))}
        fm = lambda d: "n/a" if d is None else f"{d['pull']:+5.1f}{'*' if d['edge'] else ' '}({d['sd']:.4f})"
        print(f"{f:6s} {p_:18s} {c_['UA'] - refA:+13.0f} {oracle[f]:>13s}{cv[oracle[f]]['UA'] - refA:+6.0f} {rb[0]:7.3f} {rb[1]:6.3f} {rb[2]:6.3f} {c_['a01']:+6.2f} | "
              f"{fm(pr['pk_s8']):>17s} {fm(pr['pk_om']):>17s} | {fm(pr['field_s8']):>17s} {fm(pr['field_om']):>17s}")
        prf = {f"{key}_{par}": prof_env([p_], key, idx, tr, pre) for key in ("pk", "field") for par, idx, tr, pre in (("s8", 1, 0.8079, "s8"), ("om", 0, 0.31522, "om"))}
        print(f"{'':6s} {'(held at the pick)':18s} {'':13s} {'':19s} {'':22s} {'':6s} | {fm(prf['pk_s8']):>17s} {fm(prf['pk_om']):>17s} | {fm(prf['field_s8']):>17s} {fm(prf['field_om']):>17s}")
        out["families"][f] = dict(pick=p_, oracle=oracle[f], cv=c_, profiles=pr, profiles_fixed=prf)
    print(f"  per-bin P(k) pull rms (all 12 boxes, CV pick; >1 = beyond the stochastic scatter x VF) at k = {onp.round(KC[U_], 3).tolist()}")
    for f in fams:
        c_ = cv[pick[f]]; print(f"  {f:6s} P0 {onp.round(c_['pull_rms_P0'], 2).tolist()}\n  {'':6s} P2 {onp.round(c_['pull_rms_P2'], 2).tolist()}")
    out["cv"] = cv; out["rows"] = rows; json.dump(out, open(RES_D / f"heft_virial_best_k{KCUT:g}{HVT}{'_' + TP if TP != 'theta' else ''}.json", "w"), indent=1)
