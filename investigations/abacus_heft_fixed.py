"""SAMPLING_RESULTS 9.44: HEFT + FoG on the AbacusSummit HOD boxes at the TRUE phases: calibration, then Omega_m at fixed phases.

`build`: Abacus's own ICs -> whitened s at the fiducial Omega_m, held fixed while Omega_m moves (delta_L = S(Om) s, 9.16's convention), through the split forward
at OM_ABA_NODES; the 5 HEFT channels' Fourier modes at k <= 0.4 per node, per box (before the FoG kernel: the kernel is applied to the modes), and the targets.
`fit`: per HOD, (x, f_s, sigma_1) on the train boxes at k <= OM_ABA_KCAL (0.2, REALISTIC_HALO_MODEL 7.43-7.45), at the true Omega_m. "c_1 = 1" means what the record's bias tables mean
(REALISTIC_HALO_MODEL c_1' = c . m): a field of MEAN 1, i.e. centred operators with the matter channel's weight 1, g = G_1 + sum x_i (G_i - m_i G_1), x = (c_delta, c_d2, c_s2, c_lap). Forms:
mean1 = m_i(Om) at each Omega_m (the default); fixedc = m_i at the truth's node, c frozen (9.43's "absolute"); free = all five free, no mean constraint (comparison, held only).
Residual power P_e(k) from the train boxes; per held-out box, per k_max: the field likelihood chi^2(Om) = sum w |d - g|^2 V / P_e(k), and P0 + P2 with a noise-only covariance
(omega_pk_bias's), each with x held, and with x marginalised under the physical prior (field: analytically; P(k): adaptive Metropolis).

    python abacus_heft_fixed.py build             (GPU; env abacus_s3_pk_env.sh, OM_TRACER=heft OM_FS=0)    -> $PSCRATCH/hyppm_runs/abacus_heft_fixed_a<AMP>/
    python abacus_heft_fixed.py fit               (numpy)                                                   -> results/abacus_heft_fixed_a<AMP>.json
Env: OM_ABA_AMP (1.0177, the 12-box sigma_8 excess of Abacus's ICs through our radiation-free growth, 9.43).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp

MODE = sys.argv[1]
AMP = os.environ.get("OM_ABA_AMP", "1.0177")
OUT = Path(f"/pscratch/sd/c/cjacobus/hyppm_runs/abacus_heft_fixed_a{AMP}"); OUT.mkdir(exist_ok=True)
TRAIN, TEST = ["3000", "3002", "3004", "3007", "3011"], ["3001", "3003", "3005", "3009", "3012", "3013", "3014"]
KSAVE = 0.4; BOX, RES = 500.0, 256; V = BOX ** 3; OMT = 0.31522
NODES = onp.sort(onp.r_[onp.arange(0.22, 0.4201, 0.01), OMT])
log = lambda *a: print(*a, flush=True)


def grid():
    kf = 2 * onp.pi / BOX
    k1 = onp.fft.fftfreq(RES, 1.0 / RES) * kf; k3 = onp.fft.rfftfreq(RES, 1.0 / RES) * kf
    kx, ky, kz = onp.meshgrid(k1, k1, k3, indexing="ij")
    km = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    w = onp.full(km.shape, 2.0); w[..., 0] = 1.0; w[..., -1] = 1.0
    return km, kz, w


if MODE == "prep":                                     # 9.45: OM_DATA_FILE for the chains: `data` (T / mean), `s` (true whitened phases)
    sys.path.insert(0, str(Path(__file__).resolve().parent)); ph, hod = sys.argv[2], sys.argv[3]; sys.argv = sys.argv[:1]
    import omega_hmc_open as M
    import abacus_tracer_validation as AV
    assert M.A_END != 1.0 and M.OM_TRUE == OMT
    sv = onp.asarray(M.pack(OMT)["sqrt_var"]); c_ = M.build_cosmo(OMT).cosmo
    dL = AV.load_ic(ph) * float(c_.Dplus(1.0)) / float(c_.Dplus(0.01)) / float(AMP)
    s = onp.fft.irfftn(onp.where(sv > 0, onp.fft.rfftn(dL) / onp.where(sv > 0, sv, 1.0), 0.0), s=(RES,) * 3)
    T = onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/abacus_tracer_val/ph{ph}.npz")[f"T_{hod}"].astype(onp.float64); d = T / T.mean()
    onp.savez(OUT / f"data_ph{ph}_{hod}.npz", data=d, s=s)
    log(f"[prep] ph{ph} {hod}: ABSOLUTE data sigma {d.std():.3f} skew {((d - 1) ** 3).mean() / d.std() ** 3:+.2f} max {d.max():.0f}, n_gal {T.sum():.0f}; s mean {s.mean():+.1e} std {s.std():.4f}")
    sys.exit(0)

if MODE == "build":
    os.environ.setdefault("OM_BIAS_MARG", "1"); os.environ.setdefault("OM_LIK_GPYR", "2"); os.environ["OM_PARAM"] = "whitened"
    assert os.environ.get("OM_TRACER") == "heft" and float(os.environ.get("OM_FS", 1)) == 0.0, "OM_TRACER=heft OM_FS=0: the kernel is applied to the modes"
    sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.argv = sys.argv[:1]
    import jax
    import jax.numpy as jnp
    import omega_hmc_open as M
    import abacus_tracer_validation as AV
    from hyppm import calibration
    assert M.BOX == BOX and M.RES == RES and M.OM_TRUE == OMT and M.A_END != 1.0
    PO = M.Posterior()                                 # runs the absolute startup check
    t0 = time.time()
    km, kz, w = grid(); sel = (km > 0) & (km <= KSAVE); selj = jnp.asarray(sel)
    onp.savez(OUT / "meta.npz", k=km[sel], kz=kz[sel], w=w[sel], nodes=NODES)
    p0 = M.pack(OMT); sv = onp.asarray(p0["sqrt_var"]); c_ = M.build_cosmo(OMT).cosmo
    fac = float(c_.Dplus(1.0)) / float(c_.Dplus(0.01)) / float(AMP)
    modes = jax.jit(lambda G: jax.vmap(lambda g: jnp.fft.rfftn(g)[selj])(G) / RES ** 3)
    packs = [M.pack(float(o)) for o in NODES]
    for ph in TRAIN + TEST:
        dL = AV.load_ic(ph) * fac
        s8, s8e = float(calibration.sigma_R(dL, BOX, 8.0)), float(calibration.expected_sigma_R(p0["P"], BOX, 8.0))
        s = jnp.asarray(onp.fft.irfftn(onp.where(sv > 0, onp.fft.rfftn(dL) / onp.where(sv > 0, sv, 1.0), 0.0), s=M.SHAPE))
        O = onp.empty((len(NODES), 5, int(sel.sum())), onp.complex128); m = onp.empty((len(NODES), 5))
        for i, p in enumerate(packs):
            G = M.GALAXY_CH(s, p["sqrt_var"], p["vfac"], p["tab"])
            O[i], m[i] = onp.asarray(modes(G)), onp.asarray(jnp.mean(G, axis=(1, 2, 3)))
        z = onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/abacus_tracer_val/ph{ph}.npz")
        Td = {}; n = {}
        for hod in ("sat", "bgs"):
            T = z[f"T_{hod}"].astype(onp.float64); n[hod] = float(T.sum()); Td[hod] = (onp.fft.rfftn(T / T.mean() - 1.0) / RES ** 3)[sel]
        onp.savez(OUT / f"ph{ph}.npz", O=O, m=m, T_sat=Td["sat"], T_bgs=Td["bgs"], n_sat=n["sat"], n_bgs=n["bgs"], s8=s8, s8e=s8e)
        log(f"[build] ph{ph}: ABSOLUTE sigma_8(delta_L) {s8:.4f} vs band-limited {s8e:.4f}; channel means at the truth {onp.round(m[onp.argmin(abs(NODES - OMT))], 3)}  ({time.time() - t0:.0f}s)")
    log(f"[build] done ({time.time() - t0:.0f}s)")
    sys.exit(0)

# ============================================================================== fit (numpy)
from scipy.interpolate import CubicSpline  # noqa: E402

t0 = time.time()
meta = onp.load(OUT / "meta.npz"); k, kz, w = meta["k"], meta["kz"], meta["w"]
assert onp.allclose(meta["nodes"], NODES)
Z = {ph: dict(onp.load(OUT / f"ph{ph}.npz")) for ph in TRAIN + TEST}
it = int(onp.argmin(abs(NODES - OMT)))
kf = 2 * onp.pi / BOX; ed = kf * (0.5 + 2 * onp.arange(int((KSAVE / kf - 0.5) / 2) + 1)); kc = 0.5 * (ed[1:] + ed[:-1]); nb = len(kc)
ib = onp.digitize(k, ed) - 1; ok = (ib >= 0) & (ib < nb)
mu = kz / onp.where(k > 0, k, 1.0); L2 = 0.5 * (3 * mu ** 2 - 1)
cnt = onp.bincount(ib[ok], w[ok], nb); mL2 = onp.bincount(ib[ok], (w * L2)[ok], nb) / cnt; mL22 = onp.bincount(ib[ok], (w * L2 ** 2)[ok], nb) / cnt
SIGS = onp.array([0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20.]); FSS = onp.round(onp.arange(0.0, 0.61, 0.05), 3)
SD = onp.array([0.2, 0.1, 0.1, 0.5])                   # 9.30's physical widths on (c_delta, c_delta2, c_s2, c_lap)
KMAXS = (0.1, 0.15, 0.2, 0.3, 0.4)
KCAL = float(os.environ.get("OM_ABA_KCAL", 0.2))
BANDS = [(0.02, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4)]


def bin1(x):
    return onp.bincount(ib[ok], (w * x)[ok], nb) / cnt


def fog(fs, sg):
    return (1 - fs) + fs * onp.exp(-0.5 * (kz * sg) ** 2)


def split(ph, node, K, sel, form):
    """(t, H): g = t + x . H at this node, modes in `sel`, the FoG kernel applied."""
    G = Z[ph]["O"][node][:, sel] * K[sel]; m = Z[ph]["m"][it if form == "fixedc" else node]
    return G[0], G[1:] - (m[1:] / m[0])[:, None] * G[0]


def ols(hod, fs, sg, form, kmax=KCAL):
    """the train-box normal equations at the truth's node -> (x (4) or c (5, form free), residual sum)."""
    K = fog(fs, sg); s_ = k <= kmax; ws = w[s_]; n = 5 if form == "free" else 4; A = onp.zeros((n, n)); b = onp.zeros(n); tt = 0.0
    for ph in TRAIN:
        d = Z[ph][f"T_{hod}"][s_]
        if form == "free":
            H = Z[ph]["O"][it][:, s_] * K[s_]; r = d
        else:
            t_, H = split(ph, it, K, s_, form); r = d - t_
        A += ((H * ws) @ H.conj().T).real; b += ((H * ws) @ r.conj()).real; tt += (ws * abs(r) ** 2).sum()
    x = onp.linalg.solve(A, b)
    return x, tt - 2 * x @ b + x @ A @ x


def calibrate(hod, form):
    S = onp.array([[ols(hod, fs, sg, form)[1] for sg in SIGS] for fs in FSS])
    i, j = onp.unravel_index(onp.argmin(S), S.shape)
    return float(FSS[i]), float(SIGS[j]), ols(hod, FSS[i], SIGS[j], form)[0], S


def model(ph, node, K, x, form):
    if form == "free":
        return (x @ Z[ph]["O"][node]) * K
    t_, H = split(ph, node, K, onp.ones(len(k), bool), form)
    return t_ + x @ H


def gate(hod, x, K, Pe, form, boxes):
    """at the true ICs and Omega_m: P_data / (P_model + P_e) and r per band, mean over boxes."""
    out = []
    for ph in boxes:
        f = model(ph, it, K, x, form); d = Z[ph][f"T_{hod}"]
        Pm, Pd, Px = bin1(abs(f) ** 2) * V, bin1(abs(d) ** 2) * V, bin1((f * d.conj()).real) * V
        out.append([[float((Pd / (Pm + Pe))[(kc >= a) & (kc < b)].mean()), float((Px / onp.sqrt(Pm * Pd))[(kc >= a) & (kc < b)].mean())] for a, b in BANDS])
    return onp.array(out)


def post1d(chi2):
    """(mean, sd, argmin) of exp(-chi2 / 2), chi2 cubic-splined over the nodes (chi2 is smooth even where the posterior is narrower than the node spacing)."""
    fine = onp.linspace(NODES[0], NODES[-1], 8001); c_ = CubicSpline(NODES, chi2)(fine); p = onp.exp(-0.5 * (c_ - c_.min())); p /= onp.trapezoid(p, fine)
    m = onp.trapezoid(fine * p, fine)
    return float(m), float(onp.sqrt(onp.trapezoid((fine - m) ** 2 * p, fine))), float(fine[onp.argmin(c_)])


def field_like(ph, hod, K, x0, Pe_k, kmax, form):
    """chi^2(Om) held; -2 ln of the Gaussian marginal over x with the physical prior centred on x0 (not for form free); dof."""
    s_ = k <= kmax; ws = w[s_]; Wv = ws * V / Pe_k[s_]; d = Z[ph][f"T_{hod}"][s_]
    held = onp.empty(len(NODES)); marg = onp.full(len(NODES), onp.nan); xb = onp.full((len(NODES), 4), onp.nan); Si = 1.0 / SD ** 2
    for i in range(len(NODES)):
        if form == "free":
            H = Z[ph]["O"][i][:, s_] * K[s_]; r = d
        else:
            t_, H = split(ph, i, K, s_, form); r = d - t_
        A = ((H * Wv) @ H.conj().T).real; b = ((H * Wv) @ r.conj()).real; rr = float((Wv * abs(r) ** 2).sum())
        held[i] = rr - 2 * x0 @ b + x0 @ A @ x0
        if form != "free":
            Ap = A + onp.diag(Si); Bp = b + Si * x0; xh = onp.linalg.solve(Ap, Bp); xb[i] = xh
            marg[i] = rr + float((Si * x0 ** 2).sum()) - Bp @ xh + onp.linalg.slogdet(Ap)[1]
    return held, marg, xb, float(ws.sum())


def pk_like(ph, hod, K, x0, Pe, kmax, seed, form):
    """P0 + P2 at the true phases; noise-only covariance (omega_pk_bias), P_e the noise. Held: a grid; free: adaptive Metropolis over (Om, x), physical prior (not for form free)."""
    d = Z[ph][f"T_{hod}"]; use = kc <= kmax; Mi = cnt / 2.0
    X = onp.empty((len(NODES), 2, nb, 5, 5))
    for i in range(len(NODES)):
        G = Z[ph]["O"][i] * K
        for a in range(5):
            for b_ in range(a, 5):
                P_ = (G[a] * G[b_].conj()).real * V
                X[i, 0, :, a, b_] = X[i, 0, :, b_, a] = bin1(P_); X[i, 1, :, a, b_] = X[i, 1, :, b_, a] = 5 * bin1(P_ * L2)
    D0, D2 = bin1(abs(d) ** 2) * V, 5 * bin1(abs(d) ** 2 * V * L2)
    sp = CubicSpline(NODES, X, axis=0); spm = CubicSpline(NODES, Z[ph]["m"], axis=0); mf = Z[ph]["m"][it]

    def cvec(om, x):
        if form == "free":
            return x
        m = mf if form == "fixedc" else spm(om)
        return onp.r_[1.0 - (m[1:] / m[0]) @ x, x]
    cf = cvec(OMT, x0); Pf = onp.einsum("bij,i,j->b", sp(OMT)[0], cf, cf)
    v = 2 * Pf * Pe + Pe ** 2; c00, c22, c02 = v / Mi, 25 * v * mL22 / Mi, 5 * v * mL2 / Mi; det = c00 * c22 - c02 ** 2
    i00, i22, i02 = c22 / det, c00 / det, -c02 / det

    def chi(om, x):
        cc = cvec(om, x); P = onp.einsum("lbij,i,j->lb", sp(om), cc, cc)
        r0, r2 = D0 - Pe - P[0], D2 - 5 * Pe * mL2 - P[1]
        return float(((i00 * r0 ** 2 + i22 * r2 ** 2 + 2 * i02 * r0 * r2)[use]).sum())
    h = onp.array([chi(o, x0) for o in NODES]); held = post1d(h)
    out_ = dict(held=held[:2], chi2_fid=float(chi(OMT, x0)), dof=int(2 * use.sum()))
    if form == "free":
        return out_
    rng = onp.random.default_rng(seed); x = onp.r_[held[2], x0]
    f = lambda th: onp.inf if not (NODES[0] <= th[0] <= NODES[-1]) else 0.5 * chi(th[0], th[1:]) + 0.5 * (((th[1:] - x0) / SD) ** 2).sum()
    fx = f(x); C = onp.diag(onp.r_[0.005, 0.02 * onp.ones(4)] ** 2); NS = 16000; out = onp.empty((NS, 5))
    for t_ in range(NS):
        if t_ > 1000 and t_ % 250 == 0:
            C = onp.cov(out[t_ // 2:t_].T) * 2.38 ** 2 / 5 + 1e-12 * onp.eye(5)
        y = x + rng.multivariate_normal(onp.zeros(5), C); fy = f(y)
        if onp.log(rng.uniform()) < fx - fy:
            x, fx = y, fy
        out[t_] = x
    o_ = out[NS // 3:]
    out_.update(free=[float(o_[:, 0].mean()), float(o_[:, 0].std())], c_free=o_[:, 1:].mean(0).tolist())
    return out_


if __name__ == "__main__":
    res = dict(amp=float(AMP), kcal=KCAL, om_true=OMT, nodes=NODES.tolist(), test=TEST, train=TRAIN, hods={})
    for hod in ("sat", "bgs"):
        r = dict(); shot = V / onp.mean([float(Z[ph][f"n_{hod}"]) for ph in TRAIN]); forms = {}
        for form in ("mean1", "free"):
            fs, sg, x, S = calibrate(hod, form); K = fog(fs, sg)
            Pt = sum(bin1(abs(Z[ph][f"T_{hod}"] - model(ph, it, K, x, form)) ** 2) for ph in TRAIN) / len(TRAIN) * V
            g = gate(hod, x, K, Pt, form, TEST)
            forms[form] = dict(x=x, fs=fs, sg=sg, K=K, Pt=Pt)
            prof = S.min(0) - S.min()                  # the residual's profile in sigma_1 (normalised modes, per unit P_e): how well the data locate it
            log(f"[fit] {hod} {form}: coefficients {onp.round(x, 4)} f_s {fs} sigma_1 {sg}; c . m at the truth {(1.0 if form == 'mean1' else x @ Z[TRAIN[0]]['m'][it]):.3f}; 2 dchi2 profile vs sigma_1 {SIGS.tolist()}: {onp.round(prof * V / Pt[kc <= KCAL].mean(), 0).tolist()}")
            log(f"[fit] {hod} {form}: P_e / P_shot at k {onp.round(kc[::3], 3)}: {onp.round(Pt[::3] / shot, 2)}")
            log(f"[fit] {hod} {form} GATE held-out, true ICs: " + "; ".join(f"k {a:.2f}-{b:.2f}: P_d/(P_m+P_e) {g.mean(0)[i, 0]:.3f} r {g.mean(0)[i, 1]:.3f}" for i, (a, b) in enumerate(BANDS)))
        F = forms["mean1"]; forms["fixedc"] = dict(F)
        r.update({f: dict(x=forms[f]["x"].tolist(), fs=forms[f]["fs"], sigma=forms[f]["sg"], Pe=forms[f]["Pt"].tolist()) for f in ("mean1", "free")}, kc=kc.tolist(), shot=shot, rows={})
        for km_ in KMAXS:
            for form in ("mean1", "fixedc", "free"):
                Fm = forms[form]; Pe_k = onp.interp(k, kc, Fm["Pt"]); rows = {}
                for b_i, ph in enumerate(TEST):
                    h, ma, xb, dof = field_like(ph, hod, Fm["K"], Fm["x"], Pe_k, km_, form)
                    rows[ph] = dict(field_held=post1d(h)[:2], chi2_fid=float(h[it]), dof=dof, pk=pk_like(ph, hod, Fm["K"], Fm["x"], Fm["Pt"], km_, 100 + b_i, form))
                    if form != "free":
                        rows[ph].update(field_marg=post1d(ma)[:2], x_marg_at_truth=xb[it].tolist())
                r["rows"][f"{km_}_{form}"] = rows
                keys = [("field held", lambda v: v["field_held"]), ("P(k) held", lambda v: v["pk"]["held"])]
                if form != "free":
                    keys += [("field marg", lambda v: v["field_marg"]), ("P(k) free", lambda v: v["pk"]["free"])]
                for lab, f_ in keys:
                    a_ = onp.array([f_(rows[p]) for p in TEST]); z_ = (a_[:, 0] - OMT) / a_[:, 1]
                    log(f"[fit] {hod} {form} k_max {km_}: {lab:10s} Om {a_[:, 0].mean():.4f} +- {a_[:, 0].std(ddof=1) / onp.sqrt(len(a_)):.4f}; posterior sd {a_[:, 1].mean():.4f}, scatter {a_[:, 0].std(ddof=1):.4f}, rms z {onp.sqrt((z_ ** 2).mean()):.1f} | " + " ".join(f"{v:.3f}" for v in a_[:, 0]))
                log(f"[fit] {hod} {form} k_max {km_}: field chi^2 at the truth / dof {onp.mean([rows[p]['chi2_fid'] for p in TEST]) / dof:.3f} (dof {dof:.0f})  ({time.time() - t0:.0f}s)")
        res["hods"][hod] = r
    Path(f"/global/u1/c/cjacobus/LocalPM/results/abacus_heft_fixed_a{AMP}.json").write_text(json.dumps(res, indent=1, default=float))
    log(f"[fit] done ({time.time() - t0:.0f}s)")
