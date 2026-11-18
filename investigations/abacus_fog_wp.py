"""Gamma-mixture (W_p) FoG kernels vs the Gaussian mixture, and the line-of-sight anisotropy of the residual, on the
cached 7.5 AbacusSummit boxes -- the two field-level tests Chen & Aviles (arXiv:2609.35757, "Can Fingers of God be
Resummed?") call for and do not have. Read 2026-10-30; REALISTIC_HALO_MODEL.md records the outcome.

Protocol = `abacus_fog_forward.py` (7.20): the 5 HEFT operators of the cached boxes (true Abacus ICs -> BullFrog PM ->
redshift space along z, z = 0.2), one LOS kernel K(lambda), lambda = k_par, on the COMBINED HEFT field (plane-parallel,
Fourier -- validation only), the 5 coefficients profiled at every kernel parameter, kernel parameters fit on the TRAIN
boxes at k <= K_FIT, everything scored on the 4 TEST boxes (shell sums pooled first, then ratios). Kernels:

    gauss   K = (1 - f_s) + f_s exp(-lambda^2 sigma^2 / 2)                     7.20's mixture, 2 parameters
    wp      K = (1 + lambda^2 sigma_eff^2 / (2 p))^(-p)                         paper Eq. 45: the HOD's velocity-variance
                                                                                S = sigma_u^2 Gamma-distributed over mass,
                                                                                sigma_eff^2 = <S>, 2 parameters
    wp_hod  wp with p = f_sat / (R_s - f_sat), R_s = 2 (paper, App. A.2), f_sat the HOD's own  -> 1 parameter
    gamma   K = (1 - f_s) + f_s (1 + lambda^2 sigma_s^2 / (2 p_s))^(-p_s)       explicit central spike + Gamma satellites,
                                                                                3 parameters (p_s = 1/2: Lorentzian)

The kernel depends on k_par only and k_par = 2 pi j / L takes 129 values on the rfft grid, so the train Gram matrices and
cross vectors are binned by j once and every kernel evaluation is a 129-term sum: grids + Nelder-Mead refinement are free.

Test 2: the residual r = T - model on the test boxes, P_err(k, mu) / P_shot in k shells x mu bins, and the paper's
stochastic form P_err / P_shot - 1 = b0 + b2 k^2 + a01 (k mu)^2 fitted over k <= 0.4 (pooled, and per box for the scatter).
Halo exclusion predicts a01 > 0 for sub-Poisson samples.

    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python abacus_fog_wp.py   -> results/abacus_fog_wp.json, results/abacus_fog_wp.out,
                                                                           figures/abacus_fog_wp_{kernels,aniso}.png
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import abacus_tracer_validation as AV  # noqa: E402
import abacus_fog_forward as FF        # noqa: E402

TRAIN = FF.TRAIN
TESTS = ["3001", "3003", "3005", "3009"]
K_FIT = float(os.environ.get("FW_KFIT", 0.4))
K_ANI = 0.4
HEFT = FF.HEFT
RES, BOX, DX = AV.RES, AV.BOX, AV.DX
DK = 2 * onp.pi / BOX
NJ = RES // 2 + 1
MU_EDGES = onp.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0 + 1e-9])
FIG_DIR = Path(__file__).resolve().parents[1] / "figures"
log = AV.log
R_S = 2.0                                          # paper: R_s - 1 ~ 1 for the satellites' variance distribution


# ------------------------------------------------------------------ kernels (lambda = k_par)
def k_gauss(lam, fs, sg):
    return (1.0 - fs) + fs * onp.exp(-0.5 * (lam * sg) ** 2)


def k_wp(lam, sg, p):
    return (1.0 + 0.5 * (lam * sg) ** 2 / p) ** (-p)


def k_gamma(lam, fs, sg, p):
    return (1.0 - fs) + fs * k_wp(lam, sg, p)


FAMILIES = {
    # name: (kernel(lam, *theta), parameter names, grid, transform from unconstrained u -> theta, inverse)
    "gauss": (k_gauss, ("f_s", "sigma"), [FF.FSATS, FF.SIGMAS]),
    "wp": (k_wp, ("sigma_eff", "p"), [onp.geomspace(0.25, 16.0, 37),
                                      onp.array([0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10])]),
    "gamma": (k_gamma, ("f_s", "sigma_s", "p_s"), [onp.round(onp.arange(0.05, 0.81, 0.05), 3), FF.SIGMAS,
                                                   onp.array([0.1, 0.2, 0.35, 0.5, 0.75, 1, 2, 5])]),
}


def to_u(name, th):
    th = onp.asarray(th, float)
    if name == "gauss" or name == "gamma":
        fs = onp.clip(th[0], 1e-4, 1 - 1e-4)
        return onp.r_[onp.log(fs / (1 - fs)), onp.log(th[1:])]
    return onp.log(th)


def from_u(name, u):
    u = onp.asarray(u, float)
    if name == "gauss" or name == "gamma":
        return onp.r_[1.0 / (1.0 + onp.exp(-u[0])), onp.exp(u[1:])]
    return onp.exp(u)


# ------------------------------------------------------------------ binned train statistics
def binned_train(F, t):
    """Gram (5, 5, NJ), cross (5, NJ) and |T|^2 (NJ,) of the HEFT modes at k <= K_FIT, binned by the k_par index j."""
    w = F["_w"] * (F["_k"] <= K_FIT)
    jz = onp.rint(F["_kpar"] / DK).astype(int)
    O = [F[n] for n in HEFT]
    G = onp.zeros((5, 5, NJ))
    X = onp.zeros((5, NJ))
    for i in range(5):
        X[i] = onp.bincount(jz, w * (O[i] * F[t].conj()).real, NJ)
        for j in range(i, 5):
            G[i, j] = G[j, i] = onp.bincount(jz, w * (O[i] * O[j].conj()).real, NJ)
    TT = onp.bincount(jz, w * abs(F[t]) ** 2, NJ)
    return G, X, TT


def profiled(stats, K):
    """K (NJ,) kernel on the k_par grid -> (coefficients, train chi^2) with the 5 HEFT coefficients profiled."""
    G, X, TT = stats
    A = onp.einsum("ijn,n->ij", G, K ** 2)
    b = onp.einsum("in,n->i", X, K)
    c = onp.linalg.solve(A + 1e-10 * onp.trace(A) / 5 * onp.eye(5), b)
    return c, float(TT.sum() - c @ b)


def profiled_split(stats, Ks):
    """operator-dependent damping (the paper's leading response term): model = sum_i a_i O_i + sum_i b_i W_s(lambda) O_i,
    W_s the satellite Gaussian on the k_par grid; 10 coefficients profiled. Returns (a, b, chi2)."""
    G, X, TT = stats
    G00 = onp.einsum("ijn->ij", G)
    G01 = onp.einsum("ijn,n->ij", G, Ks)
    G11 = onp.einsum("ijn,n->ij", G, Ks ** 2)
    A = onp.block([[G00, G01], [G01, G11]])
    b = onp.r_[X.sum(1), onp.einsum("in,n->i", X, Ks)]
    c = onp.linalg.solve(A + 1e-10 * onp.trace(A) / 10 * onp.eye(10), b)
    return c[:5], c[5:], float(TT.sum() - c @ b)


def fit_split(stats, lam_j):
    sg_grid = FF.SIGMAS
    chi = onp.array([profiled_split(stats, onp.exp(-0.5 * (lam_j * sg) ** 2))[2] for sg in sg_grid])
    sg0 = float(sg_grid[onp.argmin(chi)])
    f = lambda u: profiled_split(stats, onp.exp(-0.5 * (lam_j * onp.exp(u[0])) ** 2))[2]
    r = minimize(f, [onp.log(sg0)], method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-9))
    sg = float(onp.exp(r.x[0]))
    a, b, chi2 = profiled_split(stats, onp.exp(-0.5 * (lam_j * sg) ** 2))
    Ws = lambda lam: onp.exp(-0.5 * (lam * sg) ** 2)
    return dict(params=dict(sigma_s=sg), chi2=chi2, chi2_grid=float(chi.min()), coef=onp.r_[a, b].tolist(),
                coef_a=a.tolist(), coef_b=b.tolist(), damp_frac=(b / (a + b)).tolist(),
                model=lambda F: sum(ai * F[n] for ai, n in zip(a, HEFT)) + Ws(F["_kpar"]) * sum(bi * F[n] for bi, n in zip(b, HEFT)),
                kernel_i=lambda lam, i: (a[i] + b[i] * Ws(lam)) / (a[i] + b[i]))


def fit_family(name, stats, lam_j, fixed=None):
    kern, pnames, grids = FAMILIES[name]
    if fixed is not None:                                   # wp with p held: 1-d grid in sigma_eff
        grids = [grids[0]]
        kern_ = lambda lam, sg: kern(lam, sg, fixed)
        pnames = pnames[:1]
    else:
        kern_ = kern
    mesh = onp.meshgrid(*grids, indexing="ij")
    chi = onp.empty(mesh[0].shape)
    for idx in onp.ndindex(*mesh[0].shape):
        th = [m[idx] for m in mesh]
        chi[idx] = profiled(stats, kern_(lam_j, *th))[1]
    i0 = onp.unravel_index(onp.argmin(chi), chi.shape)
    th0 = onp.array([m[i0] for m in mesh])
    # continuous refinement in unconstrained coordinates
    nm_ = name if fixed is None else "wp"
    f = lambda u: profiled(stats, kern_(lam_j, *from_u(nm_, u)))[1]
    r = minimize(f, to_u(nm_, th0), method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-9, maxiter=4000))
    th = from_u(nm_, r.x)
    c, chi2 = profiled(stats, kern_(lam_j, *th))
    kernel = lambda lam: kern_(lam, *th)
    return dict(params=dict(zip(pnames, [float(v) for v in th])), grid_best=dict(zip(pnames, [float(v) for v in th0])),
                chi2=chi2, chi2_grid=float(chi[i0]), coef=c.tolist(), kernel=kernel,
                model=lambda F: kernel(F["_kpar"]) * sum(ci * F[n] for ci, n in zip(c, HEFT)))


# ------------------------------------------------------------------ test-box scoring and the anisotropy of the residual
def aniso(F, t, mdl):
    r = F[t] - mdl
    ps = F["_cic"] / F[t + "_N"]
    y = abs(r) ** 2 / ps
    k, mu, w = F["_k"], F["_kpar"] / onp.maximum(F["_k"], 1e-12), F["_w"]
    ib = onp.digitize(k, AV.EDGES) - 1
    im = onp.digitize(mu, MU_EDGES) - 1
    ok = (ib >= 0) & (ib < len(AV.EDGES) - 1) & (im >= 0) & (im < len(MU_EDGES) - 1)
    flat = ib[ok] * (len(MU_EDGES) - 1) + im[ok]
    nb = (len(AV.EDGES) - 1) * (len(MU_EDGES) - 1)
    Pe = onp.bincount(flat, (w * abs(r) ** 2)[ok], nb).reshape(len(AV.EDGES) - 1, -1)
    Ps = onp.bincount(flat, (w * ps)[ok], nb).reshape(len(AV.EDGES) - 1, -1)
    # the paper's stochastic form over k <= K_ANI: y - 1 = b0 + b2 k^2 + a01 (k mu)^2, weighted least squares
    s = k <= K_ANI
    D = onp.stack([onp.ones(s.sum()), k[s] ** 2, (k[s] * mu[s]) ** 2], 1)
    A = (D * w[s, None]).T @ D
    b = (D * w[s, None]).T @ (y[s] - 1.0)
    # per-shell mu^2 slope: y = c0 + c1 mu^2 within each shell
    sh = []
    for ish in range(len(AV.EDGES) - 1):
        m = ib == ish
        if m.sum() < 20:
            sh.append([onp.nan, onp.nan])
            continue
        Dm = onp.stack([onp.ones(m.sum()), mu[m] ** 2], 1)
        sh.append(onp.linalg.solve((Dm * w[m, None]).T @ Dm, (Dm * w[m, None]).T @ y[m]).tolist())
    return dict(Pe=Pe, Ps=Ps, A=A, b=b, shell_mu2=onp.array(sh))


def main():
    t0 = time.time()
    FIG_DIR.mkdir(exist_ok=True)
    lam_j = onp.arange(NJ) * DK
    log(f"[wp] train {TRAIN} test {TESTS}; K_FIT {K_FIT}; kernel families {list(FAMILIES)} + wp_hod")
    tr = [FF.fourier_box(ph, HEFT, K_FIT) for ph in TRAIN]
    te = {ph: FF.fourier_box(ph, HEFT, 0.8) for ph in TESTS}
    for ph, F in list(zip(TRAIN, tr)) + list(te.items()):
        mt = F["_meta"]
        assert 0.85 < mt["sigma8"] / mt["sigma8_expected"] < 1.15 and mt["skew"] > mt["skew_floor"], ph
    log(f"[wp] modes loaded; absolute checks pass on all 9 boxes  ({time.time() - t0:.0f}s)")
    rec = dict(train=TRAIN, test=TESTS, K_FIT=K_FIT, K_ANI=K_ANI, edges=AV.EDGES.tolist(), mu_edges=MU_EDGES.tolist(),
               R_s=R_S, targets={})
    for tk in ("bgs", "sat"):
        t = "T_" + tk
        stats = [binned_train(F, t) for F in tr]
        stats = tuple(sum(s[i] for s in stats) for i in range(3))
        fsat = float(onp.mean([F["_meta"]["hod_" + tk]["f_sat"] for F in tr]))
        p_hod = fsat / (R_S - fsat)
        c0, chi0 = profiled(stats, onp.ones(NJ))
        fits = {"HEFT": dict(params={}, chi2=chi0, coef=c0.tolist(), kernel=lambda lam: onp.ones_like(lam),
                             model=lambda F, c0=c0: sum(ci * F[n] for ci, n in zip(c0, HEFT)))}
        for name in FAMILIES:
            fits[name] = fit_family(name, stats, lam_j)
        fits["wp_hod"] = fit_family("wp", stats, lam_j, fixed=p_hod)
        fits["wp_hod"]["params"]["p"] = p_hod
        fits["split"] = fit_split(stats, lam_j)
        log(f"[wp] {tk} split: per-operator damped fraction b_i/(a_i+b_i) " + " ".join(f"{n[2:]} {v:+.3f}" for n, v in zip(HEFT, fits['split']['damp_frac'])))
        out = dict(f_sat_hod=fsat, p_hod=p_hod, models={})
        log(f"[wp] {tk}: HOD f_sat {fsat:.3f} -> p_hod {p_hod:.3f}; train chi2 (no FoG) {chi0:.6e}")
        for name, fz in fits.items():
            # score on the test boxes: shell sums pooled, anisotropy pooled
            sums = None
            A = onp.zeros((3, 3))
            b = onp.zeros(3)
            a01_box = []
            shell_mu2 = []
            band = dict(all=[0.0, 0.0], lo=[0.0, 0.0], hi=[0.0, 0.0])
            for ph, F in te.items():
                mdl = fz["model"](F)
                sc = FF.score(F, t, mdl)
                s_ = {k: onp.array(v) for k, v in sc["sums"].items()}
                sums = s_ if sums is None else {k: sums[k] + s_[k] for k in sums}
                an = aniso(F, t, mdl)
                A += an["A"]; b += an["b"]
                a01_box.append(onp.linalg.solve(an["A"], an["b"]).tolist())
                shell_mu2.append(an["shell_mu2"])
                if "Pe_mu" not in fz:
                    fz["Pe_mu"], fz["Ps_mu"] = an["Pe"].copy(), an["Ps"].copy()
                else:
                    fz["Pe_mu"] += an["Pe"]; fz["Ps_mu"] += an["Ps"]
            stoch = onp.linalg.solve(A, b)
            a01_box = onp.array(a01_box)
            r = sums["X"] / onp.sqrt(sums["Pt"] * sums["Pm"])
            pe = sums["Pe"] / sums["Ps"]
            with onp.errstate(divide="ignore", invalid="ignore"):
                km = fz["Pe_mu"] / fz["Ps_mu"]
            m = dict(params=fz["params"], train_chi2=fz["chi2"], train_chi2_rel_noFoG=fz["chi2"] / chi0,
                     coef=fz["coef"], r=r.tolist(), Perr_over_Pshot=pe.tolist(),
                     Perr_over_Pshot_kmu=onp.nan_to_num(km).tolist(),
                     **({"damp_frac": fz["damp_frac"], "coef_a": fz["coef_a"], "coef_b": fz["coef_b"]} if name == "split" else {}),
                     stoch_fit=dict(b0=float(stoch[0]), b2=float(stoch[1]), a01=float(stoch[2]),
                                    a01_boxes=a01_box[:, 2].tolist(), a01_err=float(a01_box[:, 2].std(ddof=1) / 2)),
                     shell_mu2_slope=onp.nanmean(onp.array(shell_mu2), 0).tolist())
            out["models"][name] = m
            pstr = " ".join(f"{k} {v:.3f}" for k, v in fz["params"].items())
            log(f"[wp] {tk} {name:7s} [{pstr}] train chi2/noFoG {m['train_chi2_rel_noFoG']:.5f}; test pooled "
                f"P_err/P_shot " + " ".join(f"{v:.3f}" for v in pe) + "\n" + " " * 18 + "r(k) "
                + " ".join(f"{v:.3f}" for v in r) + f"\n{'':18s}stoch fit k<={K_ANI}: b0 {stoch[0]:+.3f} b2 {stoch[1]:+.3f} "
                f"a01 {stoch[2]:+.3f} +- {m['stoch_fit']['a01_err']:.3f} (boxes " + " ".join(f"{v:+.2f}" for v in a01_box[:, 2]) + ")")
            for ish in range(4, 10):
                log(f"{'':18s}k {AV.EDGES[ish]:.2f}-{AV.EDGES[ish + 1]:.2f}: P_err/P_shot by mu bin "
                    + " ".join(f"{v:.3f}" for v in km[ish]) + f"  (mu^2 slope {m['shell_mu2_slope'][ish][1]:+.3f})")
        rec["targets"][tk] = out
    (AV.RES_DIR / "abacus_fog_wp.json").write_text(json.dumps(rec, indent=1))
    figures(rec)
    log(f"[wp] done ({time.time() - t0:.0f}s)")


# ------------------------------------------------------------------ figures (categorical palette: the repo's house order)
COLS = {"HEFT": "#52514e", "gauss": "#2a78d6", "wp": "#eb6834", "wp_hod": "#1baf7a", "gamma": "#eda100", "split": "#e87ba4"}
LABEL = {"HEFT": "HEFT, no FoG", "gauss": "Gaussian mixture (7.20)", "wp": "W_p, Gamma over mass (paper)",
         "wp_hod": "W_p with p from the HOD f_sat", "gamma": "central + Gamma satellites",
         "split": "per-operator damping (paper's response term)"}


def figures(rec):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c3c2b7",
                         "grid.color": "#e1e0d9", "font.size": 9})
    ed = onp.array(rec["edges"])
    kc = onp.sqrt(ed[:-1] * ed[1:])
    lam = onp.linspace(0, 0.8, 200)
    fig, ax = plt.subplots(3, 2, figsize=(11, 11))
    for c, tk in enumerate(("bgs", "sat")):
        d = rec["targets"][tk]
        for name, m in d["models"].items():
            if name == "HEFT":
                continue
            if name == "split":
                sg = m["params"]["sigma_s"]
                for i, (ls, nm) in enumerate(((":", "1"), ("--", "delta"))):
                    a_, b_ = m["coef_a"][i], m["coef_b"][i]
                    ax[0, c].plot(lam, (a_ + b_ * onp.exp(-0.5 * (lam * sg) ** 2)) / (a_ + b_), ls, color=COLS[name], lw=2,
                                  label=f"per-operator damping: O_{nm} effective K (sigma_s {sg:.1f}, damped {m['damp_frac'][i]:+.2f})")
                continue
            kern = FAMILIES[name if name != "wp_hod" else "wp"][0]
            K = kern(lam, *[m["params"][k] for k in FAMILIES[name if name != "wp_hod" else "wp"][1]])
            ax[0, c].plot(lam, K, color=COLS[name], lw=2, label=f"{LABEL[name]}: " + ", ".join(f"{k} {v:.2f}" for k, v in m["params"].items()))
        ax[0, c].set(title=f"{tk} HOD (f_sat {d['f_sat_hod']:.2f}): fitted mean-field kernel K(k_par)", xlabel="k_par [h/Mpc]",
                     ylabel="K", ylim=(0, 1.02))
        ax[0, c].legend(frameon=False, fontsize=7.5)
        base = onp.array(d["models"]["HEFT"]["Perr_over_Pshot"])
        for name, m in d["models"].items():
            ax[1, c].semilogx(kc, onp.array(m["Perr_over_Pshot"]) / base, "-o", ms=4, lw=2, color=COLS[name], label=LABEL[name])
        ax[1, c].axhline(1, color="#c3c2b7", lw=1)
        ax[1, c].axvline(rec["K_FIT"], color="#e1e0d9", lw=1, ls="--")
        ax[1, c].set(xlabel="k [h/Mpc]", ylabel="P_err / P_err(no FoG)", title="test boxes pooled: residual power vs no FoG")
        ax[1, c].legend(frameon=False, fontsize=7.5)
        for name, m in d["models"].items():
            ax[2, c].semilogx(kc, m["r"], "-o", ms=4, lw=2, color=COLS[name], label=LABEL[name])
        ax[2, c].set(xlabel="k [h/Mpc]", ylabel="r(k) model vs data", title="test boxes pooled: cross-correlation")
        ax[2, c].legend(frameon=False, fontsize=7.5)
    fig.suptitle(f"AbacusSummit z = 0.2 redshift space, true ICs: HEFT x one LOS kernel; coefficients and kernel fit on "
                 f"{len(rec['train'])} train boxes at k <= {rec['K_FIT']}, scored on {len(rec['test'])} test boxes", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "abacus_fog_wp_kernels.png", dpi=140)
    plt.close(fig)
    # anisotropy of the residual: P_err(k, mu) / P_shot vs mu^2 per k shell, for no FoG and for W_p
    ramp = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]          # ordinal in k (sequential blue ramp)
    mu_c = 0.5 * (onp.array(rec["mu_edges"][:-1]) + onp.array(rec["mu_edges"][1:]))
    rows = ("HEFT", "gauss", "split")
    fig, ax = plt.subplots(len(rows), 2, figsize=(11, 3.6 * len(rows)), sharey="col", sharex=True)
    handles = None
    for c, tk in enumerate(("bgs", "sat")):
        d = rec["targets"][tk]
        for r_, name in enumerate(rows):
            m = d["models"][name]
            km = onp.array(m["Perr_over_Pshot_kmu"])
            hs = []
            for i, ish in enumerate(range(4, 9)):
                hs += ax[r_, c].plot(mu_c ** 2, km[ish], "-o", ms=4, lw=2, color=ramp[i], label=f"k {ed[ish]:.2f}-{ed[ish + 1]:.2f}")
            handles = handles or hs
            sf = m["stoch_fit"]
            ax[r_, c].set_title(f"{tk}: {LABEL[name]}\na01 = {sf['a01']:+.2f} +- {sf['a01_err']:.2f}   (b0 {sf['b0']:+.2f}, "
                                f"b2 {sf['b2']:+.2f})", fontsize=9)
            ax[r_, c].set(ylabel="P_err / P_shot")
        ax[-1, c].set(xlabel="mu^2 = (k_par / k)^2")
    fig.legend(handles, [h.get_label() for h in handles], loc="lower center", ncol=5, frameon=False, fontsize=8)
    fig.suptitle("Residual (data - model) power on the 4 test boxes by k shell and |mu|: a positive slope in mu^2 is the\n"
                 "anisotropic stochastic term a01 (k mu)^2 of arXiv:2609.35757 (fit over k <= 0.4 with 1 + b0 + b2 k^2 + a01 (k mu)^2)",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(FIG_DIR / "abacus_fog_wp_aniso.png", dpi=140)
    plt.close(fig)
    log(f"[wp] -> {FIG_DIR / 'abacus_fog_wp_kernels.png'}, {FIG_DIR / 'abacus_fog_wp_aniso.png'}")


if __name__ == "__main__":
    main()
