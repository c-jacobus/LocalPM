"""SAMPLING_RESULTS 9.91: the field level WITHOUT known phases on held-out boxes (user, 2026-11-06: "work now on doing the same for the field level
without known phases"). Free-phase chains = cosmo3.py run (joint HMC on phases + theta, truth-free WF-CR start at Omega_m 0.27, anneal, potential-
width HEFT, 1x; slurm/cosmo3_sbc_freephase_1node.sbatch, tags sbc_heftthr_ph{b}). Burn-in: the low-k Stein gate (running mean of band 0 within
FP_TOL of 1 over FP_WIN trajectories) and at least FP_MINBURN trajectories. Uncertainty of the chain mean by batch means (tau, ESS).

Calibration variants: raw; and the FIXED-PHASE parameter calibration TRANSFERRED (delta, C_extra of 9.88's plain leave-one-out Laplace set,
excluding the target): it is an assumption that the model-error part carries over (the free-phase posterior already holds the phase variance,
which the fixed-phase H^-1 lacks); the training boxes run free-phase too, to test it. Corner per held-out box: free phases raw / transferred-
calibrated, fixed-phase field calibrated (9.85 / 9.88), P0+P2 calibrated (9.90).
    python plot_cosmo3_free_heldout.py   -> figures/cosmo3_free_heldout{,_ph*}.{png,pdf}, results/cosmo3_free_heldout.json"""
import glob, json, os, re, sys
from pathlib import Path
import numpy as np
from scipy.interpolate import make_interp_spline
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm.plotting.corner import corner   # noqa: E402
import matplotlib.pyplot as plt            # noqa: E402
ROOT = Path(__file__).resolve().parents[1]; RR = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); R = RR / "cosmo3_dm"
CT = np.load(RR / "cosmo3_pk_sat/camb_table_cb.npz"); sp = make_interp_spline(CT["W"], np.log(CT["s8"]), axis=0, k=3)
s8 = lambda t: float(np.exp(make_interp_spline(CT["H"], sp(t[0]), axis=0, k=3)(t[2]))) * np.exp(0.5 * (t[1] - np.log(2.083e-9 * 1e10)))
tru = np.array([0.14303, 3.03665, 0.6736]); TR = np.array([tru[0] / tru[2] ** 2, s8(tru), tru[2]]); rng = np.random.default_rng(5)
HELD = ["3001", "3005", "3013", "3020", "3031"]; NM = ("Omega_m", "sigma_8", "h")
MINB, WIN, TOL, BATCH = int(os.environ.get("FP_MINBURN", 250)), int(os.environ.get("FP_WIN", 50)), float(os.environ.get("FP_TOL", 0.15)), int(os.environ.get("FP_BATCH", 50))


def X_of(th, nmax=4000):
    th = th[rng.choice(len(th), min(nmax, len(th)), replace=len(th) < nmax)] if len(th) > nmax else th
    return np.c_[th[:, 0] / th[:, 2] ** 2, [s8(t) for t in th], th[:, 2]]


def cc(S, Hi):
    S = np.array(S); C1 = np.cov(S.T); w, V = np.linalg.eigh(C1 - np.mean(Hi, 0)); return S.mean(0), (V * np.maximum(w, 0)) @ V.T + C1 / len(S), len(S)


def calib_field(tag, exclude):
    S, Hi = [], []
    for f in sorted(glob.glob(str(R / f"laplace_ph*_{tag}.npz"))):
        b = re.search(r"laplace_ph(\d+)_", f).group(1); z = np.load(f); w_ = np.linalg.eigvalsh(z["H"])
        if b in exclude or not np.all(w_ > 0) or not np.any(z["shift"] != 0) or w_.min() / w_.max() < 1e-4:
            continue
        S.append(z["shift"]); Hi.append(np.linalg.inv(z["H"]))
    return cc(S, Hi)


def apply(th, dl, Ce, rep=2):
    return np.repeat(th, rep, 0) - dl + rng.multivariate_normal(np.zeros(3), Ce + 1e-30 * np.eye(3), rep * len(th))


def bm(x):
    nb = len(x) // BATCH
    if nb < 2:
        return np.nan, np.nan
    m = x[:nb * BATCH].reshape(nb, BATCH).mean(1); e = m.std(ddof=1) / np.sqrt(nb); v = x.var(ddof=1); return e, (e ** 2 * len(x) / v if v > 0 else np.nan)


def load_free(b):
    f = RR / f"cosmo3_sbc_heftthr_ph{b}/chain0/state.npz"
    if not f.exists():
        return None
    h = json.loads(str(np.load(f, allow_pickle=True)["hist"])); h = [x for x in h if not x.get("held")]
    if len(h) < MINB + 2 * BATCH:
        return dict(n=len(h), status="short")
    S0 = np.array([x["stein"][0] for x in h]); run = np.convolve(S0, np.ones(WIN) / WIN, mode="valid"); ok = np.where(np.abs(run - 1) < TOL)[0]
    burn = max(MINB, int(ok[0] + WIN)) if len(ok) else None
    if burn is None or len(h) - burn < 2 * BATCH:
        return dict(n=len(h), status="not equilibrated")
    th = np.array([x["th"] for x in h[burn:]]); X = np.c_[th[:, 0] / th[:, 2] ** 2, [x["s8"] for x in h[burn:]], th[:, 2]]
    err_tau = [bm(X[:, i]) for i in range(3)]
    return dict(n=len(h), burn=burn, used=len(th), th=th, X=X, err=[e for e, _ in err_tau], tau=[t for _, t in err_tau], status="ok")


PLAIN = "heftthr_abacus_k0.3_heftthr30_plainloo"
FIX = {"3001": ("chain_heftthr_abacus_k0.3_heftthr30_plain_ph3001.npz", PLAIN), "3013": ("chain_heftthr_abacus_k0.3_heftthr30_field30loo.npz", "heftthr_abacus_k0.3_heftthr30_loo30")}
for b in ("3005", "3020", "3031"):
    FIX[b] = (f"chain_heftthr_abacus_k0.3_heftthr30_field30loo_ph{b}.npz", "heftthr_abacus_k0.3_heftthr30_loo30")
PK = json.load(open(ROOT / "results/cosmo3_gal_pkcomp_wide.json"))
out = {}; pngs = []
boxes = sorted({re.search(r"_ph(\d+)$", str(p.parent.parent)).group(1) for p in RR.glob("cosmo3_sbc_heftthr_ph*/chain0/state.npz")})
for b in boxes:
    F = load_free(b); rec = {k: v for k, v in (F or {}).items() if k not in ("th", "X")}
    if not F or F["status"] != "ok":
        print(f"ph{b}: {rec}"); out[b] = rec; continue
    dl, Ce, n = calib_field(PLAIN, {"3001", b}); Xc = X_of(apply(F["th"], dl, Ce))
    for name, X in (("free phases, raw", F["X"]), ("free phases, fixed-phase calibration transferred", Xc)):
        m, s_ = X.mean(0), X.std(0); rec[name] = dict(mean=m.tolist(), sd=s_.tolist(), pull=((m - TR) / s_).tolist())
    rec["ess"] = [F["used"] / t if t and t > 0 else None for t in F["tau"]]; out[b] = rec
    print(f"ph{b} ({'held out' if b in HELD else 'training'}): {F['n']} traj, burn {F['burn']}, used {F['used']}, ESS " + "/".join(f"{e:.0f}" if e else "-" for e in rec["ess"]) + " | "
          + " | ".join(f"{k.split(', ')[1][:10]}: " + " ".join(f"{nm} {v['mean'][i]:.4f}±{v['sd'][i]:.4f} ({v['pull'][i]:+.1f}σ)" for i, nm in enumerate(NM))
                       for k, v in rec.items() if isinstance(v, dict)))
    if b not in HELD:
        continue
    series = {"free phases": F["X"], f"free phases + fixed-phase calibration (n={n})": Xc}
    ff, tag = FIX[b]; tf = np.load(R / ff)["th"]; tf = tf[len(tf) // 2:]; dlf, Cef, nf = calib_field(tag, {"3001", b})
    series["known phases, calibrated"] = X_of(apply(tf, dlf, Cef))
    zp = np.load(R / f"pkcomp_chain_heftthr_ph{b}.npz"); thp = (zp["c0"] + zp["z"][:, :, :3] * zp["HW"]).reshape(-1, 3)
    bs = [x for x in PK if not x.startswith("_") and x not in ("3001", b)]; dlp, Cep, _ = cc([PK[x]["shift_theta"] for x in bs], [np.array(PK[x]["cov_theta"]) for x in bs])
    series["P0+P2, calibrated"] = X_of(apply(thp, dlp, Cep))
    fig, _ = corner(series, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$"], truth=TR, ranges=[(0.18, 0.52), (0.76, 0.89), (0.50, 0.90)], extend_ranges=False,
                    title=rf"held-out Abacus box ph{b}, HEFT (potential width), 1x, $k\leq0.3$, truth-free chains" + "\n" + rf"free phases: {F['used']} trajectories after burn-in {F['burn']}")
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / "figures" / f"cosmo3_free_heldout_ph{b}.{ext}", dpi=140)
    pngs.append(ROOT / "figures" / f"cosmo3_free_heldout_ph{b}.png"); plt.close(fig)
okb = [b for b in out if isinstance(out[b].get("free phases, raw"), dict)]
for name in ("free phases, raw", "free phases, fixed-phase calibration transferred"):
    if okb:
        P = np.array([out[b][name]["pull"] for b in okb]); print(f"{name}: {len(okb)} boxes, pulls mean " + " ".join(f"{v:+.2f}" for v in P.mean(0)) + " sd " + " ".join(f"{v:.2f}" for v in P.std(0)))
json.dump(out, open(ROOT / "results" / "cosmo3_free_heldout.json", "w"), indent=1)
if pngs:
    ims = [plt.imread(p) for p in pngs]; h_ = max(i.shape[0] for i in ims); w_ = max(i.shape[1] for i in ims); nc = min(3, len(ims)); nr = (len(ims) + nc - 1) // nc
    fig = plt.figure(figsize=(nc * w_ / 140, nr * h_ / 140), dpi=140)
    for j, im in enumerate(ims):
        ax = fig.add_axes([(j % nc) / nc, 1 - (j // nc + 1) / nr, 1 / nc, 1 / nr]); ax.imshow(im); ax.axis("off")
    fig.savefig(ROOT / "figures" / "cosmo3_free_heldout.png", dpi=140); print("-> figures/cosmo3_free_heldout{,_ph*}.png")
