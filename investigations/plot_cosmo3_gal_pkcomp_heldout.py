"""SAMPLING_RESULTS 9.90: the linear-HEFT-component P0+P2 sampler as a realistic chain on held-out boxes, vs the calibrated field level.
P(k): `PC_START=prior cosmo3_gal_pkcomp.py` chains (truth-free multi-start MAP, walkers from its Laplace spread, residual covariance from the
OTHER train boxes), calibrated theta -> theta - delta + N(0, C_extra) with (delta, C_extra) from the 9.90 all-box records EXCLUDING the target
(results/cosmo3_gal_pkcomp_wide.json). Field: the existing potential-HEFT chains with 9.85's calibration excluding the target (ph3001: the
current plain pipeline, 9.88; the others: 9.85's band-term chains and their Laplace set). Pulls (mean - truth) / sd.
    python plot_cosmo3_gal_pkcomp_heldout.py   -> figures/cosmo3_gal_pkcomp_heldout_ph*.{png,pdf}, figures/cosmo3_gal_pkcomp_heldout.png,
                                                  results/cosmo3_gal_pkcomp_heldout.json"""
import glob, json, re, sys
from pathlib import Path
import numpy as np
from scipy.interpolate import make_interp_spline
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm.plotting.corner import corner   # noqa: E402
import matplotlib.pyplot as plt            # noqa: E402
ROOT = Path(__file__).resolve().parents[1]; R = Path("/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm")
CT = np.load(R.parent / "cosmo3_pk_sat/camb_table_cb.npz"); sp = make_interp_spline(CT["W"], np.log(CT["s8"]), axis=0, k=3)
s8 = lambda t: float(np.exp(make_interp_spline(CT["H"], sp(t[0]), axis=0, k=3)(t[2]))) * np.exp(0.5 * (t[1] - np.log(2.083e-9 * 1e10)))
tru = np.array([0.14303, 3.03665, 0.6736]); TR = np.array([tru[0] / tru[2] ** 2, s8(tru), tru[2]]); rng = np.random.default_rng(3)
BOXES = ["3001", "3005", "3013", "3020", "3031"]; NM = ("Omega_m", "sigma_8", "h")
PK = json.load(open(ROOT / "results/cosmo3_gal_pkcomp_wide.json"))


def X_of(th, nmax=6000):
    th = th[rng.choice(len(th), min(nmax, len(th)), replace=False)]
    return np.c_[th[:, 0] / th[:, 2] ** 2, [s8(t) for t in th], th[:, 2]]


def cc(S, Hi):
    S = np.array(S); C1 = np.cov(S.T); w, V = np.linalg.eigh(C1 - np.mean(Hi, 0)); return S.mean(0), (V * np.maximum(w, 0)) @ V.T + C1 / len(S), len(S)


def calib_pk(exclude):
    bs = [b for b in PK if not b.startswith("_") and b not in exclude]
    return cc([PK[b]["shift_theta"] for b in bs], [np.array(PK[b]["cov_theta"]) for b in bs])


def calib_field(tag, exclude):
    S, Hi = [], []
    for f in sorted(glob.glob(str(R / f"laplace_ph*_{tag}.npz"))):
        b = re.search(r"laplace_ph(\d+)_", f).group(1); z = np.load(f); w_ = np.linalg.eigvalsh(z["H"])
        if b in exclude or not np.all(w_ > 0) or not np.any(z["shift"] != 0) or w_.min() / w_.max() < 1e-4:   # 9.85 Laplace-validity cut
            continue
        S.append(z["shift"]); Hi.append(np.linalg.inv(z["H"]))
    return cc(S, Hi)


def apply(th, dl, Ce):
    return np.repeat(th, 2, 0) - dl + rng.multivariate_normal(np.zeros(3), Ce + 1e-30 * np.eye(3), 2 * len(th))


FIELD = {"3001": ("chain_heftthr_abacus_k0.3_heftthr30_plain_ph3001.npz", "heftthr_abacus_k0.3_heftthr30_plainloo", "field (plain, 9.88)")}
for b in ("3005", "3020", "3031"):
    FIELD[b] = (f"chain_heftthr_abacus_k0.3_heftthr30_field30loo_ph{b}.npz", "heftthr_abacus_k0.3_heftthr30_loo30", "field (9.85)")
FIELD["3013"] = ("chain_heftthr_abacus_k0.3_heftthr30_field30loo.npz", "heftthr_abacus_k0.3_heftthr30_loo30", "field (9.85)")
out = {}; pngs = []
for b in BOXES:
    z = np.load(R / f"pkcomp_chain_heftthr_ph{b}.npz"); th = (z["c0"] + z["z"][:, :, :3] * z["HW"]).reshape(-1, 3)
    dl, Ce, n = calib_pk({"3001", b}); series = {}
    series["P0+P2, linear HEFT components"] = X_of(th)
    series[f"P0+P2, calibrated (n={n})"] = X_of(apply(th, dl, Ce))
    ff, tag, lab = FIELD[b]; tf = np.load(R / ff)["th"]; tf = tf[len(tf) // 2:]; dlf, Cef, nf = calib_field(tag, {"3001", b})
    series[f"{lab}, calibrated (n={nf})"] = X_of(apply(tf, dlf, Cef))
    out[b] = {}
    for k, X in series.items():
        m, s_ = X.mean(0), X.std(0); out[b][k] = dict(mean=m.tolist(), sd=s_.tolist(), pull=((m - TR) / s_).tolist())
        print(f"ph{b} {k:38s} " + "  ".join(f"{nm} {m[i]:.4f}±{s_[i]:.4f} ({(m[i] - TR[i]) / s_[i]:+.1f}σ)" for i, nm in enumerate(NM)))
    out[b]["rhat_pk"] = PK.get(b, {}).get("rhat")
    fig, _ = corner(series, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$"], truth=TR, ranges=[(0.18, 0.52), (0.76, 0.89), (0.50, 0.90)], extend_ranges=False,
                    title=rf"held-out Abacus box ph{b}, HEFT (potential width), 1x, fixed phases, $k\leq0.3$" + "\n" + r"truth-free chains; calibrated = $\theta-\delta+\mathcal{N}(0,C_{\rm extra})$ from the other train boxes")
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / "figures" / f"cosmo3_gal_pkcomp_heldout_ph{b}.{ext}", dpi=140)
    pngs.append(ROOT / "figures" / f"cosmo3_gal_pkcomp_heldout_ph{b}.png"); plt.close(fig)
json.dump(out, open(ROOT / "results" / "cosmo3_gal_pkcomp_heldout.json", "w"), indent=1)
# all boxes on one sheet
ims = [plt.imread(p) for p in pngs]; h = max(i.shape[0] for i in ims); w = max(i.shape[1] for i in ims)
fig = plt.figure(figsize=(3 * w / 140, 2 * h / 140), dpi=140)
for j, im in enumerate(ims):
    ax = fig.add_axes([(j % 3) / 3, 1 - (j // 3 + 1) / 2, 1 / 3, 1 / 2]); ax.imshow(im); ax.axis("off")
fig.savefig(ROOT / "figures" / "cosmo3_gal_pkcomp_heldout.png", dpi=140); print("-> figures/cosmo3_gal_pkcomp_heldout{,_ph*}.png")
