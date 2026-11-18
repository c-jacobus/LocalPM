"""SAMPLING_RESULTS 9.85: apply the held-out calibration to the field chains (9.84 night chains, ph3001 and held-out ph3013) and compare with
P0+P2. Calibrated posterior = theta - delta + N(0, C_extra), (delta, C_extra) from the leave-one-out Laplace set of the TRAIN boxes excluding
the target box (cosmo3_gal_calibrate_posterior.py's matrix form). Pulls in sigma from the truth; corner plots per tracer.
    python plot_cosmo3_gal_calibrated.py   -> figures/cosmo3_gal_calibrated_{heftthr,s3}.{png,pdf}, results/cosmo3_gal_calibrated.json"""
import glob, json, re, sys
from pathlib import Path
import numpy as np
from scipy.interpolate import make_interp_spline
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm.plotting.corner import corner   # noqa: E402
ROOT = Path(__file__).resolve().parents[1]; R = Path("/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm")
CT = np.load(R.parent / "cosmo3_pk_sat/camb_table_cb.npz"); sp = make_interp_spline(CT["W"], np.log(CT["s8"]), axis=0, k=3)
s8 = lambda t: float(np.exp(make_interp_spline(CT["H"], sp(t[0]), axis=0, k=3)(t[2]))) * np.exp(0.5 * (t[1] - np.log(2.083e-9 * 1e10)))
tru = np.array([0.14303, 3.03665, 0.6736]); TR = [tru[0] / tru[2] ** 2, s8(tru), tru[2]]; rng = np.random.default_rng(3); out = {}


def calib(T, exclude):
    tag = {"heftthr": "heftthr_abacus_k0.3_heftthr30_loo30", "s3": "s3_abacus_k0.3_s330_loo30"}[T]; S, Hi = [], []
    for f in sorted(glob.glob(str(R / f"laplace_ph*_{tag}.npz"))):
        b = re.search(r"laplace_ph(\d+)_", f).group(1); z = np.load(f)
        w_ = np.linalg.eigvalsh(z["H"])
        if b in exclude or not np.all(w_ > 0) or not np.any(z["shift"] != 0) or w_.min() / w_.max() < 1e-4:   # the 9.85 Laplace-validity cut
            continue
        S.append(z["shift"]); Hi.append(np.linalg.inv(z["H"]))
    S = np.array(S); C1 = np.cov(S.T); w, V = np.linalg.eigh(C1 - np.mean(Hi, 0)); return S.mean(0), (V * np.maximum(w, 0)) @ V.T + C1 / len(S), len(S)


def X_of(th):
    return np.c_[th[:, 0] / th[:, 2] ** 2, [s8(t) for t in th], th[:, 2]]


for T, lab in (("heftthr", "HEFT (potential width)"), ("s3", "S3")):
    series = {}
    for box, tagf, tagp in (("3001", f"{T}_abacus_k0.3_{T}30_field30", f"{T}_pk_k0.3_ph3001_pk30"), ("3013", f"{T}_abacus_k0.3_{T}30_field30loo", f"{T}_pk_k0.3_ph3013_pk30loo")):
        f = R / f"chain_{tagf}.npz"
        if not f.exists():
            continue
        th = np.load(f)["th"]; th = th[len(th) // 2:]; dl, Ce, n = calib(T, {"3001", box})
        thc = np.repeat(th, 4, 0) - dl + rng.multivariate_normal(np.zeros(3), Ce + 1e-30 * np.eye(3), 4 * len(th))
        for name, A in ((f"ph{box} field, uncalibrated", th), (f"ph{box} field, calibrated (n={n})", thc)):
            X = X_of(A); m, s_ = X.mean(0), X.std(0); series[name] = X; out[f"{T} {name}"] = dict(pull=((m - TR) / s_).tolist(), sd=s_.tolist())
            print(f"{T:8s} {name:36s} " + "  ".join(f"{nm} {(m[i] - TR[i]) / s_[i]:+5.1f}σ (±{s_[i]:.4f})" for i, nm in enumerate(("Ωm", "σ8", "h"))))
        fp = R / f"chain_{tagp}.npz"
        if fp.exists():
            th = np.load(fp)["th"]; th = th[len(th) // 2:]; X = X_of(th); m, s_ = X.mean(0), X.std(0); series[f"ph{box} P0+P2"] = X
            out[f"{T} ph{box} P0+P2"] = dict(pull=((m - TR) / s_).tolist(), sd=s_.tolist())
            print(f"{T:8s} {'ph' + box + ' P0+P2':36s} " + "  ".join(f"{nm} {(m[i] - TR[i]) / s_[i]:+5.1f}σ (±{s_[i]:.4f})" for i, nm in enumerate(("Ωm", "σ8", "h"))))
    fig, _ = corner(series, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$"], truth=TR,
                    title=rf"{lab}, fixed phases, 1x, $k\leq0.3$: field level before / after the held-out calibration, and $P_0+P_2$" + "\n" + r"calibrated = $\theta-\delta+\mathcal{N}(0,C_{\rm extra})$ from the other train boxes")
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / "figures" / f"cosmo3_gal_calibrated_{T}.{ext}", dpi=150)
    print("->", ROOT / "figures" / f"cosmo3_gal_calibrated_{T}.png")
json.dump(out, open(ROOT / "results" / "cosmo3_gal_calibrated.json", "w"), indent=1)
