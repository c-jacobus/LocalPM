"""SAMPLING_RESULTS 9.94 (simplest formulation; derived from plot_cosmo3_gal_pkinfer_simple.py, 9.93): the recommended P(k)-only inference (decomposed HEFT components, HMC in tanh-whitened coordinates, WIDE coefficient prior,
residual debiasing refitted under that prior, leave-one-out parameter calibration) on held-out boxes, against the tight-prior P(k) and the
known-phase field level. Chains from `PI_SAVE=1 cosmo3_gal_pkinfer.py coverage` (pkinfer_chain_hmc_{prior}_ph*.npz); calibration (delta, C_extra)
from the OTHER boxes' records in results/cosmo3_gal_pkinfer_coverage_hmc_{prior}.json.
    python plot_cosmo3_gal_pkinfer_simple.py   -> figures/cosmo3_gal_pkinfer_simple{,_ph*}.{png,pdf}, results/cosmo3_gal_pkinfer_simple.json"""
import glob, json, re, sys
from pathlib import Path
import numpy as np
from scipy.interpolate import make_interp_spline
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm.plotting.corner import corner   # noqa: E402
import matplotlib.pyplot as plt            # noqa: E402
ROOT = Path(__file__).resolve().parents[1]; RR = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); R = RR / "cosmo3_dm"; rng = np.random.default_rng(11)
CT = np.load(RR / "cosmo3_pk_sat/camb_table_cb.npz"); sp = make_interp_spline(CT["W"], np.log(CT["s8"]), axis=0, k=3)
s8 = lambda t: float(np.exp(make_interp_spline(CT["H"], sp(t[0]), axis=0, k=3)(t[2]))) * np.exp(0.5 * (t[1] - np.log(2.083e-9 * 1e10)))
tru = np.array([0.14303, 3.03665, 0.6736]); TR = np.array([tru[0] / tru[2] ** 2, s8(tru), tru[2]]); HELD = ["3001", "3005", "3013", "3020", "3031"]
COV = {"wide": json.load(open(ROOT / "results/cosmo3_gal_pkinfer_coverage_hmc_wide.json")), "b1": json.load(open(ROOT / "results/cosmo3_gal_pkinfer_coverage_94_rd_b1.json"))}
CHF = {"wide": "pkinfer_chain_hmc_wide_ph{b}.npz", "b1": "pkinfer_chain_hmc_wide_94_b1save_ph{b}.npz"}


def cc(rec, exclude):
    bs = [b for b in rec if not b.startswith("_") and b not in exclude and "hmc" in rec[b]]
    S = np.array([rec[b]["hmc"]["shift_theta"] for b in bs]); C1 = np.cov(S.T); w, V = np.linalg.eigh(C1 - np.mean([rec[b]["hmc"]["cov_theta"] for b in bs], 0))
    return S.mean(0), (V * np.maximum(w, 0)) @ V.T + C1 / len(bs), len(bs)


def X_of(th, nmax=5000):
    th = th[rng.choice(len(th), min(nmax, len(th)), replace=False)]; return np.c_[th[:, 0] / th[:, 2] ** 2, [s8(t) for t in th], th[:, 2]]


def calibrated(prior, b):
    X = np.load(R / CHF[prior].format(b=b))["X"].reshape(-1, 5).astype(float); th = X[:, :3]; dl, Ce, n = cc(COV[prior], {"3001", b})
    thc = np.repeat(th[rng.choice(len(th), min(4000, len(th)), replace=False)], 2, 0); thc = thc - dl + rng.multivariate_normal(np.zeros(3), Ce + 1e-30 * np.eye(3), len(thc))
    return X_of(th), X_of(thc), n


def calib_field(tag, exclude):
    S, Hi = [], []
    for f in sorted(glob.glob(str(R / f"laplace_ph*_{tag}.npz"))):
        b = re.search(r"laplace_ph(\d+)_", f).group(1); z = np.load(f); w_ = np.linalg.eigvalsh(z["H"])
        if b in exclude or not np.all(w_ > 0) or not np.any(z["shift"] != 0) or w_.min() / w_.max() < 1e-4:
            continue
        S.append(z["shift"]); Hi.append(np.linalg.inv(z["H"]))
    S = np.array(S); C1 = np.cov(S.T); w, V = np.linalg.eigh(C1 - np.mean(Hi, 0)); return S.mean(0), (V * np.maximum(w, 0)) @ V.T + C1 / len(S)


FIX = {"3001": ("chain_heftthr_abacus_k0.3_heftthr30_plain_ph3001.npz", "heftthr_abacus_k0.3_heftthr30_plainloo"), "3013": ("chain_heftthr_abacus_k0.3_heftthr30_field30loo.npz", "heftthr_abacus_k0.3_heftthr30_loo30")}
for b in ("3005", "3020", "3031"):
    FIX[b] = (f"chain_heftthr_abacus_k0.3_heftthr30_field30loo_ph{b}.npz", "heftthr_abacus_k0.3_heftthr30_loo30")
out = {}; pngs = []
for b in HELD:
    x1, x1c, n = calibrated("b1", b); _, xwc, _ = calibrated("wide", b)
    tf = np.load(R / FIX[b][0])["th"]; tf = tf[len(tf) // 2:]; dlf, Cef = calib_field(FIX[b][1], {"3001", b})
    tfc = np.repeat(tf, 2, 0) - dlf + rng.multivariate_normal(np.zeros(3), Cef + 1e-30 * np.eye(3), 2 * len(tf))
    series = {"P0+P2, b1 only + debiasing, diag cov (raw)": x1, f"same, calibrated (n={n})": x1c, "P0+P2, 4 coefficients, calibrated (9.93)": xwc, "field, known phases, calibrated": X_of(tfc)}
    out[b] = {}
    for k, X in series.items():
        m, s_ = X.mean(0), X.std(0); out[b][k] = dict(mean=m.tolist(), sd=s_.tolist(), pull=((m - TR) / s_).tolist())
        print(f"ph{b} {k:42s} " + "  ".join(f"{nm} {m[i]:.4f}±{s_[i]:.4f} ({(m[i] - TR[i]) / s_[i]:+.1f}σ)" for i, nm in enumerate(("Om", "s8", "h"))))
    fig, _ = corner(series, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$"], truth=TR, ranges=[(0.18, 0.52), (0.72, 0.90), (0.50, 0.90)], extend_ranges=False,
                    title=rf"held-out Abacus box ph{b}: simplest $P_0+P_2$ ($k\leq0.3$): linear bias + training-box debiasing, HMC in ($\ln\Gamma,\ln\sigma_8,h$)" + "\n" + r"truth-free; calibrated = $\theta-\delta+\mathcal{N}(0,C_{\rm extra})$ from the other boxes")
    for e in ("png", "pdf"):
        fig.savefig(ROOT / "figures" / f"cosmo3_gal_pkinfer_simple_ph{b}.{e}", dpi=140)
    pngs.append(ROOT / "figures" / f"cosmo3_gal_pkinfer_simple_ph{b}.png"); plt.close(fig)
json.dump(out, open(ROOT / "results" / "cosmo3_gal_pkinfer_simple.json", "w"), indent=1)
ims = [plt.imread(p) for p in pngs]; h_ = max(i.shape[0] for i in ims); w_ = max(i.shape[1] for i in ims)
fig = plt.figure(figsize=(3 * w_ / 140, 2 * h_ / 140), dpi=140)
for j, im in enumerate(ims):
    ax = fig.add_axes([(j % 3) / 3, 1 - (j // 3 + 1) / 2, 1 / 3, 1 / 2]); ax.imshow(im); ax.axis("off")
fig.savefig(ROOT / "figures" / "cosmo3_gal_pkinfer_simple.png", dpi=140); print("-> figures/cosmo3_gal_pkinfer_simple{,_ph*}.png")
