"""SAMPLING_RESULTS 9.78: model error in the PARAMETER directions for the field likelihood. On each of the 18 train boxes, the Newton
shift from the truth of the fieldT likelihood (T + marginalised T error, T calibrated leave-one-out) = the parameter offset that box's
residual model error induces (laplace_ph<box>_abacus_fieldT_k<K>_cbmf2_lapbox.npz). Marginalising a template term
d += sum_i beta_i dm/dtheta_i, beta ~ N(0, Sigma), is -- to linear order, flat prior -- a convolution of the theta posterior with N(0, Sigma).
Two versions on the held-out ph3001 chain: "inflate" Sigma = E[beta beta'] over boxes (the systematic mean treated as uncertainty), and
"debias" theta - mean, Sigma = cov (1 + 1/n). Pulls in sigma from the truth; corner plot of (Omega_m, sigma_8, h).
    python cosmo3_dm_param_moderr.py K   -> results/cosmo3_dm_param_moderr_k{K}.json, figures/cosmo3_dm_corner_fieldT_k{K}.{png,pdf}"""
import glob, json, re, sys
from pathlib import Path
import numpy as np
from scipy.interpolate import make_interp_spline
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm.plotting.corner import corner   # noqa: E402
K = sys.argv[1] if len(sys.argv) > 1 else "0.3"; ROOT = Path(__file__).resolve().parents[1]; R = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
CT = np.load(R / "cosmo3_pk_sat/camb_table_cb.npz"); sp = make_interp_spline(CT["W"], np.log(CT["s8"]), axis=0, k=3)
s8 = lambda t: float(np.exp(make_interp_spline(CT["H"], sp(t[0]), axis=0, k=3)(t[2]))) * np.exp(0.5 * (t[1] - np.log(2.083e-9 * 1e10)))
tru = np.array([0.14303, 3.03665, 0.6736]); TR = np.r_[tru, tru[0] / tru[2] ** 2, s8(tru)]; NM = ("omega_m", "lnA", "h", "Omega_m", "sigma_8")
fs = sorted(glob.glob(str(R / f"cosmo3_dm/laplace_ph*_abacus_fieldT_k{K}_cbmf2_lapbox.npz"))); boxes = [re.search(r"ph(\d+)_", f).group(1) for f in fs]
S = np.array([np.load(f)["shift"] for f in fs]); n = len(S); mu = S.mean(0); cov = np.cov(S.T)
Hs = [np.load(f)["H"] for f in fs]; sig_stat = np.sqrt(np.diag(np.linalg.inv(np.mean(Hs, 0))))
print(f"{n} train boxes ({' '.join(boxes)}): Newton shift mean " + " ".join(f"{m:+.5f}" for m in mu) + " = " + " ".join(f"{m / s:+.1f}" for m, s in zip(mu, sig_stat)) + " stat sigma; "
      f"box-to-box sd " + " ".join(f"{v:.5f}" for v in np.sqrt(np.diag(cov))) + " = " + " ".join(f"{v / s:.1f}" for v, s in zip(np.sqrt(np.diag(cov)), sig_stat)) + " stat sigma")


def derived(th):
    return np.c_[th, th[:, 0] / th[:, 2] ** 2, [s8(t) for t in th]]


def chain(tag):
    th = np.load(R / f"cosmo3_dm/chain_{tag}.npz")["th"]; return th[len(th) // 2:]


rng = np.random.default_rng(5); out = {}; series = {}
base = chain(f"abacus_fieldT_k{K}_cbmf2_Tcov"); rep = np.repeat(base, 8, 0)
variants = {f"Abacus, field, k<={K}: T + T error": base,
            f"  + parameter-space model error (mean as uncertainty)": rep + rng.multivariate_normal(np.zeros(3), cov + np.outer(mu, mu), len(rep)),
            f"  + debiased by the train-box mean, + its scatter": rep - mu + rng.multivariate_normal(np.zeros(3), cov * (1 + 1.0 / n), len(rep))}
mock = R / f"cosmo3_dm/chain_mockT_fieldT_k{K}_cbmf2_Tcov.npz"
if mock.exists():
    m_ = chain(f"mockT_fieldT_k{K}_cbmf2_Tcov"); variants[f"self-mock (T error drawn), k<={K}"] = m_
for lab, th in variants.items():
    X = derived(th); m, s = X.mean(0), X.std(0); pull = (m - TR) / s
    print(f"{lab:58s} " + "  ".join(f"{nm} {pull[i]:+5.1f}σ" for i, nm in enumerate(NM)) + f"   (sigma_8 {m[4]:.5f} +- {s[4]:.5f})")
    out[lab] = dict(mean=m.tolist(), sd=s.tolist(), pull=pull.tolist()); series[lab.strip()] = X[:, 3:][:, [0, 1]] if False else np.c_[X[:, 3], X[:, 4], X[:, 2]]
json.dump(dict(k_max=K, boxes=boxes, shift_mean=mu.tolist(), shift_cov=cov.tolist(), stat_sigma=sig_stat.tolist(), variants=out), open(ROOT / "results" / f"cosmo3_dm_param_moderr_k{K}.json", "w"), indent=1)
TICKS = {"0.3": [np.array([0.3145, 0.3155]), np.array([0.805, 0.81]), None]}.get(K)
fig, _ = corner(series, ticks=TICKS, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$"], truth=[TR[3], TR[4], TR[2]],
                title=rf"Dark matter, real space, true phases (ph3001), field level, $k \leq {K}$" + "\n" + r"MF 2, cb normalisation, $T(k)$ on the field; model error in the $\theta$ directions from 18 held-out boxes")
for ext in ("png", "pdf"):
    fig.savefig(ROOT / "figures" / f"cosmo3_dm_corner_fieldT_k{K}.{ext}", dpi=150)
print("->", ROOT / "figures" / f"cosmo3_dm_corner_fieldT_k{K}.png")
