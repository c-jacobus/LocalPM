"""SAMPLING_RESULTS.md 9.19: the Omega_m marginal from thermodynamic integration of the marginal score (omega_hmc_open.py tiscore).
Per node (fixed Omega_m): a = dU/dOm at fixed phases, b = C . grad_s U (zero-mean control variate), after N_BURN trajectories.
    score(Om) = d log p(Om | d) / dOm = -E[a + beta b],   beta = -cov(a, b) / var(b) pooled over nodes (beta = 1 also reported)
Errors by batch means (batches of B trajectories: HMC samples are autocorrelated). The scores are fit by weighted least squares to the
Gaussian-marginal form score = -(Om - mu) / sigma^2 (linear in Om), giving mu, sigma; a quadratic term tests the Gaussian form.
    python omega_ti_analyze.py TAG [N_BURN=10] [B=10]   -> results/omega_ti_<TAG>.json, figures/omega_ti_<TAG>.png"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

tag = sys.argv[1]; nb = int(sys.argv[2]) if len(sys.argv) > 2 else 10; B = int(sys.argv[3]) if len(sys.argv) > 3 else 10
D = Path("/pscratch/sd/c/cjacobus/hyppm_runs") / f"omega_hmc_{tag}" / "chain0"
RES = Path(__file__).resolve().parents[1] / "results"; FIG = Path(__file__).resolve().parents[1] / "figures"; FIG.mkdir(exist_ok=True)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def bm(x, B):
    """mean and its batch-means standard error."""
    n = len(x) // B
    if n < 2:
        return float(np.mean(x)), float(np.std(x, ddof=1) / np.sqrt(max(len(x), 1)))
    m = x[:n * B].reshape(n, B).mean(1)
    return float(np.mean(x)), float(np.std(m, ddof=1) / np.sqrt(n))


nodes = []
for f in sorted(p for p in os.listdir(D) if p.startswith("tiscore_") and p.endswith(".npz") and ".tmp" not in p):
    z = np.load(D / f)
    a, b = z["a"][nb:], z["b"][nb:]
    if len(a) >= 2 * B:
        nodes.append(dict(om=float(z["om"]), a=a, b=b, n=len(a), acc=float(np.mean(z["acc"][nb:])), pow=float(np.mean(z["pow"][nb:]))))
A = np.concatenate([n_["a"] - n_["a"].mean() for n_ in nodes]); Bv = np.concatenate([n_["b"] - n_["b"].mean() for n_ in nodes])
beta = float(-np.sum(A * Bv) / np.sum(Bv * Bv))
rec = dict(tag=tag, n_burn=nb, batch=B, beta_pooled=beta, nodes=[])
om = np.array([n_["om"] for n_ in nodes])
fits = {}
for lab, bb in (("raw (a)", 0.0), ("beta = 1", 1.0), (f"beta = {beta:.2f} (fit)", beta)):
    sc, se = [], []
    for n_ in nodes:
        m, e = bm(n_["a"] + bb * n_["b"], B); sc.append(-m); se.append(e)
    sc, se = np.array(sc), np.array(se)
    w = 1 / se ** 2
    X = np.vstack([np.ones_like(om), om]).T
    cov = np.linalg.inv(X.T @ (w[:, None] * X)); c = cov @ X.T @ (w * sc)
    slope, icpt = c[1], c[0]
    sig = 1 / np.sqrt(-slope) if slope < 0 else float("nan"); mu = -icpt / slope
    # errors by propagation (mu = -c0/c1, sigma = (-c1)^-1/2)
    J_mu = np.array([-1 / slope, icpt / slope ** 2]); J_sg = np.array([0.0, 0.5 * (-slope) ** -1.5])
    chi2 = float(np.sum(w * (sc - X @ c) ** 2))
    fits[lab] = dict(score=sc.tolist(), score_err=se.tolist(), mu=float(mu), mu_err=float(np.sqrt(J_mu @ cov @ J_mu)),
                     sigma=float(sig), sigma_err=float(np.sqrt(J_sg @ cov @ J_sg)) if slope < 0 else float("nan"),
                     chi2=chi2, dof=len(om) - 2)
    print(f"{lab:22s}: score " + " ".join(f"{s_:+7.0f}+-{e_:4.0f}" for s_, e_ in zip(sc, se))
          + f" | mu {mu:.4f} +- {fits[lab]['mu_err']:.4f}  sigma {sig:.4f} +- {fits[lab]['sigma_err']:.4f}  chi2 {chi2:.1f}/{len(om) - 2}")
for n_ in nodes:
    rec["nodes"].append(dict(om=n_["om"], n=n_["n"], acc=n_["acc"], pow=n_["pow"], sd_a=float(np.std(n_["a"])),
                             sd_ab=float(np.std(n_["a"] + n_["b"])), sd_abeta=float(np.std(n_["a"] + beta * n_["b"]))))
    print(f"node {n_['om']:.4f}: n {n_['n']}, acc {n_['acc']:.2f}, |s|^2/N {n_['pow']:.5f}, sd(a) {np.std(n_['a']):.0f}, sd(a+b) "
          f"{np.std(n_['a'] + n_['b']):.0f}, sd(a+beta b) {np.std(n_['a'] + beta * n_['b']):.0f}")
rec["fits"] = fits
(RES / f"omega_ti_{tag}.json").write_text(json.dumps(rec, indent=1))
# figure: scores with the Gaussian fit, and the implied marginal against the references
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.titlecolor": INK})
fig, (a0, a1) = plt.subplots(1, 2, figsize=(13, 4.6))
key = [k for k in fits if k.startswith("beta =") and "fit" in k][0]; F = fits[key]
og = np.linspace(0.25, 0.45, 400)
for lab, col, mk in (("raw (a)", "0.6", "o"), ("beta = 1", "#eb6834", "s"), (key, "#2a78d6", "D")):
    a0.errorbar(om, fits[lab]["score"], fits[lab]["score_err"], fmt=mk, color=col, ms=6, capsize=3, label=lab)
a0.plot(og, -(og - F["mu"]) / F["sigma"] ** 2, color="#2a78d6", lw=1.5, label="Gaussian fit")
a0.axhline(0, color=INK, lw=0.7); a0.set_xlabel(r"$\Omega_m$"); a0.set_ylabel(r"$d\log p(\Omega_m|d)/d\Omega_m$"); a0.legend(frameon=False, fontsize=8)
for mu_, sg_, lab, col, ls in ((F["mu"], F["sigma"], f"TI marginal: {F['mu']:.4f} +- {F['sigma']:.4f}", "#2a78d6", "-"),
                               (0.3636, 0.0188, "P(k) SBI (phases marginalised): 0.364 +- 0.019", "#eb6834", "--"),
                               (0.3189, 0.0014, "field, phases FIXED at truth: 0.319 +- 0.0014", "0.4", ":")):
    a1.plot(og, np.exp(-0.5 * ((og - mu_) / sg_) ** 2) / (sg_ * np.sqrt(2 * np.pi)), color=col, ls=ls, lw=2, label=lab)
a1.axvline(0.3175, color=INK, lw=0.8, ls="--", label="truth 0.3175")
a1.set_xlabel(r"$\Omega_m$"); a1.set_ylabel("density"); a1.set_ylim(0, None); a1.legend(frameon=False, fontsize=8)
a1.set_xlim(0.25, 0.45)
for a in (a0, a1):
    a.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True)
    for s_ in ("top", "right"):
        a.spines[s_].set_visible(False)
fig.suptitle(f"Omega_m marginal by thermodynamic integration of the score (S3, 128^3 periodic; nodes at fixed Omega_m, phases sampled; "
             f"control variate C . grad U, beta {beta:.2f})", fontsize=10, x=0.01, ha="left", color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(FIG / f"omega_ti_{tag}.png", dpi=150)
print("->", FIG / f"omega_ti_{tag}.png", RES / f"omega_ti_{tag}.json")
