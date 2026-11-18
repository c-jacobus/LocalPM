"""How the unknown-phase constraints change with volume, same model / data definition / sampler (SAMPLING_RESULTS 9.141).

    python cosmo3_jh_volume_scaling.py            # after cosmo3_jh128_report.py has written results/cosmo3_jh_report_<run>.json for each run

Runs: self-mock seed 1000 at the SBI fiducial, 3.9 Mpc/h cells, k <= 0.3, white noise 1/N_BAR, theta + b1 free, flat prior box (the SBI bank's):
    jh128_k03   128^3,  500 Mpc/h  (0.125 Gpc^3/h^3)   chains l192a-f, burn 30
    jh256_k03   256^3, 1000 Mpc/h  (1     Gpc^3/h^3)   chains c0-c3,   burn 80
Joint HMC widths straight from the chain records: the POOLED sd (inflated by any between-chain spread when R-hat > 1) and the mean WITHIN-chain sd (too
small when the chains have not crossed the posterior) bracket the truth while unconverged. SBI and MUSE widths from the report records (same data).
Mode-count expectation: sd ~ V^-1/2, i.e. x 1 / sqrt(8) = 0.354 from 0.125 to 1 Gpc^3 -- valid only where the flat prior box does not cut the posterior.
-> results/cosmo3_jh_volume_scaling.json, figures/cosmo3_jh_volume_scaling.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]; R = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
RUNS = [("jh128_k03", 0.125, ["l192a", "l192b", "l192c", "l192d", "l192e", "l192f"], 30), ("jh256_k03", 1.0, ["c0", "c1", "c2", "c3"], 80)]
NM = ["Omega_m", "sigma_8", "h", "b1"]; LAB = [r"$\Omega_m$", r"$\sigma_8$", r"$h$", r"$b_1$"]; BOXW = np.array([np.nan, np.nan, 0.24, 0.45])     # prior box widths (h, b1)
res = {}
for run, V, tags, burn in RUNS:
    X = []
    for t in tags:
        f = R / f"cosmo3_muse_{run}/jhmc/chain_{t}.json"
        if f.exists():
            rec = json.loads(f.read_text())["rec"][burn:]; X.append(np.array([[r["Om"], r["s8"], r["h"], r["p"][3]] for r in rec]))
    n = min(len(x) for x in X); A = np.stack([x[-n:] for x in X]); nh = n // 2; S = np.concatenate([A[:, :nh], A[:, nh:2 * nh]])
    Wv = S.var(1, ddof=1).mean(0); Bv = nh * S.mean(1).var(0, ddof=1); rhat = np.sqrt(((nh - 1) / nh * Wv + Bv / nh) / Wv)
    rep = json.loads((ROOT / "results" / f"cosmo3_jh_report_{run}.json").read_text()); sb = {k: v for k, v in rep.items() if k.startswith("SBI")}
    res[run] = dict(V=V, chains=len(A), n=n, truth=rep["truth"][:4], mean=A.reshape(-1, 4).mean(0).tolist(), sd_pooled=A.reshape(-1, 4).std(0).tolist(), sd_within=np.sqrt(A.var(1, ddof=1).mean(0)).tolist(),
                    rhat=rhat.tolist(), ess=rep.get("ess", [np.nan] * 4)[:4],
                    sbi_pk=next(v for k, v in sb.items() if "band powers" in k and "field" not in k), sbi_field=next(v for k, v in sb.items() if "field" in k), muse=rep["muse"])
a, b = res["jh128_k03"], res["jh256_k03"]
print("self-mock seed 1000, k <= 0.3, theta + b1 free; widths (1 sd) at 0.125 -> 1 Gpc^3/h^3; mode counting predicts a ratio 0.354\n")
print(f"{'method':34s} " + " ".join(f"{n_:>26s}" for n_ in NM))
rows = [("joint HMC, pooled sd", "sd_pooled", None), ("joint HMC, within-chain sd", "sd_within", None), ("SBI field summary + band powers", "sbi_field", "sd"), ("SBI P0 + P2 band powers", "sbi_pk", "sd"), ("MUSE x prior box", "muse", "sd")]
out = dict(runs=res, ratio={})
for lab, key, sub in rows:
    va = np.array(a[key][sub] if sub else a[key])[:4]; vb = np.array(b[key][sub] if sub else b[key])[:4]; out["ratio"][lab] = (vb / va).tolist()
    print(f"{lab:34s} " + " ".join(f"{x:.4f} -> {y:.4f} (x{y / x:.2f})" .rjust(26) for x, y in zip(va, vb)))
for run in res:
    r_ = res[run]; pull = (np.array(r_["mean"]) - np.array(r_["truth"])) / np.array(r_["sd_pooled"])
    print(f"\n{run}: {r_['chains']} chains x {r_['n']} trajectories; R-hat " + " ".join(f"{v:.2f}" for v in r_["rhat"]) + "; ESS " + " ".join(f"{v:.0f}" for v in r_["ess"])
          + "\n   mean " + " ".join(f"{v:.4f}" for v in r_["mean"]) + "   pull " + " ".join(f"{v:+.2f}" for v in pull) + "   truth " + " ".join(f"{v:.4f}" for v in r_["truth"]))
(ROOT / "results" / "cosmo3_jh_volume_scaling.json").write_text(json.dumps(out, indent=1))

fig, axs = plt.subplots(1, 4, figsize=(13, 3.6), constrained_layout=True); Vs = np.array([0.125, 1.0]); sty = [("joint HMC (pooled)", "sd_pooled", None, "C3", "o-"), ("joint HMC (within chain)", "sd_within", None, "C3", "o:"),
                                                                                                         ("SBI: field + band powers", "sbi_field", "sd", "C0", "s-"), (r"SBI: $P_0+P_2$ only", "sbi_pk", "sd", "0.4", "^-"), ("MUSE x box", "muse", "sd", "C2", "d-")]
for j, ax in enumerate(axs):
    for lab, key, sub, c, m in sty:
        y = [(res[r][key][sub] if sub else res[r][key])[j] for r in ("jh128_k03", "jh256_k03")]; ax.loglog(Vs, y, m, color=c, label=lab, ms=5)
    y0 = a["sbi_field"]["sd"][j]; ax.loglog(Vs, y0 * (Vs / Vs[0]) ** -0.5, "k--", lw=0.8, label=r"$\propto V^{-1/2}$")
    ax.set_title(LAB[j]); ax.set_xlabel(r"volume  [$h^{-3}\,$Gpc$^3$]"); ax.set_xticks(Vs); ax.set_xticklabels(["0.125", "1"])
axs[0].set_ylabel("posterior sd"); axs[0].legend(fontsize=7, frameon=False)
fig.suptitle(f"Unknown phases, self-mock, $k \\leq 0.3$: constraint vs volume   (1 Gpc$^3$ chains: R-hat up to {max(b['rhat']):.2f})", fontsize=10)
fig.savefig(ROOT / "figures" / "cosmo3_jh_volume_scaling.png", dpi=170); print("\n-> figures/cosmo3_jh_volume_scaling.png")
