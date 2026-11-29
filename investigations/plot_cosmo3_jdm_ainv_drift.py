"""Drift from the truth of the truth-started Abacus chains, with and without the Laplacian kernel (SAMPLING_RESULTS 9.168 addendum 3).

    python plot_cosmo3_jdm_ainv_drift.py   -> figures/cosmo3_jdm_ainv_drift.png, results/cosmo3_jdm_ainv_drift.json

All chains start at (theta_true, the box's own true phases), DM-only 128^3 / 500 Mpc/h, 2x mesh, 15.6 Mpc/h cells. Arms: no correction and FFT transfer held
(boxes 3000-3002, 50-60 trajectories, 9.164 c), double Laplacian kernel held and marginalised (boxes 3000-3003, 110-170 trajectories). Thin lines: each box
(running mean over 10 trajectories); thick: the mean over boxes. Grey band: +- the rms offset of the eight truth-started SELF-MOCK chains at the same
trajectory (9.163) -- what a correct model does."""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import cmocean
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from hyppm.plotting.style import use_prd_style        # noqa: E402
use_prd_style(); R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); TR = np.array([0.3152, 0.8079, 0.6736]); bal = cmocean.cm.balance; W = 10
ld = lambda f: np.array([[q["Om"], q["s8"], q["h"]] for q in json.loads(f.read_text())["rec"]]) - TR
ARMS = [("T0", "no correction", "#1f1f1e", (0, (4, 2))), ("T1", "FFT transfer, held", "#8c8c8c", "-"), ("Clap-lap2-fixed", "double kernel, held", bal(0.72), "-"), ("Clap-lap2-marg", "double kernel, marginalised", bal(0.93), "-")]
S = np.array([ld(d / "jhmc/chain_c0.json")[:110] for d in sorted(R.glob("cosmo3_muse_jdm2w_inv_s*"))]); srms = np.sqrt((S ** 2).mean(0)); sm = lambda x: np.convolve(x, np.ones(W) / W, mode="valid")
fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.3), gridspec_kw=dict(wspace=0.36)); NM = [r"$\Omega_m - \Omega_m^{\rm true}$", r"$\sigma_8 - \sigma_8^{\rm true}$", r"$h - h^{\rm true}$"]; out = {}
for j in range(3):
    t = np.arange(len(srms)); e = np.convolve(srms[:, j], np.ones(W) / W, mode="same"); ax[j].fill_between(t, -e, e, color="#d4d4d4", lw=0, label=r"self-mocks, $\pm$ rms (8 chains)" if j == 0 else None)
    for key, lab, col, ls in ARMS:
        C = {d.name.rsplit("_b", 1)[1]: ld(d / "jhmc/chain_c0.json") for d in sorted(R.glob(f"cosmo3_muse_jdm2w_ainv_L2_{key}_b*")) if (d / "jhmc/chain_c0.json").exists()}; n = min(map(len, C.values())); X = np.array([c[:n] for c in C.values()])
        for x in X:
            ax[j].plot(np.arange(W - 1, n), sm(x[:, j]), color=col, lw=0.7, alpha=0.45, ls=ls)
        ax[j].plot(np.arange(W - 1, n), sm(X.mean(0)[:, j]), color=col, lw=2.4, ls=ls, label=f"{lab} ({len(X)} boxes)" if j == 0 else None)
        out.setdefault(key, dict(boxes=list(C), n=int(n)))[["Om", "s8", "h"][j]] = dict(last20_mean=float(X[:, n - 20:, j].mean()), last20_se=float(X[:, n - 20:, j].mean(1).std(ddof=1) / np.sqrt(len(X))), t40_50=float(X[:, 40:50, j].mean()), t40_50_se=float(X[:, 40:50, j].mean(1).std(ddof=1) / np.sqrt(len(X))))
    ax[j].axhline(0, color="#1f1f1e", lw=0.8); ax[j].set_xlabel("trajectory"); ax[j].set_ylabel(NM[j]); ax[j].set_xlim(0, 150)
ax[0].legend(frameon=False, fontsize=8.5, loc="lower left"); fig.suptitle("Abacus, chains started at the truth: drift with and without the kernel (thin: each box; thick: mean over boxes)", fontsize=11, y=0.99)
fig.savefig(ROOT / "figures" / "cosmo3_jdm_ainv_drift.png", dpi=170, bbox_inches="tight"); (ROOT / "results" / "cosmo3_jdm_ainv_drift.json").write_text(json.dumps(out, indent=1))
print(f"self-mock rms offset at trajectories 40-50: {np.round(srms[40:50].mean(0), 4)}; 100-110: {np.round(srms[100:110].mean(0), 4)}")
for key, lab, *_ in ARMS:
    o = out[key]; print(f"{lab:28s} {len(o['boxes'])} boxes, {o['n']} trajectories | trajectories 40-49: " + "  ".join(f"{k} {o[k]['t40_50']:+.4f} +- {o[k]['t40_50_se']:.4f}" for k in ("Om", "s8", "h")) + " | last 20: " + "  ".join(f"{k} {o[k]['last20_mean']:+.4f} +- {o[k]['last20_se']:.4f}" for k in ("Om", "s8", "h")))
