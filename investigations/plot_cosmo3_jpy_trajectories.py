"""Chain trajectories under the pyramid likelihood vs the hard mask (SAMPLING_RESULTS 9.150 b): theta + b1 against trajectory number, warm dispersed starts.
    python plot_cosmo3_jpy_trajectories.py -> figures/cosmo3_jpy_trajectories.png, results/cosmo3_jpy_trajectories.json"""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); TR = [0.3152, 0.8079, 0.6736, None]; NM = [r"$\Omega_m$", r"$\sigma_8$", r"$h$", r"$b_1$"]
RUNS = [("jpy_bm_mask_k03", "bimodal, hard mask k <= 0.3", "C0"), ("jpy_bm_L1_k03", "bimodal, pyramid L1 (7.8 Mpc/h cells)", "C1"), ("jpy_bm_L2_k03", "bimodal, pyramid L2 (15.6 Mpc/h)", "C2"), ("jpy_kick_L2_k03", "production kick, pyramid L2", "C3")]
fig, ax = plt.subplots(1, 4, figsize=(17, 4.2), constrained_layout=True); out = {}
for run, lab, col in RUNS:
    first = True
    for f in sorted((R / f"cosmo3_muse_{run}/jhmc").glob("chain_c*.json")):
        rec = json.loads(f.read_text())["rec"]
        if not rec:
            continue
        x = np.array([[q["Om"], q["s8"], q["h"], q["p"][3]] for q in rec]); n = len(x); acc = np.mean([q["acc"] for q in rec[n // 2:]]); ex = np.mean([q["dH"] is None for q in rec[n // 2:]])
        pick = [min(t, n - 1) for t in (0, 10, 25, 50, 100, 200, n - 1)]; late = x[n // 2:]; out[f"{run}/{f.stem[6:]}"] = dict(n=n, acc=float(acc), exits=float(ex), late_mean=late.mean(0).tolist(), late_sd=late.std(0).tolist())
        print(f"{run:16s} {f.stem[6:]} n {n:4d} acc {acc:.2f} exits {ex:.2f} | sigma_8 at t 0/10/25/50/100/200/last: " + " ".join(f"{x[t, 1]:.3f}" for t in pick) + " | Omega_m: " + " ".join(f"{x[t, 0]:.3f}" for t in pick) + f" | second half mean Om {late[:, 0].mean():.4f} s8 {late[:, 1].mean():.4f} h {late[:, 2].mean():.4f} b1 {late[:, 3].mean():.4f}")
        for j in range(4):
            ax[j].plot(x[:, j], color=col, lw=0.9, label=lab if (first and j == 0) else None)
        first = False
for j in range(4):
    ax[j].set_title(NM[j]); ax[j].set_xlabel("trajectory")
    if TR[j] is not None:
        ax[j].axhline(TR[j], color="k", ls=":", lw=1)
ax[0].legend(fontsize=7, frameon=False); fig.suptitle("Abacus ph3001, unknown phases, FoG strength fixed, white noise: chain trajectories, pyramid likelihood vs hard mask (dotted: truth)", fontsize=10)
fig.savefig(ROOT / "figures" / "cosmo3_jpy_trajectories.png", dpi=160); (ROOT / "results" / "cosmo3_jpy_trajectories.json").write_text(json.dumps(out, indent=1)); print("-> figures/cosmo3_jpy_trajectories.png")
