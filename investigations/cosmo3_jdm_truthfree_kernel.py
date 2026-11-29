"""Truth-free Abacus chains continued with the marginalised Laplacian kernel (SAMPLING_RESULTS 9.170).

    python cosmo3_jdm_truthfree_kernel.py   -> figures/cosmo3_jdm_truthfree_kernel.png, results/cosmo3_jdm_truthfree_kernel.json

`jdm2w_aba_L2` (ph3001, truth-free warm start, 4 chains) and its copy `jdm2w_aba_L2_Cmarg`, continued from the same saved states (trajectory 670-750) under
the likelihood with the coarse-grid double Laplacian kernel marginalised at the calibrated prior. Per chain: (Omega_m, sigma_8, h) against trajectory, the
original up to the switch (and beyond, if it has been continued without the kernel = the control), the kernel continuation after it; table of the mean over
the last 100 trajectories before the switch and over blocks after it."""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import cmocean
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from hyppm.plotting.style import use_prd_style        # noqa: E402
use_prd_style(); R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); TR = np.array([0.3152, 0.8079, 0.6736]); SW = [680, 670, 750, 700]; bal = cmocean.cm.balance; W = 20
ld = lambda run, i: np.array([[q["Om"], q["s8"], q["h"]] for q in json.loads((R / f"cosmo3_muse_{run}/jhmc/chain_c{i}.json").read_text())["rec"]])
A = [ld("jdm2w_aba_L2", i) for i in range(4)]; K = [ld("jdm2w_aba_L2_Cmarg", i) for i in range(4)]; sm = lambda x: np.convolve(x, np.ones(W) / W, mode="valid"); NM = [r"$\Omega_m$", r"$\sigma_8$", r"$h$"]
fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.3), gridspec_kw=dict(wspace=0.3))
for j in range(3):
    for i in range(4):
        ax[j].plot(np.arange(W - 1, len(A[i])), sm(A[i][:, j]), color="#8c8c8c", lw=1.3, label="no kernel" if i == 0 and j == 0 else None)
        if len(K[i]) > SW[i] + W:
            ax[j].plot(np.arange(SW[i] + W - 1, len(K[i])), sm(K[i][SW[i]:, j]), color=bal(0.85), lw=1.6, label="kernel marginalised, from the same state" if i == 0 and j == 0 else None)
        ax[j].plot(SW[i], A[i][SW[i] - W:SW[i], j].mean(), "o", color="#1f1f1e", ms=3.5)
    ax[j].axhline(TR[j], color="#1f1f1e", lw=0.9, ls=(0, (1, 2))); ax[j].set_xlabel("trajectory"); ax[j].set_ylabel(NM[j])
ax[0].legend(frameon=False, fontsize=9); fig.suptitle("Abacus ph3001, truth-free chains: continued with the marginalised kernel (dots: the switch; dotted: truth; running mean over 20)", fontsize=11, y=0.99)
fig.savefig(ROOT / "figures" / "cosmo3_jdm_truthfree_kernel.png", dpi=170, bbox_inches="tight")
n = min(len(K[i]) - SW[i] for i in range(4)); pre = np.array([A[i][SW[i] - 100:SW[i]].mean(0) for i in range(4)]); out = dict(switch=SW, n_after=int(n), pre=pre.tolist(), blocks=[])
print(f"trajectories after the switch: {[len(K[i]) - SW[i] for i in range(4)]}; original chains now {[len(a) for a in A]}")
print(f"before (last 100, no kernel): mean over chains {np.round(pre.mean(0), 4)}  per chain Omega_m {np.round(pre[:, 0], 4)} h {np.round(pre[:, 2], 4)}")
for b0 in range(0, n - 49, 50):
    blk = np.array([K[i][SW[i] + b0:SW[i] + b0 + 50].mean(0) for i in range(4)]); out["blocks"].append(dict(t0=b0, mean=blk.mean(0).tolist(), per_chain=blk.tolist()))
    print(f"after, +{b0:3d}..+{b0 + 49:<3d}: mean over chains {np.round(blk.mean(0), 4)}  change {np.round(blk.mean(0) - pre.mean(0), 4)} (+- {np.round((blk - pre).std(0, ddof=1) / 2, 4)})  per chain Omega_m {np.round(blk[:, 0], 4)} h {np.round(blk[:, 2], 4)}")
ctl = [a[SW[i]:] for i, a in enumerate(A)]
if min(map(len, ctl)) >= 50:
    m = min(map(len, ctl)); c = np.array([x[:m].mean(0) for x in ctl]); out["control"] = dict(n=int(m), mean=c.mean(0).tolist()); print(f"control (the same chains continued WITHOUT the kernel, {m} trajectories): mean {np.round(c.mean(0), 4)}  change {np.round(c.mean(0) - pre.mean(0), 4)}")
(ROOT / "results" / "cosmo3_jdm_truthfree_kernel.json").write_text(json.dumps(out, indent=1))
