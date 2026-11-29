"""Pooled corner plot of the invariance test (SAMPLING_RESULTS 9.163): field level vs P(k) only, as offsets from the truth, pooled over self-mocks.

    python plot_cosmo3_jdm_invariance.py [PREFIX=jdm2w_inv]      -> figures/cosmo3_jdm_invariance_<PREFIX>.png

Field level: the truth-started chains `cosmo3_muse_<PREFIX>_s<seed>/jhmc/chain_c0.json` (one per seed), every trajectory kept (a chain started at the truth
is in equilibrium from trajectory 0), theta - theta_true pooled over seeds = a sample of the AVERAGE posterior about the truth -- under-dispersed while the
chains are short (each has moved only part of its posterior's width). P(k) only: cosmo3_dm_pk_baseline.py samples of the same seeds, pooled the same way.
Colours: P(k) grey, field red (the diagrams/ style).
"""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from hyppm.plotting.corner import corner             # noqa: E402
import cmocean                                       # noqa: E402
from matplotlib.colors import to_hex                 # noqa: E402
PRE = sys.argv[1] if len(sys.argv) > 1 else "jdm2w_inv"; R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); PK = R / "cosmo3_dm_pk_baseline_mf2"
TR = np.array([0.3152, 0.8079, 0.6736]); GREY = "#8c8c8c"; RED = to_hex(cmocean.cm.balance(0.80)); fld, pks, seeds, nn = [], [], [], []
for d in sorted(R.glob(f"cosmo3_muse_{PRE}_s*")):
    s = int(d.name.split("_s")[-1]); f = d / "jhmc/chain_c0.json"; g = PK / f"samples_{s}.npz"
    if f.exists() and g.exists():
        x = np.array([[q["Om"], q["s8"], q["h"]] for q in json.loads(f.read_text())["rec"]]); fld.append(x - TR); pks.append(np.load(g)["q"].astype(float) - TR); seeds.append(s); nn.append(len(x))
n = min(nn); F = np.concatenate([x[:n] for x in fld]); m = min(map(len, pks)); P = np.concatenate([p[:m] for p in pks]); sm = np.array([x[:n].mean(0) for x in fld]); se = sm.std(0, ddof=1) / np.sqrt(len(seeds))
title = (f"{len(seeds)} self-mocks, chains started at the truth: offsets from truth, pooled\nfield level: {n} trajectories per seed (short: under-dispersed)\n"
         f"field mean over seeds / standard error = {sm.mean(0)[0] / se[0]:+.1f}, {sm.mean(0)[1] / se[1]:+.1f}, {sm.mean(0)[2] / se[2]:+.1f}")
fig, _ = corner({"$P(k)$ only": P, "field level (joint HMC)": F}, names=[r"$\Delta\Omega_m$", r"$\Delta\sigma_8$", r"$\Delta h$"], truth=[0, 0, 0], title=title, colors=[GREY, RED],
                ticks=[[-0.1, 0.0, 0.1], [-0.03, 0.0, 0.03], [-0.1, 0.0, 0.1]])
fig.savefig(ROOT / "figures" / f"cosmo3_jdm_invariance_{PRE}.png", dpi=170)
print(f"{PRE}: seeds {seeds}, {n} trajectories each; pooled field mean {np.round(F.mean(0), 4)} sd {np.round(F.std(0), 4)}; mean over seeds {np.round(sm.mean(0), 4)} +- {np.round(se, 4)}; "
      f"pooled P(k) mean {np.round(P.mean(0), 4)} sd {np.round(P.std(0), 4)}; sd ratio P(k) / field {np.round(P.std(0) / F.std(0), 1)}; sd of the seeds' field means {np.round(sm.std(0, ddof=1), 4)}")
