"""Joint HMC posterior at 0.125 vs 1 Gpc^3/h^3 as one corner plot (SAMPLING_RESULTS 9.141). SELF-MOCKS (seed 1000 at the SBI fiducial), not Abacus.
    python plot_cosmo3_jh_volume_corner.py  -> figures/cosmo3_jh_volume_corner.png
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); R = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
from hyppm.plotting.corner import corner             # noqa: E402

S = {}; truth = json.loads((ROOT / "results/cosmo3_jh_report_jh256_k03.json").read_text())["truth"][:4]
for run, lab, tags, burn in [("jh128_k03", r"joint HMC, $128^3$, 500 Mpc/$h$ (0.125 Gpc$^3$): 6 chains, R-hat $\leq$ 1.10", ["l192a", "l192b", "l192c", "l192d", "l192e", "l192f"], 30),
                             ("jh256_k03", r"joint HMC, $256^3$, 1 Gpc/$h$ (1 Gpc$^3$): 4 chains, R-hat 1.5-1.65 (unconverged)", ["c0", "c1", "c2", "c3"], 80)]:
    X = np.concatenate([np.array([[r["Om"], r["s8"], r["h"], r["p"][3]] for r in json.loads((R / f"cosmo3_muse_{run}/jhmc/chain_{t}.json").read_text())["rec"][burn:]]) for t in tags])
    S[lab] = X; print(run, len(X), X.mean(0).round(4), X.std(0).round(4))
fig, _ = corner(S, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$", r"$b_1$"], truth=truth, title="Self-mock (seed 1000), unknown phases, $k \\leq 0.3$:\njoint HMC over phases + parameters at two volumes")
fig.savefig(ROOT / "figures/cosmo3_jh_volume_corner.png", dpi=170); print("-> figures/cosmo3_jh_volume_corner.png")
