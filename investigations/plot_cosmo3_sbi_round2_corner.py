"""Corner plot of one observation of the two-round SBI (cosmo3_sbi_round2.py fit must have run: it writes post2.npz).
    python plot_cosmo3_sbi_round2_corner.py BANK TAG K REF [DATA_TAG]
Series: round 1 (wide fast bank BANK + band powers), the wide matched bank REF + band powers, round 2 (targeted simulations of TAG_K; DATA_TAG = another
compression of them, e.g. r2m). -> figures/cosmo3_sbi_round2_corner_<DATA_TAG>_<K>.png"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
BANK, TAG, K, REF = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]; DTAG = sys.argv[5] if len(sys.argv) > 5 else TAG; sys.argv = sys.argv[:1]
import cosmo3_sbi_score_fit as F                      # noqa: E402
from hyppm.plotting.corner import corner             # noqa: E402

COLS = [4, 5, 2, 3]; rng = np.random.default_rng(0)


def ids(run):
    return sum([[int(f.stem.split("_")[1]) for f in sorted((F.R / f"cosmo3_sbi_{r}").glob("t_*.npz"))] for r in run.split("@")[0].split("+")], [])


def post(run, sim):
    its, P, s8, T, U, pk, _ = F.load(run); Y = np.c_[P, P[:, 0] / P[:, 2] ** 2, s8]; tp = F.crossfit(np.c_[np.log(np.abs(pk[:, 0::2])), pk[:, 1::2] / pk[:, 0::2]], P, quad=False)
    adj, w = F.abc_one(F.crossfit(np.c_[T[:, -1], tp], P, quad=True), Y, ids(run).index(sim)); return adj[:, COLS], w, len(P)


pr = np.load(F.R / f"cosmo3_sbi_{TAG}_{K}" / "prop.npz"); sim = int(pr["sim"]); z = np.load(F.R / f"cosmo3_sbi_{DTAG}_{K}" / "post2.npz"); truth = z["truth"]
n2 = len(list((F.R / f"cosmo3_sbi_{DTAG}_{K}").glob("t_*.npz"))); S = {}
for lab, (a, w, n) in [("round 1: wide bank, 2-step 40-its MAPs + band powers", post(BANK, sim)), ("wide bank, matched 120-its MAPs + band powers", post(REF, sim)),
                       (f"round 2: {n2} targeted sims, re-centred fiducial", (z["samples"], z["w"], n2))]:
    S[lab] = a[rng.choice(len(w), 6000, p=w)]; m = w @ a; s = np.sqrt(w @ (a - m) ** 2); print(f"{lab:52s} " + " ".join(f"{x:.4f}+-{y:.4f} ({(x - t) / y:+.1f})" for x, y, t in zip(m, s, truth)))
print("truth", truth)
fig, _ = corner(S, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$", r"$b_1$"], truth=list(truth), title=f"Two-round SBI, unknown phases, 128$^3$, $k\\leq0.3$\nobservation {K} (simulation {sim}), round 2 = {DTAG}")
out = Path(__file__).resolve().parents[1] / "figures" / f"cosmo3_sbi_round2_corner_{DTAG}_{K}.png"; fig.savefig(out, dpi=170); print("->", out)
