"""Corner plot of the score-compression SBI posteriors (cosmo3_sbi_score.py / cosmo3_sbi_score_fit.py) for ONE simulation taken as data.

    python plot_cosmo3_sbi_score_corner.py RUN [INDEX [ITS0]]   # INDEX default (or -1): the simulation closest to the prior box's centre;
                                                               # ITS0 = iterations of the warm-start MAPs a continuation run began from (label only)
Series: P0 + P2 band powers, the field summary (last MAP checkpoint), both. Each is p(theta | summary of this data) by local-linear ABC on the
other simulations; the samples are the regression-adjusted neighbours resampled by their kernel weights. -> figures/cosmo3_sbi_score_corner_<RUN>_<i>.png
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
RUN = sys.argv[1]; IDX = int(sys.argv[2]) if len(sys.argv) > 2 and int(sys.argv[2]) >= 0 else None; ITS0 = int(sys.argv[3]) if len(sys.argv) > 3 else 0; sys.argv = sys.argv[:1]
import cosmo3_sbi_score_fit as F                      # noqa: E402
from hyppm.plotting.corner import corner             # noqa: E402

its, P, s8, T, U, pk, sec = F.load(RUN); Y = np.c_[P, P[:, 0] / P[:, 2] ** 2, s8]
if IDX is None:
    z = (P - P.mean(0)) / P.std(0); IDX = int(np.argmin((z ** 2).sum(1)))
Xpk = np.c_[np.log(np.abs(pk[:, 0::2])), pk[:, 1::2] / pk[:, 0::2]]; Th_pk = F.crossfit(Xpk, P, quad=False)
ser = {r"$P_0+P_2$ band powers": Th_pk, f"field summary (MAP, {its[-1] + ITS0} its)": F.crossfit(T[:, -1], P, quad=True),
       "field + band powers": F.crossfit(np.c_[T[:, -1], Th_pk], P, quad=True)}
rng = np.random.default_rng(0); cols = [4, 5, 2, 3]; S = {}
for lab, Th in ser.items():
    adj, w = F.abc_one(Th, Y, IDX); S[lab] = adj[rng.choice(len(w), 6000, p=w)][:, cols]
    m = w @ adj; sd = np.sqrt(w @ (adj - m) ** 2)
    print(f"{lab:38s} " + " ".join(f"{a:.4f}+-{b:.4f}" for a, b in zip(m[cols], sd[cols])) + f"   ({len(w)} neighbours, effective {1 / (w ** 2).sum():.0f})")
print(f"{'truth (sim ' + str(IDX) + ')':38s} " + " ".join(f"{v:.4f}" for v in Y[IDX, cols]))
fig, _ = corner(S, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$", r"$b_1$"], truth=list(Y[IDX, cols]),
                title=f"Score compression + SBI, unknown phases\n{RUN}, simulation {IDX} as data, {len(Y)} simulations")
out = Path(__file__).resolve().parents[1] / "figures" / f"cosmo3_sbi_score_corner_{RUN}_{IDX}.png"; fig.savefig(out, dpi=170); print("->", out)
