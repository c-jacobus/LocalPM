"""Fast compression (2-step forward, short MAP) vs the matched 120-iteration one on the SAME simulations (SAMPLING_RESULTS 9.120). CPU.
    python cosmo3_sbi_fast_vs_matched.py FAST MATCHED      # e.g. x128_np2 "g128_k03_d+g128_k03_e@80"
Posterior sd (median), pull sd and 68% coverage by leave-one-out ABC on the common simulations; error correlation of the two field estimators."""
import json, sys
from pathlib import Path
import numpy as np
FAST, MATCHED = sys.argv[1], sys.argv[2]; sys.argv = sys.argv[:1]
import cosmo3_sbi_score_fit as F                      # noqa: E402


def ids(run):
    return sum([[int(f.stem.split("_")[1]) for f in sorted((F.R / f"cosmo3_sbi_{r}").glob("t_*.npz"))] for r in run.split("@")[0].split("+")], [])


ia, ib = ids(FAST), ids(MATCHED); com = sorted(set(ia) & set(ib)); pa = [ia.index(i) for i in com]; pb = [ib.index(i) for i in com]
its, P, s8, T, U, pk, _ = F.load(FAST); P, s8, T, pk = P[pa], s8[pa], T[pa], pk[pa]; _, Pm, _, Tm, _, _, _ = F.load(MATCHED); Tm = Tm[pb]; assert np.allclose(P, Pm[pb])
Y = np.c_[P, P[:, 0] / P[:, 2] ** 2, s8]; tp = F.crossfit(np.c_[np.log(np.abs(pk[:, 0::2])), pk[:, 1::2] / pk[:, 0::2]], P, quad=False); out = dict(fast=FAST, matched=MATCHED, n=len(com))
print(f"{len(com)} common simulations; columns " + " ".join(F.NAMES))


def row(lab, Th):
    r, m, s = F.abc_loo(Th, Y); pl = (m - Y) / s
    print(f"  {lab:38s} sd " + " ".join(f"{v:.4f}" for v in np.median(s, 0)) + " | pull sd " + " ".join(f"{v:.2f}" for v in pl.std(0)) + " | 68% " + " ".join(f"{v:.2f}" for v in (np.abs(r - 0.5) < 0.34).mean(0)))
    out[lab] = dict(sd=np.median(s, 0).tolist(), pull_sd=pl.std(0).tolist()); return Th


row("band powers", tp)
for j, k in enumerate(its):
    tf = row(f"fast, {k} its", F.crossfit(T[:, j], P, quad=True)); row(f"fast, {k} its + band powers", F.crossfit(np.c_[T[:, j], tp], P, quad=True))
tm = row("matched, 120 its", F.crossfit(Tm[:, -1], P, quad=True)); row("matched, 120 its + band powers", F.crossfit(np.c_[Tm[:, -1], tp], P, quad=True))
row("fast + matched + band powers", F.crossfit(np.c_[T[:, -1], Tm[:, -1], tp], P, quad=False))
c = [float(np.corrcoef(tf[:, q] - P[:, q], tm[:, q] - P[:, q])[0, 1]) for q in range(4)]; print("  error correlation, fast (last) vs matched: " + " ".join(f"{v:.2f}" for v in c)); out["err_corr"] = c
(Path(__file__).resolve().parents[1] / "results" / f"cosmo3_sbi_fast_vs_matched_{FAST}.json").write_text(json.dumps(out, indent=1))
