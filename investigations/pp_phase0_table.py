"""Side-by-side P/P_Q - 1 and 1 - r per band for a baseline record and pair-correction variants (results/quijote_hr_matched_*.json).
    python pp_phase0_table.py SIM base_tag tag1 [tag2 ...]
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sim, tags = sys.argv[1], sys.argv[2:]
recs = {t: json.load(open(REPO / "results" / f"quijote_hr_matched_{sim}_{t}.json")) for t in tags}
base = recs[tags[0]]
print(f"{'band':>13} | " + " | ".join(f"{t[-26:]:>26}" for t in tags))
print(f"{'':>13} | " + " | ".join(f"{'P-1      1-r':>26}" for _ in tags))
for i, s in enumerate(base["shells"]):
    row = f"{s['k_lo']:.3f}-{s['k_hi']:.3f} | "
    cells = []
    for t in tags:
        sh = recs[t]["shells"][i]
        cells.append(f"{sh['P_ratio_minus_1']:+.4f}  {sh['one_minus_r']:.2e}")
    print(row + " | ".join(f"{c:>26}" for c in cells))
print("\nrelative to the baseline (dP in points of P, 1-r ratio):")
for i, s in enumerate(base["shells"]):
    cells = []
    for t in tags[1:]:
        sh = recs[t]["shells"][i]
        cells.append(f"{100 * (sh['P_ratio_minus_1'] - s['P_ratio_minus_1']):+.2f} pts  x{sh['one_minus_r'] / max(s['one_minus_r'], 1e-30):.3f}")
    print(f"{s['k_lo']:.3f}-{s['k_hi']:.3f} | " + " | ".join(f"{c:>26}" for c in cells))
for t in tags:
    r = recs[t]["run"]
    ev = r["evolved"]
    print(f"{t}: t_dyn {r['t_dynamics']:.1f} s (compile incl.), t_fwd {r['t_forward']:.0f} s; field sigma {ev['sigma']:.3f} skew {ev['skew']:+.1f} max {ev['max']:.0f} f(>10) {ev['frac_gt_10']:.4f}")
