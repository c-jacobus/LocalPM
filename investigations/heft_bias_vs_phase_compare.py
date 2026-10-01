"""Collects the bias-vs-phase ablation arms into the one table that answers the question:
does the MAP phase failure come from FITTING the bias parameters, or from the bias OPERATORS
themselves (with their coefficients known exactly)?

Reports `cos(dphi)` per shell (the phase channel proper) and `A` (the amplitude channel), plus
the fraction of the cold-start-to-truth `-lnP` gap each arm closed -- so a phase difference can be
distinguished from a mere difference in how far the optimizer got.
"""
import json
import sys
from pathlib import Path

import numpy as onp

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
ARM_ORDER = ["full", "bfit", "nolap", "linear", "matter"]
LABEL = {"full": "full bias (b FIXED at truth)",
         "bfit": "full bias, b PROFILED in fit",
         "nolap": "quadratics on, O_lap off",
         "linear": "quadratics OFF (linear+lap)",
         "matter": "pure matter (O_1 only)"}


def main():
    res = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    nf = sys.argv[2] if len(sys.argv) > 2 else "0.1"
    arms = {}
    for a in ARM_ORDER:
        p = RESULTS_DIR / f"heft_bias_vs_phase_{a}_res{res}_nf{nf}.json"
        if p.exists():
            arms[a] = json.loads(p.read_text())
        else:
            print(f"[missing] {p.name}")
    if not arms:
        print("no arms found"); return

    k_lab = [f"{r['k_lo']:.3f}-{r['k_hi']:.3f}" for r in next(iter(arms.values()))["map"]]
    print(f"\n{'='*104}\ncos(dphi) per k-shell AT THE MAP  (1.0 = perfect phase; bias exactly "
          f"known in every arm except 'bfit')\n{'='*104}")
    print(f"{'arm':34s} " + " ".join(f"{s:>12s}" for s in k_lab))
    print("-" * 104)
    for a in ARM_ORDER:
        if a not in arms:
            continue
        c = [r["cos_dphi"] for r in arms[a]["map"]]
        print(f"{LABEL[a]:34s} " + " ".join(f"{v:12.4f}" for v in c))
    print(f"\n{'start (identical cold draw)':34s} "
          + " ".join(f"{r['cos_dphi']:12.4f}" for r in next(iter(arms.values()))["start"]))

    print(f"\n{'='*104}\nmed|dphi| per shell [rad] AT THE MAP  (0 = perfect; pi/2~1.571 = random)"
          f"\n{'='*104}")
    print(f"{'arm':34s} " + " ".join(f"{s:>12s}" for s in k_lab))
    print("-" * 104)
    for a in ARM_ORDER:
        if a not in arms:
            continue
        m = [r["med_abs_dphi"] for r in arms[a]["map"]]
        print(f"{LABEL[a]:34s} " + " ".join(f"{v:12.4f}" for v in m))

    print(f"\n{'='*104}\nAmplitude channel A per shell AT THE MAP  (1.0 = correct amplitude)"
          f"\n{'='*104}")
    print(f"{'arm':34s} " + " ".join(f"{s:>12s}" for s in k_lab))
    print("-" * 104)
    for a in ARM_ORDER:
        if a not in arms:
            continue
        A = [r["A"] for r in arms[a]["map"]]
        print(f"{LABEL[a]:34s} " + " ".join(f"{v:12.4f}" for v in A))

    print(f"\n{'='*104}\nOptimizer progress -- distinguishes a real phase difference from an arm "
          f"that simply got further\n{'='*104}")
    print(f"{'arm':34s} {'-lnP start':>13s} {'-lnP MAP':>13s} {'-lnP truth':>13s} "
          f"{'frac gap closed':>16s} {'t_map':>8s}")
    print("-" * 104)
    for a in ARM_ORDER:
        if a not in arms:
            continue
        d = arms[a]
        s, m, t = d["nlp_start"], d["nlp_map"], d["nlp_truth"]
        frac = (s - m) / (s - t) if (s - t) != 0 else float("nan")
        print(f"{LABEL[a]:34s} {s:13.5e} {m:13.5e} {t:13.5e} {frac:16.4f} "
              f"{d['t_map_s']:7.0f}s")

    out = RESULTS_DIR / f"heft_bias_vs_phase_summary_res{res}_nf{nf}.json"
    out.write_text(json.dumps({a: arms[a] for a in arms}, indent=1))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
