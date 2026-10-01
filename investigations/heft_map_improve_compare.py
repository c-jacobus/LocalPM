"""Scores the MAP-improvement arms against the plain-L-BFGS baseline on the phase channel.

Every arm shares the same mock, cold start and metrics (`heft_p3_1_map_improve.build_problem`), so
`cos(dphi)` is directly comparable across arms at equal budget. Arms measured at a DIFFERENT noise
level are listed separately -- they are a different inference problem, not a better optimizer.
"""
import json
import glob
from pathlib import Path

import numpy as onp

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
BASE = RESULTS_DIR / "heft_bias_vs_phase_full_res64_nf0.1.json"


def rows_of(d, key="map"):
    return [r["cos_dphi"] for r in d[key]], [r["med_abs_dphi"] for r in d[key]]


def main():
    entries = []
    if BASE.exists():
        b = json.loads(BASE.read_text())
        entries.append(("baseline L-BFGS 250 (nf=0.1)", b, 0.1))
    for p in sorted(RESULTS_DIR.glob("heft_map_improve_*.json")):
        d = json.loads(p.read_text())
        nm = d["mode"] + (f"-{d['stage1_arm']}" if d.get("stage1_arm") else "")
        tag = f"{nm:16s} n={d['n_iters']:<5d}"
        entries.append((f"{tag} (nf={d['noise_frac']:g})", d, d["noise_frac"]))
    if not entries:
        print("no results yet"); return

    ref = entries[0][1]
    k_lab = [f"{r['k_lo']:.3f}-{r['k_hi']:.3f}" for r in ref["map"]]

    for nf in sorted({e[2] for e in entries}):
        sel = [e for e in entries if e[2] == nf]
        print(f"\n{'='*112}\ncos(dphi) at the MAP -- noise_frac = {nf:g}"
              + ("   [TIGHT PLACEHOLDER, ~60x tighter than real LRG]" if nf < 1
                 else "   [REALISTIC DESI-LRG shot noise]")
              + f"\n{'='*112}")
        print(f"{'arm':38s} " + " ".join(f"{s:>12s}" for s in k_lab) + f" {'fracgap':>9s}")
        print("-" * 112)
        for lbl, d, _ in sel:
            c, _m = rows_of(d)
            fg = (d["nlp_start"] - d["nlp_map"]) / (d["nlp_start"] - d["nlp_truth"])
            print(f"{lbl:38s} " + " ".join(f"{v:12.4f}" for v in c) + f" {fg:9.4f}")
        print(f"{'(cold start)':38s} "
              + " ".join(f"{r['cos_dphi']:12.4f}" for r in sel[0][1]["start"]))

        print(f"\n{'med|dphi| [rad]':38s} " + " ".join(f"{s:>12s}" for s in k_lab))
        print("-" * 112)
        for lbl, d, _ in sel:
            _c, m = rows_of(d)
            print(f"{lbl:38s} " + " ".join(f"{v:12.4f}" for v in m))

    # per-stage trace for the multi-stage arms -- shows whether a stage LOSES the phase it gained
    for lbl, d, _ in entries:
        st = d.get("stages") or []
        if len(st) > 1 and any("rows" in s for s in st):
            print(f"\n{'-'*112}\nstage trace: {lbl}   (does a later stage destroy earlier phase?)")
            for s in st:
                if "rows" not in s:
                    continue
                nm = s.get("stage") or (f"k_max={s['k_max']:.4f}" if s.get("k_max") else "full-k")
                c = [r["cos_dphi"] for r in s["rows"]]
                print(f"   {nm:22s} " + " ".join(f"{v:8.4f}" for v in c)
                      + f"   -lnP_full={s['nlp_full']:.4e}")
            c = [r["cos_dphi"] for r in d["map"]]
            print(f"   {'FINAL':22s} " + " ".join(f"{v:8.4f}" for v in c))


if __name__ == "__main__":
    main()
