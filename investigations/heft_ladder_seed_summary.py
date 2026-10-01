"""Reproducibility of the RECOMMENDED MAP configuration -- realistic DESI-LRG noise + the k_max
ladder with a taper -- across independent truth realizations.

Reported because this track's own case for the taper is VARIANCE, not the mean: with a hard mask
the cross-seed spread was 172% with seven carry failures, with a taper 4.2% with none. The mean
alone would not distinguish a method that works from one that works on average.

Also re-checks CARRY per seed: a stage must not degrade any shell already inside the previous
stage's band. That is this track's own per-shell, phase-resolved analogue of the standard EFT
Lambda-independence test, and it is the property that makes a laddered result trustworthy.
"""
import json
from pathlib import Path

import numpy as onp

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def main():
    runs = {}
    for p in sorted(RESULTS_DIR.glob("heft_map_improve_ladder_n250_res64_nf5.966*.json")):
        d = json.loads(p.read_text())
        runs[d.get("truth_seed", 0)] = d
    if not runs:
        print("no seeded ladder runs yet"); return

    ref = next(iter(runs.values()))
    k_lab = [f"{r['k_lo']:.3f}-{r['k_hi']:.3f}" for r in ref["map"]]
    seeds = sorted(runs)
    print(f"RECOMMENDED CONFIG: realistic DESI-LRG noise (noise_frac=5.966) + k_max ladder, "
          f"taper width 6, cold start, bias fixed, 250 iters")
    print(f"{len(seeds)} truth realizations: seeds {seeds}\n")

    print(f"cos(dphi) at the MAP")
    print(f"{'seed':>6s} " + " ".join(f"{s:>12s}" for s in k_lab))
    print("-" * 72)
    arr = []
    for s in seeds:
        c = [r["cos_dphi"] for r in runs[s]["map"]]
        arr.append(c)
        print(f"{s:6d} " + " ".join(f"{v:12.4f}" for v in c))
    arr = onp.asarray(arr)
    print("-" * 72)
    print(f"{'mean':>6s} " + " ".join(f"{v:12.4f}" for v in arr.mean(0)))
    print(f"{'sd':>6s} " + " ".join(f"{v:12.4f}" for v in arr.std(0, ddof=1)
                                    if len(seeds) > 1) if len(seeds) > 1 else "")
    if len(seeds) > 1:
        rel = arr.std(0, ddof=1) / onp.abs(arr.mean(0))
        print(f"{'sd/mean':>6s} " + " ".join(f"{v*100:11.2f}%" for v in rel))
        print(f"\nrange (max-min)/mean per shell: "
              + " ".join(f"{(arr.max(0)[i]-arr.min(0)[i])/abs(arr.mean(0)[i])*100:.1f}%"
                         for i in range(arr.shape[1])))

    print(f"\n\nCARRY check per seed -- does any stage DEGRADE a shell already inside the "
          f"previous stage's band?")
    print(f"{'seed':>6s}  {'verdict':>10s}   worst per-shell drop across stage transitions")
    print("-" * 78)
    for s in seeds:
        st = [x for x in runs[s]["stages"] if "rows" in x]
        drops, ok = [], True
        for a, b in zip(st[:-1], st[1:]):
            ca = onp.array([r["cos_dphi"] for r in a["rows"]])
            cb = onp.array([r["cos_dphi"] for r in b["rows"]])
            # only shells inside the EARLIER stage's own band are subject to the carry test
            kmax_a = a.get("k_max") or 1e9
            inband = onp.array([r["k_hi"] <= kmax_a for r in a["rows"]])
            if inband.any():
                d = (cb - ca)[inband]
                drops.append(float(d.min()))
                if d.min() < -0.01:
                    ok = False
        v = "CARRY OK" if ok else "CARRY FAIL"
        print(f"{s:6d}  {v:>10s}   " + " ".join(f"{x:+.4f}" for x in drops))

    out = RESULTS_DIR / "heft_ladder_lrgnoise_seed_summary.json"
    out.write_text(json.dumps({"seeds": seeds,
                               "cos_dphi": arr.tolist(),
                               "k_labels": k_lab}, indent=1))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
