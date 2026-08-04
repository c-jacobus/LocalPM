"""Aggregate the multi-chunk forward-assembly seed scan (seeds 0-4) into mean +/- std error bars
(RESULTS.md, twenty-first session continuation, item 2)."""
import json
from pathlib import Path

import numpy as onp

RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/p_suite")

# seed=0's numbers come from the ORIGINAL multi_chunk_assembly_forward.json (ran before this
# seed-scan script existed); seeds 1-4 come from the seed-scan's own per-seed JSON files.
with open(RESULTS_DIR / "multi_chunk_assembly_forward.json") as f:
    seed0_raw = json.load(f)
seed0 = {
    "seed": 0, "rel_rms": seed0_raw["rel_rms"],
    "max_1mr_science_band": seed0_raw["max_1mr_science_band"],
    "max_ampdev_science_band": seed0_raw["max_ampdev_science_band"],
    "rms_near_seam": seed0_raw["rms_near_seam"], "rms_deep_interior": seed0_raw["rms_deep_interior"],
    "seam_ratio": seed0_raw["rms_near_seam"] / seed0_raw["rms_deep_interior"],
    "even_odd_power_ratio": seed0_raw["even_odd_power_ratio"],
}

results = [seed0]
for seed in [1, 2, 3, 4]:
    path = RESULTS_DIR / f"multi_chunk_seed_scan_seed{seed}.json"
    if path.exists():
        with open(path) as f:
            results.append(json.load(f))

print(f"n = {len(results)} realizations (seeds: {[r['seed'] for r in results]})\n")

fields = ["rel_rms", "max_1mr_science_band", "max_ampdev_science_band", "seam_ratio", "even_odd_power_ratio"]
labels = {"rel_rms": "assembled rel_rms", "max_1mr_science_band": "max(1-r) k<0.1",
         "max_ampdev_science_band": "max|amp_ratio-1| k<0.1", "seam_ratio": "seam/interior RMS ratio",
         "even_odd_power_ratio": "comb even/odd power ratio"}

summary = {}
for field in fields:
    vals = onp.array([r[field] for r in results])
    mean, std = float(vals.mean()), float(vals.std())
    print(f"{labels[field]:30s}: {vals}  ->  mean={mean:.5f}  std={std:.5f}")
    summary[field] = {"values": vals.tolist(), "mean": mean, "std": std}

with open(RESULTS_DIR / "multi_chunk_seed_scan_summary.json", "w") as f:
    json.dump({"n_realizations": len(results), "seeds": [r["seed"] for r in results],
              "per_seed": results, "summary": summary}, f, indent=2)
