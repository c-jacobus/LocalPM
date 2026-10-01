"""Accuracy side of the SUMMARY.md sec-14 speed test: compares every cached whole-box result
(the existing `res_pm` sweep plus this test's own `budget_frac`/`unroll` variants) against the
SAME real Quijote Gadget ground truth, with NO cropping, at Quijote's own native RES=512 mesh.

Reports the phase channel (`r(k)`) and the amplitude channel (`P_ratio`) SEPARATELY, per this
project's standing rule -- the whole sec-14 argument is that the cost reductions land in the
amplitude channel, which a free `T(k)` nuisance absorbs at fixed cosmology, while the phase
channel (the deliverable for IC inference) is what must survive.

Also reports each arm against the `F(k)=1` information ceiling (0.456 h/Mpc at DESI LRG density),
since that -- not the N-body-truth bar the resolution standard was set against -- is what bounds
the sampler.
"""
import json
from pathlib import Path

import numpy as onp

from abacus_realphase_wholebox_vs_abacus_res768 import power_and_cross
from quijote_realphase_wholebox_compare import (
    BOXSIZE_SUPER, RES_PM as RES_ANALYSIS, CACHE_DIR as WHOLEBOX_CACHE_DIR,
)

SWEEP_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_meshres_sweep")
BUDGET_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_budget_speed")
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
K_CEILING = 0.456   # F(k)=1 at DESI LRG density (PHASE_RESULTS.md, measured P_eps)


def summarize(k, Pa, Pb, r, kmax):
    m = (k > 0) & (k <= kmax)
    ratio = Pa[m] / Pb[m]
    return {"max_abs_P_ratio_minus1": float(onp.max(onp.abs(ratio - 1.0))),
            "mean_P_ratio": float(onp.mean(ratio)),
            "max_1_minus_r": float(onp.max(1.0 - r[m]))}


def main():
    truth = onp.load(WHOLEBOX_CACHE_DIR / "quijote_true_delta_deconv_res512_z0.npy").astype(onp.float64)

    arms = []
    for res_pm in (256, 384, 512, 768, 1024):
        p = SWEEP_DIR / f"delta_meshres{res_pm}.npy"
        if p.exists():
            arms.append((f"res_pm={res_pm} bf=1 u=1 (sweep)", p, None))
    for p in sorted(BUDGET_DIR.glob("delta_respm*.npy")):
        meta_p = BUDGET_DIR / p.name.replace("delta_", "meta_").replace(".npy", ".json")
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else None
        lbl = p.stem.replace("delta_", "")
        arms.append((lbl, p, meta))

    rows = []
    print(f"{'arm':38s} {'t_dyn':>8s} | "
          f"{'r@0.1':>7s} {'r@0.3':>7s} {'r@0.456':>8s} {'r@1.0':>7s} | "
          f"{'P@0.1':>7s} {'P@0.3':>7s} {'P@0.456':>8s} {'P@1.0':>7s}")
    print("-" * 118)
    for label, path, meta in arms:
        delta = onp.load(path).astype(onp.float64)
        k, Pa, Pb, r, n_modes = power_and_cross(delta, truth, BOXSIZE_SUPER,
                                                n_bins=RES_ANALYSIS // 2)
        ratio = Pa / Pb
        def at(kt):
            i = int(onp.argmin(onp.abs(k - kt)))
            return r[i], ratio[i]
        vals = [at(x) for x in (0.1, 0.3, K_CEILING, 1.0)]
        t = f"{meta['t_dyn_s']:.1f}s" if meta else "--"
        print(f"{label:38s} {t:>8s} | "
              + " ".join(f"{v[0]:7.4f}" for v in vals[:1])
              + " " + " ".join(f"{v[0]:7.4f}" for v in vals[1:2])
              + " " + f"{vals[2][0]:8.4f}" + " " + f"{vals[3][0]:7.4f}" + " | "
              + " ".join(f"{v[1]:7.4f}" for v in vals[:2])
              + " " + f"{vals[2][1]:8.4f}" + " " + f"{vals[3][1]:7.4f}")
        row = {"arm": label, "t_dyn_s": (meta or {}).get("t_dyn_s"),
               "at_k": {f"{kt}": {"r": float(v[0]), "P_ratio": float(v[1])}
                        for kt, v in zip((0.1, 0.3, K_CEILING, 1.0), vals)}}
        for kmax, name in ((0.1, "k_le_0.1"), (K_CEILING, "k_le_ceiling_0.456"),
                           (1.0, "k_le_1.0")):
            row[name] = summarize(k, Pa, Pb, r, kmax)
        rows.append(row)

    print()
    print("band summaries (max over band):")
    print(f"{'arm':38s} | {'k<=0.1: max(1-r)':>17s} {'|dP|':>8s} | "
          f"{'k<=0.456: max(1-r)':>19s} {'|dP|':>8s}")
    print("-" * 100)
    for row in rows:
        a = row["k_le_0.1"]; b = row["k_le_ceiling_0.456"]
        print(f"{row['arm']:38s} | {a['max_1_minus_r']:17.3e} {a['max_abs_P_ratio_minus1']:8.4f} | "
              f"{b['max_1_minus_r']:19.3e} {b['max_abs_P_ratio_minus1']:8.4f}")

    out = RESULTS_DIR / "budget_speed_accuracy_compare.json"
    out.write_text(json.dumps({"k_ceiling": K_CEILING, "boxsize": BOXSIZE_SUPER,
                               "res_analysis": RES_ANALYSIS, "arms": rows}, indent=1))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
