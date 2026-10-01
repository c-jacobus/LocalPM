"""Equal-budget evaluation of the collapse-only anneal arms: phase AND amplitude per shell.

For each run, the final iterate `x_final` is re-read and compared with its own truth field
(rebuilt from the run's recorded truth seed through the same whitening), per fixed physical shell,
aggregated BEFORE ratioing: `r`, `A = sqrt(P_fit/P_true)` and the amplitude-weighted `cos(dphi)`.
`A` is in the table because sec 52 found the band opening inflating the initial field's
`k ~ 0.1` power -- prior arbitrage -- and a phase number alone cannot show it.
"""
import json
import os
from pathlib import Path

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_map import rAcosdphi_by_kshell
from discodj.core.grids import get_fourier_grid

R = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
RES, BOX = 128, 250.0
ARMS = [("seed 0", "tslavedfull", "hs_collapse_anneal_tslavedfull"),
        ("seed 0", "tslaved", "hs_collapse_anneal_tslaved"),
        ("seed 0", "fixed", "hs_collapse_anneal_fixed"),
        ("seed 0", "fixed +200", "hs_collapse_anneal_fixed_cont"),
        ("seed 0", "flat", "hs_collapse_anneal_flat"),
        ("seed 1", "tslaved", "hs_collapse_anneal_tslaved_t1"),
        ("seed 1", "fixed", "hs_collapse_anneal_fixed_t1")]


def main():
    s2x, x2s, log_prior, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    kv = get_fourier_grid((RES,) * 3, boxsize=BOX, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = np.sqrt(sum(k ** 2 for k in np.broadcast_arrays(*kv)))
    k_edges = np.geomspace(2 * np.pi / BOX, np.pi * RES / BOX * 1.001, 6)
    truth = {}
    rows = {}
    print(f"  {'':7s} {'arm':<12s} {'its':>4s} {'-lnP@last snap':>11s} | per shell  cos / A   "
          f"(0.025-0.058 | 0.058-0.133 | 0.133-0.305 | 0.305-0.701)")
    for seedlab, lab, d in ARMS:
        p = R / d
        if not (p / "meta.json").exists():
            print(f"  {seedlab:7s} {lab:<12s} (not finished)")
            continue
        M = json.load(open(p / "meta.json"))
        ts = int(M.get("truth_seed", 0))
        if ts not in truth:
            truth[ts] = x2s(s2x(draw(np.random.default_rng(ts))).at[0, 0, 0].set(0.0))
        x = np.load(p / "frames.npz")["x_final"]
        tbl = rAcosdphi_by_kshell(x2s(x), truth[ts], kmag, k_edges)
        its = int(M["rungs"][0]["iters"]) + (200 if M.get("resumed_from") else 0)
        rows[(seedlab, lab)] = dict(its=its, nlp=M["meta"][-1]["nlp"],
                                    cos=[float(t[5]) for t in tbl[:4]],
                                    A=[float(t[4]) for t in tbl[:4]],
                                    r=[float(t[3]) for t in tbl[:4]],
                                    k_max=M["meta"][-1]["k_max"])
        rr = rows[(seedlab, lab)]
        print(f"  {seedlab:7s} {lab:<12s} {its:>4d} {rr['nlp']:>11.4e} | "
              + "  ".join(f"{c:+.3f}/{a:.2f}" for c, a in zip(rr["cos"], rr["A"]))
              + f"   (k_max {rr['k_max']:.3f})")
    json.dump({f"{a}|{b}": v for (a, b), v in rows.items()},
              open(Path(__file__).resolve().parent.parent / "results"
                   / "HS_COLLAPSE_ANNEAL_EVAL.json", "w"), indent=1)


if __name__ == "__main__":
    main()
