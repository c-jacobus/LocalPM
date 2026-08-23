"""Follow-up to `diagnose_leave_one_chunk_oracle.py` (this session): that test found the
res_super=512 k_F anomaly is NOT uniform across the 8 chunks -- 3 of 8 chunks account for ~86% of
the total, one contributes ~nothing. This script checks the simplest candidate explanation: chunks
that sit further from the box's mean density at the LARGE-SCALE (super-box) level carry more of the
actual k_F(super) mode's own power to begin with, so the SAME fractional reconstruction error
translates into a larger ABSOLUTE contribution to that mode -- i.e. the anomaly's per-chunk
non-uniformity may just reflect which chunks happen to carry more cosmic-variance weight for this
one mode/realization, not a per-chunk defect that varies in KIND.

Correlates each chunk's own core-region large-scale mean overdensity, peak density, and std against
its `improvement` (leave-one-chunk-oracle score) from the prior diagnostic. Pure numpy, CPU only,
reuses the same cached arrays.
"""
import numpy as onp

import multi_chunk_resolution_scan as mcrs

TAG = "512_seed1"
RES_SUPER = 512
N_CHUNKS_PER_AXIS = 2
RES_SUB_CORE = RES_SUPER // N_CHUNKS_PER_AXIS

IMPROVEMENTS = {
    (0, 0, 0): 0.023047, (0, 0, 1): 0.003472, (0, 1, 0): 0.036282, (0, 1, 1): 0.002678,
    (1, 0, 0): -0.000086, (1, 0, 1): 0.006930, (1, 1, 0): 0.018587, (1, 1, 1): 0.001801,
}


def main():
    delta_mono = onp.load(mcrs.CACHE_DIR / f"mono_{TAG}.npy")

    rows = []
    for ix in range(N_CHUNKS_PER_AXIS):
        for iy in range(N_CHUNKS_PER_AXIS):
            for iz in range(N_CHUNKS_PER_AXIS):
                lo_x, hi_x, lo_y, hi_y, lo_z, hi_z = mcrs.chunk_bounds(RES_SUB_CORE, ix, iy, iz)
                core_true = delta_mono[lo_x:hi_x, lo_y:hi_y, lo_z:hi_z]
                core_tiled = onp.load(mcrs.CACHE_DIR / f"chunk_{TAG}_{ix}{iy}{iz}.npy")
                mean_delta = float(core_true.mean())
                max_delta = float(core_true.max())
                std_delta = float(core_true.std())
                bias = float((core_tiled - core_true).mean())
                rows.append({"chunk": (ix, iy, iz), "improvement": IMPROVEMENTS[(ix, iy, iz)],
                            "mean_delta": mean_delta, "abs_mean_delta": abs(mean_delta),
                            "max_delta": max_delta, "std_delta": std_delta, "bias": bias})

    print(f"{'chunk':>10} {'improvement':>12} {'mean_delta':>11} {'|mean_delta|':>12} "
         f"{'max_delta':>10} {'std_delta':>10} {'bias':>10}")
    for r in sorted(rows, key=lambda r: -r["improvement"]):
        print(f"{str(r['chunk']):>10} {r['improvement']:>12.6f} {r['mean_delta']:>11.5f} "
             f"{r['abs_mean_delta']:>12.5f} {r['max_delta']:>10.3f} {r['std_delta']:>10.4f} "
             f"{r['bias']:>10.5f}")

    imp = onp.array([r["improvement"] for r in rows])
    for key in ("mean_delta", "abs_mean_delta", "max_delta", "std_delta", "bias"):
        vals = onp.array([r[key] for r in rows])
        corr = float(onp.corrcoef(imp, vals)[0, 1])
        print(f"corr(improvement, {key}) = {corr:.4f}")


if __name__ == "__main__":
    main()
