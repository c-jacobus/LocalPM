"""Is the per-chunk mean bias driving the res_super=512 k_F(super) anomaly
(`diagnose_leave_one_chunk_oracle.py`: corr=0.89 between a chunk's own real-space mean-density
bias and how much replacing it with the truth improves the anomaly) already present in the bare
2LPT INITIAL CONDITIONS, or does it emerge/change through each chunk's own 6 steps of local N-body
dynamics?

For each of the 8 chunk cores, compares:
  bias_2lpt   = mean(bare_2lpt_core - true_core)   -- static, one-shot IC approximation error
  bias_tiled  = mean(tiled_chunk_core - true_core)  -- after 6 BullFrog steps of local dynamics

If bias_tiled ~= bias_2lpt (same sign, same rough magnitude, high correlation), the chunk's own
LOCAL dynamics does not introduce new bias -- it inherits (and does not correct) whatever error
2LPT already had for that specific chunk/realization, meaning the anomaly is fundamentally an IC
(2LPT-approximation) limitation, not a dynamical one. If bias_tiled diverges substantially from
bias_2lpt, the chunk's own local evolution is itself introducing (or removing) bias beyond what
2LPT already had.

Pure numpy, CPU only, reuses cached fields (mono, tiled chunks, bare 2LPT).
"""
import numpy as onp

import multi_chunk_resolution_scan as mcrs

TAG = "512_seed1"
RES_SUPER = 512
N_CHUNKS_PER_AXIS = 2
RES_SUB_CORE = RES_SUPER // N_CHUNKS_PER_AXIS

IMPROVEMENT = {
    (0, 0, 0): 0.023047, (0, 0, 1): 0.003472, (0, 1, 0): 0.036282, (0, 1, 1): 0.002678,
    (1, 0, 0): -0.000086, (1, 0, 1): 0.006930, (1, 1, 0): 0.018587, (1, 1, 1): 0.001801,
}


def main():
    delta_mono = onp.load(mcrs.CACHE_DIR / f"mono_{TAG}.npy")
    delta_2lpt = onp.load(mcrs.CACHE_DIR / f"bare_2lpt_{TAG}.npy")

    rows = []
    for ix in range(N_CHUNKS_PER_AXIS):
        for iy in range(N_CHUNKS_PER_AXIS):
            for iz in range(N_CHUNKS_PER_AXIS):
                lo_x, hi_x, lo_y, hi_y, lo_z, hi_z = mcrs.chunk_bounds(RES_SUB_CORE, ix, iy, iz)
                true_core = delta_mono[lo_x:hi_x, lo_y:hi_y, lo_z:hi_z]
                lpt_core = delta_2lpt[lo_x:hi_x, lo_y:hi_y, lo_z:hi_z]
                tiled_core = onp.load(mcrs.CACHE_DIR / f"chunk_{TAG}_{ix}{iy}{iz}.npy")

                bias_2lpt = float((lpt_core - true_core).mean())
                bias_tiled = float((tiled_core - true_core).mean())
                rows.append({"chunk": (ix, iy, iz), "bias_2lpt": bias_2lpt,
                            "bias_tiled": bias_tiled, "improvement": IMPROVEMENT[(ix, iy, iz)]})

    print(f"{'chunk':>10} {'bias_2lpt':>11} {'bias_tiled':>11} {'ratio':>8} {'improvement':>12}")
    for r in sorted(rows, key=lambda r: -r["improvement"]):
        ratio = r["bias_tiled"] / r["bias_2lpt"] if abs(r["bias_2lpt"]) > 1e-12 else float("nan")
        print(f"{str(r['chunk']):>10} {r['bias_2lpt']:>11.5f} {r['bias_tiled']:>11.5f} "
             f"{ratio:>8.3f} {r['improvement']:>12.6f}")

    b2 = onp.array([r["bias_2lpt"] for r in rows])
    bt = onp.array([r["bias_tiled"] for r in rows])
    imp = onp.array([r["improvement"] for r in rows])
    print(f"\ncorr(bias_2lpt, bias_tiled) = {onp.corrcoef(b2, bt)[0, 1]:.4f}")
    print(f"corr(bias_2lpt, improvement) = {onp.corrcoef(b2, imp)[0, 1]:.4f}")
    print(f"corr(bias_tiled, improvement) = {onp.corrcoef(bt, imp)[0, 1]:.4f}")
    print(f"mean|bias_2lpt| = {onp.abs(b2).mean():.5f}   mean|bias_tiled| = {onp.abs(bt).mean():.5f}")


if __name__ == "__main__":
    main()
