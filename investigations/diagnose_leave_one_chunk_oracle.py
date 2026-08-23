"""Leave-one-chunk-oracle diagnostic for the res_super=512 low-k P(k) anomaly (this session,
continuing the twenty-fourth session's boundary-side elimination: numerics, relaxation time, AND
boundary-VALUE accuracy [oracle ghosts] have all been ruled out as the dominant cause -- the
remaining suspect is the chunk's own interior source, given a fully-correct boundary, being
intrinsically unable to reconstruct the k_F(super) mode's amplitude).

This test asks a question the assembled-8-chunk statistic can't answer on its own: is the
anomaly a UNIFORM defect spread evenly across all 8 chunks (consistent with "the architecture
itself is intrinsically biased at this mode, regardless of which chunk"), or is it concentrated in
one or a few chunks (consistent with a REALIZATION-specific defect, e.g. one chunk mishandling a
massive structure near its own boundary)?

Method: for each of the 8 chunks in turn, build a HYBRID assembled field that is the TILED
(2LPT-ghost) result everywhere EXCEPT that one chunk, whose core is replaced by the TRUE
monolithic reference's own corresponding sub-region -- an oracle substitution of an entire chunk,
not just its boundary. If max|amp_ratio-1| (k<0.1) drops by roughly 1/8 of the total anomaly for
EVERY chunk, that is a uniform-bias signature. If it drops by most of the total for one or two
chunks and barely at all for the rest, that is a localized-defect signature.

Needs NO new GPU computation -- reuses the already-cached tiled chunk cores
(`chunk_512_seed1_{ix}{iy}{iz}.npy`) and the monolithic reference (`mono_512_seed1.npy`), both
already on disk from the twenty-second/twenty-fourth sessions. Pure numpy, runs on CPU.
"""
import numpy as onp

import multi_chunk_resolution_scan as mcrs
from buffer_kband_convergence import kbinned_diagnostics

TAG = "512_seed1"
RES_SUPER = 512
BOXSIZE_SUPER = 1000.0
N_CHUNKS_PER_AXIS = 2
RES_SUB_CORE = RES_SUPER // N_CHUNKS_PER_AXIS
K_SCIENCE_MAX = 0.1


def main():
    delta_mono = onp.load(mcrs.CACHE_DIR / f"mono_{TAG}.npy")
    assert delta_mono.shape == (RES_SUPER, RES_SUPER, RES_SUPER)

    chunk_specs = []
    for ix in range(N_CHUNKS_PER_AXIS):
        for iy in range(N_CHUNKS_PER_AXIS):
            for iz in range(N_CHUNKS_PER_AXIS):
                lo_x, hi_x, lo_y, hi_y, lo_z, hi_z = mcrs.chunk_bounds(RES_SUB_CORE, ix, iy, iz)
                chunk_specs.append((ix, iy, iz, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z))

    cores = {}
    for ix, iy, iz, *_ in chunk_specs:
        cores[(ix, iy, iz)] = onp.load(mcrs.CACHE_DIR / f"chunk_{TAG}_{ix}{iy}{iz}.npy")

    assembled_baseline = onp.zeros((RES_SUPER,) * 3)
    for ix, iy, iz, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z in chunk_specs:
        assembled_baseline[lo_x:hi_x, lo_y:hi_y, lo_z:hi_z] = cores[(ix, iy, iz)]

    rows = kbinned_diagnostics(assembled_baseline, delta_mono, BOXSIZE_SUPER, RES_SUPER,
                               K_SCIENCE_MAX, b=100.0, n_bins=16)
    baseline_max_ampdev = max(abs(r["amp_ratio"] - 1) for r in rows)
    baseline_max_1mr = max(r["one_minus_r"] for r in rows)
    print(f"=== baseline (all 8 chunks tiled): max|amp_ratio-1|={baseline_max_ampdev:.6f}  "
         f"max(1-r)={baseline_max_1mr:.6f} ===")

    # Sanity check: replacing ALL 8 chunks with their true monolithic sub-region must reproduce
    # delta_mono EXACTLY (the core blocks partition the box with no gaps/overlaps by construction).
    assembled_all_oracle = onp.zeros((RES_SUPER,) * 3)
    for ix, iy, iz, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z in chunk_specs:
        assembled_all_oracle[lo_x:hi_x, lo_y:hi_y, lo_z:hi_z] = \
            delta_mono[lo_x:hi_x, lo_y:hi_y, lo_z:hi_z]
    sanity_rel_diff = float(onp.linalg.norm(assembled_all_oracle - delta_mono) / onp.linalg.norm(delta_mono))
    print(f"=== sanity check (all 8 chunks oracle-replaced): rel_diff from delta_mono={sanity_rel_diff:.3e} "
         f"(should be ~0) ===\n")

    print(f"{'chunk':>8} {'max|amp-1|':>12} {'improvement':>12} {'max(1-r)':>10}")
    results = []
    for ix, iy, iz, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z in chunk_specs:
        hybrid = assembled_baseline.copy()
        hybrid[lo_x:hi_x, lo_y:hi_y, lo_z:hi_z] = delta_mono[lo_x:hi_x, lo_y:hi_y, lo_z:hi_z]
        rows_h = kbinned_diagnostics(hybrid, delta_mono, BOXSIZE_SUPER, RES_SUPER,
                                     K_SCIENCE_MAX, b=100.0, n_bins=16)
        max_ampdev_h = max(abs(r["amp_ratio"] - 1) for r in rows_h)
        max_1mr_h = max(r["one_minus_r"] for r in rows_h)
        improvement = baseline_max_ampdev - max_ampdev_h
        results.append({"chunk": (ix, iy, iz), "max_ampdev": max_ampdev_h,
                        "improvement": improvement, "max_1mr": max_1mr_h})
        print(f"{f'({ix},{iy},{iz})':>8} {max_ampdev_h:>12.6f} {improvement:>12.6f} {max_1mr_h:>10.6f}")

    print(f"\n=== if uniform bias: each improvement ~= {baseline_max_ampdev/8:.6f} "
         f"(1/8 of baseline {baseline_max_ampdev:.6f}) ===")
    print(f"=== sum of individual improvements: {sum(r['improvement'] for r in results):.6f} "
         f"(compare to baseline {baseline_max_ampdev:.6f} -- nonlinearity in the k-binned max "
         f"means these need not add up exactly) ===")


if __name__ == "__main__":
    main()
