"""Chunk1 (a_end=0.732162) shows SEVERE ringing post-wraparound-fix; chunk3 (a_end=0.404447) shows
only a mild residual, despite chunk3 having LESS relaxation time -- a non-monotonic-in-duration
reversal that contradicts the "longer duration relaxes the artifact away" narrative. Tests whether
a_end=0.732162 ITSELF is resonant/bad, reusing the ALREADY-VALIDATED clean isolated harness
(diagnose_wraparound_fix_nowrap.py: RES_SUPER=600, no decoupling, no wraparound on any axis/face,
TAU pinned to the reference k_F) -- if THIS specific duration rings even here, the mechanism is
duration-resonance, not wraparound/decoupling.
"""
import diagnose_wraparound_fix_nowrap as m
import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import copy
import time

if __name__ == "__main__":
    t0 = time.time()
    cosmo, q_grid, gp_grid, gm_grid = m.build_super_box()
    print(f"setup: {time.time()-t0:.1f}s")

    configs = [("a_end=0.404447 (chunk3, already tested clean)", 0.404447),
              ("a_end=0.732162 (chunk1, untested in isolation)", 0.732162)]

    slabs = {}
    for label, a_end in configs:
        m.A_END = a_end
        print(f"=== {label} ===")
        t1 = time.time()
        pos, res_local, boxsize_local, buf_cells = m.run_wrapping_chunk(
            cosmo, q_grid, gp_grid, gm_grid, ix=1, iy=0, iz=0)
        print(f"    ... {time.time()-t1:.1f}s")
        slabs[label] = m.render_slice(pos, res_local, boxsize_local, buf_cells, 440.0, 480.0)

    onp.savez("/tmp/claude-95809/-global-u1-c-cjacobus-LocalPM/404a35b2-35a5-4693-b9ea-0d441949892a/scratchpad/aend_resonance.npz",
             **{f"s{i}": v for i, v in enumerate(slabs.values())})

    cmap_grey = copy.copy(plt.get_cmap("gray_r")); cmap_grey.set_under("white")
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    for ax, (label, slab) in zip(axes, slabs.items()):
        ax.imshow(slab.T + 1.0, origin="lower", norm=LogNorm(vmin=0.1, vmax=10), cmap=cmap_grey)
        ax.set_title(label)
    fig.tight_layout()
    fig.savefig("/tmp/claude-95809/-global-u1-c-cjacobus-LocalPM/404a35b2-35a5-4693-b9ea-0d441949892a/scratchpad/aend_resonance.png", dpi=140)
    print("saved")
    print("DONE")
