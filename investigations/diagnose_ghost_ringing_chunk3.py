"""Same A/B test as diagnose_ghost_ringing_hires.py, but on chunk (ix=3, iy=0) -- the chunk with
the SHORTEST a_end (fewest substeps per BullFrog step) and the most dramatic ringing burst in the
actual production figure. The earlier A/B test ran on chunk 1, where the effect is mild -- too
small to cleanly separate from noise. If ghost decoupling is the true cause, its signature should
be far more obvious here.
"""
import diagnose_ghost_ringing_hires as t
import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import copy

print("=== chunk3, res_ghost=512 (current production setting) ===")
pos_512, res_local, boxsize_local, buf_cells = t.run_variant(res_ghost=512, ix=3)
print("=== chunk3, res_ghost=256 (more decoupled) ===")
pos_256, _, _, _ = t.run_variant(res_ghost=256, ix=3)

slab_512_edge = t.render_slice(pos_512, res_local, boxsize_local, buf_cells, 0.0, 40.0)
slab_256_edge = t.render_slice(pos_256, res_local, boxsize_local, buf_cells, 0.0, 40.0)

onp.savez("/tmp/claude-95809/-global-u1-c-cjacobus-LocalPM/404a35b2-35a5-4693-b9ea-0d441949892a/scratchpad/chunk3_ghost_ab.npz",
         slab_512_edge=slab_512_edge, slab_256_edge=slab_256_edge)

cmap_grey = copy.copy(plt.get_cmap("gray_r")); cmap_grey.set_under("white")
fig, axes = plt.subplots(1, 2, figsize=(14, 7))
axes[0].imshow(slab_512_edge.T + 1.0, origin="lower", norm=LogNorm(vmin=0.1, vmax=10), cmap=cmap_grey)
axes[0].set_title("chunk3, res_ghost=512, z=[0,40]")
axes[1].imshow(slab_256_edge.T + 1.0, origin="lower", norm=LogNorm(vmin=0.1, vmax=10), cmap=cmap_grey)
axes[1].set_title("chunk3, res_ghost=256, z=[0,40]")
fig.tight_layout()
fig.savefig("/tmp/claude-95809/-global-u1-c-cjacobus-LocalPM/404a35b2-35a5-4693-b9ea-0d441949892a/scratchpad/chunk3_ghost_ab.png", dpi=140)
print("saved")
print("DONE")
