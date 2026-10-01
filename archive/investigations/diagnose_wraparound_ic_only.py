"""Cheap follow-up to diagnose_wraparound_ringing.py: is the central cross already present in the
BARE extracted particle set (Lagrangian q, no field dynamics at all) for chunk3's wrapping
extraction, or does it only emerge after the field solver runs? If present in the bare IC, this is
an extraction/indexing bug. If absent, it's a dynamical mechanism (matching the project's own
established "missing-particle"/edge-deficit precedent, which was also dynamical, not IC-inherited).
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import copy

from discodj.core.scatter_and_gather import scatter
from lightcone_run_chunk_buffered import extract_cube_general_numpy
import diagnose_ghost_ringing_hires as t

ix, iy, iz = 3, 0, 0

with onp.load(t.FINE_IC_PATH) as d:
    q_grid, gp_grid, gm_grid = d["q_grid"], d["grad_phi_ini_grid"], d["grad_inv_mu2_grid"]

buf_cells = int(round(t.BUFFER_MPC / t.DX))
lo_x, hi_x = ix * t.RES_SUB_CORE - buf_cells, (ix + 1) * t.RES_SUB_CORE + buf_cells
lo_y, hi_y = iy * t.RES_SUB_CORE - buf_cells, (iy + 1) * t.RES_SUB_CORE + buf_cells
lo_z, hi_z = iz * t.RES_SUB_CORE - buf_cells, (iz + 1) * t.RES_SUB_CORE + buf_cells
res_local = hi_x - lo_x
boxsize_local = res_local * t.DX

q_local_np, gp_local_np, gm_local_np = extract_cube_general_numpy(
    q_grid, gp_grid, gm_grid, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z, t.RES_SUPER, t.DX)
q_local = jnp.asarray(q_local_np, dtype=jnp.float64)
n_part_local = q_local.shape[0]
print(f"n_part_local={n_part_local}, res_local={res_local}, boxsize_local={boxsize_local}")

# Bare Lagrangian grid (q only, no displacement at all -- pure IC, zero dynamics)
mesh0 = jnp.zeros((res_local,) * 3, dtype=jnp.float64)
delta_bare = onp.asarray(scatter(mesh0, q_local, n_part_local, res_local, boxsize_local,
                                 dtype_num=64, worder=4))

# Also render the 2LPT-displaced (D=1,E=0 -- crude but nonzero displacement) field for comparison
import hyppm.forcesplit as forcesplit
gp_local = jnp.asarray(gp_local_np, dtype=jnp.float64)
gm_local = jnp.asarray(gm_local_np, dtype=jnp.float64)
x_2lpt = q_local + forcesplit.psi_2lpt(1.0, 0.0, gp_local, gm_local)
delta_2lpt = onp.asarray(scatter(mesh0, x_2lpt, n_part_local, res_local, boxsize_local,
                                 dtype_num=64, worder=4))

buf_mpc = buf_cells * t.DX
dx = t.DX
z_lo, z_hi = buf_mpc + 0.0, buf_mpc + 40.0
iz0 = int(round(z_lo / dx)); iz1 = max(iz0 + 1, int(onp.ceil(z_hi / dx)))
slab_bare = delta_bare[:, :, iz0:iz1].mean(axis=2)
slab_2lpt = delta_2lpt[:, :, iz0:iz1].mean(axis=2)

onp.savez("/tmp/claude-95809/-global-u1-c-cjacobus-LocalPM/404a35b2-35a5-4693-b9ea-0d441949892a/scratchpad/wraparound_ic_only.npz",
         slab_bare=slab_bare, slab_2lpt=slab_2lpt)

cmap_grey = copy.copy(plt.get_cmap("gray_r")); cmap_grey.set_under("white")
fig, axes = plt.subplots(1, 2, figsize=(14, 7))
axes[0].imshow(slab_bare.T + 1.0, origin="lower", norm=LogNorm(vmin=0.1, vmax=10), cmap=cmap_grey)
axes[0].set_title("chunk3 bare Lagrangian grid q (zero displacement)")
axes[1].imshow(slab_2lpt.T + 1.0, origin="lower", norm=LogNorm(vmin=0.1, vmax=10), cmap=cmap_grey)
axes[1].set_title("chunk3 2LPT-displaced (D=1,E=0), no field dynamics")
fig.tight_layout()
fig.savefig("/tmp/claude-95809/-global-u1-c-cjacobus-LocalPM/404a35b2-35a5-4693-b9ea-0d441949892a/scratchpad/wraparound_ic_only.png", dpi=140)
print("saved")
print("DONE")
