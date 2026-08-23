"""Direct inspection of the ghost FACE arrays themselves (x_lo/y_lo/z_lo), for chunk3's actual
wrapping extraction, at step 0's own D_mid/E_mid -- no field dynamics run at all. If these 2D
arrays show a visible discontinuity/seam at the wrap point, that pins the defect to the ghost
computation/indexing. If they're smooth, the defect must be in how the open-boundary field solver
reacts to them over many steps (a resonance/standing-wave mechanism).
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from discodj.core.scatter_and_gather import scatter
from hyppm import driver, forcesplit
from lightcone_run_chunk_buffered import cheap_cosmo, extract_cube_general_numpy
from lightcone_geometry import build_lightcone_geometry
import diagnose_ghost_ringing_hires as t

ix, iy, iz = 3, 0, 0
RES_GHOST = 512

with onp.load(t.FINE_IC_PATH) as d:
    q_grid, gp_grid, gm_grid = d["q_grid"], d["grad_phi_ini_grid"], d["grad_inv_mu2_grid"]

buf_cells = int(round(t.BUFFER_MPC / t.DX))
lo_x, hi_x = ix * t.RES_SUB_CORE - buf_cells, (ix + 1) * t.RES_SUB_CORE + buf_cells
lo_y, hi_y = iy * t.RES_SUB_CORE - buf_cells, (iy + 1) * t.RES_SUB_CORE + buf_cells
lo_z, hi_z = iz * t.RES_SUB_CORE - buf_cells, (iz + 1) * t.RES_SUB_CORE + buf_cells
res_local = hi_x - lo_x
print(f"res_local={res_local}, wraps: x={hi_x>t.RES_SUPER}, y={lo_y<0}, z={lo_z<0}")
del q_grid, gp_grid, gm_grid

with onp.load(t.GHOST512_PATH) as d:
    q_ghost_grid = d["q_grid_ghost"]; gp_ghost_grid = d["grad_phi_ini_grid_ghost"]
    gm_ghost_grid = d["grad_inv_mu2_grid_ghost"]
q_full_flat = jnp.asarray(q_ghost_grid.reshape(-1, 3), dtype=jnp.float64)
gp_full_flat = jnp.asarray(gp_ghost_grid.reshape(-1, 3), dtype=jnp.float64)
gm_full_flat = jnp.asarray(gm_ghost_grid.reshape(-1, 3), dtype=jnp.float64)
n_part_full_ghost = q_full_flat.shape[0]
chunk_size_full = max(1, (RES_GHOST ** 3) // 64)
del q_ghost_grid, gp_ghost_grid, gm_ghost_grid

def fine_to_ghost(fine_idx_arr):
    factor = t.RES_SUPER // RES_GHOST
    return jnp.asarray((onp.asarray(fine_idx_arr) // factor) % RES_GHOST)

idx_x = fine_to_ghost(onp.arange(lo_x, hi_x))
idx_y = fine_to_ghost(onp.arange(lo_y, hi_y))
idx_z = fine_to_ghost(onp.arange(lo_z, hi_z))
idx_x_lo = int(fine_to_ghost(onp.array([(lo_x - 1) % t.RES_SUPER]))[0])
idx_x_hi = int(fine_to_ghost(onp.array([hi_x % t.RES_SUPER]))[0])
idx_y_lo = int(fine_to_ghost(onp.array([(lo_y - 1) % t.RES_SUPER]))[0])
idx_y_hi = int(fine_to_ghost(onp.array([hi_y % t.RES_SUPER]))[0])
idx_z_lo = int(fine_to_ghost(onp.array([(lo_z - 1) % t.RES_SUPER]))[0])
idx_z_hi = int(fine_to_ghost(onp.array([hi_z % t.RES_SUPER]))[0])
print("idx_x (first/last 5):", onp.asarray(idx_x)[:5], onp.asarray(idx_x)[-5:])
print("idx_y (first/last 5):", onp.asarray(idx_y)[:5], onp.asarray(idx_y)[-5:])
# find any non-monotonic jump locations (besides the single expected wrap point)
for name, arr in [("idx_x", idx_x), ("idx_y", idx_y), ("idx_z", idx_z)]:
    a = onp.asarray(arr)
    d = onp.diff(a.astype(int))
    jumps = onp.where(onp.abs(d) > 1)[0]
    print(f"{name}: jump locations (local k) = {jumps}, jump values = {d[jumps]}")

cosmo = cheap_cosmo()
core_offset = onp.array([ix * t.BOXSIZE_CHUNK, iy * t.BOXSIZE_CHUNK, iz * t.BOXSIZE_CHUNK])
r_min = float(onp.linalg.norm(core_offset))
geo = build_lightcone_geometry()
z_near = float(geo["r_to_z"](r_min))
a_end = min(1.0, 1.0 / (1.0 + z_near))
schedule = driver.bullfrog_schedule(cosmo, t.A_INI, a_end, t.N_P, dtype_num=64)
D_mid = 0.5 * (schedule["all_D"][0] + schedule["all_D"][1])
E_mid = forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, D_mid))

x_2lpt_full = q_full_flat + D_mid * gp_full_flat + E_mid * gm_full_flat
mesh0_super = jnp.zeros((RES_GHOST,) * 3, dtype=jnp.float64)
delta_2lpt_full = scatter(mesh0_super, x_2lpt_full, n_part_full_ghost, RES_GHOST, t.BOXSIZE_SUPER,
                          dtype_num=64, worder=2, chunk_size=chunk_size_full)
phi_2lpt_full = onp.asarray(driver.fft_poisson_solve(delta_2lpt_full, t.BOXSIZE_SUPER))

x_lo = phi_2lpt_full[idx_x_lo][onp.asarray(idx_y)][:, onp.asarray(idx_z)]
y_lo = phi_2lpt_full[onp.asarray(idx_x)][:, idx_y_lo][:, onp.asarray(idx_z)]
z_lo = phi_2lpt_full[onp.asarray(idx_x)][:, onp.asarray(idx_y)][:, :, idx_z_lo]

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
for ax, face, name in zip(axes, [x_lo, y_lo, z_lo], ["x_lo (vs y,z)", "y_lo (vs x,z)", "z_lo (vs x,y)"]):
    im = ax.imshow(face.T, origin="lower")
    ax.set_title(name)
    fig.colorbar(im, ax=ax)
fig.tight_layout()
fig.savefig("/tmp/claude-95809/-global-u1-c-cjacobus-LocalPM/404a35b2-35a5-4693-b9ea-0d441949892a/scratchpad/ghost_face_seam.png", dpi=140)

# Also profile a 1D cut through the middle of each face, to spot a discontinuity precisely
fig2, axes2 = plt.subplots(1, 3, figsize=(18, 5))
axes2[0].plot(onp.asarray(idx_y), label="idx_y (ghost index vs local k)")
axes2[0].axvline(166, color='r', ls='--', label='local center k=166')
axes2[0].legend(); axes2[0].set_title("idx_y vs local k")
axes2[1].plot(x_lo[:, res_local // 2])
axes2[1].axvline(166, color='r', ls='--')
axes2[1].set_title("x_lo[:, mid_z] profile")
axes2[2].plot(y_lo[res_local // 2, :])
axes2[2].axvline(166, color='r', ls='--')
axes2[2].set_title("y_lo[mid_x, :] profile")
fig2.tight_layout()
fig2.savefig("/tmp/claude-95809/-global-u1-c-cjacobus-LocalPM/404a35b2-35a5-4693-b9ea-0d441949892a/scratchpad/ghost_face_profiles.png", dpi=140)
print("saved")
print("DONE")
