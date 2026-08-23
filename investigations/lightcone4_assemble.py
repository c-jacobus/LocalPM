"""Assemble the 4x1x1 diagnostic chunks (lightcone4_run_chunk.py) two ways -- OLD (Eulerian final-
position crop) vs NEW (Lagrangian ownership) -- and render side-by-side comparisons.

**Correction, same session: an earlier version of this script used ONE big padded-cubic mesh
(res=RES_SUPER=512, boxsize=BOXSIZE_SUPER=4000, since DiscoDJ's own `scatter()` only supports a
single scalar boxsize/res for a genuinely cubic domain) to avoid per-chunk cropping. This produced
an all-saturated-black image -- traced to `scatter()`'s own density-contrast normalization,
`rhomean = n_part_tot/res**dim` (verified by reading `scatter_or_gather_core`'s source), which is
defined relative to the FULL cubic mesh's volume. Since this test's actual domain only occupies
y,z in [0,1000) (1/16 of the padded 4000^3 cube), NO single `n_part_tot` choice makes both (a) the
truly empty padding read delta=-1 (a real vacuum) AND (b) the truly populated region read the
correct physical contrast relative to its OWN local mean -- the two requirements are
mathematically incompatible on one global mesh with a mismatched domain aspect ratio.

Fix: do NOT force one padded cubic mesh. Each chunk's own CORE is already an exactly-matched cube
(RES_SUB_CORE=128, boxsize=1000) -- deposit each chunk's own core-owned particles (converted from
GLOBAL to core-LOCAL coordinates by subtracting its own `core_offset`) via a PROPERLY MATCHED
scatter() call (`n_part_tot=RES_SUB_CORE**3` exactly, the standard convention used everywhere else
in this project), then TILE the 4 resulting (128,128,128) arrays into one (512,128,128) assembled
array via plain numpy placement. This still satisfies the plan's actual intent (no double-counting,
no particle loss, no GUARD_MPC trim/resize needed) since Lagrangian ownership makes the 4 tiles
exactly disjoint and gapless by construction -- unlike the OLD scheme, which needed a margin
specifically because its own final-position crop was NOT reliably gapless. It is not "per-chunk
local meshes" in the old (buffer-cropped, margin-trimmed) sense; each tile IS exactly and only the
chunk's own nominal core box, with nothing discarded or overlapped.

One real, small, honestly-reported side effect of tiling via a per-chunk MATCHED-cubic scatter
(unlike a single unified global mesh): particles that drift slightly outside their OWN chunk's
core bounds (the NEW/Lagrangian scheme allows this -- ownership is fixed by START position, not
final position) wrap via scatter()'s own periodic convention to the OPPOSITE face of their SAME
chunk, rather than correctly landing in the true neighboring chunk's tile. This is small (this
session's own data: at most ~15-16 Mpc/h drift, ~1.5% of the 1000 Mpc/h core) and localized exactly
at the tile edges -- exactly where the border-continuity check below is looking anyway, so its
size is directly visible in the comparison, not hidden.
"""
import copy
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy import ndimage

from discodj.core.scatter_and_gather import scatter

from lightcone4_extract import CACHE_DIR, N_CHUNKS_PER_AXIS, RES_SUB_CORE, DX

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "lightcone4"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

WORDER = 4
SMOOTH_SIGMA = 1.0
BOXSIZE_CHUNK = 1000.0
N_PART_TOT_MATCHED = RES_SUB_CORE ** 3   # the standard matched-scaling convention (1 particle/cell)
N_X_TOTAL_PX = N_CHUNKS_PER_AXIS * RES_SUB_CORE


def load_and_scatter_tiled(field="new"):
    """field: 'old' (Eulerian in_core crop) or 'new' (Lagrangian ownership). Returns the assembled
    (N_X_TOTAL_PX, RES_SUB_CORE, RES_SUB_CORE) density-contrast array, built by depositing each
    chunk's own core-owned particles onto its OWN exactly-matched (RES_SUB_CORE,)*3 cubic mesh
    (core-LOCAL coordinates), then tiling along x -- see module docstring for why this replaced a
    single padded global mesh."""
    assembled = onp.full((N_X_TOTAL_PX, RES_SUB_CORE, RES_SUB_CORE), -1.0, dtype=onp.float64)
    missing = []
    for ix in range(N_CHUNKS_PER_AXIS):
        p = CACHE_DIR / f"chunk4_{ix}_0_lightcone_buffered.npz"
        if not p.exists():
            missing.append(ix)
            continue
        with onp.load(p) as d:
            pos_global = onp.asarray(d[f"pos_global_{field}"], dtype=onp.float64)
            core_offset = onp.asarray(d["core_offset"], dtype=onp.float64)
        pos_local = pos_global - core_offset[None, :]
        print(f"[{field}] chunk ix={ix}: n={pos_local.shape[0]}, "
             f"local x range [{pos_local[:,0].min():.2f},{pos_local[:,0].max():.2f}], "
             f"y range [{pos_local[:,1].min():.2f},{pos_local[:,1].max():.2f}], "
             f"z range [{pos_local[:,2].min():.2f},{pos_local[:,2].max():.2f}]")

        mesh0 = jnp.zeros((RES_SUB_CORE,) * 3, dtype=jnp.float64)
        delta_chunk = scatter(mesh0, jnp.asarray(pos_local), N_PART_TOT_MATCHED, RES_SUB_CORE,
                             BOXSIZE_CHUNK, dtype_num=64, worder=WORDER)
        assembled[ix * RES_SUB_CORE:(ix + 1) * RES_SUB_CORE] = onp.asarray(delta_chunk)
    if missing:
        print(f"WARNING: missing chunks (ix): {missing}")
    return assembled


MARGIN_CELLS = 8   # comfortably > the documented max Lagrangian-ownership drift (~15-16 Mpc/h,
                   # module docstring above) -- 8 cells * DX(~3.9-7.8 Mpc/h depending on pipeline)
                   # gives >2x headroom before a genuine outlier could still wrap.


def load_and_scatter_tiled_margin(field="new", margin_cells=MARGIN_CELLS):
    """Fixes the wraparound gap documented in this module's own docstring (lines 27-34): instead of
    depositing each chunk's owned particles onto an EXACTLY-boxsize_chunk periodic mesh (where a
    particle that drifted past its own chunk's nominal edge wraps to the OPPOSITE edge of the SAME
    tile, leaving a real deficit right at the seam), deposit onto a mesh padded by `margin_cells` on
    every side (wide enough that the documented drift never wraps), then combine overlapping margins
    from adjacent chunks by ADDING their density contributions -- the physically correct combination
    since Lagrangian ownership makes the two chunks' own particle sets disjoint by construction, so
    a global cell touched by both chunks' padded meshes should receive both real contributions, not
    a choice of one or an average. Working in "density ratio" units (rho/rho_bar = delta+1, using
    the SAME rho_bar for every chunk since this project's own matched-scaling convention gives every
    chunk the identical 1-particle/cell target density): rho_ratio_combined = sum(rho_ratio_i) at a
    cell touched by 1 chunk is trivially itself; at a cell touched by n chunks it is the sum minus
    (n-1) baseline units, i.e. combined_delta = sum(delta_i) + (n_contributors - 1) -- verified
    algebraically in the investigation session that added this function (rho_A+rho_B combined over
    the SAME rho_bar gives delta_A+delta_B+1 for n=2, reducing correctly to plain delta_i for n=1).
    Correct normalization requires passing n_part_tot=res_padded**3 (matching the padded VOLUME at
    the core's own 1-particle/cell density), NOT RES_SUB_CORE**3 (the true owned-particle count) --
    otherwise scatter()'s own rhomean=n_part_tot/res**dim would assume the true particles are spread
    over the larger padded volume, inflating delta inside the real core (the same class of
    normalization pitfall this module's docstring already hit once with a single global mesh)."""
    dx = DX
    res_padded = RES_SUB_CORE + 2 * margin_cells
    boxsize_padded = res_padded * dx
    margin_mpc = margin_cells * dx
    # scatter() takes one scalar (res, boxsize) pair shared by all 3 axes -- pad y,z to the SAME
    # padded cube as x (simplest correct option) and slice the y,z margins back off on return,
    # since only x (the tiling axis) is actually combined across chunks in this 4x1x1 diagnostic.
    pad_yz_lo = margin_cells

    sum_delta = onp.zeros((N_X_TOTAL_PX, RES_SUB_CORE, RES_SUB_CORE), dtype=onp.float64)
    count = onp.zeros((N_X_TOTAL_PX,), dtype=onp.int32)
    for ix in range(N_CHUNKS_PER_AXIS):
        p = CACHE_DIR / f"chunk4_{ix}_0_lightcone_buffered.npz"
        with onp.load(p) as d:
            pos_global = onp.asarray(d[f"pos_global_{field}"], dtype=onp.float64)
            core_offset = onp.asarray(d["core_offset"], dtype=onp.float64)
        pos_local = pos_global - core_offset[None, :]
        pos_padded = pos_local + margin_mpc  # shift all 3 axes: [-margin,BOXSIZE_CHUNK+margin) -> [0,boxsize_padded)

        mesh_cube = jnp.zeros((res_padded,) * 3, dtype=jnp.float64)
        delta_cube = scatter(mesh_cube, jnp.asarray(pos_padded), res_padded ** 3, res_padded,
                            boxsize_padded, dtype_num=64, worder=WORDER)
        delta_padded_x = onp.asarray(delta_cube)[:, pad_yz_lo:pad_yz_lo + RES_SUB_CORE,
                                                pad_yz_lo:pad_yz_lo + RES_SUB_CORE]

        global_lo_px = ix * RES_SUB_CORE - margin_cells
        global_hi_px = ix * RES_SUB_CORE + RES_SUB_CORE + margin_cells
        src_lo, src_hi = 0, res_padded
        dst_lo, dst_hi = global_lo_px, global_hi_px
        if dst_lo < 0:
            src_lo += -dst_lo
            dst_lo = 0
        if dst_hi > N_X_TOTAL_PX:
            src_hi -= (dst_hi - N_X_TOTAL_PX)
            dst_hi = N_X_TOTAL_PX
        sum_delta[dst_lo:dst_hi] += delta_padded_x[src_lo:src_hi]
        count[dst_lo:dst_hi] += 1
        print(f"[{field}, margin] chunk ix={ix}: n_owned={pos_local.shape[0]}, "
             f"local x range [{pos_local[:,0].min():.2f},{pos_local[:,0].max():.2f}] "
             f"(margin={margin_mpc:.2f})")

    assert onp.all(count >= 1), "some global pixel column received no chunk contribution at all"
    combined = sum_delta + (count[:, None, None] - 1)
    return combined


def slice_xy(delta, z_lo, z_hi, smooth_sigma=SMOOTH_SIGMA):
    iz0 = int(round(z_lo / DX)); iz1 = max(iz0 + 1, int(onp.ceil(z_hi / DX)))
    slab = delta[:, :, iz0:iz1].mean(axis=2)
    return ndimage.gaussian_filter(slab, sigma=smooth_sigma, mode="nearest")


def make_comparison_figure(slabs, titles, out_path, vmin=0.1, vmax=10.0):
    cmap_grey = copy.copy(plt.get_cmap("gray_r"))
    cmap_grey.set_under("white"); cmap_grey.set_bad("white")
    boxsize_x = N_X_TOTAL_PX * DX
    fig, axes = plt.subplots(1, len(slabs), figsize=(7 * len(slabs), 7 / N_CHUNKS_PER_AXIS + 1))
    if len(slabs) == 1:
        axes = [axes]
    for ax, slab, title in zip(axes, slabs, titles):
        ax.imshow(slab.T + 1.0, origin="lower", norm=LogNorm(vmin=vmin, vmax=vmax),
                  cmap=cmap_grey, extent=[0, boxsize_x, 0, BOXSIZE_CHUNK])
        ax.set_title(title)
        ax.set_xlabel("global x [Mpc/h]")
        ax.set_ylabel("global y [Mpc/h]")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    print(f"saved: {out_path}")


def column_profile(delta, z_lo, z_hi):
    iz0 = int(round(z_lo / DX)); iz1 = max(iz0 + 1, int(onp.ceil(z_hi / DX)))
    slab = delta[:, :, iz0:iz1].mean(axis=2)
    return slab.mean(axis=1)  # mean over y at each x pixel


if __name__ == "__main__":
    delta_old = load_and_scatter_tiled("old")
    delta_new = load_and_scatter_tiled("new")
    print(f"delta_old stats: min={delta_old.min():.3f} max={delta_old.max():.3f} mean={delta_old.mean():.5f}")
    print(f"delta_new stats: min={delta_new.min():.3f} max={delta_new.max():.3f} mean={delta_new.mean():.5f}")

    onp.savez_compressed(RESULTS_DIR / "assembled_4x1x1.npz", delta_old=delta_old.astype(onp.float32),
                         delta_new=delta_new.astype(onp.float32))

    # (a) near-edge z-slab, matching the production figure's own z=[0,40] convention -- the slab
    # this session's Step 2 found sits exactly at every chunk's own buffer/core seam.
    slab_old_edge = slice_xy(delta_old, 0.0, 40.0)
    slab_new_edge = slice_xy(delta_new, 0.0, 40.0)
    make_comparison_figure(
        [slab_old_edge, slab_new_edge], ["OLD (Eulerian crop), z=[0,40]", "NEW (Lagrangian own.), z=[0,40]"],
        RESULTS_DIR / "compare_old_vs_new_edge_slice.png")

    # (b) safe, deep-core z-slab (per Step 2: clean in every z-slice tested away from the
    # buffer/core boundary).
    slab_old_safe = slice_xy(delta_old, 440.0, 480.0)
    slab_new_safe = slice_xy(delta_new, 440.0, 480.0)
    make_comparison_figure(
        [slab_old_safe, slab_new_safe], ["OLD (Eulerian crop), z=[440,480]", "NEW (Lagrangian own.), z=[440,480]"],
        RESULTS_DIR / "compare_old_vs_new_safe_slice.png")

    # (c) column-mean profile along x -- direct, quantitative border-continuity check at the
    # chunk-ownership boundaries (x=1000,2000,3000), both z-slabs.
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    x_px = (onp.arange(N_X_TOTAL_PX) + 0.5) * DX
    for ax, (zlo, zhi), label in zip(axes, [(0.0, 40.0), (440.0, 480.0)], ["edge z=[0,40]", "safe z=[440,480]"]):
        ax.plot(x_px, column_profile(delta_old, zlo, zhi), label="OLD (Eulerian crop)", alpha=0.8)
        ax.plot(x_px, column_profile(delta_new, zlo, zhi), label="NEW (Lagrangian own.)", alpha=0.8)
        ax.set_title(f"column-mean delta vs x, {label}")
        ax.set_xlabel("global x [Mpc/h]"); ax.set_ylabel("mean delta (y,z-averaged)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "column_profile_comparison.png", dpi=140)
    print(f"saved: {RESULTS_DIR / 'column_profile_comparison.png'}")
    print("DONE")
