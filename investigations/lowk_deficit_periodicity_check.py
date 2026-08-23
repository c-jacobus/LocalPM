"""Periodicity check on Test A's window-function dip, per direct user follow-up: a hard cubic
tophat crop's own leakage kernel has a SPECIFIC signature -- exact zeros at multiples of the
crop's own fundamental mode (k=2*pi/L=0.00628 for L=1000 Mpc/h) along a pure coordinate axis
(where the 3D sinc product collapses to a clean 1D sinc), with an envelope decaying ~1/k. The
competing candidate (Lagrangian-vs-Eulerian selection mismatch) has no reason to show that
specific period -- its natural scale is set by the particle displacement itself (99th-percentile
~19.4 Mpc/h => Delta_k ~ 2*pi/19.4 ~ 0.32) or by the crop face separation, both very different
numbers from 0.00628.

Uses the SAME already-cached data as `lowk_deficit_window_vs_binning.py`'s own Test A (no new
dynamics) but extracts the PURE-AXIS line (ky=kz=0) directly from each field's own rfft grid,
rather than a shell-averaged (isotropic) bin -- shell-averaging over a whole k-shell mixes many
different (kx,ky,kz) directions with different anisotropic sidelobe phases and would wash out
exactly the zero-crossing structure this check is looking for. A pure-axis cut is where the 3D
window's sinc(kx*L/2)*sinc(ky*L/2)*sinc(kz*L/2) product collapses to a single clean 1D sinc.
"""
import json
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from discodj.core.scatter_and_gather import scatter

from lowk_deficit_production_config import NEW_CACHE_DIR, BOXSIZE_CORE

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "p_suite"
BOXSIZE_SUPER = 2000.0
K_F_SUB = 2 * onp.pi / BOXSIZE_CORE          # 0.00628 -- the tophat-leakage prediction
DISP_99TH_MPC = 19.4                          # from the earlier Lagrangian-boundary-crossing check
K_DISP = 2 * onp.pi / DISP_99TH_MPC           # ~0.32 -- the competing candidate's own scale


def scatter_matched(pos, boxsize, res):
    pos = jnp.asarray(pos, dtype=jnp.float64)
    n_part = pos.shape[0]
    assert n_part == res ** 3
    mesh0 = jnp.zeros((res,) * 3, dtype=jnp.float64)
    return onp.asarray(scatter(mesh0, pos, n_part, res, boxsize, dtype_num=64, worder=2,
                               chunk_size=None))


def axis_power(delta, boxsize):
    """Pure-axis (ky=kz=0) periodogram, raw (no deconvolution -- a smooth, zero-free correction
    that cannot manufacture or hide a periodic zero-crossing structure)."""
    res = delta.shape[0]
    f = onp.fft.rfftn(delta)          # shape (res, res, res//2+1), axis0/1 full, axis2 half
    line = f[:, 0, 0]                 # ky=kz=0 -- pure kx axis, positive-kx half via axis0[0:res//2+1]
    line = line[:res // 2 + 1]
    kx = 2 * onp.pi * onp.arange(res // 2 + 1) / boxsize
    P = onp.abs(line) ** 2 * boxsize ** 3 / res ** 6
    return kx, P


def main():
    t0 = time.time()
    print("=== loading already-cached whole-box + Lagrangian-core data (NO new dynamics) ===",
         flush=True)
    with onp.load(NEW_CACHE_DIR / "complete_reference_wholebox_ghost512.npz") as d:
        pos_full = d["pos"]
    pos_sub = onp.load(NEW_CACHE_DIR / "complete_reference_core_pos.npy")
    res_full = round(pos_full.shape[0] ** (1 / 3))
    res_sub = round(pos_sub.shape[0] ** (1 / 3))
    print(f"res_full={res_full}, res_sub={res_sub}, {time.time()-t0:.1f}s", flush=True)

    delta_full = scatter_matched(pos_full, BOXSIZE_SUPER, res_full)
    delta_sub = scatter_matched(pos_sub, BOXSIZE_CORE, res_sub)
    print(f"... scattered both, {time.time()-t0:.1f}s", flush=True)

    kx_full, P_full = axis_power(delta_full, BOXSIZE_SUPER)
    kx_sub, P_sub = axis_power(delta_sub, BOXSIZE_CORE)
    print(f"... axis periodograms computed, {time.time()-t0:.1f}s", flush=True)

    # kx_sub's own grid IS a subset of kx_full's grid (0.00628*n vs 0.00314*n -- every other point
    # of the full box's own finer axis grid lands exactly on a sub-box grid point).
    P_full_on_sub_grid = onp.interp(kx_sub, kx_full, P_full)
    with onp.errstate(divide="ignore", invalid="ignore"):
        window_ratio_axis = onp.where(P_full_on_sub_grid > 0, P_sub / P_full_on_sub_grid, onp.nan)

    n_show = 40
    print(f"\n{'n':>4}  {'kx':>9}  {'kx/K_F_SUB':>11}  {'window_ratio_axis':>18}", flush=True)
    rows = []
    for n in range(1, min(n_show, len(kx_sub))):
        ki = kx_sub[n]
        ri = window_ratio_axis[n]
        print(f"{n:4d}  {ki:9.5f}  {ki/K_F_SUB:11.3f}  {ri:18.4f}", flush=True)
        rows.append({"n": n, "kx": float(ki), "kx_over_K_F_SUB": float(ki / K_F_SUB),
                    "window_ratio_axis": float(ri)})

    # Look for local minima (candidate "zeros"/deep dips) and report their spacing.
    vals = window_ratio_axis[1:n_show]
    is_min = (vals[1:-1] < vals[:-2]) & (vals[1:-1] < vals[2:])
    minima_idx = onp.where(is_min)[0] + 2   # +2: offset for [1:-1] slice and the initial n=1 skip
    minima_kx = kx_sub[minima_idx]
    print(f"\nlocal minima at kx = {minima_kx.tolist()}", flush=True)
    if len(minima_kx) > 1:
        spacings = onp.diff(minima_kx)
        print(f"minima spacing: {spacings.tolist()}, mean={spacings.mean():.5f} "
             f"(tophat prediction: {K_F_SUB:.5f}; displacement-scale prediction: {K_DISP:.5f})",
             flush=True)

    with open(RESULTS_DIR / "lowk_deficit_periodicity_check.json", "w") as f:
        json.dump({"rows": rows, "k_f_sub_tophat_prediction": float(K_F_SUB),
                  "k_disp_alternative_prediction": float(K_DISP),
                  "minima_kx": minima_kx.tolist(),
                  "wall_time_s": time.time() - t0}, f, indent=2)

    fig, ax = plt.subplots(figsize=(10, 6))
    n_plot = min(80, len(kx_sub) - 1)
    ax.plot(kx_sub[1:n_plot], window_ratio_axis[1:n_plot], "o-", ms=4, color="tab:purple",
           label="pure-axis window_ratio (P_sub/P_full, ky=kz=0)")
    for n in range(1, 13):
        ax.axvline(n * K_F_SUB, color="gray", ls=":", lw=0.8,
                   label="multiples of tophat k_F=0.00628" if n == 1 else None)
    ax.axvline(K_DISP, color="red", ls="--", lw=1.2, label=f"displacement scale k~{K_DISP:.3f}")
    ax.axhline(1.0, color="black", ls="-", lw=0.8)
    ax.set_xlabel("kx [h/Mpc] (pure axis, ky=kz=0)")
    ax.set_ylabel("window_ratio_axis(kx)")
    ax.set_title("Periodicity check: does the window dip show tophat-sidelobe zeros\n"
                "(dotted, spacing 0.00628) or the displacement scale (dashed, ~0.32)?")
    ax.legend(fontsize=8)

    outpath = RESULTS_DIR / "lowk_deficit_periodicity_check.png"
    fig.savefig(outpath, dpi=150)
    print(f"\nSaved {outpath}", flush=True)
    print(f"total wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
