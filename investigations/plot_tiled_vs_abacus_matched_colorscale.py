"""Side-by-side density-slice comparison: the tiled (2x2x2-chunk, Abacus-cosmology, Lagrangian-
ownership-assembled) dynamics result at z=0.2 vs. Abacus's OWN real z=0.2 field, cropped to the
identical [0,1000)^3 window (the window-matched comparison established in
`abacus_windowed_crop_reduction.py`, per user critique that the raw/unwindowed comparison was
confounded by a deterministic window-function suppression, not cosmic variance). Loads the FULL 3D
delta fields (not just a pre-saved 2D slice) so both the full-window and edge-trimmed views can be
rendered from the same source data with one shared colorscale.

TWO fixes applied per direct user report ("structures do not correspond... noticeable edge
effects on the outer border"):

(1) Outer-border edge effect -- a REAL bug, now fixed, PLUS a real, smaller, separate physical
    effect, quantified (not fixed away, since it isn't a bug).
    (a) DISCO-DJ's own `scatter()` unconditionally wraps positions via `np.mod(pos, boxsize)`
        (confirmed by reading its source directly) -- correct for a genuinely periodic box, wrong
        for this NON-PERIODIC, open [0,1000)^3 window (every one of the 8 chunks touches the tiled
        volume's own outer boundary). Particles that drifted slightly outside the window at those
        true edges (0.98% of all owned particles, confirmed directly) were being silently wrapped
        to the OPPOSITE face instead of correctly dropped -- see `abacus_tiled_window_filter.py`.
        Fixed in `abacus_tiled_density_slices.py` / `abacus_tiled_windowed_compare.py`.
    (b) EVEN with (a) fixed, a real, SMALLER residual edge effect remains: a genuine density
        deficit right at the tiled volume's own true outer boundary (first-cell mean delta~-0.5,
        decaying to the interior level by ~24-30 cells / ~47-59 Mpc/h) -- the same, already-well-
        documented "missing-particle" mechanism found at every open-boundary chunk edge elsewhere
        in this project (real mass streams outward with nothing beyond the analyzed window to
        replace it). This is real, physical, and NOT fixable by a rendering change -- quantified
        directly (`abacus_tiled_windowed_compare.py`'s own edge-trim comparison): trimming a
        47 Mpc/h margin changes the reported P(k) ratio only mildly (mean 0.944->0.938 over
        k in (0.01,0.3); science band 0.971->0.937, well within the bin-to-bin scatter already
        present) -- this edge shell is NOT the dominant driver of the reported accuracy numbers.
        Shown here via an explicit inset box on the full-window panels, plus a second row showing
        the edge-trimmed interior directly.
(2) "Structures do not correspond, not just lower resolution" -- NOT a bug. The tiled dynamics run
    uses a SYNTHETIC Gaussian-random IC (`abacus_tiled_extract.py`'s own `.with_ics(seed=...)`),
    statistically matched to Abacus's cosmology but with COMPLETELY INDEPENDENT PHASES from
    Abacus's own real field -- there is no shared-phase input anywhere in this pipeline (Abacus's
    public `ic_dens` products cap at 576^3, below this pipeline's own super-box resolution, an
    already-flagged, not-yet-closed gap). Two independent Gaussian realizations of the SAME power
    spectrum look completely different pixel-by-pixel by construction, no matter how accurate the
    forward model is -- confirmed quantitatively: a genuine same-mesh r(k) cross-correlation gives
    r(k)=0.005+/-0.021 across k in (0.01,0.3), indistinguishable from zero, exactly what
    uncorrelated phases predict. P(k) agreement is the meaningful accuracy statistic here; the
    panels below are correctly labeled as independent realizations, not a failed pixel-match.
"""
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/moving_mesh")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
P_SUITE_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")

TILED_FULL_PATH = P_SUITE_DIR / "abacus_tiled_delta_full_z02.npy"
ABACUS_FULL_PATH = P_SUITE_DIR / "abacus_windowed_crop_delta_full.npy"

BOXSIZE = 1000.0  # Mpc/h
RES = 512
DX = BOXSIZE / RES
SLAB_CELLS = 4
MARGIN_CELLS = 24  # matches abacus_tiled_windowed_compare.py's own edge-trim diagnostic


def slab(delta_3d):
    iz0 = RES // 2 - SLAB_CELLS // 2
    iz1 = iz0 + SLAB_CELLS
    return delta_3d[:, :, iz0:iz1].mean(axis=2)


def main():
    delta_tiled_3d = onp.load(TILED_FULL_PATH)
    delta_abacus_3d = onp.load(ABACUS_FULL_PATH).astype(onp.float64)
    assert delta_tiled_3d.shape == delta_abacus_3d.shape, (delta_tiled_3d.shape, delta_abacus_3d.shape)

    delta_tiled = slab(delta_tiled_3d)
    delta_abacus = slab(delta_abacus_3d)

    lo, hi = MARGIN_CELLS, RES - MARGIN_CELLS
    delta_tiled_trim = delta_tiled[lo:hi, lo:hi]
    delta_abacus_trim = delta_abacus[lo:hi, lo:hi]
    margin_mpc = MARGIN_CELLS * DX
    trim_extent = [margin_mpc, BOXSIZE - margin_mpc, margin_mpc, BOXSIZE - margin_mpc]

    log_tiled = onp.log10(1 + delta_tiled)
    log_abacus = onp.log10(1 + delta_abacus)
    log_tiled_trim = onp.log10(1 + delta_tiled_trim)
    log_abacus_trim = onp.log10(1 + delta_abacus_trim)

    # Shared colorscale over the UNION of both FULL-window fields, so neither panel's own outliers
    # alone set the range, and both rows (full + trimmed) use the identical scale.
    combined = onp.concatenate([log_tiled.ravel(), log_abacus.ravel()])
    vmin, vmax = onp.percentile(combined, [0.5, 99.5])
    print(f"shared colorscale: log10(1+delta) in [{vmin:.3f}, {vmax:.3f}] "
         f"(0.5-99.5 percentile over both full-window fields)")

    fig, axes = plt.subplots(2, 2, figsize=(13, 12.4), constrained_layout=True)

    axes[0, 0].imshow(log_tiled.T, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax,
                      extent=[0, BOXSIZE, 0, BOXSIZE])
    axes[0, 0].set_title("HYP-PM tiled (2x2x2 chunks, Lagrangian-ownership assembly)\n"
                        "z=0.2, Abacus cosmology, INDEPENDENT synthetic IC (edge-wrap fixed)")

    axes[0, 1].imshow(log_abacus.T, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax,
                      extent=[0, BOXSIZE, 0, BOXSIZE])
    axes[0, 1].set_title("Abacus real field, cropped to identical [0,1000)$^3$ window\n"
                        "z=0.2 (same window as left panel, real phases)")

    for ax in axes[0]:
        ax.set_xlabel("x [Mpc/h]"); ax.set_ylabel("y [Mpc/h]")
        rect = mpatches.Rectangle((margin_mpc, margin_mpc), BOXSIZE - 2 * margin_mpc,
                                  BOXSIZE - 2 * margin_mpc, fill=False, edgecolor="cyan", lw=1.2,
                                  ls="--")
        ax.add_patch(rect)

    im2 = axes[1, 0].imshow(log_tiled_trim.T, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax,
                           extent=trim_extent)
    axes[1, 0].set_title(f"Same, edge-trimmed to the cyan box above\n"
                        f"({margin_mpc:.0f} Mpc/h margin removed -- real open-boundary "
                        f"missing-particle edge, not a bug)")

    im3 = axes[1, 1].imshow(log_abacus_trim.T, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax,
                           extent=trim_extent)
    axes[1, 1].set_title("Abacus, same edge-trimmed window")

    for ax in axes[1]:
        ax.set_xlabel("x [Mpc/h]"); ax.set_ylabel("y [Mpc/h]")

    cbar = fig.colorbar(im3, ax=axes, shrink=0.85, pad=0.02)
    cbar.set_label(r"$\log_{10}(1+\delta)$")

    fig.suptitle(f"Density slice comparison, same colorscale (dx={DX:.4f} Mpc/h, "
                f"4-cell ({4*DX:.2f} Mpc/h) z-slab)\n"
                "NOT phase-matched -- independent Gaussian realizations of the same cosmology "
                "(measured r(k)=0.005$\\pm$0.021, consistent with zero); "
                "compare statistics (P(k)), not pixel positions", y=1.05)

    out_path = RESULTS_DIR / "tiled_vs_abacus_matched_colorscale.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
