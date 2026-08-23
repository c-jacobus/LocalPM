"""Disentangles the two remaining candidates for the ~35-40% low-k P(k) dip seen in both the
synthetic-phase AND real-phase tiled-vs-Abacus comparisons (RESULTS.md's newest two sections):

  (A) finite-sub-volume WINDOW-FUNCTION/mode-leakage: our own P(k) is measured from a 1000 Mpc/h
      CROP of the (matching, real-box-size) 2000 Mpc/h super-box, vs Abacus's own spectrum
      measured from their FULL box -- a real, phase-independent Fourier-leakage effect.
  (B) BINNING-CONVENTION mismatch: our own coarse `n_bins=40` linear-spaced scheme vs Abacus's
      very different `nfft2048`-based `kavg` grid.

Both are tested here using ONLY our own internal pipeline and ALREADY-CACHED data from this
session's `lowk_deficit_production_config.py` run (a whole-2000-Mpc/h-box periodic evolution, its
own Lagrangian-extracted 1000 Mpc/h core) -- no new dynamics, no dependence on Abacus's own
measurement code at all, so this is decisive regardless of what Abacus's own pipeline does
internally.

Test A (window function): compute P_full(k) from the WHOLE box and P_sub(k) from its OWN
Lagrangian-extracted 1000 Mpc/h core -- SAME field, SAME underlying realization, only the volume
used for the Fourier transform differs. Both particle counts are matched 1:1 to their own mesh
(512^3 particles/512^3 cells full; 256^3/256^3 sub) -- avoids the earlier resolution-mismatch
artifact this investigation already diagnosed and ruled out as a separate confound. If P_sub/
P_full reproduces the observed ~0.60-0.67 dip at k=0.012-0.024, window leakage is confirmed as
(at least a major part of) the mechanism.

Test B (binning convention): the SAME P_sub(k) field, binned two ways (coarse n_bins=40, matching
the original comparison's own choice, vs fine n_bins=128=RES//2) -- if these two agree closely,
binning coarseness is NOT a significant independent contributor.

Uses the SAME whole-box run reused throughout this investigation family (synthetic-phase,
RES_SUPER_GHOST=512/BOXSIZE_SUPER=2000) -- legitimate reuse since the mechanism under test
(volume-dependent Fourier leakage) is, by hypothesis, phase-independent, exactly as already
demonstrated by the real-vs-synthetic-phase comparison giving nearly identical dip numbers.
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

from discodj.core.grids import get_fourier_grid
from discodj.core.scatter_and_gather import scatter
from hyppm.diagnostics import _k_bins, _bin_radially

from lowk_deficit_production_config import NEW_CACHE_DIR, BOXSIZE_CORE

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "p_suite"
BOXSIZE_SUPER = 2000.0

# Real-vs-synthetic-phase numbers already measured this session (RESULTS.md), for direct
# side-by-side comparison against whatever this script measures at the SAME k.
ABACUS_COMPARISON_REFERENCE = {
    0.01161: {"synthetic_phase": 0.6322, "real_phase": 0.6239},
    0.01335: {"synthetic_phase": 0.6170, "real_phase": 0.6090},
    0.01473: {"synthetic_phase": 0.6016, "real_phase": 0.5938},
    0.01650: {"synthetic_phase": 0.6723, "real_phase": 0.6635},
    0.01828: {"synthetic_phase": 0.6831, "real_phase": 0.6742},
    0.01974: {"synthetic_phase": 0.7060, "real_phase": 0.6968},
    0.02127: {"synthetic_phase": 0.6727, "real_phase": 0.6639},
    0.02278: {"synthetic_phase": 0.6655, "real_phase": 0.6568},
    0.02433: {"synthetic_phase": 0.6330, "real_phase": 0.6247},
}


def load_abacus_kavg():
    from astropy.table import Table
    from abacus_forward_model_compare import POWER_DIR
    t = Table.read(f"{POWER_DIR}/pack9/power_nfft2048.csv", format="ascii.ecsv")
    kavg = onp.asarray(t["kavg"], dtype=onp.float64)
    valid = ~onp.isnan(kavg) & (kavg > 0)
    return kavg[valid]


def scatter_matched(pos, boxsize, res):
    """Scatter onto a mesh with res chosen to match the particle count 1:1 (n_part = res^3)."""
    pos = jnp.asarray(pos, dtype=jnp.float64)
    n_part = pos.shape[0]
    assert n_part == res ** 3, f"n_part={n_part} != res^3={res**3}"
    mesh0 = jnp.zeros((res,) * 3, dtype=jnp.float64)
    return onp.asarray(scatter(mesh0, pos, n_part, res, boxsize, dtype_num=64, worder=2,
                               chunk_size=None))


def deconvolved_power_fine(delta, boxsize, n_bins=None):
    """CIC-deconvolved, shot-noise-subtracted P(k), fine-binned -- same formula as
    abacus_tiled_assemble_compare.py's own (worder=2) deconvolution, generalized to any res."""
    res = delta.shape[0]
    if n_bins is None:
        n_bins = res // 2
    n_part = res ** 3  # matched 1:1 by construction (scatter_matched's own assertion)
    dx = boxsize / res
    grid = get_fourier_grid(delta.shape, boxsize=boxsize, sparse_k_vecs=False, full=False,
                            relative=False, dtype_num=64, with_jax=False)
    kx, ky, kz = (onp.asarray(k) for k in grid["k_vecs"])

    def sinc(x):
        return onp.where(onp.abs(x) < 1e-12, 1.0, onp.sin(x) / onp.where(x == 0, 1.0, x))

    W = sinc(kx * dx / 2.0) ** 2 * sinc(ky * dx / 2.0) ** 2 * sinc(kz * dx / 2.0) ** 2
    f_delta = onp.fft.rfftn(delta)
    P_raw_permode = onp.abs(f_delta) ** 2 * boxsize ** 3 / res ** 6
    P_deconv_permode = P_raw_permode / W ** 2

    kmag, bin_edges = _k_bins(delta.shape, boxsize, n_bins=n_bins)
    centers, P_binned, n_modes = _bin_radially(P_deconv_permode, kmag, bin_edges)
    P_shot = boxsize ** 3 / n_part
    return centers, P_binned - P_shot, n_modes


def main():
    t0 = time.time()
    print("=== loading already-cached whole-box + Lagrangian-core data "
         "(NO new dynamics) ===", flush=True)
    with onp.load(NEW_CACHE_DIR / "complete_reference_wholebox_ghost512.npz") as d:
        pos_full = d["pos"]
    pos_sub = onp.load(NEW_CACHE_DIR / "complete_reference_core_pos.npy")
    print(f"... loaded: pos_full.shape={pos_full.shape}, pos_sub.shape={pos_sub.shape}, "
         f"{time.time()-t0:.1f}s", flush=True)

    res_full = round(pos_full.shape[0] ** (1 / 3))
    res_sub = round(pos_sub.shape[0] ** (1 / 3))
    print(f"res_full={res_full} (expect 512), res_sub={res_sub} (expect 256)", flush=True)

    delta_full = scatter_matched(pos_full, BOXSIZE_SUPER, res_full)
    delta_sub = scatter_matched(pos_sub, BOXSIZE_CORE, res_sub)
    print(f"... scattered both (matched 1:1 particle:cell), {time.time()-t0:.1f}s", flush=True)

    print("\n=== TEST A: window-function/volume-cropping effect "
         "(same field, same code, only volume differs) ===", flush=True)
    k_full, P_full, n_full = deconvolved_power_fine(delta_full, BOXSIZE_SUPER)  # n_bins=256
    k_sub, P_sub, n_sub = deconvolved_power_fine(delta_sub, BOXSIZE_CORE)       # n_bins=128

    kavg_abacus = load_abacus_kavg()
    valid_full = n_full > 0
    valid_sub = n_sub > 0
    k_max_common = min(k_full[valid_full].max(), k_sub[valid_sub].max())
    kavg_test = kavg_abacus[kavg_abacus <= k_max_common]

    P_full_interp = onp.interp(kavg_test, k_full[valid_full], P_full[valid_full])
    P_sub_interp = onp.interp(kavg_test, k_sub[valid_sub], P_sub[valid_sub])
    window_ratio = P_sub_interp / P_full_interp

    print(f"{'k':>8}  {'window_ratio (ours, sub/full)':>30}  {'real Abacus synth-phase':>22}  "
         f"{'real Abacus real-phase':>22}", flush=True)
    ref_keys = onp.array(sorted(ABACUS_COMPARISON_REFERENCE.keys()))

    rows = []
    for ki, ri in zip(kavg_test[:15], window_ratio[:15]):
        ref = {}
        if len(ref_keys):
            j = int(onp.argmin(onp.abs(ref_keys - float(ki))))
            if abs(ref_keys[j] - float(ki)) < 1e-4:
                ref = ABACUS_COMPARISON_REFERENCE[float(ref_keys[j])]
        syn = ref.get("synthetic_phase")
        real = ref.get("real_phase")
        print(f"{ki:8.5f}  {ri:30.4f}  {str(syn):>22}  {str(real):>22}", flush=True)
        rows.append({"k": float(ki), "window_ratio": float(ri), "synthetic_phase": syn,
                    "real_phase": real})

    print("\n=== TEST B: binning-convention effect "
         "(SAME sub-volume field, coarse vs fine binning) ===", flush=True)
    k_sub_coarse, P_sub_coarse, n_sub_coarse = deconvolved_power_fine(delta_sub, BOXSIZE_CORE,
                                                                       n_bins=40)
    valid_coarse = n_sub_coarse > 0
    P_sub_coarse_interp = onp.interp(kavg_test, k_sub_coarse[valid_coarse],
                                     P_sub_coarse[valid_coarse])
    binning_ratio = P_sub_coarse_interp / P_sub_interp  # coarse-binned / fine-binned, same volume
    print(f"{'k':>8}  {'coarse/fine binning ratio (same volume)':>40}", flush=True)
    for ki, ri in zip(kavg_test[:15], binning_ratio[:15]):
        print(f"{ki:8.5f}  {ri:40.4f}", flush=True)

    summary = {
        "note": "Test A isolates window-function/volume-cropping (same field, code; only volume "
               "differs). Test B isolates binning convention (same volume/field; only n_bins "
               "differs). Both use already-cached whole-box data, no new dynamics.",
        "test_A_window_function": rows,
        "test_B_binning_ratio_first15": binning_ratio[:15].tolist(),
        "test_B_k_first15": kavg_test[:15].tolist(),
        "wall_time_s": time.time() - t0,
    }
    with open(RESULTS_DIR / "lowk_deficit_window_vs_binning.json", "w") as f:
        json.dump(summary, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    ax = axes[0]
    valid_plot = kavg_test <= 0.1
    ax.semilogx(kavg_test[valid_plot], window_ratio[valid_plot], "o-", ms=4, color="tab:purple",
               label="P_sub/P_full, OUR OWN pipeline\n(window-function test)")
    syn_k = sorted(ABACUS_COMPARISON_REFERENCE.keys())
    syn_v = [ABACUS_COMPARISON_REFERENCE[k]["synthetic_phase"] for k in syn_k]
    real_v = [ABACUS_COMPARISON_REFERENCE[k]["real_phase"] for k in syn_k]
    ax.semilogx(syn_k, syn_v, "s--", ms=4, color="tab:blue", label="ours/Abacus, synthetic-phase")
    ax.semilogx(syn_k, real_v, "^--", ms=4, color="tab:orange", label="ours/Abacus, real-phase")
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("P_ratio")
    ax.set_title("Test A: does volume-cropping ALONE reproduce\nthe observed low-k dip magnitude?")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.semilogx(kavg_test[valid_plot], binning_ratio[valid_plot], "o-", ms=4, color="tab:green",
               label="coarse (n_bins=40) / fine (n_bins=128)\nSAME sub-volume field")
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("P_ratio")
    ax.set_title("Test B: does binning coarseness ALONE\nintroduce a comparable artifact?")
    ax.legend(fontsize=8)

    outpath = RESULTS_DIR / "lowk_deficit_window_vs_binning.png"
    fig.savefig(outpath, dpi=150)
    print(f"\nSaved {outpath}", flush=True)
    print(f"total wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
