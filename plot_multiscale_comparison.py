"""P(k)/r(k) accuracy vs DISCO-DJ's true spectral reference, for every single-GPU-feasible
resolution at BOXSIZE=1000 (1 Gpc/h), matched and mesh-only, per `max_box_size_test.py`'s own
findings: mesh-only ceiling res_pm=512 (RES=256 particles fixed); matched ceiling res=384
(RES=RES_PM together, res=448 confirmed a genuine mesh-level OOM wall even at 8x smaller
chunk_size). Legend reports wall-clock time per Gpc (all configs share BOXSIZE=1000=1 Gpc/h, so
this is just the WARM, post-compile execution time -- excludes the one-time jax.jit compile cost,
this session's own established convention).

Rerun (this session) with two changes: (1) `driver.field_subcycle`'s own 1.83x speedup (hoisted
zero-mode projection + unroll=8) is now PROMOTED into `hyppm/driver.py` itself, so these are the
TRUE, current production times, not the pre-promotion numbers; (2) all 3 configs now share
IDENTICAL initial conditions up to each one's own Nyquist (`with_ics(white_noise_space="fourier",
k_order_fourier="stable", enforce_mode_stability=True)`, verified in `investigations/
verify_mode_stable_ics.py`), replacing independent per-resolution seeds -- so this is also now a
fair, shared-realization comparison, not just a shared-seed one. Timing is read directly from
each fresh run's own saved `t_warm` (not hardcoded), for exactly this reason.
"""
import json
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = Path(__file__).resolve().parent / "results"
P_SUITE_DIR = RESULTS_DIR / "p_suite"

# (label, npz_path, color) -- warm time now read directly from each npz's own saved t_warm
CONFIGS = [
    ("mesh-only, res=256/res_pm=512", P_SUITE_DIR / "multiscale_mesh512.npz", "#1f77b4"),
    ("matched, res=res_pm=320", P_SUITE_DIR / "multiscale_matched320.npz", "#ff7f0e"),
    ("matched, res=res_pm=384", P_SUITE_DIR / "multiscale_matched384.npz", "#2ca02c"),
]

fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)

for label, path, color in CONFIGS:
    d = onp.load(path)
    t_warm = float(d["t_warm"])
    k_r, r_k, n_modes_r = d["k_r"], d["r_k"], d["n_modes_r"]
    k_t, t_k, n_modes_t = d["k_t"], d["t_k"], d["n_modes_t"]
    valid_r = n_modes_r > 0
    valid_t = n_modes_t > 0
    res_pm = int(d["res_pm"])
    k_nyq_half = float(onp.pi * res_pm / 1000.0) / 2

    leg = f"{label}  |  {t_warm:.1f} s/Gpc  |  $k_{{\\rm Nyq}}/2$={k_nyq_half:.2f}"

    axes[0].semilogx(k_r[valid_r], 1 - r_k[valid_r], color=color, label=leg)
    axes[0].axvline(k_nyq_half, color=color, ls=":", lw=1, alpha=0.6)

    axes[1].semilogx(k_t[valid_t], t_k[valid_t], color=color, label=leg)
    axes[1].axvline(k_nyq_half, color=color, ls=":", lw=1, alpha=0.6)

axes[0].axhline(0.1, color="gray", ls="--", lw=1)
axes[0].axvline(0.1, color="black", ls=":", lw=1.2, label="k=0.1 (science band)")
axes[0].set_xlabel("k [h/Mpc]"); axes[0].set_ylabel("1 - r(k)"); axes[0].set_yscale("log")
axes[0].set_title("Cross-correlation deficit vs true DISCO-DJ")
axes[0].legend(fontsize=7.5, loc="lower right")

axes[1].axhline(1.0, color="gray", ls="--", lw=1)
axes[1].axhline(0.9, color="gray", ls=":", lw=1)
axes[1].axhline(1.1, color="gray", ls=":", lw=1)
axes[1].axvline(0.1, color="black", ls=":", lw=1.2, label="k=0.1 (science band)")
axes[1].set_xlabel("k [h/Mpc]"); axes[1].set_ylabel("P_ours / P_true")
axes[1].set_title("Power ratio vs true DISCO-DJ")
axes[1].legend(fontsize=7.5, loc="lower left")

fig.suptitle("Accuracy vs single-GPU cost, every 1 Gpc/h resolution that fits on one 40GB A100\n"
            "(jit + refit composite correction + PROMOTED field_subcycle 1.83x speedup; identical "
            "ICs up to Nyquist; dotted vertical lines mark each config's own $k_{\\rm Nyq}/2$)",
            fontsize=10)

outpath = RESULTS_DIR / "multiscale_comparison.png"
fig.savefig(outpath, dpi=150)
print(f"Saved {outpath}")
