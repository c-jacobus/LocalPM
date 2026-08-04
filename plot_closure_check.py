"""Closure check requested twice and skipped twice: differential T(k)-1 vs the gradient-symbol
prediction (sinc(k dx) for the pre-Fix-1 mismatch scale, sinc(k dx/2) for the staggered-gradient
scale) -- overlaid, not just tabulated, so the SHAPE match (or mismatch) is visible directly.
"""
import json
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/p_suite")
data = json.load(open(RESULTS_DIR / "p2d_fix1_differential.json"))
rows = data["rows"]

k = onp.array([r["k"] for r in rows])
T_minus_1 = onp.array([r["T_minus_1"] for r in rows])
sinc_kh = onp.array([r["sinc_kh"] for r in rows])
sinc_kh2 = onp.array([r["sinc_kh2"] for r in rows])

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), constrained_layout=True)

ax = axes[0]
ax.plot(k, T_minus_1, "o-", color="#1f7a72", label="measured T(k)-1 (Fix 1, vs DISCO-DJ)")
ax.plot(k, sinc_kh - 1, "--", color="#a85a34", label="sinc(k dx) - 1  (2nd-order gradient)")
ax.plot(k, sinc_kh2 - 1, ":", color="#5c6b6a", label="sinc(k dx/2) - 1  (staggered gradient)")
ax.axvline(0.603, color="gray", lw=0.8, ls="-", alpha=0.5)
ax.text(0.603, ax.get_ylim()[0], " k_Nyq(res_pm)", fontsize=8, color="gray", va="bottom")
ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("value")
ax.set_title("Differential T(k)-1 vs gradient-symbol predictions")
ax.legend(fontsize=8)

ax2 = axes[1]
ratio_kh = T_minus_1 / (sinc_kh - 1)
ratio_kh2 = T_minus_1 / (sinc_kh2 - 1)
ax2.plot(k, ratio_kh, "o-", color="#a85a34", label="[T(k)-1] / [sinc(k dx)-1]")
ax2.plot(k, ratio_kh2, "s-", color="#5c6b6a", label="[T(k)-1] / [sinc(k dx/2)-1]")
ax2.axhline(1.0, color="gray", lw=0.8, ls="--")
ax2.set_xlabel("k [h/Mpc]"); ax2.set_ylabel("ratio")
ax2.set_title("Proportionality check (flat = clean linear closure)")
ax2.legend(fontsize=8)

fig.suptitle("Closure check: does the amplitude deficit track the gradient-symbol's own shape?", fontsize=10)
outpath = RESULTS_DIR / "closure_check.png"
fig.savefig(outpath, dpi=150)
print(f"Saved {outpath}")

print("\nratio T-1/(sinc(kh)-1):", onp.round(ratio_kh, 3))
print("ratio T-1/(sinc(kh/2)-1):", onp.round(ratio_kh2, 3))
