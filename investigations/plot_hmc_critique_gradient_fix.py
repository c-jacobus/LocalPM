"""Before/after figure for the whitening-normalization bug found and fixed per the external
critique of `hmc_chunked_no_bias.py`'s gradient-chaos finding: |grad(log_post)| vs distance from
truth (eps, in `s_true + eps*noise`), buggy whitening vs fixed whitening, same script
(`diagnose_hmc_near_truth.py`/`diagnose_hmc_near_truth2.py`), same forward model, same truth.
Numbers hardcoded from the actual runs (both pre-fix, quoted in CLAUDE.md/RESULTS.md, and
post-fix, this session's own reruns) -- not re-derived."""
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")

# Pre-fix: only ONE individual eps-specific value from this exact eps-scan (diagnose_hmc_near_
# truth2.py's own docstring: "eps=0.01 was ALSO chaotic (1.3e10)") is on record -- the rest of the
# original claim is a qualitative range ("~1e9-3e11 ... NO monotonic trend"), not a clean per-point
# sequence, and is shown as a shaded band, not fabricated individual points.
eps_before_point = [0.01]
grad_before_point = [1.3e10]
band_lo, band_hi = 1e9, 3e11

# Post-fix: diagnose_hmc_near_truth.py + diagnose_hmc_near_truth2.py, THIS session, unchanged
# scripts, whitening fix applied -- exact measured values.
eps_after = [0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0003, 0.0001, 0.0]
grad_after = [7.4510e7, 3.9558e7, 9.9616e6, 3.6887e6, 1.1181e6, 3.3523e5, 1.0112e5, 3.2580e4,
             2974.09]

fig, ax = plt.subplots(figsize=(8, 6.2))
ax.axhspan(band_lo, band_hi, color="#d62728", alpha=0.12,
          label=r"BEFORE fix: reported range ($10^9$-$3{\times}10^{11}$,"
                "\nNO monotonic trend in $\\epsilon$)")
ax.loglog(eps_before_point, grad_before_point, "o", color="#d62728", ms=9, mec="k",
         label=r"BEFORE fix: the one on-record point ($\epsilon$=0.01)")
ax.loglog([e if e > 0 else 3e-5 for e in eps_after], grad_after, "o-", color="#1f77b4", ms=6,
         lw=1.8, label="AFTER fix (smooth, monotonic,\n$\\to$2974 at truth)")
ax.axhline(2974.09, color="gray", ls=":", lw=1)
ax.text(4e-5, 2974.09 * 2.2, r"$\sqrt{2\,|\log p(s_{true})|}=2974$ (exact)",
       fontsize=8.5, color="gray")
ax.set_xlabel(r"$\epsilon$  ($s = s_{true} + \epsilon \times$ unit-variance noise)")
ax.set_ylabel(r"$|\nabla \log p(s)|$")
ax.set_title("HMC gradient near truth: whitening-normalization bug, before vs after fix",
            fontsize=12)
ax.legend(fontsize=8.5, loc="upper left")
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
out = RESULTS_DIR / "hmc_critique_gradient_before_after_fix.png"
fig.savefig(out, dpi=140)
print(f"saved {out}")
