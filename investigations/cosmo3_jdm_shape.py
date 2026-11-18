"""The SHAPE of the DM-only chains in the full (omega_m, ln A_s, h) space, not 1-D projections (SAMPLING_RESULTS 9.155).
    python cosmo3_jdm_shape.py RUN [RUN ...] [--from T0=60] -> results/cosmo3_jdm_shape.json, figures/cosmo3_jdm_shape_<RUN>.png
Per run: the principal axes of the WITHIN-chain covariance (the local posterior shape each chain sees), their widths, the truth's offset along each axis in
units of that width, each chain's mean along each axis (in the same units: chains that agree are within ~1), the Mahalanobis distance of the truth under
the pooled and the within-chain covariance (3 dof: 1 / 2 / 3 sigma-equivalent at 1.88 / 2.83 / 3.76), and a figure of the chains projected on the three
principal planes with the truth marked."""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
a = sys.argv[1:]; T0 = int(a[a.index("--from") + 1]) if "--from" in a else 60; RUNS = [r for i, r in enumerate(a) if not r.startswith("--") and (i == 0 or a[i - 1] != "--from")]
ROOT = Path(__file__).resolve().parents[1]; R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); TR = np.array([0.14302696453119998, 3.0366466285505247, 0.6736]); out = {}
for run in RUNS:
    X = [np.array([q["p"][:3] for q in json.loads(f.read_text())["rec"] if q["t"] >= T0]) for f in sorted((R / f"cosmo3_muse_{run}/jhmc").glob("chain_c*.json"))]; X = [x for x in X if len(x) > 20]
    if len(X) < 2:
        print(f"{run}: too short"); continue
    P = np.concatenate(X); m = P.mean(0); Wc = np.mean([np.cov(x.T) for x in X], 0); w, V = np.linalg.eigh(Wc); sd = np.sqrt(w); C = np.cov(P.T); d = TR - m
    off = (d @ V) / sd; cm = np.array([((x.mean(0) - m) @ V) / sd for x in X]); mp, mw = float(np.sqrt(d @ np.linalg.solve(C, d))), float(np.sqrt(d @ np.linalg.solve(Wc, d)))
    drift = np.array([((x[len(x) // 2:].mean(0) - x[:len(x) // 2].mean(0)) @ V) / sd for x in X])
    print(f"\n== {run}: {len(X)} chains x {[len(x) for x in X]}; truth Mahalanobis {mp:.1f} (pooled cov) / {mw:.1f} (within-chain cov)")
    for i in range(3):
        print(f"   axis {i}: width {sd[i]:.5f}, direction (omega_m, lnA, h) {np.round(V[:, i], 3)}; truth at {off[i]:+.1f}; chain means {np.round(cm[:, i], 1)}; chain drift 1st->2nd half {np.round(drift[:, i], 1)}")
    out[run] = dict(chains=len(X), n=[len(x) for x in X], width=sd.tolist(), axes=V.T.tolist(), truth_offset=off.tolist(), chain_means=cm.tolist(), drift=drift.tolist(), maha_pooled=mp, maha_within=mw)
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.2), constrained_layout=True)
    for j, (i0, i1) in enumerate([(2, 1), (2, 0), (1, 0)]):
        for c, x in enumerate(X):
            y = ((x - m) @ V) / sd; ax[j].plot(y[:, i0], y[:, i1], lw=0.5, color=f"C{c}", alpha=0.7); ax[j].plot(y[0, i0], y[0, i1], "o", color=f"C{c}", ms=4); ax[j].plot(y[-1, i0], y[-1, i1], "s", color=f"C{c}", ms=5)
        ax[j].plot(off[i0], off[i1], "k*", ms=14, label="truth"); ax[j].set_xlabel(f"axis {i0} (width {sd[i0]:.4f})  [within-chain sd]"); ax[j].set_ylabel(f"axis {i1} (width {sd[i1]:.4f})"); ax[j].axhline(0, color="0.8", lw=0.5); ax[j].axvline(0, color="0.8", lw=0.5)
    ax[0].legend(frameon=False); fig.suptitle(f"{run}: chains in the principal axes of the within-chain covariance of (omega_m, ln A_s, h); circle = start (after burn-in), square = end; truth Mahalanobis {mp:.1f} pooled / {mw:.1f} within", fontsize=9)
    fig.savefig(ROOT / "figures" / f"cosmo3_jdm_shape_{run}.png", dpi=150); plt.close(fig)
(ROOT / "results" / "cosmo3_jdm_shape.json").write_text(json.dumps(out, indent=1))
