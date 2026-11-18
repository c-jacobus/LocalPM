"""SAMPLING_RESULTS 9.104 (user, 2026-11-09: "Show me these results vs P(k) on the 4D and 5D posteriors as corner plot").

Per held-out Abacus box: corner plots in (Omega_m, sigma_8, h, c_delta) and (Omega_m, sigma_8, h, c_delta, c_delta2) of
  * P(k) only (9.94 b1 recipe, raw HMC chain) -- theta panels only (its bias convention is P(k)'s, not the field's c_delta);
  * MUSE theta + b1 (run b1_k0.2_aba31_n63, last recorded round), no prior and with the P(k) prior x1, leave-one-out calibrated (theta);
  * MUSE theta + b1 + b2 (b12_k0.2_aba31_pk, and the wider-b2-prior reruns b12w_* when recorded), no prior and P(k) prior x1 / x2.
MUSE series are Gaussian draws from the recorded derived means / covariances (results/cosmo3_muse_post4d_{run}_r{R}.json, `*_cal`). c_delta, c_delta2 are the
field-level (mean-1 form) HEFT coefficients; their truth is unknown for Abacus (no truth line).
    python plot_cosmo3_muse_corner4d.py [BOX ...] -> figures/cosmo3_muse_corner{4d,5d}_ph{BOX}.png (+ montage figures/cosmo3_muse_corner{4d,5d}_heldout.png)
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
src = open(Path(__file__).resolve().parent / "plot_cosmo3_free_heldout.py").read().split("PLAIN = ")[0]
ns = {"__file__": str(Path(__file__).resolve().parent / "plot_cosmo3_free_heldout.py")}; exec(src, ns)
X_of, corner, plt, TR, R, ROOT, rng = (ns[k] for k in ("X_of", "corner", "plt", "TR", "R", "ROOT", "rng"))
BOXES = sys.argv[1:] or ["3001", "3005", "3013", "3020", "3031"]
RUNS = [("b1_k0.2_aba31_n63", "theta+b1"), ("b12_k0.2_aba31_pk", "theta+b1+b2"), ("b12w_k0.2_aba31_pk1", "theta+b1+b2, wide b2 prior"),
        ("b12w_k0.2_aba31_pk2", "theta+b1+b2, wide b2 prior, P(k) x2 chain")]


def last_record(run):
    fs = sorted((ROOT / "results").glob(f"cosmo3_muse_post4d_{run}_r*.json"), key=lambda f: int(f.stem.split("_r")[-1]))
    return json.loads(fs[-1].read_text()) if fs else None


REC = {run: last_record(run) for run, _ in RUNS}
NAMES5 = [r"$\Omega_m$", r"$\sigma_8$", r"$h$", r"$c_\delta$", r"$c_{\delta^2}$"]


def draws(q, D):
    m, C = np.asarray(q["derived_mean_cal"]), np.asarray(q["derived_cov_cal"]); k = min(len(m), D)
    X = np.full((6000, D), np.nan); X[:, :k] = rng.multivariate_normal(m[:k], C[:k, :k], 6000); return X


pngs = {4: [], 5: []}
for B in BOXES:
    th = np.load(R / f"pkinfer_chain_hmc_wide_94_b1save_ph{B}.npz")["X"].reshape(-1, 5).astype(float)[:, :3]
    for D in (4, 5):
        S = {}
        X = np.full((len(th[:4000]), D), np.nan); X[:, :3] = X_of(th); S["P(k) only (theta panels)"] = X
        for run, lab in RUNS:
            rec = REC[run]
            if rec is None or f"aba{B}" not in rec["posteriors"].get("no P(k) prior", {}):
                continue
            nfree = len(rec["posteriors"]["no P(k) prior"][f"aba{B}"]["mean"])
            if D == 4 and nfree > 4 and run != "b12_k0.2_aba31_pk":
                continue
            for var, vl in (("no P(k) prior", "no prior"), ("P(k) prior x1", "+ P(k) prior")):
                if var in rec["posteriors"] and f"aba{B}" in rec["posteriors"][var]:
                    S[f"MUSE {lab}, {vl} (r{rec['round']})"] = draws(rec["posteriors"][var][f"aba{B}"], D)
        lo, hi = [], []
        for p in range(D):
            v = [x[:, p] for x in S.values() if np.isfinite(x[:, p]).any()]
            lo.append(min(np.nanmean(x) - 4 * np.nanstd(x) for x in v)); hi.append(max(np.nanmean(x) + 4 * np.nanstd(x) for x in v))
        fig, _ = corner(S, names=NAMES5[:D], truth=list(TR) + [None] * (D - 3), ranges=list(zip(lo, hi)), extend_ranges=False,
                        title=rf"Abacus ph{B}: MUSE {D}D posteriors (calibrated) vs P(k) only" + "\n" + r"$c_\delta$, $c_{\delta^2}$: field-level HEFT coefficients (truth unknown)")
        f = ROOT / "figures" / f"cosmo3_muse_corner{D}d_ph{B}.png"; fig.savefig(f, dpi=120); fig.savefig(f.with_suffix(".pdf")); plt.close(fig); pngs[D].append(f)
        print(f"ph{B} {D}D: " + "; ".join(f"{k}: " + " ".join(f"{np.nanmean(x[:, p]):.4f}±{np.nanstd(x[:, p]):.4f}" for p in range(D) if np.isfinite(x[:, p]).any()) for k, x in S.items()))
for D in (4, 5):
    if len(pngs[D]) > 1:
        ims = [plt.imread(p) for p in pngs[D]]; h_ = max(i.shape[0] for i in ims); w_ = max(i.shape[1] for i in ims); nc = 3; nr = (len(ims) + 2) // 3
        fig = plt.figure(figsize=(nc * w_ / 120, nr * h_ / 120), dpi=120)
        for j, im in enumerate(ims):
            ax = fig.add_axes([(j % nc) / nc, 1 - (j // nc + 1) / nr, 1 / nc, 1 / nr]); ax.imshow(im); ax.axis("off")
        fig.savefig(ROOT / "figures" / f"cosmo3_muse_corner{D}d_heldout.png", dpi=90); plt.close(fig)
print("-> figures/cosmo3_muse_corner{4d,5d}_ph*.png and _heldout montages")
