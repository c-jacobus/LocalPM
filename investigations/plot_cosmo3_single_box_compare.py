"""SAMPLING_RESULTS 9.100 (user, 2026-11-08: "Can we see this vs P(k) and HMC on a single box from cached data?"). One Abacus box (default ph3001),
everything from cached results, in (Omega_m, sigma_8, h):
  * P(k) only: 9.94's b1-only HMC chain (pkinfer_chain_hmc_wide_94_b1save_ph{b}.npz), RAW (9.94: unbiased without calibration);
  * free-phase field-level HMC: cosmo3.py run chain (cosmo3_sbc_heftthr_ph{b}), after the Stein-gated burn-in, RAW;
  * known-phase field level, calibrated (9.85 / 9.88; the information ceiling -- real data never have known phases);
  * MUSE, theta + b1 (9.98 `rune` ensemble run b1_k0.2_aba31_n63): the box's one-step estimate at the LAST round, Gaussian with the MUSE covariance
    (theta block), raw and with the leave-one-out Abacus calibration (shift + C_extra from the other boxes). PROVISIONAL while the ensemble centre
    is still moving (the title says how far the box sits from the centre).
    python plot_cosmo3_single_box_compare.py [BOX] -> figures/cosmo3_single_box_compare_ph{BOX}.{png,pdf}, results/cosmo3_single_box_compare_ph{BOX}.json
"""
import json, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
src = open(Path(__file__).resolve().parent / "plot_cosmo3_free_heldout.py").read().split("PLAIN = ")[0]
ns = {"__file__": str(Path(__file__).resolve().parent / "plot_cosmo3_free_heldout.py")}; exec(src, ns)
X_of, calib_field, apply, load_free, corner, plt, TR, RR, R, ROOT, rng = (ns[k] for k in ("X_of", "calib_field", "apply", "load_free", "corner", "plt", "TR", "RR", "R", "ROOT", "rng"))
B = sys.argv[1] if len(sys.argv) > 1 else "3001"; RUN = "b1_k0.2_aba31_n63"; NM = ("Omega_m", "sigma_8", "h"); tru = np.array([0.14303, 3.03665, 0.6736])
series, info = {}, {}
th = np.load(R / f"pkinfer_chain_hmc_wide_94_b1save_ph{B}.npz")["X"].reshape(-1, 5).astype(float)[:, :3]
series["P(k) only (b1, debiased, diag cov), raw"] = X_of(th)
F = load_free(B)
if F and F["status"] == "ok":
    series[f"free-phase field HMC, raw ({F['used']} traj.)"] = F["X"]; info["free"] = dict(burn=F["burn"], used=F["used"], tau=F["tau"])
else:
    info["free"] = {k: v for k, v in (F or {}).items() if k not in ("th", "X")}; print(f"free-phase chain ph{B}: {info['free']}")
FIX = {"3001": ("chain_heftthr_abacus_k0.3_heftthr30_plain_ph3001.npz", "heftthr_abacus_k0.3_heftthr30_plainloo"), "3013": ("chain_heftthr_abacus_k0.3_heftthr30_field30loo.npz", "heftthr_abacus_k0.3_heftthr30_loo30")}
ff, tag = FIX.get(B, (f"chain_heftthr_abacus_k0.3_heftthr30_field30loo_ph{B}.npz", "heftthr_abacus_k0.3_heftthr30_loo30"))
tf = np.load(R / ff)["th"]; tf = tf[len(tf) // 2:]; dlf, Cef, nf = calib_field(tag, {"3001", B})
series["known-phase field, calibrated (reference)"] = X_of(apply(tf, dlf, Cef))
D = RR / f"cosmo3_muse_{RUN}"; P4 = sorted((ROOT / "results").glob(f"cosmo3_muse_post4d_{RUN}_r*.json"), key=lambda f: int(f.stem.split("_r")[-1]))
if P4:                                                 # 9.101: the recorded 4D posteriors (theta-calibrated), last round
    rec4 = json.loads(P4[-1].read_text()); R4 = rec4["round"]
    for lab, nm in (("no P(k) prior", "MUSE theta+b1, calibrated"), ("P(k) prior x1", "MUSE theta+b1 + P(k) prior, calibrated")):
        q = rec4["posteriors"][lab][f"aba{B}"]; m4, C4 = np.asarray(q["mean_cal"]), np.asarray(q["cov_cal"])
        series[f"{nm} (round {R4})"] = X_of(rng.multivariate_normal(m4[:3], C4[:3, :3], 6000))
    info["muse"] = dict(round=R4, record=str(P4[-1].name))
out = {}
for k, X in series.items():
    m, s = X.mean(0), X.std(0); out[k] = dict(mean=m.tolist(), sd=s.tolist(), pull=((m - TR) / s).tolist())
    print(f"{k:58s} " + "  ".join(f"{n} {m[i]:.4f}±{s[i]:.4f} ({(m[i] - TR[i]) / s[i]:+.1f}σ)" for i, n in enumerate(NM)))
ttl = rf"Abacus ph{B}, HEFT (potential width), 1x: P(k) vs field-level HMC vs MUSE (cached)"
if "muse" in info:
    ttl += "\n" + rf"MUSE: converged ensemble centre, round {info['muse']['round']} (theta + b1, 31 boxes, leave-one-out calibration)"
lo = np.min([X.mean(0) - 4 * X.std(0) for X in series.values()], 0); hi = np.max([X.mean(0) + 4 * X.std(0) for X in series.values()], 0)
fig, _ = corner(series, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$"], truth=TR, ranges=list(zip(lo, hi)), extend_ranges=False, title=ttl)
for ext in ("png", "pdf"):
    fig.savefig(ROOT / "figures" / f"cosmo3_single_box_compare_ph{B}.{ext}", dpi=140)
(ROOT / "results" / f"cosmo3_single_box_compare_ph{B}.json").write_text(json.dumps(dict(series=out, info=info), indent=1, default=float))
print(f"-> figures/cosmo3_single_box_compare_ph{B}.png")
