"""Fisher ellipses against the chains, P(k) only and field level, DM-only 128^3 / 500 Mpc/h, 2x mesh, pyramid level 2 (SAMPLING_RESULTS 9.165).

    python cosmo3_fisher_vs_chain.py     -> figures/cosmo3_fisher_vs_chain_selfmock1000.png, results/cosmo3_fisher_vs_chain.json

P(k) Fisher: results/cosmo3_dm_pk_fisher_mf2.json (PKB_FISHER=1 cosmo3_dm_pk_baseline.py fit: mean Hessian of the baseline's own likelihood at the truth).
Field Fisher: the phase-marginalised F = F_tt - F_ts F_ss^-1 F_st (cosmo3_muse.py jfisher, $R/cosmo3_muse_jdm2w_fisher_L2_s1000/jhmc/jfisher_<i>.npz); the CG
is monotone, so an unconverged solve gives a Fisher that is too LARGE (widths too small): the json carries the iteration and residual.
Chains: P(k) Metropolis per mock (samples_<seed>.npz, 9 mocks) and the field joint HMC of seed 1000 (the two longer chains, first 40 move samples dropped).
Calibration: P(k) pulls over the 9 mocks; the field has one converged-ish mock, so only its widths are compared, plus the truth-started chains of 9.163.
"""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from hyppm.plotting.corner import corner             # noqa: E402
import cmocean                                       # noqa: E402
from matplotlib.colors import to_hex                 # noqa: E402
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); RES = ROOT / "results"; TR = np.array([0.3152, 0.8079, 0.6736]); GREY = "#8c8c8c"; RED = to_hex(cmocean.cm.balance(0.80)); out = {}; rng = np.random.default_rng(0)
zp = json.loads((RES / "cosmo3_dm_pk_fisher_mf2.json").read_text()); Cp = np.array(zp["cov_q"]); J = np.array(zp["J"]); zb = json.loads((RES / "cosmo3_dm_pk_baseline_mf2.json").read_text())
sdp = np.array([v["sd"] for v in zb["mocks"].values()]); pl = np.array([v["pull"] for v in zb["mocks"].values()]); mh = np.array([v["maha2"] for v in zb["mocks"].values()])
out["pk"] = dict(fisher_sd=np.sqrt(np.diag(Cp)).tolist(), chain_sd_mean=sdp.mean(0).tolist(), chain_over_fisher=(sdp.mean(0) / np.sqrt(np.diag(Cp))).tolist(), pull_mean=pl.mean(0).tolist(), pull_rms=np.sqrt((pl ** 2).mean(0)).tolist(), maha2_mean=float(mh.mean()), n=len(pl))
print(f"P(k): Fisher sd (Omega_m, sigma_8, h) {np.round(np.sqrt(np.diag(Cp)), 4)}; chains' mean sd over {len(pl)} mocks {np.round(sdp.mean(0), 4)} = {np.round(sdp.mean(0) / np.sqrt(np.diag(Cp)), 2)} x Fisher; "
      f"pull mean {np.round(pl.mean(0), 2)} rms {np.round(np.sqrt((pl ** 2).mean(0)), 2)} (expect 1 +- {1 / np.sqrt(2 * len(pl)):.2f}); mean 3-D distance^2 {mh.mean():.2f} (expect 3 +- {np.sqrt(6 / len(pl)):.2f})")
ch = []
for i in (0, 1):
    rec = json.loads((R / f"cosmo3_muse_jdm2w_self_L2/jhmc/chain_c{i}.json").read_text())["rec"]; ch.append(np.array([[q["Om"], q["s8"], q["h"]] for q in rec if q.get("tm")])[40:])
hm = np.concatenate(ch); Cc = np.cov(hm.T); pk = np.load(R / "cosmo3_dm_pk_baseline_mf2/samples_1000.npz")["q"].astype(float); series = {"$P(k)$ chain": pk, "$P(k)$ Fisher": rng.multivariate_normal(TR, Cp, 40000)}; cols = [GREY, "#1f1f1e"]
fz = [R / f"cosmo3_muse_jdm2w_fisher_L2_s1000/jhmc/jfisher_{i}.npz" for i in range(3)]
if all(f.exists() for f in fz):
    Z = [np.load(f) for f in fz]; F = np.array([z["row"] for z in Z]); asym = float(np.abs(F - F.T).max() / np.abs(F).max()); F = 0.5 * (F + F.T); ev = np.linalg.eigvalsh(F); Ftt = Z[0]["Ftt"]
    print(f"field Fisher: CG iterations {[int(z['it']) for z in Z]}, residuals {[float(z['rel']) for z in Z]}; asymmetry of the assembled matrix {asym:.1e}; eigenvalues {ev}; marginal / fixed-phase diagonal {np.round(np.diag(F) / np.diag(Ftt), 4)}")
    if ev.min() > 0:
        Cf = J @ np.linalg.inv(F) @ J.T; sdf = np.sqrt(np.diag(Cf)); series["field Fisher"] = rng.multivariate_normal(TR, Cf, 40000); cols.append(to_hex(cmocean.cm.balance(0.97)))
        out["field"] = dict(fisher_sd=sdf.tolist(), fisher_cov=Cf.tolist(), cg_it=[int(z["it"]) for z in Z], cg_rel=[float(z["rel"]) for z in Z], chain_sd=hm.std(0).tolist(), chain_over_fisher=(hm.std(0) / sdf).tolist(),
                            fixed_phase_sd=np.sqrt(np.diag(J @ np.linalg.inv(Ftt) @ J.T)).tolist(), pk_over_field_fisher=(np.sqrt(np.diag(Cp)) / sdf).tolist())
        print(f"field: Fisher sd {np.round(sdf, 5)} (fixed phases {np.round(out['field']['fixed_phase_sd'], 5)}); seed-1000 chains sd {np.round(hm.std(0), 5)} = {np.round(hm.std(0) / sdf, 2)} x Fisher; P(k) Fisher / field Fisher {np.round(np.sqrt(np.diag(Cp)) / sdf, 2)}; "
              f"chain mean - truth in Fisher sd {np.round((hm.mean(0) - TR) / sdf, 2)}")
        fi = RES / "cosmo3_jdm_invariance_jdm2w_inv.json"
fm = R / "cosmo3_muse_muse_dm2w_L2/round0.json"       # 9.166: MUSE on the same mocks (cosmo3_muse.py rune, jh128_logs/muse_dm.sh): one round centred on the truth,
if fm.exists():                                        # Sigma = H^-1 J H^-T (H by finite differences over 12 seeds, J = the 32 simulations' score covariance); ellipse at mock 1000's estimate
    zm = json.loads(fm.read_text()); Sm = J @ np.array(zm["Sigma"]) @ J.T; sdm = np.sqrt(np.diag(Sm)); Jm = np.array(zm["J"]); Hm = np.array(zm["H"]); SJ = J @ np.linalg.inv(Jm) @ J.T
    est = {b: np.array(v["derived"]) for b, v in zm["est"].items()}; pulls = np.array([(est[b] - TR) / sdm for b in est]); c0 = est["mock1000"]
    out["muse"] = dict(sd=sdm.tolist(), cov=Sm.tolist(), sd_from_J_alone=np.sqrt(np.diag(SJ)).tolist(), H_asymmetry=float(np.abs(Hm - Hm.T).max() / np.abs(Hm).max()), H_eig_sym=np.linalg.eigvalsh(0.5 * (Hm + Hm.T)).tolist(),
                       J_eig=np.linalg.eigvalsh(Jm).tolist(), est={b: v.tolist() for b, v in est.items()}, pulls=pulls.tolist(), pull_mean=pulls.mean(0).tolist(), pull_rms=np.sqrt((pulls ** 2).mean(0)).tolist(),
                       chain_over_muse=(hm.std(0) / sdm).tolist(), pk_fisher_over_muse=(np.sqrt(np.diag(Cp)) / sdm).tolist())
    print(f"MUSE (field): sd (Omega_m, sigma_8, h) {np.round(sdm, 5)} [from J alone {np.round(np.sqrt(np.diag(SJ)), 5)}]; H asymmetry {out['muse']['H_asymmetry']:.3f}, eigenvalues of its symmetric part {np.round(out['muse']['H_eig_sym'], 1)}, of J {np.round(out['muse']['J_eig'], 1)}")
    print(f"MUSE: mock 1000 estimate {np.round(c0, 4)} = {np.round((c0 - TR) / sdm, 2)} sd from truth; over {len(pulls)} mocks pull mean {np.round(pulls.mean(0), 2)} rms {np.round(np.sqrt((pulls ** 2).mean(0)), 2)} (expect 1 +- {1 / np.sqrt(2 * len(pulls)):.2f})")
    print(f"field chain sd / MUSE sd {np.round(hm.std(0) / sdm, 2)}; P(k) Fisher sd / MUSE sd {np.round(np.sqrt(np.diag(Cp)) / sdm, 2)}; chain mean - MUSE estimate in MUSE sd {np.round((hm.mean(0) - c0) / sdm, 2)}")
    # H check: (g_fd - g_base) x delta_j is the same vector for every perturbed parameter when the finite-difference MAPs merely kept converging (9.107's trap)
    D_ = np.array([float(v) for v in "0.002,0.02,0.006".split(",")]); cols_ = Hm * D_[None, :]; hbad = bool(np.abs(cols_ / cols_[:, :1] - 1).max() < 0.5 or np.linalg.eigvalsh(0.5 * (Hm + Hm.T)).min() < 0)
    RD = R / "cosmo3_muse_muse_dm2w_L2"; GS = np.array([np.load(f)["g"][:3] for f in sorted(RD.glob("r0_sim*.npz"))]); gm = GS.mean(0); p0 = np.array(zm["p"])[:3]; q_of = lambda th: np.array([th[0] / th[2] ** 2, TR[1] + J[1] @ (th - p0), th[2]])
    estJ = {f.stem[3:]: q_of(p0 - np.linalg.solve(Jm, np.load(f)["g"][:3] - gm)) for f in sorted(RD.glob("r0_mock*.npz"))}; sdJ = np.sqrt(np.diag(SJ)); pJ = np.array([(v - TR) / sdJ for v in estJ.values()])
    out["muse"].update(H_invalid=hbad, H_cols_times_delta=cols_.tolist(), est_J={b: v.tolist() for b, v in estJ.items()}, pulls_J=pJ.tolist(), pull_J_mean=pJ.mean(0).tolist(), pull_J_rms=np.sqrt((pJ ** 2).mean(0)).tolist(),
                       chain_over_museJ=(hm.std(0) / sdJ).tolist(), pk_fisher_over_museJ=(np.sqrt(np.diag(Cp)) / sdJ).tolist())
    print(f"MUSE H check: columns x delta_j = {np.round(cols_.T, 0).tolist()} -> {'INVALID (the same vector for every parameter: convergence drift of the finite-difference MAPs, not a response)' if hbad else 'ok'}")
    print(f"MUSE with H = J (score covariance of the {len(GS)} simulations): sd {np.round(sdJ, 5)}; mock 1000 estimate {np.round(estJ['mock1000'], 4)} = {np.round((estJ['mock1000'] - TR) / sdJ, 2)} sd from truth; over {len(pJ)} mocks pull mean {np.round(pJ.mean(0), 2)} rms {np.round(np.sqrt((pJ ** 2).mean(0)), 2)}; "
          f"field chain sd / MUSE sd {np.round(hm.std(0) / sdJ, 2)}; P(k) Fisher sd / MUSE sd {np.round(np.sqrt(np.diag(Cp)) / sdJ, 2)}")
    if hbad:
        series["field MUSE ($H = J$)"] = rng.multivariate_normal(estJ["mock1000"], SJ, 40000); cols.append("#5a1a14")
    elif np.all(np.linalg.eigvalsh(Sm) > 0):
        series["field MUSE"] = rng.multivariate_normal(c0, Sm, 40000); cols.append("#5a1a14")
series["field chain"] = hm; cols.append(RED)
fig, _ = corner(series, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$"], truth=TR.tolist(), colors=cols, title="self-mock (seed 1000): chains and Gaussian ellipses\n$P(k)$ Fisher at the truth, MUSE at its estimate")
fig.savefig(ROOT / "figures" / "cosmo3_fisher_vs_chain_selfmock1000.png", dpi=170); (RES / "cosmo3_fisher_vs_chain.json").write_text(json.dumps(out, indent=1))
