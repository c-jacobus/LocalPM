"""P(k) and field chains against their Fisher estimates, per likelihood smoothing (SAMPLING_RESULTS 9.181): pyramid level 2 / 1 / 0 = 15.6 / 7.8 / 3.9
Mpc/h cells (level 0 = no smoothing), self-mock 1000, K2 noise (the level-2 noise model at every level, as in the 9.178 audit). CPU only.

    python plot_cosmo3_k2_corner_levels.py

  P(k)          $R/cosmo3_dm_pk_baseline_mf2k2/samples_1000.npz and results/cosmo3_dm_pk_fisher_mf2k2.json (the same at every level)
  field Fisher  $R/cosmo3_muse_jdm2w_fishJ<l>_s1000/jhmc/fisher_gn.json: Gauss-Newton, phases marginalised by PCG (150 iterations, finite-difference
                step 3e-5 |s|: the 1e-3 step of 9.176 biased the coupling by 0.35% and left the > 99.9% cancellation indefinite). The marginal Fisher's
                softest eigenvalue is below the numerical resolution at levels 1 / 0 (-0.10, -0.16 against +-1): it is set to ZERO information there,
                and the plotted Gaussian is  (field Fisher + the P(k)-posterior prior)^-1  centred on the truth = the Laplace forecast of what the chains
                sample (their cosmology prior is that P(k) posterior).
  field chains  truth-started: level 2 jdm2w_invK2_s1000, levels 1 / 0 jdm2w_invLev<l>_s1000; truth-free: level 2 k2pn_b (+ k2s_3) and k2pn_a from
                trajectory 200, levels 1 / 0 k2pL<l> (single-stage anneal at that level) from trajectory TF0 (130), if long enough
-> figures/cosmo3_k2_corner_selfmock1000_lev<l>.{png,pdf}, results/cosmo3_k2_corner_levels.json
"""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from hyppm.plotting.style import use_prd_style       # noqa: E402
from hyppm.plotting.corner import corner             # noqa: E402
import cmocean                                       # noqa: E402
from matplotlib.colors import to_hex                 # noqa: E402
use_prd_style()
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); RES = ROOT / "results"; FIG = ROOT / "figures"
TR = np.array([0.3152, 0.8079, 0.6736]); SDT = np.array([0.0017, 0.02, 0.006]); TF0 = 130
GREY = "#8c8c8c"; BLACK = "#1f1f1e"; RED = to_hex(cmocean.cm.balance(0.80)); DRED = to_hex(cmocean.cm.balance(0.97)); LRED = to_hex(cmocean.cm.balance(0.66))
NM = [r"$\Omega_m$", r"$\sigma_8$", r"$h$"]; rng = np.random.default_rng(0); out = {}
zp = json.loads((RES / "cosmo3_dm_pk_fisher_mf2k2.json").read_text()); Cp = np.array(zp["cov_q"]); J = np.array(zp["J"])
pkq = np.load(R / "cosmo3_dm_pk_baseline_mf2k2/samples_1000.npz")["q"].astype(float); Ppk = np.linalg.inv(np.cov(pkq.T)); iJD = np.linalg.inv(J @ np.diag(SDT))   # y = iJD (q - truth)
CELL = {2: "15.6", 1: "7.8", 0: "3.9"}


def chain(run, c=0):
    f = R / f"cosmo3_muse_{run}/jhmc/chain_c{c}.json"
    return np.array([[q["Om"], q["s8"], q["h"]] for q in json.loads(f.read_text())["rec"]]) if f.exists() else np.zeros((0, 3))


for lev in (2, 1, 0):
    z = json.loads((R / f"cosmo3_muse_jdm2w_fishJ{lev}_s1000/jhmc/fisher_gn.json").read_text()); F = np.array(z["F_marg"]); w, V = np.linalg.eigh(F)
    Fq = iJD.T @ (V @ np.diag(np.maximum(w, 0.0)) @ V.T) @ iJD; Cf = np.linalg.inv(Fq + Ppk)
    Cfix = J @ np.diag(SDT) @ np.linalg.inv(np.array(z["H_tt"])) @ np.diag(SDT) @ J.T
    if lev == 2:
        ts = chain("jdm2w_invK2_s1000")[40:]; a = chain("k2pn_b", 0); b = chain("k2s_3", 0); tf = [np.vstack([a, b[len(a):]])[200:], chain("k2pn_b", 2)[200:], chain("k2pn_a", 0)[200:], chain("k2pn_a", 2)[200:]]
    else:
        ts = chain(f"jdm2w_invLev{lev}_s1000")[20:]; tf = [chain(f"k2pL{lev}")[TF0:]]
    tf = np.concatenate(tf) if sum(len(t) for t in tf) else np.zeros((0, 3))
    series = {r"$P(k)$ posterior": pkq, r"$P(k)$ Fisher": rng.multivariate_normal(TR, Cp, 40000), r"field Fisher + $P(k)$ prior": rng.multivariate_normal(TR, Cf, 40000)}; cols = [GREY, BLACK, DRED]
    if len(ts) >= 30:
        series[f"field chain, truth-started ({len(ts)} traj.)"] = ts; cols.append(RED)
    if len(tf) >= 30:
        series[f"field chain{'s' if lev == 2 else ''}, truth-free ({len(tf)} traj., unconverged)"] = tf; cols.append(LRED)
    ttl = f"self-mock 1000, K2 noise, {CELL[lev]} Mpc/h cells" + (" (no smoothing)" if lev == 0 else "") + "\nFisher Gaussians centred on the truth"
    try:
        fig, _ = corner(series, names=NM, truth=TR.tolist(), colors=cols, title=ttl)
    except ValueError:      # a chain far narrower than the panel range has no contour levels on the shared grid: mark its mean instead
        keep = {k: v for k, v in series.items() if 'field chain' not in k}; fig, _ = corner(keep, names=NM, truth=TR.tolist(), colors=cols[:len(keep)], title=ttl + '\n(field chains too narrow to contour: see the JSON)')
    for e in ("png", "pdf"):
        fig.savefig(FIG / f"cosmo3_k2_corner_selfmock1000_lev{lev}.{e}", dpi=170)
    out[str(lev)] = dict(cell=CELL[lev], cg_rel=z["cg_rel"], eig_F_marg_y=w.tolist(), eig_H_tt_y=np.linalg.eigvalsh(np.array(z["H_tt"])).tolist(), sd_field_fisher_plus_pk_prior=np.sqrt(np.diag(Cf)).tolist(),
                         sd_field_fisher_alone=(np.sqrt(np.diag(np.linalg.inv(iJD.T @ F @ iJD))).tolist() if w.min() > 0 else None), sd_fixed_phases=np.sqrt(np.diag(Cfix)).tolist(),
                         truth_started=dict(n=len(ts), mean_minus_truth=(ts.mean(0) - TR).tolist(), sd=ts.std(0).tolist()) if len(ts) else None,
                         truth_free=dict(n=len(tf), mean_minus_truth=(tf.mean(0) - TR).tolist(), sd=tf.std(0).tolist()) if len(tf) else None)
    o = out[str(lev)]; print(f"level {lev} ({CELL[lev]} Mpc/h): F_marg eig (y) {np.round(w, 3)}; sd field Fisher + P(k) prior {np.round(o['sd_field_fisher_plus_pk_prior'], 4)}; field Fisher alone {None if o['sd_field_fisher_alone'] is None else np.round(o['sd_field_fisher_alone'], 4)}; phases fixed {np.round(o['sd_fixed_phases'], 5)}")
    for k_ in ("truth_started", "truth_free"):
        if o[k_]:
            print(f"    {k_}: n {o[k_]['n']} mean - truth {np.round(o[k_]['mean_minus_truth'], 4)} sd {np.round(o[k_]['sd'], 4)}")
out["pk"] = dict(fisher_sd=np.sqrt(np.diag(Cp)).tolist(), posterior_sd=pkq.std(0).tolist(), posterior_mean_minus_truth=(pkq.mean(0) - TR).tolist())
(RES / "cosmo3_k2_corner_levels.json").write_text(json.dumps(out, indent=1)); print("P(k): Fisher sd", np.round(np.sqrt(np.diag(Cp)), 4), "posterior sd", np.round(pkq.std(0), 4))
