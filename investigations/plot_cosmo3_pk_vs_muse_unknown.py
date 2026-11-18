"""P(k) only vs field level (MUSE score) on unknown mocks with unknown phases -- from EXISTING solves only, two kinds of result kept apart.

LEFT  (POSTERIORS): SAMPLING_RESULTS 9.115, score-compression SBI, 128^3, k <= 0.3, run g128_k03_c, one simulation as data. Both series are
      p(theta | summary) by leave-one-out local-linear ABC over the other simulations (calibrated over the prior box in 9.115): the P0 + P2
      band powers, and the MUSE score (+ chi^2 + MAP power) at a fixed-procedure 120-iteration phase MAP. Samples = ABC-adjusted neighbours.
RIGHT (ESTIMATES WITH COVARIANCE): SAMPLING_RESULTS 9.114, the 256^3 self-mock (seed 1000), k <= 0.3: the MUSE one-step estimate with its
      sandwich covariance (converged finite-difference H) and the linearised P0 + P2 Gaussian-likelihood estimate with its Fisher covariance
      (results/cosmo3_data_estimates.json). Drawn as Gaussians -- a point estimate and a covariance, not posterior samples.
    python plot_cosmo3_pk_vs_muse_unknown.py [RUN [INDEX [ITS0]]]  -> figures/cosmo3_pk_vs_muse_unknown.{png,pdf} (+ the two panels separately)
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
RUN = sys.argv[1] if len(sys.argv) > 1 else "g128_k03_c"; IDX = int(sys.argv[2]) if len(sys.argv) > 2 else 510
ITS0 = int(sys.argv[3]) if len(sys.argv) > 3 else (40 if RUN == "g128_k03_c" else 0)   # warm-start iterations of a continuation run (9.115: g128_k03_c began from 40)
sys.argv = sys.argv[:1]
import cosmo3_sbi_score_fit as F                      # noqa: E402
import matplotlib.pyplot as plt                       # noqa: E402
from hyppm.plotting.corner import corner             # noqa: E402

NAMES = [r"$\Omega_m$", r"$\sigma_8$", r"$h$", r"$b_1$"]; rng = np.random.default_rng(0); out = {}

# ---- LEFT: SBI posteriors (9.115) ----
its, P, s8, T, U, pk, sec = F.load(RUN); Y = np.c_[P, P[:, 0] / P[:, 2] ** 2, s8]; cols = [4, 5, 2, 3]
Xpk = np.c_[np.log(np.abs(pk[:, 0::2])), pk[:, 1::2] / pk[:, 0::2]]
ser = {"POSTERIOR  P(k) only: P0+P2 band powers (ABC samples)": F.crossfit(Xpk, P, quad=False),
       f"POSTERIOR  field level: MUSE-score summary, {its[-1] + ITS0}-its MAP (ABC samples)": F.crossfit(T[:, -1], P, quad=True)}
SL = {}
for lab, Th in ser.items():
    adj, w = F.abc_one(Th, Y, IDX); SL[lab] = adj[rng.choice(len(w), 8000, p=w)][:, cols]
    m = w @ adj[:, cols]; sd = np.sqrt(w @ (adj[:, cols] - m) ** 2); out[lab] = dict(mean=m.tolist(), sd=sd.tolist(), neighbours=len(w))
trL = Y[IDX, cols]
figL, _ = corner(SL, names=NAMES, truth=list(trL), extend_ranges=True,
                 title=f"POSTERIORS -- 128$^3$ mock (simulation {IDX} of {len(Y)}), k $\\leq$ 0.3, phases unknown\n"
                       f"score-compression SBI (9.115): p($\\theta$ | summary), calibrated over the prior box")
# ---- RIGHT: estimates with covariance (9.114) ----
E = json.loads((ROOT / "results/cosmo3_data_estimates.json").read_text()); trR = np.array(E["truth"])[:4]
mu = E["muse"]["k<=0.3, converged H"]; pkE = E["pk"]["P0+P2 k<=0.3, hard FoG data"]
SR = {"ESTIMATE + COVARIANCE  P(k) only: P0+P2, linearised Gaussian likelihood": rng.multivariate_normal(pkE["mean"][:4], np.array(pkE["cov"])[:4, :4], 40000),
      "ESTIMATE + COVARIANCE  field level: MUSE one step, converged-H sandwich": rng.multivariate_normal(mu["mean"][:4], np.array(mu["cov"])[:4, :4], 40000)}
for lab, src in zip(SR, (pkE, mu)):
    out[lab] = dict(mean=src["mean"][:4], sd=src["sd"][:4])
figR, _ = corner(SR, names=NAMES, truth=list(trR), extend_ranges=True,
                 title="ESTIMATES WITH COVARIANCE -- 256$^3$ mock (seed 1000), k $\\leq$ 0.3, phases unknown\n"
                       "(9.114) drawn as Gaussians from (mean, covariance): NOT posterior samples")
pl, pr = ROOT / "figures/cosmo3_pk_vs_muse_unknown_posteriors.png", ROOT / "figures/cosmo3_pk_vs_muse_unknown_estimates.png"
figL.savefig(pl, dpi=130, bbox_inches="tight"); figR.savefig(pr, dpi=130, bbox_inches="tight"); plt.close(figL); plt.close(figR)
# ---- ABACUS: existing P(k)-only posteriors on AbacusSummit (user: "also show the existing ... runs on abacus using P(k)") ----
# (no 512^3 Abacus P(k) run exists: the 512^3 fixed-phase chain of REALISTIC_HALO_MODEL 7.56 h was killed by host memory and never ran)
RR = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); BOX = int(__import__("os").environ.get("PKA_BOX", 3001))
z94 = np.load(RR / f"cosmo3_dm/pkinfer_chain_hmc_wide_94_b1save_ph{BOX}.npz"); X94 = z94["X"].reshape(-1, 5)[:, [3, 4, 2]]   # (omega_m, lnA, h, Omega_m, sigma_8)
cst = np.load(RR / "cosmo3_pk_sat_vir/chains_stackA216_free_k0.3.npy")[:, 1500:].reshape(-1, 8)   # (Omega_m, ln sigma_8, h, x4, a); first half = burn-in
Xst = np.c_[cst[:, 0], np.exp(cst[:, 1]), cst[:, 2]]; trA = np.array([0.31522, 0.8079, 0.6736])                 # AbacusSummit c000
lab94 = f"POSTERIOR  P(k), box ph{BOX}, phases KNOWN"
labst = "POSTERIOR  P(k), 216-box stack, phases UNKNOWN"
SA = {lab94: X94[rng.choice(len(X94), min(len(X94), 20000), replace=False)], labst: Xst}
for lab, X_ in SA.items():
    out[lab] = dict(mean=X_.mean(0).tolist(), sd=X_.std(0).tolist())
figA, _ = corner(SA, names=NAMES[:3], truth=list(trA), extend_ranges=True,
                 title="ABACUS, P(k) only, k $\\leq$ 0.3\nPOSTERIORS (chain samples), 256$^3$")
pa = ROOT / "figures/cosmo3_pk_vs_muse_unknown_abacus.png"; figA.savefig(pa, dpi=130, bbox_inches="tight"); plt.close(figA)
# ---- three panels + caption ----
ims = [plt.imread(p_) for p_ in (pl, pr, pa)]; h = max(i_.shape[0] for i_ in ims); w = sum(i_.shape[1] for i_ in ims); dpi = 130; CAPH = 330
fig = plt.figure(figsize=(w / dpi, (h + CAPH) / dpi), dpi=dpi); x0 = 0
for im in ims:
    ax = fig.add_axes([x0 / w, CAPH / (h + CAPH) + (h - im.shape[0]) / (h + CAPH), im.shape[1] / w, im.shape[0] / (h + CAPH)]); ax.imshow(im); ax.axis("off"); x0 += im.shape[1]
cap = ("P(k) only vs field level (MUSE score) from existing solves. The three panels are DIFFERENT data and DIFFERENT kinds of result; compare methods WITHIN a panel.\n"
       "LEFT, POSTERIORS (128$^3$ self-mock, unknown phases): p($\\theta$ | summary) from simulation-based inference (local-linear ABC over prior-drawn simulations); "
       "calibrated: pulls and 68 % coverage over the whole prior box (SAMPLING_RESULTS 9.115).\n"
       "MIDDLE, ESTIMATES WITH COVARIANCE (256$^3$ self-mock, unknown phases): one point estimate per method with its covariance (MUSE: converged-H sandwich, columns 2-4 "
       "from one seed, +-30 %; P(k): Fisher of 64 simulations), one linear step from the truth, drawn as Gaussians -- not posterior samples, not calibration-tested (9.114).\n"
       f"RIGHT, ABACUS P(k)-ONLY POSTERIORS (real N-body, 500 Mpc/h boxes): blue = ONE held-out box (ph{BOX}), the box's own phases emulated in the model, so phases are KNOWN "
       "(leave-one-out calibrated, SAMPLING_RESULTS 9.94);\n"
       "orange = the 216-box stack (~27 (Gpc/h)$^3$), phases UNKNOWN via a random-phase simulation design, through the polynomial emulator retired 2026-11-03; "
       "chi$^2$ 64 / 24 dof at the best point (REALISTIC_HALO_MODEL 7.56 i).\n"
       "No 512$^3$ Abacus P(k) run exists (the 512$^3$ fixed-phase chain was never completed). Self-mocks: free $\\omega_m$, $\\ln 10^{10}A_s$, $h$, $b_1$, other HEFT "
       "coefficients held; $\\Omega_m$, $\\sigma_8$ derived. Cross: each data set's truth.")
fig.text(0.005, 0.01, cap, fontsize=10, va="bottom", ha="left", linespacing=1.45)
for ext in ("png", "pdf"):
    fig.savefig(ROOT / "figures" / f"cosmo3_pk_vs_muse_unknown.{ext}", dpi=dpi)
(ROOT / "results/cosmo3_pk_vs_muse_unknown.json").write_text(json.dumps(dict(run=RUN, index=IDX, abacus_box=BOX, truth_left=trL.tolist(), truth_right=trR.tolist(),
                                                                             truth_abacus=trA.tolist(), series=out), indent=1))
print(f"{'':78s} " + " ".join(f"{n:>16s}" for n in ("Omega_m", "sigma_8", "h", "b1")))
for lab, v in out.items():
    tr = trA if lab in SA else (trL if lab.startswith("POSTERIOR") else trR)
    print(f"{lab:78s} " + " ".join(f"{m:.4f}+-{s:.4f}" for m, s in zip(v["mean"], v["sd"])) + "   pulls " + " ".join(f"{(m - t) / s:+.1f}" for m, s, t in zip(v["mean"], v["sd"], tr)))
print("-> figures/cosmo3_pk_vs_muse_unknown.png")
