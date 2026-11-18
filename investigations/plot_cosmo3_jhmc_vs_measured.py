"""SAMPLING_RESULTS 9.114: the joint-HMC posterior next to MUSE and P(k) estimates MEASURED FROM THE SAME DATA (not forecasts).
Reads the chains (cosmo3_muse.py jhmc, tags below, after --burn) and results/cosmo3_data_estimates.json (cosmo3_data_estimates.py).
    python plot_cosmo3_jhmc_vs_measured.py [--burn 20] [--cut 0.3] -> figures/cosmo3_jhmc_vs_measured_k03.{png,pdf}
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from hyppm.plotting.corner import corner   # noqa: E402

a = sys.argv[1:]; BURN = int(a[a.index("--burn") + 1]) if "--burn" in a else 20; CUT = a[a.index("--cut") + 1] if "--cut" in a else "0.3"
D = Path("/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_muse_jhmc_k03/jhmc"); TAGS = [f"s_shift{i}" for i in range(1, 8)]
E = json.loads((ROOT / "results/cosmo3_data_estimates.json").read_text()); TR = np.array(E["truth"])
X = [np.array([[r["Om"], r["s8"], r["h"], r["p"][3]] for r in json.loads((D / f"chain_{t}.json").read_text())["rec"][BURN:]]) for t in TAGS if (D / f"chain_{t}.json").exists()]
n = min(len(x) for x in X); P = np.concatenate([x[:n] for x in X])
h_ = n // 2; Sp = np.array([x[:2 * h_].reshape(2, h_, 4) for x in X]).reshape(-1, h_, 4)
W = Sp.var(1, ddof=1).mean(0); B = h_ * Sp.mean(1).var(0, ddof=1); rhat = np.sqrt(((h_ - 1) / h_ * W + B / h_) / W)
rng = np.random.default_rng(0)
mu = E["muse"][f"k<={CUT}, converged H"]; pk = E["pk"][f"P0+P2 k<={CUT}, smooth FoG data"]
S = {"Field level, joint HMC posterior (NOT converged)": P,
     "Field level, MUSE estimate from the data (Gaussian)": rng.multivariate_normal(mu["mean"][:4], np.array(mu["cov"])[:4, :4], 40000),
     "P(k) only, P0+P2 estimate from the data (Gaussian)": rng.multivariate_normal(pk["mean"][:4], np.array(pk["cov"])[:4, :4], 40000)}
fig, ax = corner(S, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$", r"$c_\delta$"], truth=list(TR[:4]), extend_ranges=True,
                 title=f"k $\\leq$ {CUT} self-mock: all three measured from the SAME data, phases unknown")
for (i, j), a_ in np.ndenumerate(ax):                       # the prior box edge in h
    if a_ is None:
        continue
    if j == 2 and i >= 2:
        a_.axvline(0.8599, color="0.35", ls="--", lw=1.2)
    if i == 2 and j < 2:
        a_.axhline(0.8599, color="0.35", ls="--", lw=1.2)
nseed = mu.get("seeds_per_column")
cap = (f"Data: one self-mock (seed 1000), 500 Mpc/h box, 256$^3$ phases, HEFT galaxies with the potential-width FoG, likelihood to k = {CUT} h/Mpc.\n"
       f"Free: $\\omega_m$, $\\ln 10^{{10}}A_s$, $h$ (flat priors), $c_\\delta$ (b1, Gaussian prior); other HEFT coefficients held; $\\Omega_m$, $\\sigma_8$ derived.\n"
       f"Blue: exact joint HMC over phases and parameters, {len(X)} chains x {n} trajectories after burn-in ({len(P)} samples); split-R-hat "
       f"{rhat.min():.2f}-{rhat.max():.2f} -- NOT converged, widths are lower bounds.\n"
       f"Orange: MUSE, one Newton step from the truth on this data, sandwich covariance with the converged finite-difference H "
       f"(FD seeds per parameter column: {nseed}; one-seed columns are uncertain by ~30 %).\n"
       f"Green: P(k) only, Gaussian P0 + P2 likelihood of this data (64-simulation covariance, finite-difference derivatives), one Gauss-Newton step from the truth.\n"
       f"MUSE and P(k) are measured estimates drawn as Gaussians (mean, covariance), not posterior samples. Dashed: prior edge h = 0.86 (HMC h, $\\Omega_m$ marginals box-dependent).\n"
       f"HMC and P(k) use the smooth-FoG version of the data; MUSE used the hard-threshold version (P(k) estimates of the two differ by < 0.1 sigma).")
fig.text(0.0, -0.02, cap, fontsize=8, va="top", ha="left", linespacing=1.5, transform=fig.transFigure)
name = f"cosmo3_jhmc_vs_measured_k0{CUT.split('.')[1]}"
for ext in ("png", "pdf"):
    fig.savefig(ROOT / "figures" / f"{name}.{ext}", dpi=130, bbox_inches="tight")
print(f"-> figures/{name}.png ({len(X)} chains x {n}, R-hat {np.round(rhat, 2)})")
