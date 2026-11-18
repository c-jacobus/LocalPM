"""SAMPLING_RESULTS 9.113: the joint-HMC posterior (cosmo3_muse.py jhmc, 9.108-9.112 configuration) on the k <= 0.3 self-mock.

Pools the chains given (after --burn trajectories each), reports per-chain means, split-R-hat and ESS per parameter (Geyer initial-positive
sequence on the chain-averaged autocorrelation), the pooled posterior mean / sd and the pull from the truth (mean - truth) / sd; next to
  * MUSE: the sandwich covariance (H^-1 J H^-T)^-1 + P_c from the converged finite-difference H (fdconv seed 0 of lik_k03, 180 its; 9.107 --
    ONE seed, +-30 % on the widths) and J of lik_k03 (31 simulations), centred on the truth (a forecast, not this data set's estimate);
  * P(k) alone: the 64-simulation P0 + P2 Fisher at k <= 0.3 (pkfisher_truth), centred on the truth.
Caveat: the chains use OM_VIR_SMOOTH 1.5 (9.111: +0.3 % in P0 at k >= 0.2); MUSE and P(k) used the hard threshold.
    python cosmo3_jhmc_posterior.py [--burn 30] [--plot] TAG ... -> results/cosmo3_jhmc_posterior_k03.json (+ figures/cosmo3_jhmc_posterior_k03.png)
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import make_interp_spline

ROOT = Path(__file__).resolve().parents[1]; RR = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); D = RR / "cosmo3_muse_jhmc_k03/jhmc"
a = sys.argv[1:]; BURN = int(a[a.index("--burn") + 1]) if "--burn" in a else 30; PLOT = "--plot" in a
TAGS = [t for i, t in enumerate(a) if not t.startswith("--") and not (i > 0 and a[i - 1] == "--burn")]
NM = ["Omega_m", "sigma_8", "h", "c_delta", "omega_m", "lnA"]
P0 = np.array([0.14302696453119998, 3.0366466285505247, 0.6736, 1.2222309084468395]); DEL = np.array([0.006, 0.1, 0.013, 0.045]); Pc = np.diag([0, 0, 0, 1 / 0.2 ** 2])
CT = np.load(RR / "cosmo3_pk_sat/camb_table_cb.npz"); sp = make_interp_spline(CT["W"], np.log(CT["s8"]), axis=0, k=3)
s8f = lambda t: float(np.exp(make_interp_spline(CT["H"], sp(t[0]), axis=0, k=3)(t[2]))) * np.exp(0.5 * (t[1] - np.log(2.083e-9 * 1e10)))
dfun = lambda t: np.array([t[0] / t[2] ** 2, s8f(t), t[2], t[3], t[0], t[1]])
TR = dfun(P0)


def derived_cov(C):
    J = np.zeros((6, 4)); e = np.array([1e-5, 1e-4, 1e-4, 1e-4])
    for k in range(4):
        d = np.zeros(4); d[k] = e[k]; J[:, k] = (dfun(P0 + d) - dfun(P0 - d)) / (2 * e[k])
    return J @ C @ J.T


def chains():
    out = {}
    for t in TAGS:
        f = D / f"chain_{t}.json"
        if f.exists():
            R = json.loads(f.read_text())["rec"][BURN:]
            if len(R) >= 10:
                out[t] = np.array([[r["Om"], r["s8"], r["h"], r["p"][3], r["p"][0], r["p"][1]] for r in R])
    return out


def ess_rhat(X):                                    # X: list of (n_i, P) chains, truncated to a common length
    n = min(len(x) for x in X); X = np.array([x[:n] for x in X]); m = X.shape[0]
    h = n // 2; S = np.concatenate([X[:, :h], X[:, h:2 * h]], 0); W = S.var(1, ddof=1).mean(0); B = h * S.mean(1).var(0, ddof=1)
    rhat = np.sqrt(((h - 1) / h * W + B / h) / W)
    ess = []
    for p in range(X.shape[2]):
        xc = X[:, :, p] - X[:, :, p].mean(1, keepdims=True); f = np.fft.rfft(xc, 2 * n, axis=1)
        ac = np.fft.irfft(f * np.conj(f), axis=1)[:, :n].mean(0); ac /= ac[0]
        var_plus = ((n - 1) / n * X[:, :, p].var(1, ddof=1).mean() + X[:, :, p].mean(1).var(ddof=1)) if m > 1 else X[:, :, p].var()
        rho = 1 - (X[:, :, p].var(1, ddof=1).mean() * (1 - ac)) / var_plus; s = 0.0
        for k in range(1, n - 1, 2):
            pr = rho[k] + rho[k + 1]
            if pr < 0:
                break
            s += pr
        ess.append(m * n / (1 + 2 * s))
    return rhat, np.array(ess), n


C = chains()
if not C:
    sys.exit("no chains")
rhat, ess, n = ess_rhat(list(C.values())); P = np.concatenate(list(C.values()))
mean, sd = P.mean(0), P.std(0, ddof=1)
print(f"{len(C)} chains x {n} trajectories (after burn {BURN}; pooled {len(P)} samples): " + ", ".join(f"{t} {len(x)}" for t, x in C.items()))
print(f"{'':10s} " + " ".join(f"{v:>9s}" for v in NM))
for t, x in C.items():
    print(f"{t:10s} " + " ".join(f"{v:9.4f}" for v in x.mean(0)))
print(f"{'pooled':10s} " + " ".join(f"{v:9.4f}" for v in mean)); print(f"{'sd':10s} " + " ".join(f"{v:9.4f}" for v in sd))
print(f"{'truth':10s} " + " ".join(f"{v:9.4f}" for v in TR)); print(f"{'pull':10s} " + " ".join(f"{(m_ - t_) / s_:+9.2f}" for m_, t_, s_ in zip(mean, TR, sd)))
print(f"{'R-hat':10s} " + " ".join(f"{v:9.3f}" for v in rhat)); print(f"{'ESS':10s} " + " ".join(f"{v:9.1f}" for v in ess))
REF = {}
try:
    Jm = np.array(json.loads((RR / "cosmo3_muse_lik_k03/round0.json").read_text())["J"]); O = RR / "cosmo3_muse_lik_k03/fdconv_a"
    b = np.load(O / "seed000_base.npz"); k = list(b["its"]).index(180)
    H = np.stack([-(np.load(O / f"seed000_d{j}.npz")["g"][k] - b["g"][k])[:4] / DEL[j] for j in range(4)], 1); Hi = np.linalg.inv(H)
    REF["MUSE (converged H, 1 FD seed)"] = derived_cov(np.linalg.inv(np.linalg.inv(Hi @ Jm @ Hi.T) + Pc))
except Exception as e:
    print("MUSE reference unavailable:", e)
A = np.array([np.load(RR / f"cosmo3_muse_pkfisher_truth/pk_sim{i:03d}.npz")["P"] for i in range(64)])
kf = 2 * np.pi / 500.0; ed = kf * np.arange(0.5, 0.3 / kf + 0.5 + 1e-9, 2); ed = ed[ed <= 0.3 + 1e-12]; kc = 0.5 * (ed[:-1] + ed[1:]); mk = np.r_[kc <= 0.3, kc <= 0.3]
C_ = np.cov(A[:, 0, mk].T); dmu = np.array([(A[:, 1 + 2 * j, mk] - A[:, 2 + 2 * j, mk]).mean(0) / (2 * DEL[j]) for j in range(4)])
REF["P(k) alone, P0+P2, k<=0.3"] = derived_cov(np.linalg.inv((64 - mk.sum() - 2) / 63 * dmu @ np.linalg.solve(C_, dmu.T) + Pc))
for lab, Cd in REF.items():
    print(f"{lab[:10]:10s} " + " ".join(f"{v:9.4f}" for v in np.sqrt(np.diag(Cd))) + f"   <- sd ({lab})")
out = dict(tags=list(C), burn=BURN, n_common=n, mean=mean.tolist(), sd=sd.tolist(), truth=TR.tolist(), rhat=rhat.tolist(), ess=ess.tolist(), names=NM,
           per_chain_mean={t: x.mean(0).tolist() for t, x in C.items()}, ref_sd={k_: np.sqrt(np.diag(v)).tolist() for k_, v in REF.items()})
(ROOT / "results" / "cosmo3_jhmc_posterior_k03.json").write_text(json.dumps(out, indent=1))
if PLOT:
    sys.path.insert(0, str(ROOT)); from hyppm.plotting.corner import corner; import matplotlib.pyplot as plt   # noqa: E402,E401
    rng = np.random.default_rng(0); HEDGE = 0.8599                  # the prior box edge in h (cosmo3_muse.py LO / HI)
    S = {f"Field level, joint HMC posterior (this data set; NOT converged)": P[:, :4]}
    short = {"MUSE (converged H, 1 FD seed)": "Field level, MUSE forecast (Gaussian at the truth)",
             "P(k) alone, P0+P2, k<=0.3": "P(k) only, P0+P2 Fisher forecast (Gaussian at the truth)"}
    for lab, Cd in REF.items():
        S[short.get(lab, lab)] = rng.multivariate_normal(TR[:4], Cd[:4, :4], 40000)
    fig, ax = corner(S, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$", r"$c_\delta$"], truth=list(TR[:4]), extend_ranges=True,
                     title="k $\\leq$ 0.3 self-mock, phases unknown in every method")
    for (i, j), a_ in np.ndenumerate(ax):                           # the prior edge in h: vertical where h is the x axis, horizontal where it is y
        if a_ is None:
            continue
        if j == 2 and i >= 2:
            a_.axvline(HEDGE, color="0.35", ls="--", lw=1.2)
        if i == 2 and j < 2:
            a_.axhline(HEDGE, color="0.35", ls="--", lw=1.2)
    cap = (f"Data: one self-mock, 500 Mpc/h box, 256$^3$ phases, HEFT galaxies with the potential-width FoG, likelihood to k = 0.3 h/Mpc.\n"
           f"Free: $\\omega_m$, "
           f"$\\ln 10^{{10}}A_s$, $h$ (flat priors) and the linear bias $c_\\delta$ (b1, Gaussian prior sd 0.2); other HEFT coefficients held. "
           f"$\\Omega_m$ and $\\sigma_8$ are derived.\n"
           f"Blue: exact joint HMC over the phases and parameters, {len(C)} chains x {n} trajectories after burn-in ({len(P)} samples), all started from the "
           f"truth; split-R-hat {rhat[:4].min():.2f}-{rhat[:4].max():.2f} -- not converged, so the widths are lower bounds.\n"
           f"Orange: MUSE sandwich covariance with the converged finite-difference H (one simulation seed, widths +-30 %).  "
           f"Green: Fisher forecast from the P0 + P2 covariance of 64 random-phase simulations to k = 0.3.\n"
           f"Orange and green are FORECASTS drawn as Gaussians centred on the truth, not fits to this data set; the blue posterior need not be centred on the truth.\n"
           f"Dashed: the prior edge h = 0.86 -- the HMC chains walk a flat ($\\omega_m$, h, $A_s$) ridge toward it, so the blue h and $\\Omega_m$ marginals depend on the prior box.\n"
           f"The HMC model uses the smooth FoG threshold (OM_VIR_SMOOTH 1.5); MUSE and P(k) used the hard one (+0.3 % in P0 at k $\\geq$ 0.2, SAMPLING_RESULTS 9.111).")
    fig.text(0.0, -0.02, cap, fontsize=8, va="top", ha="left", linespacing=1.5, transform=fig.transFigure)
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / "figures" / f"cosmo3_jhmc_posterior_k03.{ext}", dpi=130, bbox_inches="tight")
    print("-> figures/cosmo3_jhmc_posterior_k03.png")
