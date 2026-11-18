"""SAMPLING_RESULTS 9.114: parameter estimates MEASURED FROM THE DATA (the k-cut self-mock, seed 1000), not forecasts.

MUSE (one round at the truth p0, data job "mock1000" of the lik_<cut> runs): the recorded one-step estimate p_b = p0 - (H + P_c)^-1 z_b
used the 30-warm-iteration finite-difference H (9.107: biased high -> covariance too small). Here z_b is recovered exactly from the recorded
estimate (z = (H_rec + P_c)(p0 - p_b)) and the estimate / sandwich covariance recomputed with the CONVERGED H where it exists:
  k <= 0.3: fdconv seed 0 at 180 its (base re-run alongside) + the 150-its FD jobs of lik_k03_fd150 (column means over the seeds present);
  k <= 0.4: the 150-its FD jobs of lik_k04_fd150 + fdconv seeds 0, 1 at 350 its;
  k <= 0.2: no converged H exists -> only the recorded (biased-H) version.
The one step is from the truth: valid while the estimate stays within the linear range of z (|step| ~ 1-2 sigma here).
P(k) only: P0 + P2 bandpowers of the data (cosmo3_muse.py pkdata, same estimator as pkfisher), Gaussian likelihood with the 64-simulation
covariance at the truth (Hartlap) and the finite-difference mean derivatives (simulations at p0 +- delta_j), linearised about the truth,
the same Gaussian prior on c_delta as MUSE; one Gauss-Newton step from the truth (the mean P(theta) is known only near the truth).
Data: MUSE and P(k) used the hard FoG threshold; the joint HMC (9.113) the smooth one (+0.3 % in P0 at k >= 0.2). P(k) is given for both.
    python cosmo3_data_estimates.py   -> results/cosmo3_data_estimates.json
"""
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import make_interp_spline

R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); ROOT = Path(__file__).resolve().parents[1]
DEL = np.array([0.006, 0.1, 0.013, 0.045]); Pc = np.diag([0, 0, 0, 1 / 0.2 ** 2]); C_MU = 1.24808   # c_delta prior: N(BM_MU[1], 0.2) (OM_BM_MU, channel 0 held)
P0 = np.array([0.14302696453119998, 3.0366466285505247, 0.6736, 1.2222309084468395])
CT = np.load(R / "cosmo3_pk_sat/camb_table_cb.npz"); sp = make_interp_spline(CT["W"], np.log(CT["s8"]), axis=0, k=3)
s8f = lambda t: float(np.exp(make_interp_spline(CT["H"], sp(t[0]), axis=0, k=3)(t[2]))) * np.exp(0.5 * (t[1] - np.log(2.083e-9 * 1e10)))
dfun = lambda t: np.array([t[0] / t[2] ** 2, s8f(t), t[2], t[3], t[0], t[1]])
NM = ["Omega_m", "sigma_8", "h", "c_delta", "omega_m", "lnA"]


def derived(p, C):
    J = np.zeros((6, 4)); e = np.array([1e-5, 1e-4, 1e-4, 1e-4])
    for k in range(4):
        d = np.zeros(4); d[k] = e[k]; J[:, k] = (dfun(p + d) - dfun(p - d)) / (2 * e[k])
    return dfun(p), J @ C @ J.T


def sandwich(H, J):
    Hi = np.linalg.inv(H); return np.linalg.inv(np.linalg.inv(Hi @ J @ Hi.T) + Pc)


def fd_columns(run, its_key=None):
    """column means of the finite-difference H over the FD seeds present in a rune run (FD jobs warm 150 its; base = that round's sim MAP)."""
    D = R / f"cosmo3_muse_{run}"; cols = {}
    for j in range(4):
        hs = []
        for i in range(64):
            f = D / f"r0_fd{j}_{i:03d}.npz"; g0 = D / f"r0_sim{i:03d}.npz"
            if f.exists() and g0.exists():
                hs.append(-(np.load(f)["g"][:4] - np.load(g0)["g"][:4]) / DEL[j])
        if hs:
            cols[j] = np.array(hs)
    return cols


def fdconv_H(run, tag, seed, it):
    O = R / f"cosmo3_muse_{run}/fdconv_{tag}"; b = np.load(O / f"seed{seed:03d}_base.npz"); k = list(b["its"]).index(it)
    return np.stack([-(np.load(O / f"seed{seed:03d}_d{j}.npz")["g"][k] - b["g"][k])[:4] / DEL[j] for j in range(4)], 1)


def combine(cols, extra):
    """per column j: the mean over all seeds (FD-job seeds + fdconv seeds)."""
    H = np.zeros((4, 4)); n = []
    for j in range(4):
        v = [*cols.get(j, []), *[e[:, j] for e in extra]]; H[:, j] = np.mean(v, 0); n.append(len(v))
    return H, n


out = {"names": NM, "truth": dfun(P0).tolist(), "muse": {}, "pk": {}}
for cut, run in (("0.2", "lik_k02"), ("0.3", "lik_k03"), ("0.4", "lik_k04")):
    rd = json.loads((R / f"cosmo3_muse_{run}/round0.json").read_text()); J = np.array(rd["J"]); Hr = np.array(rd["H"])
    pb = np.array(rd["est"]["mock1000"]["p_free"]); z = (Hr + Pc) @ (P0 - pb)
    S_rec = sandwich(Hr, J); chk = np.max(np.abs(np.sqrt(np.diag(S_rec)) / np.array(rd["sigma"]) - 1)) if "sigma" in rd else np.nan
    m, Cd = derived(pb, S_rec)
    out["muse"][f"k<={cut}, recorded H (30 its, biased)"] = dict(mean=m.tolist(), sd=np.sqrt(np.diag(Cd)).tolist(), cov=Cd.tolist(), theta=pb.tolist(), sigma_check=chk)
    Hc, nseed = None, None
    if cut == "0.3":
        Hc, nseed = combine(fd_columns("lik_k03_fd150"), [fdconv_H("lik_k03", "a", 0, 180)])
    if cut == "0.4":
        Hc, nseed = combine(fd_columns("lik_k04_fd150"), [fdconv_H("lik_k04_conv", "a", 0, 350), fdconv_H("lik_k04_conv", "b", 1, 350)])
    if Hc is not None:
        pc = P0 - np.linalg.solve(Hc + Pc, z); S = sandwich(Hc, J); m, Cd = derived(pc, S)
        out["muse"][f"k<={cut}, converged H"] = dict(mean=m.tolist(), sd=np.sqrt(np.diag(Cd)).tolist(), cov=Cd.tolist(), theta=pc.tolist(), seeds_per_column=nseed)
A = np.array([np.load(R / f"cosmo3_muse_pkfisher_truth/pk_sim{i:03d}.npz")["P"] for i in range(64)]); nb = A.shape[2] // 2
kf = 2 * np.pi / 500.0; ed = kf * np.arange(0.5, 0.3 / kf + 0.5 + 1e-9, 2); ed = ed[ed <= 0.3 + 1e-12]; kc = 0.5 * (ed[:-1] + ed[1:])
for fog in ("hard", "smooth"):
    dP = np.load(R / f"cosmo3_muse_pkfisher_truth/pk_data1000_{fog}.npz")["P"]
    for kmax in (0.2, 0.3):
        mk = np.r_[kc <= kmax, kc <= kmax]; X = A[:, 0, mk]; mu0 = X.mean(0); C_ = np.cov(X.T); hart = (64 - mk.sum() - 2) / 63; Ci = hart * np.linalg.inv(C_)
        dmu = np.array([(A[:, 1 + 2 * j, mk] - A[:, 2 + 2 * j, mk]).mean(0) / (2 * DEL[j]) for j in range(4)])
        F = dmu @ Ci @ dmu.T + Pc; r = dP[mk] - mu0
        th = P0 + np.linalg.solve(F, dmu @ Ci @ r + Pc @ (np.r_[P0[:3], C_MU] - P0)); Cth = np.linalg.inv(F)
        chi2 = float(r @ Ci @ r); m, Cd = derived(th, Cth)
        out["pk"][f"P0+P2 k<={kmax}, {fog} FoG data"] = dict(mean=m.tolist(), sd=np.sqrt(np.diag(Cd)).tolist(), cov=Cd.tolist(), theta=th.tolist(),
                                                           chi2_at_truth=chi2, ndata=int(mk.sum()))
(ROOT / "results" / "cosmo3_data_estimates.json").write_text(json.dumps(out, indent=1, default=float))
tr = np.array(out["truth"])
print(f"{'estimate (measured from the data)':48s} " + " ".join(f"{n:>15s}" for n in NM[:4]) + "   (mean +- sd; pull from truth)")
for grp in ("muse", "pk"):
    for lab, v in out[grp].items():
        m, s = np.array(v["mean"]), np.array(v["sd"])
        extra = f"  [sigma check {v['sigma_check']:.1e}]" if "sigma_check" in v else (f"  [seeds/col {v['seeds_per_column']}]" if "seeds_per_column" in v else f"  [chi2 at truth {v['chi2_at_truth']:.1f}/{v['ndata']}]")
        print(f"{('MUSE ' if grp == 'muse' else 'P(k) ') + lab:48s} " + " ".join(f"{m[i]:.4f}+-{s[i]:.4f}({(m[i] - tr[i]) / s[i]:+.1f})" for i in range(4)) + extra)
