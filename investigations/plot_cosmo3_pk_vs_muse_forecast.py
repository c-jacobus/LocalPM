"""SAMPLING_RESULTS 9.106 (user, 2026-11-09: "Show me P(k)-alone vs MUSE with unknown phases").

Self-mock model at the truth, theta + b1 free (other HEFT coefficients held), phases UNKNOWN in both:
  * P(k) alone: P0+P2 Fisher from 64 random-phase simulations (cosmo3_muse.py pkfisher, run pkfisher_truth), full covariance, Hartlap-corrected, + the c_delta prior;
  * MUSE: the sandwich covariance (H^-1 J H^-T)^-1 + P_c inverted, from the one-round runs at the truth with the CONVERGED finite-difference H
    (9.107: lik_k02_fd150 / lik_k03_fd150 / lik_k04_fd150, 24 FD seeds, 150 warm its per perturbed MAP; Fourier cuts 0.2 / 0.3 / 0.4). The
    30-its-H runs (lik_k02 / k03 / k04, 9.106) are biased narrow and are not plotted (MU_FC_OLD=1 adds them). Bootstrap over the FD seeds -> json.
Shown as Gaussians centred on the truth in (Omega_m, sigma_8, h, c_delta) by first-order propagation.
    python plot_cosmo3_pk_vs_muse_forecast.py -> figures/cosmo3_pk_vs_muse_forecast_conv.{png,pdf}, results/cosmo3_pk_vs_muse_forecast_conv.json
"""
import json, os, sys
from pathlib import Path
import numpy as np
from scipy.interpolate import make_interp_spline
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm.plotting.corner import corner   # noqa: E402
import matplotlib.pyplot as plt            # noqa: E402
ROOT = Path(__file__).resolve().parents[1]; RR = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
CT = np.load(RR / "cosmo3_pk_sat/camb_table_cb.npz"); sp = make_interp_spline(CT["W"], np.log(CT["s8"]), axis=0, k=3)
s8 = lambda t: float(np.exp(make_interp_spline(CT["H"], sp(t[0]), axis=0, k=3)(t[2]))) * np.exp(0.5 * (t[1] - np.log(2.083e-9 * 1e10)))
P0 = np.array([0.14302696453119998, 3.0366466285505247, 0.6736, 1.2222309084468395]); Pc = np.diag([0, 0, 0, 1 / 0.2 ** 2])
DEL = np.array([0.006, 0.1, 0.013, 0.045]); rng = np.random.default_rng(3)


def derived(C):
    f = lambda t: np.array([t[0] / t[2] ** 2, s8(t), t[2], t[3]]); J = np.zeros((4, 4)); e = np.array([1e-5, 1e-4, 1e-4, 1e-4])
    for k in range(4):
        d = np.zeros(4); d[k] = e[k]; J[:, k] = (f(P0 + d) - f(P0 - d)) / (2 * e[k])
    return f(P0), J @ C @ J.T


COV = {}
A = np.array([np.load(RR / f"cosmo3_muse_pkfisher_truth/pk_sim{i:03d}.npz")["P"] for i in range(64)]); nb = A.shape[2] // 2
kf = 2 * np.pi / 500.0; e = kf * np.arange(0.5, 0.3 / kf + 0.5 + 1e-9, 2); e = e[e <= 0.3 + 1e-12]; kc = 0.5 * (e[:-1] + e[1:])
for kmax in (0.2, 0.3):
    mk = np.r_[kc <= kmax, kc <= kmax]; C_ = np.cov(A[:, 0, mk].T); hart = (64 - mk.sum() - 2) / 63
    dmu = np.array([(A[:, 1 + 2 * j, mk] - A[:, 2 + 2 * j, mk]).mean(0) / (2 * DEL[j]) for j in range(4)])
    COV[f"P(k) alone, P0+P2, k<={kmax:g}"] = np.linalg.inv(hart * dmu @ np.linalg.solve(C_, dmu.T) + Pc)
BOOT = {}
RUNS = [(f"{v}_fd150", kmax, f"MUSE field, k<={kmax:g}") for v, kmax in (("k02", 0.2), ("k03", 0.3), ("k04", 0.4))]
if os.environ.get("MU_FC_OLD") == "1":
    RUNS += [(v, kmax, f"MUSE, 30-its H (biased), k<={kmax:g}") for v, kmax in (("k03", 0.3), ("k04", 0.4))]
for v, kmax, lab in RUNS:
    D_ = RR / f"cosmo3_muse_lik_{v}"; f = D_ / "round0.json"
    if not f.exists():
        print(f"{lab}: not finished"); continue
    d = json.loads(f.read_text()); J, H = np.asarray(d["J"]), np.asarray(d["H"]); Hi = np.linalg.inv(H)
    COV[lab] = np.linalg.inv(np.linalg.inv(Hi @ J @ Hi.T) + Pc)
    M_ = sum(1 for _ in D_.glob("r0_fd0_*.npz")); G0 = np.array([np.load(D_ / f"r0_sim{i:03d}.npz")["g"][:4] for i in range(M_)])
    HS = np.array([np.stack([-(np.load(D_ / f"r0_fd{j}_{i:03d}.npz")["g"][:4] - G0[i]) / DEL[j] for j in range(4)], 1) for i in range(M_)])
    bs = []
    for _b in range(1000):
        Hb = HS[rng.integers(0, M_, M_)].mean(0)
        try:
            Hbi = np.linalg.inv(Hb); m_, Cd_ = derived(np.linalg.inv(np.linalg.inv(Hbi @ J @ Hbi.T) + Pc)); bs.append(np.sqrt(np.diag(Cd_)))
        except np.linalg.LinAlgError:
            pass
    bs = np.array(bs); BOOT[lab] = dict(n_fd_seeds=M_, p16=np.nanpercentile(bs, 16, 0).tolist(), p50=np.nanpercentile(bs, 50, 0).tolist(), p84=np.nanpercentile(bs, 84, 0).tolist())
series, out = {}, {}
for k, C in COV.items():
    m, Cd = derived(C); series[k] = rng.multivariate_normal(m, Cd, 20000); sd = np.sqrt(np.diag(Cd))
    out[k] = dict(sd_theta=np.sqrt(np.diag(C)).tolist(), sd_derived=sd.tolist(), cov_derived=Cd.tolist(), bootstrap_fd_seeds=BOOT.get(k))
    bt = BOOT.get(k); bq = (" | FD-seed bootstrap 16-84%: " + " ".join(f"{a:.4f}-{b:.4f}" for a, b in zip(bt["p16"], bt["p84"]))) if bt else ""
    print(f"{k:34s} sd Omega_m {sd[0]:.4f}  sigma_8 {sd[1]:.4f}  h {sd[2]:.4f}  c_delta {sd[3]:.4f}{bq}")
m, _ = derived(np.eye(4)); TR = list(m)
fig, _ = corner(series, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$", r"$c_\delta$"], truth=TR, extend_ranges=True,
                title="Self-mock, 500 Mpc/h, HEFT (potential width), phases unknown in both:\nP(k) alone (Fisher, 64 random-phase sims) vs field-level MUSE (theta + b1, converged H)")
for ext in ("png", "pdf"):
    fig.savefig(ROOT / "figures" / f"cosmo3_pk_vs_muse_forecast_conv.{ext}", dpi=130)
(ROOT / "results" / "cosmo3_pk_vs_muse_forecast_conv.json").write_text(json.dumps(out, indent=1))
print("-> figures/cosmo3_pk_vs_muse_forecast_conv.png")
