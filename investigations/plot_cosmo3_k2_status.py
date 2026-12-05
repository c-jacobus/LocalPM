"""Status figures of the DM-only joint field-level inference under the recalibrated (K2) noise (SAMPLING_RESULTS 9.176): P(k) and field-level
estimates against their Fisher forecasts. 128^3 / 500 Mpc/h, 2x force mesh, pyramid level 2 (15.6 Mpc/h). CPU only.

    python plot_cosmo3_k2_status.py

Inputs (all K2 noise):
  P(k)   Fisher        results/cosmo3_dm_pk_fisher_mf2k2.json (cosmo3_dm_pk_baseline.py fit, PKB_FISHER=1: mean Hessian over 512 simulations)
         posteriors    $R/cosmo3_dm_pk_baseline_mf2k2/samples_<seed>.npz (9 self-mocks), results/cosmo3_dm_pk_baseline_mf2k2.json
  field  Fisher        $R/cosmo3_muse_jdm2w_fishK2_s<seed>/jhmc/fisher_gn.json (cosmo3_muse.py MU_J_RESP + MU_J_FISH: Gauss-Newton, phases marginalised
                       by PCG, at the truth of the self-mock)
         fixed phases  results/cosmo3_jscore_k2val_mock.json (Hessian in theta at the true phases: the conditional Fisher, a lower bound on the width)
         chains        truth-started $R/cosmo3_muse_jdm2w_invK2_s<seed> (8 seeds, 9.174-9.175: unbiased; their spread is a LOWER bound on the
                       posterior width until it saturates); truth-free k2_self100x (9.174, unconverged)
-> figures/cosmo3_k2_widths_vs_fisher.{png,pdf}, figures/cosmo3_k2_corner_selfmock1000.{png,pdf}, results/cosmo3_k2_status.json
"""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from hyppm.plotting.style import use_prd_style       # noqa: E402
from hyppm.plotting.corner import corner             # noqa: E402
import cmocean                                       # noqa: E402
from matplotlib.colors import to_hex                 # noqa: E402
use_prd_style()
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); RES = ROOT / "results"; FIG = ROOT / "figures"
TR = np.array([0.3152, 0.8079, 0.6736]); TH0 = np.array([0.14302696453119998, 3.0366466285505247, 0.6736]); SDT = np.array([0.0017, 0.02, 0.006])
GREY = "#8c8c8c"; BLACK = "#1f1f1e"; RED = to_hex(cmocean.cm.balance(0.80)); DRED = to_hex(cmocean.cm.balance(0.97)); LRED = to_hex(cmocean.cm.balance(0.66))
NM = [r"$\Omega_m$", r"$\sigma_8$", r"$h$"]; rng = np.random.default_rng(0); out = {}

# ---- P(k)
zp = json.loads((RES / "cosmo3_dm_pk_fisher_mf2k2.json").read_text()); Cp = np.array(zp["cov_q"]); J = np.array(zp["J"]); sd_pkF = np.sqrt(np.diag(Cp))
zb = json.loads((RES / "cosmo3_dm_pk_baseline_mf2k2.json").read_text()); pk_sd = np.array([v["sd"] for v in zb["mocks"].values()]); pk_pull = np.array([v["pull"] for v in zb["mocks"].values()])
out["pk"] = dict(fisher_sd=sd_pkF.tolist(), post_sd_mean=pk_sd.mean(0).tolist(), pull_mean=pk_pull.mean(0).tolist(), pull_rms=np.sqrt((pk_pull ** 2).mean(0)).tolist())


def to_q(C_theta):
    return J @ C_theta @ J.T


# ---- field Fisher (Gauss-Newton, phases marginalised) and fixed-phase Fisher
fieldF = {}; fieldF40 = {}; fieldEig = {}
for f in sorted(R.glob("cosmo3_muse_jdm2w_fishK2_s*/jhmc/fisher_gn.json")):
    s = int(f.parts[-3].split("_s")[-1]); D = np.diag(SDT)
    for fn, store in (("fisher_gn.json", fieldF), ("fisher_gn_cg40.json", fieldF40)):     # 120 and 40 PCG iterations: an unconverged solve gives a Fisher too LARGE
        z = json.loads((f.parent / fn).read_text()); Fm = np.array(z["F_marg"]); fieldEig.setdefault(s, {})[fn] = np.linalg.eigvalsh(Fm).tolist()
        if np.linalg.eigvalsh(Fm).min() > 0:
            store[s] = dict(cov=to_q(D @ np.linalg.inv(Fm) @ D), cov_cond=to_q(D @ np.linalg.inv(np.array(z["H_tt"])) @ D), cg=z["cg_rel"])
zj = json.loads((RES / "cosmo3_jscore_k2val_mock.json").read_text()); Hfix = np.array(next(iter(zj.values()))["H"]); Cfix = to_q(np.linalg.inv(Hfix)); sd_fix = np.sqrt(np.diag(Cfix))
sd_fF = np.array([np.sqrt(np.diag(v["cov"])) for v in fieldF.values()]) if fieldF else np.full((1, 3), np.nan)
sd_fF40 = np.array([np.sqrt(np.diag(v["cov"])) for v in fieldF40.values()])
out["field_fisher"] = {str(s): dict(sd=np.sqrt(np.diag(v["cov"])).tolist(), sd_fixed_phase_gn=np.sqrt(np.diag(v["cov_cond"])).tolist(), cg_rel=v["cg"]) for s, v in fieldF.items()}
out["field_fisher_cg40"] = {str(s): dict(sd=np.sqrt(np.diag(v["cov"])).tolist(), cg_rel=v["cg"]) for s, v in fieldF40.items()}; out["field_fisher_eigs_y"] = fieldEig
out["field_fixed_phase_sd"] = sd_fix.tolist()

# ---- truth-started chains (8 seeds): rms over seeds of q_t - truth, / sqrt(2) = posterior sd once decorrelated (a lower bound before)
ts = {}
for d in sorted(R.glob("cosmo3_muse_jdm2w_invK2_s*")):
    f = d / "jhmc/chain_c0.json"
    if f.exists():
        rec = json.loads(f.read_text())["rec"]; ts[int(d.name.split("_s")[-1])] = np.array([[q["Om"], q["s8"], q["h"]] for q in rec])
n8 = min(len(v) for v in ts.values()); X8 = np.array([v[:n8] for v in ts.values()]) - TR; W = 20
tb = np.arange(0, n8 - W + 1, 10); rms_t = np.array([np.sqrt((X8[:, t:t + W].mean(1) ** 2).mean(0)) / np.sqrt(2) for t in tb])
inner = np.array([np.mean([X8[i, max(0, t + W - 80):t + W].std(0) for i in range(len(X8))], 0) for t in tb])
out["truth_started"] = dict(seeds=sorted(ts), n=int(n8), t=tb.tolist(), rms_over_sqrt2=rms_t.tolist(), within_sd_80=inner.tolist())

# ---- truth-free chains (9.174, unconverged): last 150 trajectories pooled per run
tf = {}
for s in (1000, 1001, 1002):
    Q = []
    for f in sorted((R / f"cosmo3_muse_k2_self{s}/jhmc").glob("chain_c*.json")):
        rec = json.loads(f.read_text())["rec"]; Q.append(np.array([[q["Om"], q["s8"], q["h"]] for q in rec])[-150:])
    Q = np.concatenate(Q); tf[s] = Q
out["truth_free"] = {str(s): dict(mean=Q.mean(0).tolist(), sd=Q.std(0).tolist(), offset_in_pk_sd=((Q.mean(0) - TR) / pk_sd.mean(0)).tolist()) for s, Q in tf.items()}

# ================= figure 1: widths vs Fisher (top), the truth-started spread growing toward them (middle), offsets from the truth (bottom)
fig, ax = plt.subplots(3, 3, figsize=(10.5, 9.2), gridspec_kw=dict(height_ratios=[1, 1.1, 1]))
for p in range(3):
    a = ax[0, p]; x = 0
    a.axhline(sd_pkF[p], color=GREY, lw=1.4, ls="--"); a.scatter(np.full(len(pk_sd), x) + rng.uniform(-0.12, 0.12, len(pk_sd)), pk_sd[:, p], s=16, color=GREY, zorder=3)
    x = 1
    for k, s in enumerate(fieldF40):                   # 40 -> 120 PCG iterations; a mock without a 120-iteration point lost positive-definiteness there
        xx = x - 0.15 + 0.15 * k; y40 = np.sqrt(np.diag(fieldF40[s]["cov"]))[p]
        a.scatter([xx], [y40], marker="D", s=24, facecolor="none", edgecolor=DRED, zorder=3)
        if s in fieldF:
            y120 = np.sqrt(np.diag(fieldF[s]["cov"]))[p]; a.scatter([xx], [y120], marker="D", s=26, color=DRED, zorder=3); a.annotate("", (xx, y120), (xx, y40), arrowprops=dict(arrowstyle="->", color=DRED, lw=0.9))
        else:
            a.annotate("", (xx, y40 * 3.0), (xx, y40), arrowprops=dict(arrowstyle="->", color=DRED, lw=0.9, ls=":"))
    a.scatter([x + 0.35], [sd_fix[p]], marker="v", s=26, color=BLACK, zorder=3)
    x = 2; tf_sd = np.array([Q.std(0)[p] for Q in tf.values()])
    a.scatter([x - 0.2], [rms_t[-1, p]], marker="^", s=34, color=RED, zorder=3)
    a.scatter(np.full(len(tf_sd), x + 0.2) + rng.uniform(-0.05, 0.05, len(tf_sd)), tf_sd, marker="o", s=20, facecolor="none", edgecolor=RED, zorder=3)
    a.set_yscale("log"); a.set_xlim(-0.6, 2.7); a.set_xticks([0, 1, 2]); a.set_xticklabels([r"$P(k)$", "field\nFisher", "field\nchains"], fontsize=9)
    a.set_title(NM[p]); a.grid(alpha=0.25, which="both")
ax[0, 0].set_ylabel(r"$1\sigma$ width")
from matplotlib.lines import Line2D
hs = [Line2D([], [], color=GREY, ls="--", label=r"$P(k)$ Fisher at the truth"), Line2D([], [], color=GREY, marker="o", ls="", label=r"$P(k)$ posterior sd, 9 mocks"),
      Line2D([], [], color=DRED, marker="D", mfc="none", ls="", label="field Fisher, phases marginalised (GN), 40 PCG iterations, 3 mocks"),
      Line2D([], [], color=DRED, marker="D", ls="", label=r"same, 120 iterations (dotted arrow: no longer positive definite)"),
      Line2D([], [], color=BLACK, marker="v", ls="", label="field, phases held at the truth"),
      Line2D([], [], color=RED, marker="^", ls="", label=r"truth-started chains: rms$/\sqrt{2}$ over 8 seeds (lower bound)"),
      Line2D([], [], color=RED, marker="o", mfc="none", ls="", label="truth-free chains: pooled sd (unconverged)")]
fig.legend(handles=hs, loc="upper center", ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 1.0))
for p in range(3):
    a = ax[1, p]; a.plot(tb + W / 2, rms_t[:, p], color=RED, lw=2, label=r"rms over seeds$/\sqrt{2}$"); a.plot(tb + W / 2, inner[:, p], color=LRED, lw=1.4, ls="-.", label="within-chain sd (80 traj.)")
    a.axhline(sd_pkF[p], color=GREY, ls="--", lw=1.4, label=r"$P(k)$ Fisher")
    if 1000 in fieldF:
        a.axhline(np.sqrt(np.diag(fieldF[1000]["cov"]))[p], color=DRED, ls=":", lw=1.6, label="field Fisher (mock 1000, 120 it.)")
    a.axhline(sd_fix[p], color=BLACK, ls=":", lw=1.0, label="fixed phases")
    a.set_yscale("log"); a.set_xlabel("trajectory (truth-started)"); a.grid(alpha=0.25, which="both")
ax[1, 0].set_ylabel(r"$1\sigma$ width"); ax[1, 2].legend(fontsize=7, frameon=False, loc="lower right")
for p in range(3):
    a = ax[2, p]; a.axhline(0, color=BLACK, lw=0.8)
    a.scatter(np.arange(len(pk_pull)) * 0.08 - 0.32, pk_pull[:, p], color=GREY, s=16, label=r"$P(k)$ posterior mean, 9 mocks")
    a.axhspan(-1, 1, color=GREY, alpha=0.12, lw=0)
    for k, (s, Q) in enumerate(tf.items()):
        a.errorbar([0.7 + 0.12 * k], [(Q.mean(0)[p] - TR[p]) / pk_sd.mean(0)[p]], yerr=[Q.std(0)[p] / pk_sd.mean(0)[p]], color=RED, fmt="o", ms=5, capsize=2)
    m8 = X8[:, -40:].mean(1)[:, p] / pk_sd.mean(0)[p]; a.scatter(np.full(len(m8), 1.5) + rng.uniform(-0.1, 0.1, len(m8)), m8, marker="^", color=RED, s=18)
    a.set_xticks([-0.0, 0.82, 1.5]); a.set_xticklabels([r"$P(k)$", "truth-free\nfield chains", "truth-started\nfield chains"], fontsize=9); a.set_xlim(-0.6, 1.9)
    a.grid(alpha=0.25)
ax[2, 0].set_ylabel(r"(mean $-$ truth) / $\sigma_{P(k)}$")
fig.tight_layout(rect=(0, 0, 1, 0.93))
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"cosmo3_k2_widths_vs_fisher.{ext}", dpi=170)

# ================= figure 2: corner, self-mock 1000
pk1000 = np.load(R / "cosmo3_dm_pk_baseline_mf2k2/samples_1000.npz")["q"].astype(float)
series = {r"$P(k)$ posterior": pk1000, r"$P(k)$ Fisher": rng.multivariate_normal(TR, Cp, 40000)}; cols = [GREY, BLACK]
if 1000 in fieldF:
    series["field Fisher (GN, 120 it.)"] = rng.multivariate_normal(TR, fieldF[1000]["cov"], 40000); cols.append(DRED)
series["field, truth-started"] = ts[1000][40:]; cols.append(RED)
series["field, truth-free (unconverged)"] = tf[1000]; cols.append(LRED)
fig2, _ = corner(series, names=NM, truth=TR.tolist(), colors=cols, title="self-mock 1000, recalibrated noise, 15.6 Mpc/h\nGaussians centred on the truth")
for ext in ("png", "pdf"):
    fig2.savefig(FIG / f"cosmo3_k2_corner_selfmock1000.{ext}", dpi=170)
(RES / "cosmo3_k2_status.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: (v if k != "truth_started" else {kk: vv for kk, vv in v.items() if kk in ("seeds", "n")}) for k, v in out.items()}, indent=1)[:3000])
print("truth-started rms/sqrt2 at the end", np.round(rms_t[-1], 5), "P(k) Fisher", np.round(sd_pkF, 5), "field Fisher", np.round(sd_fF.mean(0), 5), "fixed phases", np.round(sd_fix, 5))
