"""Current best TRUTH-STARTED and TRUTH-FREE results of the DM-only joint field-level sampler (SAMPLING_RESULTS 9.174-9.181). CPU only.

    python plot_cosmo3_k2_truth_vs_free.py

128^3 / 500 Mpc/h, 2x force mesh, pyramid level 2 (15.6 Mpc/h), K2 noise, self-mocks.
  truth-started  $R/cosmo3_muse_jdm2w_invK2_s100{0..7}  (start = the true cosmology and phases: an exact posterior draw; 9.174)
  truth-free     $R/cosmo3_muse_k2pn_b (single-stage level-2 anneal from a prior draw, no MAP) and k2pn_a (level 3 -> 2), self-mock 1000 (9.179.1),
                 with the continuation of k2pn_b c0 in k2s_3 (short trajectories, 9.180)
  P(k)           $R/cosmo3_dm_pk_baseline_mf2k2/samples_<seed>.npz (the same data's P(k)-only posterior; it is also the chains' cosmology prior)
-> figures/cosmo3_k2_truthfree_traces_selfmock1000.{png,pdf}, figures/cosmo3_k2_truth_vs_truthfree_summary.{png,pdf}, results/cosmo3_k2_truth_vs_free.json
"""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from hyppm.plotting.style import use_prd_style       # noqa: E402
import cmocean                                       # noqa: E402
from matplotlib.colors import to_hex                 # noqa: E402
use_prd_style()
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); RES = ROOT / "results"; FIG = ROOT / "figures"
TR = np.array([0.3152, 0.8079, 0.6736]); TH0 = np.array([0.14302696453119998, 3.0366466285505247, 0.6736])
GREY = "#8c8c8c"; BLACK = "#1f1f1e"; RED = to_hex(cmocean.cm.balance(0.80)); DRED = to_hex(cmocean.cm.balance(0.97)); LRED = to_hex(cmocean.cm.balance(0.66)); BLUE = to_hex(cmocean.cm.balance(0.20))
NM = [r"$\Omega_m$", r"$\sigma_8$", r"$h$"]; out = {}
J = np.array(json.loads((RES / "cosmo3_dm_pk_fisher_mf2k2.json").read_text())["J"])       # d (Omega_m, sigma_8, h) / d (omega_m, ln A, h) at the truth


def chain(run, c):
    rec = json.loads((R / f"cosmo3_muse_{run}/jhmc/chain_c{c}.json").read_text())["rec"]
    return np.array([[q["Om"], q["s8"], q["h"]] for q in rec]), rec


def pk(seed):
    th = np.load(R / f"cosmo3_dm_pk_baseline_mf2k2/samples_{seed}.npz")["theta"].astype(float); q = TR + (th - TH0) @ J.T
    return q.mean(0), q.std(0)


# ---------------- figure 1: traces on self-mock 1000
pm, ps = pk(1000)
TF = [("k2pn_b", 0, 65, "level 2 anneal, chain 1", RED), ("k2pn_b", 2, 65, "level 2 anneal, chain 2", DRED), ("k2pn_a", 0, 155, r"level 3 $\to$ 2, chain 1", LRED), ("k2pn_a", 2, 155, r"level 3 $\to$ 2, chain 2", BLUE)]
fig, ax = plt.subplots(3, 2, figsize=(7.0, 5.2), sharex="col", sharey="row", gridspec_kw=dict(wspace=0.05, hspace=0.08, width_ratios=[1.35, 1]))
Xts, _ = chain("jdm2w_invK2_s1000", 0); tf_last = {}
for run, c, rel, lab, col in TF:
    X, rec = chain(run, c)
    if (run, c) == ("k2pn_b", 0):
        X2, _ = chain("k2s_3", 0); X = np.vstack([X, X2[len(X):]])
    for i in range(3):
        ax[i, 0].plot(np.arange(len(X)), X[:, i], color=col, lw=0.7, label=lab if i == 0 else None)
    tf_last[f"{run}_c{c}"] = dict(n=len(X), sampling_from=rel, mean_last40=X[-40:].mean(0).tolist(), sd_last40=X[-40:].std(0).tolist())
for i in range(3):
    for a in ax[i]:
        a.axhspan(pm[i] - ps[i], pm[i] + ps[i], color=GREY, alpha=0.25, lw=0); a.axhline(TR[i], color=BLACK, lw=0.8, ls="--")
    ax[i, 1].plot(np.arange(len(Xts)), Xts[:, i], color=BLACK, lw=0.7)
    ax[i, 0].axvspan(0, 65, color=GREY, alpha=0.12, lw=0); ax[i, 0].set_ylabel(NM[i]); ax[i, 0].yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4, prune="both"))
ax[0, 0].set_title("truth-free (anneal from a prior draw)", fontsize=9); ax[0, 1].set_title("truth-started", fontsize=9)
ax[2, 0].set_xlabel("trajectory"); ax[2, 1].set_xlabel("trajectory"); ax[0, 0].legend(fontsize=6.5, ncol=2, frameon=False, loc="upper right")
ax[2, 1].plot([], [], color=BLACK, lw=0.8, ls="--", label="truth"); ax[2, 1].fill_between([], [], [], color=GREY, alpha=0.25, label=r"$P(k)$ posterior, $\pm 1\sigma$"); ax[2, 1].legend(fontsize=6.5, frameon=False, loc="lower right")
for e in ("png", "pdf"):
    fig.savefig(FIG / f"cosmo3_k2_truthfree_traces_selfmock1000.{e}", dpi=220, bbox_inches="tight")
plt.close(fig); out["truth_free_selfmock1000"] = tf_last; out["pk_selfmock1000"] = dict(mean=pm.tolist(), sd=ps.tolist())

# ---------------- figure 2: summary -- truth-started seeds, truth-free chains, and the phases
seeds = list(range(1000, 1008)); ts = {}
for s in seeds:
    X, _ = chain(f"jdm2w_invK2_s{s}", 0); h = X[len(X) // 2:]; ts[s] = dict(n=len(X), mean=h.mean(0), sd=h.std(0), pk=pk(s))
D = np.array([ts[s]["mean"] - TR for s in seeds]); out["truth_started"] = dict(n=[ts[s]["n"] for s in seeds], mean_offset=D.mean(0).tolist(), rms_offset=np.sqrt((D ** 2).mean(0)).tolist(),
                                                                        err_of_mean=(D.std(0, ddof=1) / np.sqrt(len(seeds))).tolist(), per_seed={str(s): (ts[s]["mean"] - TR).tolist() for s in seeds})
fig = plt.figure(figsize=(7.0, 5.6)); gs = fig.add_gridspec(3, 2, width_ratios=[1.5, 1], wspace=0.28, hspace=0.1)
for i in range(3):
    a = fig.add_subplot(gs[i, 0]); a.axhline(0, color=BLACK, lw=0.8, ls="--")
    for k, s in enumerate(seeds):
        m_, s_ = ts[s]["pk"]; a.errorbar(k - 0.17, m_[i] - TR[i], s_[i], color=GREY, fmt="o", ms=3, lw=1, capsize=0)
        a.errorbar(k + 0.0, ts[s]["mean"][i] - TR[i], ts[s]["sd"][i], color=BLACK, fmt="s", ms=3, lw=1, capsize=0)
    for j, (run, c, rel, lab, col) in enumerate(TF):
        v = tf_last[f"{run}_c{c}"]; a.errorbar(0.17 + 0.09 * j, v["mean_last40"][i] - TR[i], v["sd_last40"][i], color=RED, fmt="D", ms=2.6, lw=0.8, capsize=0, mfc="none")
    a.set_ylabel(NM[i] + r" $-$ truth"); a.set_xticks(range(8)); a.set_xticklabels([str(s) for s in seeds] if i == 2 else [])
    if i == 2:
        a.set_xlabel("self-mock seed")
    if i == 0:
        a.errorbar([], [], [], color=GREY, fmt="o", ms=3, label=r"$P(k)$ posterior"); a.errorbar([], [], [], color=BLACK, fmt="s", ms=3, label="field, truth-started (chain sd)")
        a.errorbar([], [], [], color=RED, fmt="D", ms=2.6, mfc="none", label="field, truth-free (last 40)"); a.legend(fontsize=6.5, frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(-0.02, 1.0), columnspacing=0.8, handletextpad=0.2)
# phases of self-mock 1000: correlation with the true phases and whitened power per mode
n = 128; BOX = 500.0; k1 = 2 * np.pi * np.fft.fftfreq(n, BOX / n); k3 = 2 * np.pi * np.fft.rfftfreq(n, BOX / n); K = np.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2)
W = np.full(K.shape, 2.0); W[..., 0] = 1; W[..., -1] = 1; ed = np.linspace(0.025, 0.5, 20); kc = 0.5 * (ed[1:] + ed[:-1]); FT = np.fft.rfftn(np.random.default_rng(1000).standard_normal((n, n, n)))


def bands(run, c):
    F = np.fft.rfftn(np.load(R / f"cosmo3_muse_{run}/jhmc/state_c{c}.npz")["r"]); r_, p_ = [], []
    for lo, hi in zip(ed[:-1], ed[1:]):
        m = (K >= lo) & (K < hi); p = (W[m] * np.abs(F[m]) ** 2).sum(); r_.append((W[m] * (F[m] * np.conj(FT[m])).real).sum() / np.sqrt(p * (W[m] * np.abs(FT[m]) ** 2).sum())); p_.append(p / (W[m].sum() * n ** 3))
    return np.array(r_), np.array(p_)


a1 = fig.add_subplot(gs[0:2, 1]); a2 = fig.add_subplot(gs[2, 1], sharex=a1); ph = {}
pt = np.array([(W[(K >= lo) & (K < hi)] * np.abs(FT[(K >= lo) & (K < hi)]) ** 2).sum() / (W[(K >= lo) & (K < hi)].sum() * n ** 3) for lo, hi in zip(ed[:-1], ed[1:])])
for run, c, col, lab in (("jdm2w_invK2_s1000", 0, BLACK, "truth-started"), ("k2pn_b", 0, RED, "truth-free"), ("k2pn_b", 2, DRED, None), ("k2L768", 0, LRED, "truth-free, long traj."), ("k2L768", 1, LRED, None)):
    r_, p_ = bands(run, c); a1.plot(kc, r_, color=col, lw=0.9, label=lab); a2.plot(kc, p_ / pt, color=col, lw=0.9); ph[f"{run}_c{c}"] = dict(r=r_.tolist(), power_over_truth=(p_ / pt).tolist())
a1.set_ylabel("correlation with the true phases"); a1.legend(fontsize=6.5, frameon=False, loc="lower left"); a1.tick_params(labelbottom=False); a1.set_title("phases, self-mock 1000", fontsize=9)
a2.axhline(1, color=BLACK, lw=0.8, ls="--"); a2.set_ylabel("power / truth"); a2.set_xlabel(r"$k\ [h\,{\rm Mpc}^{-1}]$"); a2.set_ylim(0.85, 1.08)
for e in ("png", "pdf"):
    fig.savefig(FIG / f"cosmo3_k2_truth_vs_truthfree_summary.{e}", dpi=220, bbox_inches="tight")
out["phases_selfmock1000"] = dict(k=kc.tolist(), **ph)
(RES / "cosmo3_k2_truth_vs_free.json").write_text(json.dumps(out, indent=1))
print("truth-started, 8 seeds, second half of each chain: mean offset", np.round(D.mean(0), 4), "+-", np.round(D.std(0, ddof=1) / np.sqrt(8), 4), " rms", np.round(np.sqrt((D ** 2).mean(0)), 4), " lengths", [ts[s]["n"] for s in seeds])
print("P(k) posterior of mock 1000: mean - truth", np.round(pm - TR, 4), "sd", np.round(ps, 4))
for k_, v in tf_last.items():
    print(k_, "n", v["n"], "last-40 mean - truth", np.round(np.array(v["mean_last40"]) - TR, 4), " in P(k) sd", np.round((np.array(v["mean_last40"]) - TR) / ps, 2))

# ---------------- figure 3: corner, self-mock 1000 -- the most recent P(k) and field chains against their Fisher estimates (Gaussians centred on the truth)
from hyppm.plotting.corner import corner             # noqa: E402
rng = np.random.default_rng(0); SDT = np.array([0.0017, 0.02, 0.006]); Cp = np.array(json.loads((RES / "cosmo3_dm_pk_fisher_mf2k2.json").read_text())["cov_q"])
zf = json.loads((R / "cosmo3_muse_jdm2w_fishK2_s1000/jhmc/fisher_gn.json").read_text()); Cf = J @ (np.diag(SDT) @ np.linalg.inv(np.array(zf["F_marg"])) @ np.diag(SDT)) @ J.T
th = np.load(R / "cosmo3_dm_pk_baseline_mf2k2/samples_1000.npz")["theta"].astype(float); pkq = np.load(R / "cosmo3_dm_pk_baseline_mf2k2/samples_1000.npz")["q"].astype(float)
free = []
for run, c, rel, lab, col in TF:
    X, _ = chain(run, c)
    if (run, c) == ("k2pn_b", 0):
        X2, _ = chain("k2s_3", 0); X = np.vstack([X, X2[len(X):]])
    free.append(X[200:])
free = np.concatenate(free)
series = {r"$P(k)$ posterior": pkq, r"$P(k)$ Fisher": rng.multivariate_normal(TR, Cp, 40000), "field Fisher (GN, 120 it.: lower bound)": rng.multivariate_normal(TR, Cf, 40000),
          "field chain, truth-started": Xts[40:], "field chains, truth-free (4 pooled, unconverged)": free}
fig3, _ = corner(series, names=NM, truth=TR.tolist(), colors=[GREY, BLACK, DRED, RED, LRED], title="self-mock 1000, K2 noise, 15.6 Mpc/h\nFisher Gaussians centred on the truth")
for e in ("png", "pdf"):
    fig3.savefig(FIG / f"cosmo3_k2_corner_selfmock1000.{e}", dpi=170)
out["corner_selfmock1000"] = dict(pk_fisher_sd=np.sqrt(np.diag(Cp)).tolist(), pk_post_sd=pkq.std(0).tolist(), pk_post_mean=pkq.mean(0).tolist(), field_fisher_sd=np.sqrt(np.diag(Cf)).tolist(),
                                  truth_started=dict(n=len(Xts[40:]), mean=Xts[40:].mean(0).tolist(), sd=Xts[40:].std(0).tolist()), truth_free=dict(n=len(free), mean=free.mean(0).tolist(), sd=free.std(0).tolist()))
(RES / "cosmo3_k2_truth_vs_free.json").write_text(json.dumps(out, indent=1))
print("corner: sd  P(k) Fisher", np.round(np.sqrt(np.diag(Cp)), 4), " P(k) posterior", np.round(pkq.std(0), 4), " field Fisher", np.round(np.sqrt(np.diag(Cf)), 4), " truth-started chain", np.round(Xts[40:].std(0), 4), " truth-free pooled", np.round(free.std(0), 4))
print("corner: mean - truth  P(k) posterior", np.round(pkq.mean(0) - TR, 4), " truth-started", np.round(Xts[40:].mean(0) - TR, 4), " truth-free pooled", np.round(free.mean(0) - TR, 4))
