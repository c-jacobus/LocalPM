"""SAMPLING_RESULTS 9.42: every field-level Omega_m posterior so far, truth-free chains only, against the phase-marginalised P(k) on the same mock.
results/omega_summary_numbers.json -> figures/omega_field_posteriors_{held,marg}.png. Burn-in: max(100, 30%) of the post-release trajectories."""
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "/global/u1/c/cjacobus/LocalPM"
N = json.load(open(f"{ROOT}/results/omega_summary_numbers.json")); T = N["true"]
B, O, A, Y = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED, GRID = "#1f1f1e", "#6b6a65", "#e4e3de"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False, "axes.grid": False, "legend.frameon": False, "text.color": INK})
XG = np.linspace(0.26, 0.40, 500)


def post(tag, c):
    h = json.loads(str(np.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/omega_hmc_{tag}/chain{c}/state.npz", allow_pickle=True)["hist"]))
    i0 = next((i for i, r in enumerate(h) if r["om"] != h[0]["om"]), len(h)); om = np.array([r["om"] for r in h[i0:]])
    return om[max(100, int(0.3 * len(om))):], h[0]["om"]


def kde(x, xg):
    bw = 0.35 * x.std()                                 # correlated samples: a fixed fraction of the sd, not a sample-size rule
    p = np.exp(-0.5 * ((xg[:, None] - x[::2, None].T) / bw) ** 2).sum(1)
    return p / np.trapezoid(p, xg)


def gauss(xg, m, s):
    return np.exp(-0.5 * ((xg - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))


# ---- held coefficients
fig, axs = plt.subplots(2, 7, figsize=(14.5, 5.0), sharex=True)
for row, (tr, pk) in enumerate((("HEFT", "HEFT 250"), ("S3", "S3 250"))):
    seeds = N["truthfree"][tr]; P = {r["mock"]: r for r in N["pk"][pk]}
    for j in range(7):
        ax = axs[row, j]
        if j >= len(seeds):
            ax.axis("off"); continue
        s = list(seeds)[j]; ttl = []
        for cs in seeds[s]:
            if not cs["usable"]:
                continue
            x, st = post(cs["tag"], cs["chain"]); below = st < 0.3
            ax.plot(XG, kde(x, XG), color=B if below else O, lw=1.7, label="field, from 0.27" if below else "field, from 0.41")
            ttl.append(f"{x.mean():.3f}")
        if int(s) in P:
            ax.plot(XG, gauss(XG, P[int(s)]["held"], P[int(s)]["held_sd"]), color=MUTED, lw=1.2, ls="--", label="P(k), same mock, bias held")
        ax.axvline(T, color=INK, lw=1, ls=":"); ax.set_yticks([]); ax.set_title(f"{tr} seed {s}: " + " / ".join(ttl), fontsize=8.5)
        if row == 1 or j >= len(N["truthfree"]["S3"]):
            ax.set_xlabel(r"$\Omega_m$")
        ax.tick_params(labelbottom=True)
h, l = axs[1, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower right", bbox_to_anchor=(0.995, 0.2), fontsize=9, title="dotted: truth 0.3175")
fig.suptitle("Field level, bias held at the truth: truth-free chains", x=0.01, ha="left", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(f"{ROOT}/figures/omega_field_posteriors_held.png", dpi=140, facecolor="white"); plt.close(fig)

# ---- marginalised
XW = np.linspace(0.24, 0.62, 700)
P = {r["mock"]: r for r in N["pk"]["HEFT 250"]}; PS = {r["mock"]: r for r in N["pk"]["S3 250"]}
H = {k: {str(c["chain"]): c for c in N["truthfree"]["HEFT"][k]} for k in ("2", "3")}
panels = [("HEFT seed 2, wide prior", [("mshbm_s2", 0, B, "all 5 free, from 0.27"), ("mshbm_s2", 2, O, "all 5 free, from 0.41"), ("mshb1_s2", 2, A, r"$c_1$ = 1, from 0.41")], P[2], ("msh_s2", 0)),
          ("HEFT seed 3, wide prior", [("mshbm_s3", 0, B, "all 5 free, from 0.27"), ("mshbm_s3", 2, O, "all 5 free, from 0.41"), ("mshb1_s3", 2, A, r"$c_1$ = 1, from 0.41")], P[3], ("msh_s3", 0)),
          ("S3 seed 5, physical prior (not converged)", [("ms3bph_s5", 0, B, "from 0.27, last 150"), ("ms3bph_s5", 2, O, "from 0.41, last 150")], PS[5], ("mss3_s5", 0))]
fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.8), sharex=True)
for ax, (ttl, chs, pk, hc) in zip(axs, panels):
    for tag, c, col, lab in chs:
        x, _ = post(tag, c)
        if "ms3bph" in tag:
            h_ = json.loads(str(np.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/omega_hmc_{tag}/chain{c}/state.npz", allow_pickle=True)["hist"])); x = np.array([r["om"] for r in h_])[-150:]
        ax.plot(XW, kde(x, XW), color=col, lw=1.7, label=f"{lab}: {x.mean():.3f}")
    xh, _ = post(*hc); ax.plot(XW, kde(xh, XW), color=INK, lw=1.3, label=f"field, bias held: {xh.mean():.3f}")
    ax.plot(XW, gauss(XW, pk["free"], pk["free_sd"]), color=MUTED, lw=1.2, ls="--", label=f"P(k), physical prior: {pk['free']:.3f}")
    ax.axvline(T, color=INK, lw=1, ls=":"); ax.set_yticks([]); ax.set_title(ttl); ax.set_xlabel(r"$\Omega_m$"); ax.set_ylim(0, ax.get_ylim()[1] * 1.55); ax.legend(loc="upper right", fontsize=7.8)
fig.suptitle("Field level, bias marginalised, against the bias-held chains and P(k) on the same mock (dotted: truth)", x=0.01, ha="left", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(f"{ROOT}/figures/omega_field_posteriors_marg.png", dpi=140, facecolor="white"); plt.close(fig)
print("figures written")
