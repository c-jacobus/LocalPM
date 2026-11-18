"""The sampling-pipeline summary figures (SAMPLING_RESULTS 9.17-9.41) from results/omega_summary_numbers.json and
results/omega_chain_diag_bm_s2.json -> figures/omega_summary_*.png. Categorical colours: the validated dataviz palette, by entity."""
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "/global/u1/c/cjacobus/LocalPM"
N = json.load(open(f"{ROOT}/results/omega_summary_numbers.json"))
T = N["true"]
B, O, A, Y, M, G = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"
INK, MUTED, GRID = "#1f1f1e", "#6b6a65", "#e4e3de"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 10.5,
                     "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False, "legend.fontsize": 9, "text.color": INK})


def truth(ax, horizontal=True):
    (ax.axhline if horizontal else ax.axvline)(T, color=INK, lw=1, ls=":")


def save(fig, name):
    fig.tight_layout(); fig.savefig(f"{ROOT}/figures/omega_summary_{name}.png", dpi=150, facecolor="white"); plt.close(fig)


# ---- 1. the defect and the fix: same mock, same forward
fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True)
for k, col in zip(("c0", "c1", "c2", "c3"), (B, O, A, Y)):
    t = N["shear"][k]
    a.plot(t["om"], color=col, lw=1.3, label=f"start {t['start']:.2f}")
t = N["shear_truth"]
a.plot(t["om"], color=INK, lw=1.6, marker="o", ms=5, label="truth start")
a.annotate("truth start: 0.32 to 0.69\nin 2 trajectories", (1, t["om"][-1]), xytext=(150, 10), textcoords="offset points", fontsize=9, va="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
a.set_title("Before: linear shear solved at the chain's state"); a.set_xlabel("trajectories since release"); a.set_ylabel(r"$\Omega_m$"); a.legend(loc="lower right", ncol=2)
for k, col in zip(("c0", "c1", "c2", "c3"), (B, O, A, Y)):
    t = N["partial"][k]
    b.plot(t["om"], color=col, lw=1.3, label=("truth start" if k == "c3" else f"start {t['start']:.2f}"))
b.set_title("After: partial coordinates, no shear"); b.set_xlabel("trajectories since release"); b.legend(loc="upper right", ncol=2)
for x in (a, b):
    truth(x); x.set_ylim(0.2, 0.72)
b.text(218, T - 0.006, "truth 0.3175", color=MUTED, fontsize=9, va="top", ha="right")
save(fig, "fix")

# ---- 2. truth-free, coefficients held
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
for ax, tr, col in zip(axs, ("HEFT", "S3"), (B, O)):
    seeds = N["truthfree"][tr]; xs = []; off = []; off2 = []
    for i, (s, cs) in enumerate(seeds.items()):
        use = [c for c in cs if c["usable"]]
        for c in use:
            below = c["start"] < 0.3
            dx = (-0.13 if below else 0.13) if len(use) > 1 else 0
            ax.errorbar(i + dx, c["mean"], yerr=c["sd"], fmt="^" if below else "v", color=col, ms=7, mec="white", mew=1, elinewidth=1.1, capsize=0)
        off.append(np.mean([c["mean"] for c in use]) - T); off2.append(np.mean([c["half2"] for c in use]) - T)
        xs.append(s)
    off, off2 = np.array(off), np.array(off2)
    ax.set_xticks(range(len(xs))); ax.set_xticklabels([f"seed {s}" for s in xs]); ax.grid(axis="x", visible=False)
    truth(ax)
    ax.set_title(f"{tr}: mean offset {off.mean():+.3f} $\\pm$ {off.std(ddof=1) / np.sqrt(len(off)):.3f}\nchains' second halves {off2.mean():+.3f} $\\pm$ {off2.std(ddof=1) / np.sqrt(len(off2)):.3f}")
axs[0].set_ylabel(r"$\Omega_m$ (bars: posterior sd)")
axs[0].plot([], [], "^", color=INK, ms=7, label="started below (0.27)"); axs[0].plot([], [], "v", color=INK, ms=7, label="started above (0.41)"); axs[0].legend(loc="upper left")
save(fig, "truthfree")

# ---- 3. the score test
fig, axs = plt.subplots(1, 4, figsize=(13.2, 3.5), sharey=True)
runs = (("ti2h_s2", "HEFT seed 2: coefficients held"), ("ti2p_s2", "HEFT seed 2: physical prior"), ("ti2w_s2", "HEFT seed 2: wide prior"), ("ti2p3_s5", "S3 seed 5: physical prior"))
for ax, (k, ttl) in zip(axs, runs):
    for (om, d), col in zip(sorted(N["score"][k].items()), (B, O)):
        x = 25 * (np.arange(len(d["a25"])) + 0.5)
        ax.plot(x, d["a25"], color=col, lw=1.8, label=f"$\\Omega_m$ = {float(om):.4g}: {d['last100']:+.0f} $\\pm$ {d['se']:.0f}")
    ax.axhline(0, color=INK, lw=1, ls=":"); ax.set_title(ttl); ax.set_xlabel("trajectories at fixed $\\Omega_m$"); ax.legend(loc="lower right", title="last 100", title_fontsize=8.5)
    ax.set_ylim(-4000, 800)
axs[0].set_ylabel(r"$\langle \partial U/\partial\Omega_m\rangle$ per 25 trajectories")
save(fig, "score")

# ---- 4. the ridge: bias-marginalised chains and what they do to the field
D = {(c["tag"], c["chain"]): c for c in json.load(open(f"{ROOT}/results/omega_chain_diag_bm_s2.json"))["chains"]}
fig, (a, b, c_) = plt.subplots(1, 3, figsize=(13.2, 3.8))
for k, col, lab in (("mshbm_s2/0", B, "seed 2, all 5 free, from 0.27"), ("mshbm_s2/2", O, "seed 2, all 5 free, from 0.41"), ("mshbm_s3/0", A, "seed 3, all 5 free, from 0.27"), ("mshbm_s3/2", Y, "seed 3, all 5 free, from 0.41"),
                    ("mshb1_s2/2", M, r"seed 2, $c_1$ = 1, from 0.41"), ("mshb1_s3/2", G, r"seed 3, $c_1$ = 1, from 0.41")):
    a.plot(N["bm_chains"][k]["om"], color=col, lw=1.2, label=lab)
truth(a); a.set_xlabel("trajectories since release"); a.set_ylabel(r"$\Omega_m$"); a.set_title("HEFT, coefficients marginalised, wide prior"); a.set_ylim(0.08, 0.64); a.legend(loc="lower right", fontsize=8, ncol=2, columnspacing=0.8)
BL = ["<0.1", "0.1-0.2", "0.2-0.3", "0.3-0.4", "0.4-0.6", ">0.6"]; X = np.arange(6)
for key, col, lab in ((("msh_s2", 0), INK, "coefficients held"), (("mshbm_s2", 0), B, "marginalised, from 0.27"), (("mshbm_s2", 2), O, "marginalised, from 0.41")):
    s = D[key]["snaps"]; rel = D[key]["release_it"]; rows = [r for r in s if r["it"] >= rel + 300] or s[-10:]
    b.plot(X, np.mean([r["pow_vs_truth"] for r in rows], 0), "-o", color=col, ms=5, lw=1.6, label=lab)
    c_.plot(X, np.mean([r["r"] for r in rows], 0), "-o", color=col, ms=5, lw=1.6, label=lab)
b.axhline(1, color=INK, lw=1, ls=":"); b.set_ylabel(r"state / truth $|\delta_L|^2$"); b.set_title("Seed 2: linear power against the truth's"); b.legend(loc="upper left")
c_.set_ylabel(r"$r(k)$ with the true $\delta_L$"); c_.set_title("Seed 2: correlation with the truth"); c_.legend(loc="upper right"); c_.set_ylim(-0.05, 1.02)
for x in (b, c_):
    x.set_xticks(X); x.set_xticklabels(BL, fontsize=8.5); x.set_xlabel(r"$k$ band [$h$/Mpc]")
save(fig, "ridge")

# ---- 5. P(k) with the coefficients marginalised, and against the field level
fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 3.9), gridspec_kw=dict(width_ratios=[1.25, 1]))
y = 0; yt = []; yl = []
for lab, rows, col in (("HEFT 250 Mpc/h", N["pk"]["HEFT 250"], B), ("HEFT 500 Mpc/h", N["pk"]["HEFT 500"], O), ("S3 250 Mpc/h", N["pk"]["S3 250"], A)):
    for r in rows:
        a.errorbar(r["held"], y + 0.17, xerr=r["held_sd"], fmt="o", mfc="white", mec=col, color=col, ms=6, elinewidth=1, capsize=0)
        a.errorbar(r["free"], y - 0.17, xerr=r["free_sd"], fmt="o", color=col, ms=6, mec="white", elinewidth=1, capsize=0)
        yt.append(y); yl.append(f"{lab}, mock {r['mock']}"); y -= 1
    y -= 0.6
truth(a, False); a.set_yticks(yt); a.set_yticklabels(yl, fontsize=7.5); a.grid(axis="y", visible=False); a.set_xlabel(r"$\Omega_m$")
a.set_title("Phase-marginalised P(k): held (open) vs marginalised, physical prior (filled)")
_p = {r["mock"]: r for r in N["pk"]["HEFT 250"]}
rows = [("P(k), coefficients held", _p[2]["held"], _p[2]["held_sd"], _p[3]["held"], _p[3]["held_sd"], MUTED, "o"), ("P(k), physical prior", _p[2]["free"], _p[2]["free_sd"], _p[3]["free"], _p[3]["free_sd"], MUTED, "o"),
        ("Field, coefficients held", N["truthfree"]["HEFT"]["2"][0]["mean"], N["truthfree"]["HEFT"]["2"][0]["sd"], N["truthfree"]["HEFT"]["3"][0]["mean"], N["truthfree"]["HEFT"]["3"][0]["sd"], B, "s"),
        ("Field, wide prior, $c_1$ = 1", np.mean(N["bm_chains"]["mshb1_s2/2"]["om"][-100:]), np.std(N["bm_chains"]["mshb1_s2/2"]["om"][-100:]), np.mean(N["bm_chains"]["mshb1_s3/2"]["om"][-100:]), np.std(N["bm_chains"]["mshb1_s3/2"]["om"][-100:]), O, "s")]
for i, (lab, m2, s2, m3, s3, col, mk) in enumerate(rows):
    yy = len(rows) - 1 - i
    b.errorbar(m2, yy + 0.14, xerr=s2, fmt=mk, color=col, ms=6.5, mec="white", elinewidth=1.1, capsize=0)
    b.errorbar(m3, yy - 0.14, xerr=s3, fmt=mk, mfc="white", mec=col, color=col, ms=6.5, elinewidth=1.1, capsize=0)
b.set_yticks(range(len(rows))); b.set_yticklabels([r[0] for r in rows][::-1], fontsize=8.5); b.grid(axis="y", visible=False); truth(b, False); b.set_xlabel(r"$\Omega_m$")
b.set_title("HEFT, same data: seed 2 (filled), seed 3 (open)")
save(fig, "compare")

# ---- 6. relaxation: the 256^3 chains and the long-hold S3 chains
fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.8))
for k, col in zip(("c0", "c1", "c2", "c3"), (B, O, A, Y)):
    t = N["c256"][k]; a.plot(t["om"], color=col, lw=1.6, label=f"start {t['start']:.3f}")
truth(a); a.set_title(r"256$^3$ S3, physical prior, hold 30-60"); a.set_xlabel("trajectories since release"); a.set_ylabel(r"$\Omega_m$"); a.legend(loc="center right")
for k, col, lab in (("ms3bph_s5/0", B, "from 0.27, released at 283"), ("ms3bph_s5/2", O, "from 0.41, released at 217")):
    b.plot(N["bm_chains"][k]["om"], color=col, lw=1.4, label=lab)
b.axhline(T, color=INK, lw=1, ls=":", label="truth 0.3175"); b.axhline(0.331, color=MUTED, lw=1, ls="--", label="held-coefficient chains 0.331")
b.set_title(r"128$^3$ S3 seed 5, physical prior, long hold"); b.set_xlabel("trajectories since release"); b.legend(loc="upper right")
save(fig, "relax")
print("figures written")
