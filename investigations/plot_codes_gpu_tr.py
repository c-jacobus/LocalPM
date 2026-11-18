"""GPU particle-mesh codes alone, dynamics only (2026-11-09, user: "Return to comparing against other codes, without IC generation or
HEFT painting, how do we stand against other GPU codes like pmwd, JaxPM, FlowPM? Show these alone on T(k) r(k) plot with times
forward/grad"). Matched IC: Quijote fiducial #0, 1 Gpc/h, 512^3 particles, z = 0, every code from the same linear field with its own
LPT + time stepping, the same CIC + deconvolution analysis (bench_codes_matched_ic.py). T(k) = sqrt(P / P_Quijote), r(k) = the
cross-correlation with the Quijote field. Timing = N-body only, warm, one A100-80GB, per Gpc^3 (ours: bench_lc_nbody_only_*.json;
the others time their own LPT + steps, which is all they do).
    python plot_codes_gpu_tr.py   -> figures/codes_gpu_T_r_time.{png,pdf}"""
import json
import sys
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from hyppm.plotting import style as ST  # noqa: E402

runs = json.load(open(REPO / "results" / "bench_codes_matched_ic.json"))["runs"]
NB = lambda t: json.load(open(REPO / "results" / f"bench_lc_nbody_only_{t}.json"))
C_OURS, C_PMWD, C_JAX, C_FLOW = ST.SERIES[0], ST.SERIES[1], ST.SERIES[2], ST.SERIES[3]
# tag, label, colour, line style, N-body-only timing (None = the run's own record)
NBo = lambda t, fb: NB(t) if (REPO / "results" / f"bench_lc_nbody_only_{t}.json").exists() else NB(fb)
C_OURS2, C_COLA = ST.SERIES[5], ST.SERIES[3]
# 2026-11-09 (user: "Make 8 steps with in-loop PGD the 1x default, 2x with no PGD and 16 steps. Rebuild the comparison plot vs pmwd JaxPM and
# COLA"): ours = the two new defaults (sweep rows, P3M_VS_PGD sec 10) + the previous default for reference; COLA = FastPM force_mode=cola with
# growth LCDM (its advised setting), timed on ONE CPU node (128 cores), forward only (no gradient in a CPU COLA code).
SPEC = [("sweep_np8_mf1_pgdon", "ours 1x, 8 steps + in-loop PGD (default)", C_OURS, "-", NB("sweep_np8_mf1_pgdon")),
        ("sweep_np16_mf2_pgdoff", "ours 2x mesh, 16 steps (default)", C_OURS2, "-", NB("sweep_np16_mf2_pgdoff")),
        ("ours_prod_convf_c512", "ours 1x, 12 steps (previous default)", ST.tint(C_OURS, 0.45), ":", NBo("c256_convf_mf1_pgdoff", "c256_convf_mf1")),
        ("pmwd_m1_n16_nojit", "pmwd 1x, 16 steps", C_PMWD, "-", None),
        ("pmwd_m1_n63", "pmwd 1x, 63 steps", C_PMWD, "--", None),
        ("jaxpm_n16", "JaxPM 1x, 16 steps", C_JAX, "-", None),
        ("jaxpm_n64", "JaxPM 1x, 64 steps", C_JAX, "--", None),
        ("fastpm_cola_b1_n16_lcdm", "COLA (FastPM) 1x, 16 steps [CPU node]", C_COLA, "-", None),
        ("fastpm_cola_b2_n10_lcdm", "COLA (FastPM) 2x, 10 steps [CPU node]", C_COLA, "--", None)]
SPEC = [s for s in SPEC if s[0] in runs]


def timing(tag, nb):
    if nb is not None:
        return nb["per_gpc3_forward"], nb["per_gpc3_gradient"]
    r = runs[tag]
    return r["t_forward"], r.get("t_grad")


ST.use_prd_style(0.85)
fig = plt.figure(figsize=(14.2, 6.6))
gs = fig.add_gridspec(2, 2, width_ratios=(1.25, 1.0), height_ratios=(1.0, 1.0), hspace=0.07, wspace=0.62)
a1, a2, a3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])
for tag, lab, col, ls, _nb in SPEC:
    sh = onp.asarray(runs[tag]["shells"])
    k, p1, omr = sh[:, 0], sh[:, 1], sh[:, 2]
    lw = 1.9 if ls == "-" else 1.5
    a1.plot(k, onp.sqrt(1.0 + p1), color=col, ls=ls, lw=lw, label=lab)
    a2.plot(k, 1.0 - omr, color=col, ls=ls, lw=lw)
a1.axhline(1.0, color=ST.MUTED, lw=0.8)
a1.axhspan(0.99, 1.01, color=ST.tint(ST.MUTED, 0.12), lw=0, zorder=0)
a1.set_ylim(0.55, 1.03); a1.set_ylabel(r"$T(k) = \sqrt{P/P_\mathrm{Quijote}}$")
a2.axhline(1.0, color=ST.MUTED, lw=0.8)
a2.set_ylim(0.88, 1.005); a2.set_ylabel(r"$r(k)$ with Quijote")
for a in (a1, a2):
    a.set_xscale("log"); a.set_xlim(0.01, 1.6)
a1.tick_params(labelbottom=False)
a2.set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
a1.legend(loc="lower left", fontsize=7.2, ncol=2, framealpha=0.9)
a1.set_title(r"Matched IC: Quijote fid. #0, 1 Gpc$/h$, $512^3$, $z = 0$", fontsize=11)

y = onp.arange(len(SPEC))[::-1]
xmax = 0.0
for yi, (tag, lab, col, ls, nb) in zip(y, SPEC):
    tf, tg = timing(tag, nb)
    a3.barh(yi + 0.19, tf, height=0.36, color=col, edgecolor="white", linewidth=1.0)
    a3.text(tf + 0.8, yi + 0.19, f"{tf:.1f} s", va="center", fontsize=8.3, color=ST.INK)
    if tg is not None:
        a3.barh(yi - 0.19, tg, height=0.36, color=ST.tint(col, 0.45), edgecolor="white", linewidth=1.0)
        a3.text(tg + 0.8, yi - 0.19, f"{tg:.1f} s", va="center", fontsize=8.3, color=ST.MUTED)
        xmax = max(xmax, tg)
    else:
        why = ("no gradient (CPU code); 1 CPU node, 128 cores" if tag.startswith("fastpm") else
               runs[tag].get("grad_note") or "gradient does not fit one A100-80GB")
        a3.text(0.8, yi - 0.19, why, va="center", fontsize=8.0, color=ST.MUTED, style="italic")
    xmax = max(xmax, tf)
a3.set_yticks(y); a3.set_yticklabels([s[1].replace(" (", "\n(").replace(" [", "\n[") for s in SPEC], fontsize=8.2)
a3.set_xlim(0, 1.25 * xmax)
a3.set_xlabel(r"s per Gpc$^3$, N-body only, warm")
a3.set_ylim(-0.75, len(SPEC) - 0.35)
a3.set_title("forward (dark), gradient incl. forward (light)", fontsize=11)
a3.tick_params(axis="y", length=0)
fig.text(0.125, -0.115, "N-body only: no IC synthesis, no tracer painting. ours = 2LPT start (a = 0.1) + B_k precompute + BullFrog steps + lightcone crossing on 8 open\n"
         "C = 256 + 32 chunks per Gpc$^3$ (each evolves 1.95x its core's particles), gradient = forward + reversible adjoint; 1x default = convf + the FUSED in-loop PGD\n"
         "(g 0.6 on steps 5-8), 2x default = pyramid short range, no PGD; fields from one C = 512 + 24 chunk. pmwd / JaxPM: own 2LPT + steps, periodic box (pmwd\n"
         "from a = 1/64, JaxPM from 0.1), gradient = reverse mode (JaxPM 0.1.6: 1.16 kB / particle, does not fit). COLA: FastPM force_mode = cola, growth LCDM, one\n"
         "128-core CPU node (forward only). FlowPM 0.1.1 does not run 512$^3$ on one A100-80GB (OOM after three local patches). Same analysis for every field.",
         fontsize=7.3, color=ST.MUTED, va="bottom")
(REPO / "figures").mkdir(exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(REPO / "figures" / f"codes_gpu_T_r_time.{ext}", dpi=170, bbox_inches="tight")
print("wrote figures/codes_gpu_T_r_time.{png,pdf}:", [s[0] for s in SPEC])
