"""Figure for P3M_HALO_CORRECTION_DESIGN.md sec 10.11: the 1024^3 lattice against the production 512^3 lattice, like for like (the SAME
HR sim 0 phases and cosmology on both lattices, 1x and 2x force meshes), on P(k), r(k), the FoF mass function, compiled dynamics per
Gpc^3 and peak memory; the production cosmology's 512^3 runs (Quijote fiducial) as grey references, since HR sim 0 is a latin-hypercube
cosmology (Omega_m 0.1755, sigma_8 0.664). Spectra: results/quijote_hr_matched_*.json; haloes: results/pp_hmf_{hr0,fid512}.json;
cost: the run logs' compiled per-chunk times (TIMEREP for convf; the group-5 line, output assembly included, for local) and the
nvidia-smi / RSS samplers of chain_res512.sh. Writes figures/pp_res_compare.png and results/pp_res_compare_cost.json.
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as onp

REPO = Path(__file__).resolve().parents[1]
R = REPO / "results"
LOG = Path("/pscratch/sd/c/cjacobus/hyppm_runs/pp_phase0")
BLK, GRY, BLU, LBL = "#1f1f1f", "#8a8982", "#2a78d6", "#7fb2e8"
# key -> (label, spectra record, HMF record (json, model key), colour, linestyle, per-Gpc^3 geometry)
CFG = {
    "512_1x": ("512$^3$ lattice, 1x mesh (production geometry)", "0_b24_g8_r512_convf_c512_lp2", ("pp_hmf_hr0.json", "hr0r512_base"), BLK, "-",
               dict(chunks=1, C=512, particles=512 ** 3, log="hmf_run_hr0r512_base.log", kind="convf")),
    "512_2x": ("512$^3$ lattice, 2x mesh", "0_b24_g8_r512_mf2_local", ("pp_hmf_hr0.json", "hr0r512_mf2_local"), BLK, "--",
               dict(chunks=8, C=256, particles=512 ** 3, log="hmf_run_hr0r512_mf2_local.log", kind="local")),
    "1024_1x": ("1024$^3$ lattice, 1x mesh", "0_b24_g8_convf_c512_lp2", ("pp_hmf_hr0.json", "hr0_base"), BLU, "-",
                dict(chunks=8, C=512, particles=1024 ** 3, log="hmf_run_hr0r512_base.log", kind="convf", scale=8, host_rss_gib=onp.nan)),   # not sampled: the harness stages 8 x 2 x 2.11 GB of 2LPT windows (34 GB) before the dynamics
    "1024_2x": ("1024$^3$ lattice, 2x mesh (HMF: 24 steps)", "0_b24_g8_mf2_local", ("pp_hmf_hr0.json", "hr0_mf2_np24_local"), BLU, "--",
                dict(chunks=64, C=256, particles=1024 ** 3, log="hmf_run_hr0r512_mf2_local.log", kind="local", scale=8, host_rss_gib=53.0)),   # ps RSS of the HR 2x run, 16:14 (cgroup anon 46 GB)
}
REF = {  # production cosmology references (Quijote fiducial), grey
    "fid_1x": ("fiducial cosmology, 512$^3$, 1x (production)", "fid512_b24_g8_convf_c512_lp2", ("pp_hmf_fid512.json", "fid512_base"), GRY, "-"),
    "fid_2x": ("fiducial cosmology, 512$^3$, 2x", "fid512_b24_g8_mf2_local", ("pp_hmf_fid512.json", "fid512_mf2_local"), GRY, "--"),
}


def spectra(tag):
    p = R / f"quijote_hr_matched_{tag}.json"
    if not p.exists():
        return None
    sh = [s for s in json.load(open(p))["shells"] if s["k_lo"] >= 0.05 - 1e-9]
    if "_r512_" in tag:                  # 512-lattice model vs the TRUNCATED 1024 truth: drop the band on the 512 Nyquist edge (ill-defined there)
        sh = [s for s in sh if s["k_hi"] <= 1.5 + 1e-9]
    return (onp.sqrt([s["k_lo"] * s["k_hi"] for s in sh]), onp.asarray([s["P_ratio_minus_1"] for s in sh]), onp.asarray([s["one_minus_r"] for s in sh]))


def hmf(fn, key):
    p = R / fn
    if not p.exists():
        return None
    J = json.load(open(p))
    truth = J["truth"] if "truth" in J else J["models"].get("hr0_truth")
    rec = J["models"].get(key)
    if rec is None or truth is None:
        return None
    e = onp.asarray(J["meta"]["m_edges"]); m = onp.sqrt(e[:-1] * e[1:])
    d, t = onp.asarray(rec["diff"], float), onp.asarray(truth["diff"], float)
    mp = rec.get("m_p", J["meta"].get("m_p"))
    ok = (t >= 20) & (e[:-1] >= J["meta"]["n_min"] * mp * 0.999)
    return m[ok], d[ok] / t[ok], t[ok], mp


def per_chunk_time(log, kind):
    s = (LOG / log).read_text() if (LOG / log).exists() else ""
    if kind == "convf":
        m = re.findall(r"TIMEREP forward call, compiled: ([\d.]+) s", s)
        return float(m[-1]) if m else None
    m = re.findall(r"group (\d+)/\d+: dynamics ([\d.]+) s per 1 chunks", s)
    m = [float(v) for g, v in m if int(g) > 1]
    return m[-1] if m else None


def sampler_peak(name):
    g = LOG / f"gpu_{name}.log"; r = LOG / f"rss_{name}.log"
    gpu = max([float(x) for x in g.read_text().split() if x.strip()] or [onp.nan]) / 1024 if g.exists() else onp.nan
    rss = max([float(x) for x in r.read_text().split() if x.strip()] or [onp.nan]) / 2 ** 20 if r.exists() else onp.nan
    return gpu, rss


fig, ax = plt.subplots(2, 3, figsize=(19.5, 10.4))
# ---- spectra and HMF
for key, (lab, tag, hm, c, ls) in list(REF.items()) + [(k, v[:5]) for k, v in CFG.items()]:
    thin = key in REF
    sp = spectra(tag)
    kw = dict(color=c, ls=ls, lw=1.2 if thin else 2.0, marker="o" if ls == "-" else "s", ms=3.5 if thin else 4.5, mfc="white" if ls != "-" else c, mew=1.1, label=lab)
    if sp is not None:
        k, dp, omr = sp
        ax[0, 0].plot(k, 100 * dp, **kw); ax[0, 1].plot(k, omr, **kw)
    h = hmf(*hm)
    if h is not None:
        m, r, t, mp = h
        ax[0, 2].plot(m, r, **kw)
        if not thin:
            ax[0, 2].fill_between(m, r - r / onp.sqrt(t), r + r / onp.sqrt(t), color=c, alpha=0.08, lw=0)
ax[0, 0].axhline(0, color="#b5b4ad", lw=0.8); ax[0, 0].set_ylim(-50, 3); ax[0, 0].set_ylabel("P / P$_{\\rm truth}$ $-$ 1  [%]")
ax[0, 0].set_title("power vs the simulation's own truth (same phases)", fontsize=10.5)
ax[0, 1].set_yscale("log"); ax[0, 1].set_ylim(2e-6, 2e-1); ax[0, 1].set_ylabel("1 $-$ r"); ax[0, 1].set_title("phases", fontsize=10.5)
for a in ax[0, :2]:
    a.set_xscale("log"); a.set_xlabel("k  [h/Mpc]")
ax[0, 2].axhline(1, color="#b5b4ad", lw=0.8); ax[0, 2].set_xscale("log"); ax[0, 2].set_ylim(0, 1.3)
ax[0, 2].set_xlabel("FoF mass  [Msun/h]  (b = 0.2; 15-particle floor per lattice; HR: (300 Mpc/h)$^3$)")
ax[0, 2].set_ylabel("dn/dlnM  /  truth"); ax[0, 2].set_title("halo mass function", fontsize=10.5)
ax[0, 0].legend(fontsize=7.8, frameon=False, loc="lower left")
# ---- cost
cost = {}
for key, (lab, tag, hm, c, ls, g) in CFG.items():
    tpc = per_chunk_time(g["log"], g["kind"])
    gpu, rss = sampler_peak(g["log"].replace("hmf_run_", "").replace(".log", ""))
    cost[key] = dict(label=lab, per_chunk_s=tpc, chunks_per_gpc3=g["chunks"], dynamics_s_per_gpc3=None if tpc is None else tpc * g["chunks"],
                     gpu_peak_gib_per_chunk=gpu, host_rss_gib=g["host_rss_gib"] if "host_rss_gib" in g else rss,
                     C=g["C"], particles_per_gpc3=g["particles"], note="per-chunk time and GPU peak measured on the 512-lattice run of the same chunk geometry"
                     if g.get("scale") else "measured")
keys = list(CFG)
x = onp.arange(len(keys)); cols = [CFG[k][3] if CFG[k][4] == "-" else (GRY if CFG[k][3] == BLK else LBL) for k in keys]
hatch = ["" if CFG[k][4] == "-" else "//" for k in keys]
short = ["512$^3$\n1x", "512$^3$\n2x", "1024$^3$\n1x", "1024$^3$\n2x"]
for j, (field, ylab, title, logy) in enumerate([("dynamics_s_per_gpc3", "compiled dynamics  [s per (Gpc/h)$^3$, one A100]", "runtime per Gpc$^3$ (12 steps)", True),
                                                 ("gpu_peak_gib_per_chunk", "GPU peak per chunk  [GiB]", "GPU memory per chunk (the per-GPU footprint)", False),
                                                 ("host_rss_gib", "host RSS peak of the harness  [GiB]", "host memory (harness stages all chunks' 2LPT windows)", False)]):
    a = ax[1, j]
    vals = [cost[k][field] if cost[k][field] is not None else onp.nan for k in keys]
    bars = a.bar(x, vals, color=cols, hatch=hatch, edgecolor="white", width=0.62)
    for b, v, k in zip(bars, vals, keys):
        if onp.isfinite(v):
            a.text(b.get_x() + b.get_width() / 2, v, f"{v:.3g}" + ("\n(" + str(cost[k]["chunks_per_gpc3"]) + " x C = " + str(cost[k]["C"]) + ")" if j == 0 else ""),
                   ha="center", va="bottom", fontsize=8.5)
        elif j == 2:
            a.text(b.get_x() + b.get_width() / 2, 2, "not sampled\n(stages 34 GB\nof 2LPT windows)", ha="center", va="bottom", fontsize=8)
    a.set_xticks(x); a.set_xticklabels(short, fontsize=9); a.set_ylabel(ylab); a.set_title(title, fontsize=10.5)
    if logy:
        a.set_yscale("log"); a.set_ylim(1, 3e3)
for a in ax.ravel():
    a.grid(True, which="major", color="#e6e5df", lw=0.6); a.set_axisbelow(True)
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
fig.suptitle("1024$^3$ vs the production 512$^3$ lattice per (Gpc/h)$^3$: same HR sim 0 phases and cosmology (Omega_m 0.1755, sigma_8 0.664) on both; grey = the production cosmology (Quijote fiducial) at 512$^3$  (2026-10-30)", fontsize=10)
fig.tight_layout()
out = REPO / "figures" / "pp_res_compare.png"
fig.savefig(out, dpi=140)
json.dump(cost, open(R / "pp_res_compare_cost.json", "w"), indent=1)
print("wrote", out); print(json.dumps(cost, indent=1))
