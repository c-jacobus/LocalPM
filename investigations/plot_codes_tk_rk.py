"""T(k) and r(k) of our forward model vs the competing codes at MATCHED resolution (2026-11-18, user: "generate a similar figure 2x1 panels
showing T(k) and r(k) vs the competing models at matched resolution. Make our curves red and all other shades of grey, label on-curve. use
cached data on this if able").

Box: Quijote fiducial #0, 512^3 particles in 1 Gpc/h, z = 0, every code from the SAME linear field (the box's own phases; the matched-IC
benchmark of CODE_AUDIT_2026-11-02.md), every code with 512^3 particles and a 1x (512^3) force mesh. Truth: the Gadget-III snapshot, CIC on
512^3 with the window divided out; every field through the same deposit + window removal. Cached fields: /global/cfs/cdirs/nyx/
cjacobus_bench_codes/delta_*.npy (bench_codes_matched_ic.py); ours = the upgraded forward (QH_PHYS=diffpm, 1x / 8 steps from 2LPT at a = 0.1,
convf, open tiles) through quijote_hr_matched_forward.py on the same box (fid512); DISCO-DJ re-run with DJ_SAVE_DELTA=1 (bench_discodj_matched.py).
P and the cross power summed per k bin first, then the ratios.
    python plot_codes_tk_rk.py   -> figures/codes_Tk_rk_matched.{pdf,png}, results/codes_tk_rk_matched.npz

PLOT_TIMES=combined (2026-11-24 .. 26) -> code-comp/codes_Tk_rk_matched_times_combined.{pdf,png} + results/codes_times_combined.json:
  top     T(k) / r(k) of every code incl. Gadget-4 / RAMSES on the uniform 512^3 box (their z = 0 snapshots, _nbody.npz); r(k) labelled on the right
  middle  cost per 1 Gpc^3/h^3 at 512^3 (forward / gradient; GPU-s left axis, CPU node-s right axis, same scale)
  lower   the R = 5 Gpc/h light cone, FORWARD, uniform 512 vs nested 256 -> 2048 per code (GPU-h / CPU node-h). Sources, newest first:
          ours uniform = the production C = 512 tile per distance class (forward-only program, coarse long-range source when its record
          exists, IC-free, BFC) summed over the 720 tiles within 5 Gpc/h; ours nested = the fastest measured configuration per tier
          (onion_timing_full_tier<i>_<tag>.json, the graded layout first); DISCO-DJ / pmwd / JaxPM = REAL runs over the same tiles
          (bench_codes_sphere.py -> results/bench_codes_sphere_r5.json); Gadget-4 / RAMSES uniform = measured 512^3 box x volume, nested = the
          per-tier 256^3 runs (tier_cost_ics.py, slurm/tier_cost_cpu.sbatch) x the nested particle counts; sCOLA = the paper's rates (not run,
          dashed range); FastPM = its measured box x volume. Hatched = extrapolated; every choice is in CODE_AUDIT_2026-11-02.md addenda 11-24 .. 26."""
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CD = Path("/global/cfs/cdirs/nyx/cjacobus_bench_codes")
TRUTH = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_realphase_wholebox_compare/quijote_true_delta_deconv_res512_z0.npy")
OURS = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_hr_matched/fid512/delta_model_b16_g16_np8_convf_lp2_dpm_512.npy")
BOX, N = 1000.0, 512
# (label, file, grey level or None for ours, meta key for the step count)
# (label, file, grey level or None for ours, line style). 2026-11-18 (user): GPU codes only; each competitor dashed, the dash LONGER the better its
# phases (1 - r at k = 0.3: DISCO-DJ 1.2e-3 < JaxPM 1.3e-3 < pmwd 2.7e-3)
CODES = [("Ours (8)", OURS, None, "-"),
         ("DISCO-DJ (8)", CD / "delta_discodj_m1_n8.npy", 0.15, (0, (9, 3))),
         ("JaxPM (64)", CD / "delta_jaxpm_n64.npy", 0.35, (0, (4.5, 2.5))),
         ("pmwd (16)", CD / "delta_pmwd_m1_n16_nojit.npy", 0.50, (0, (1.6, 1.8)))]
# Run times (2026-11-18, user: "Make sure to gather times for all of these and record them"), on ONE basis: forward = one full forward of the
# 1 Gpc/h box; gradient = forward + adjoint (one gradient evaluation from scratch, as jax.vjp times it). Sources: each code's own record
# (meta_*.json next to the cached field, written when it ran); ours = the production C = 512 open tile (= the 1 Gpc/h box, B 16 / G 8, full
# model INCLUDING the FFT-free IC stage and its gradient), bench_lc_chunk512_full_diffpm_n512_c512_mf1_none.json, forward + backward.
# 2026-11-19 (user: "Always compare like-like without IC generations"): ours = the same tile WITHOUT the IC stage (BENCH_NOIC=1: the ICs
# made once outside the timed calls, forward(ic=) / grad_through(ic_adjoint=False)) on the BFC pool the other codes ran on (LH_ALLOC=bfc;
# the earlier record was on the platform allocator, +25% gradient): 2.41 / 4.88 s fwd / bwd. The other codes start from the given linear
# field (no IC generation); their forward includes their own FFT 2LPT from it (pmwd 0.09 s, JaxPM 0.39 s measured: <= 2.5%).
# 2026-11-28: re-measured with LH_CT_GPU + the resident layout (DIFFPM_DESIGN.md 21.2; long range as is): 2.51 / 3.41 s (was 2.41 / 4.88)
TIMES_SRC = {"Ours (8)": ("bench", REPO / "results" / "bench_lc_chunk512_full_diffpm_n512_c512_mf1_none_bfc_noic_1128r0.json"),
             "DISCO-DJ (8)": ("meta", CD / "meta_discodj_m1_n8.json"),
             "pmwd (16)": ("meta", CD / "meta_pmwd_m1_n16_nojit.json"),
             "FastPM (16)": ("meta", CD / "meta_fastpm_b1_n16.json"),
             "JaxPM (64)": ("meta", CD / "meta_jaxpm_n64.json"),
             "COLA (20, BORG-like)": ("meta", CD / "meta_fastpm_cola_b1_n20_z69.json"),
             "map2map": ("meta", CD / "meta_map2map_zdep.json"),
             "LNCA": ("meta", CD / "meta_lnca_apex_20260806.json")}

# ---- variants (2026-11-18, user: "Run a similar plot for a 2x mesh and on 256 2x"): PLOT_VAR = 512_1x (default, above) | 512_2x | 256_2x.
# 2x mesh: ours 2x / 16 (production default at 2x), DISCO-DJ 2x / 16, pmwd 2x / 16, JaxPM 2x / 64 (its 1x step count). 256^3: the shared field
# EXACTLY truncated to 256^3 for every code; truth = the 512^3 truth truncated to 256^3 (quijote_hr_matched/fid256/delta_true_256.npy).
# Ours' times: the production tile records of DIFFPM_DESIGN.md 7.3 (fastest tile), forward and forward + backward, per Gpc^3.
VAR = __import__("os").environ.get("PLOT_VAR", "512_1x")
VSUF = "" if VAR == "512_1x" else f"_{VAR}"
OURS_COST = ("bench", REPO / "results" / "bench_lc_chunk512_full_diffpm_n512_c512_mf1_none_bfc_noic_1128r0.json", 1.0)
CORNER = r"$z = 0$, $512^3$ particles" + "\n" + r"$1\times$ mesh ($512^3$), 1 Gpc$/h$"
if VAR == "512_2x":
    HM = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_hr_matched/fid512")
    CODES = [("Ours (16)", HM / "delta_model_b16_g16_mf2_np16_convf_lp2_dpm_512.npy", None, "-"),
             ("DISCO-DJ (16)", CD / "delta_discodj_m2_n16.npy", 0.15, (0, (9, 3))),
             ("JaxPM (64)", CD / "delta_jaxpm_m2_n64.npy", 0.35, (0, (4.5, 2.5))),
             ("pmwd (16)", CD / "delta_pmwd_m2_n16_nojit.npy", 0.50, (0, (1.6, 1.8)))]
    TIMES_SRC = {"DISCO-DJ (16)": ("meta", CD / "meta_discodj_m2_n16.json"), "JaxPM (64)": ("meta", CD / "meta_jaxpm_m2_n64.json"),
                 "pmwd (16)": ("meta", CD / "meta_pmwd_m2_n16_nojit.json")}
    OURS_COST = ("bench", REPO / "results" / "bench_lc_chunk256_full_diffpm_n512_c256_mf2_none.json", 0.125)
    CORNER = r"$z = 0$, $512^3$ particles" + "\n" + r"$2\times$ mesh ($1024^3$), 1 Gpc$/h$"
elif VAR == "256_2x":
    N = 256
    TRUTH = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_hr_matched/fid256/delta_true_256.npy")
    HM = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_hr_matched/fid256")
    CODES = [("Ours (16)", HM / "delta_model_b8_g8_r256_mf2_np16_convf_c128_lp2_dpm_256.npy", None, "-"),
             ("DISCO-DJ (16)", Path("/pscratch/sd/c/cjacobus/hyppm_runs/diffpm_ideas/res256/pos_discodj_mf2_n16_r256.npy"), 0.15, (0, (9, 3))),
             ("JaxPM (64)", CD / "delta_jaxpm_m2_n64_r256.npy", 0.35, (0, (4.5, 2.5))),
             ("pmwd (16)", CD / "delta_pmwd_m2_n16_nojit_r256.npy", 0.50, (0, (1.6, 1.8)))]
    TIMES_SRC = {"DISCO-DJ (16)": ("res", REPO / "results" / "bench_discodj_matched_mf2_n16_r256.json"),
                 "JaxPM (64)": ("meta", CD / "meta_jaxpm_m2_n64_r256.json"), "pmwd (16)": ("meta", CD / "meta_pmwd_m2_n16_nojit_r256.json")}
    OURS_COST = ("bench", REPO / "results" / "bench_lc_chunk256_full_diffpm_n256_c256_mf2_none.json", 1.0)
    CORNER = r"$z = 0$, $256^3$ particles" + "\n" + r"$2\times$ mesh ($512^3$), 1 Gpc$/h$"
# 2026-11-24 (combined figure): the N-body codes on the SAME box at matched resolution (uniform 512^3 particles, same 2LPT state at a = 0.1 as
# zoom_suite.py; one CPU node each, slurm/codes_uniform512_{gadget4,ramses}_cpu.sbatch) -- z = 0 particle positions, CIC + window removal here.
COMBINED = __import__("os").environ.get("PLOT_TIMES") == "combined"
NBODY = [("RAMSES (AMR)", Path("/pscratch/sd/c/cjacobus/hyppm_runs/zoom_suite/pos_ramses_uniform512.npy"), 0.62, (0, (6, 1.5, 1.2, 1.5))),
         ("Gadget-4 (TreePM)", Path("/pscratch/sd/c/cjacobus/hyppm_runs/zoom_suite/pos_gadget4_uniform512.npy"), 0.0, (0, (3, 1.2)))]
if COMBINED and VAR == "512_1x":
    CODES = CODES + [c for c in NBODY if c[1].exists()]
NOT_RUN = {}
if VAR == "512_2x":                                              # 2026-11-18: JaxPM's 2x / 512^3 FORWARD asks 70 GiB (RESOURCE_EXHAUSTED) on one A100-80GB
    NOT_RUN["JaxPM (64)"] = "forward OOM on one A100"
if VAR in ("512_2x", "256_2x"):                                  # pmwd's own 2x-mesh path gives an invalid field (+14..19% low-k power, 1 - r 1e-2 at
    NOT_RUN["pmwd (16)"] = "2x field invalid, excluded"          # k < 0.03; CODE_AUDIT 2026-11-02 "invalid ... its own 2x path"; re-checked 2026-11-18)
if VAR != "512_1x":
    TIMES_SRC = {CODES[0][0]: OURS_COST[:2], **TIMES_SRC}
EDGES = np.geomspace(2 * np.pi / BOX * 0.99, np.pi * N / BOX, 56)


def gather_times():
    out = {}
    for lab, (kind, f) in TIMES_SRC.items():
        if not f.exists():
            out[lab] = dict(missing=str(f)); continue
        r = json.load(open(f))
        if kind == "res":                                       # a results/ record (t_forward, t_grad, gpu)
            out[lab] = dict(t_forward=r.get("t_forward"), t_gradient=r.get("t_grad"), hardware=r.get("gpu"), source=str(f),
                            note=str(r.get("grad_error") or ""))
            continue
        if kind == "bench":
            vol = OURS_COST[2] if lab == CODES[0][0] else 1.0
            tf, tb = r["t_forward_warm"] / vol, r["t_gradient_warm"] / vol
            out[lab] = dict(t_forward=tf, t_gradient=tf + tb, hardware=r.get("gpu", "A100"), source=str(f),
                            note="production C = 512 open tile (the whole 1 Gpc/h box), IC stage excluded, BFC pool; gradient = forward + backward")
        else:
            hw = r.get("hardware") or r.get("gpu")
            out[lab] = dict(t_forward=r.get("t_forward"), t_gradient=r.get("t_grad"), hardware=hw, source=str(f),
                            note="; ".join(str(r[k]) for k in ("t_forward_note", "t_grad_note", "t_note", "grad_error", "patch") if r.get(k)))
            if lab.startswith("JaxPM") and out[lab]["t_gradient"] is None and VAR == "512_1x":
                # user, 2026-11-18: "Show 16 / 60*" -- the 512^3 gradient does not fit one A100-80GB (348 GiB requested, 1.16 kB / particle;
                # bench_mosaic_time_jaxpm_n16_T512.json); ESTIMATE = the measured 256^3 64-step gradient (bench_mosaic_time_jaxpm_n64_T256.json,
                # 7.37 s) x 8 particles. Not a measurement: flagged with * in the figure, the note lives elsewhere.
                g256 = json.load(open(REPO / "results" / "bench_mosaic_time_jaxpm_n64_T256.json"))["t_tile_grad_warm"]
                out[lab]["t_gradient_estimate"] = 8.0 * g256
                out[lab]["note"] = (out[lab]["note"] + "; " if out[lab]["note"] else "") + \
                    f"gradient does not fit one A100-80GB at 512^3 (348 GiB); t_gradient_estimate = 8 x the 256^3 gradient ({g256:.2f} s), not measured"
            if (hw or "").lower().startswith(("1 perlmutter cpu", "cpu")) or r.get("gpu") == "cpu":
                out[lab]["note"] = (out[lab]["note"] + "; " if out[lab]["note"] else "") + "CPU node (2 x 64-core Milan); FastPM has no adjoint"
    (REPO / "results" / f"codes_times_matched{VSUF}.json").write_text(json.dumps(out, indent=1))
    return out


def tlab(t):
    """compact time string for the on-curve labels"""
    if t.get("t_forward") is None:
        return ""
    f = lambda v: f"{v:.2g}" if v < 10 else f"{v:.0f}"
    cpu = "CPU" in (t.get("note") or "") or "cpu" in str(t.get("hardware")).lower()
    oom = any(w in (t.get("note") or "").lower() for w in ("out of memory", "resource_exhausted"))
    g = (f" / {f(t['t_gradient'])}" if t.get("t_gradient") else
         (f" / {round(t['t_gradient_estimate'], -1):.0f}*" if t.get("t_gradient_estimate") else (" / OOM" if oom else "")))
    if g == " / OOM":
        return f"{f(t['t_forward'])} s / OOM" + (" (CPU)" if cpu else "")
    return f"{f(t['t_forward'])}" + g + " s" + (" (CPU)" if cpu else "")


EDGES = np.geomspace(2 * np.pi / BOX * 0.99, np.pi * N / BOX, 56)


def kgrid():
    k1 = 2 * np.pi * np.fft.fftfreq(N, BOX / N)
    kz = 2 * np.pi * np.fft.rfftfreq(N, BOX / N)
    K = np.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2).astype(np.float32)
    w = np.full(K.shape, 2.0, np.float32)
    w[..., 0] = 1.0
    w[..., -1] = 1.0
    return K, w


def spectra(codes=None, tag=""):
    codes = CODES if codes is None else codes
    K, w = kgrid()
    idx = np.digitize(K, EDGES) - 1
    ok = (K > 0) & (idx >= 0) & (idx < len(EDGES) - 1)
    idx, wk, Kk = idx[ok], w[ok], K[ok]
    nb = len(EDGES) - 1
    cnt = np.bincount(idx, wk, nb)
    g = cnt > 0
    kc = np.bincount(idx, wk * Kk, nb)[g] / cnt[g]
    T = np.fft.rfftn(np.load(TRUTH).astype(np.float64))[ok]
    pt = np.bincount(idx, wk * abs(T) ** 2, nb)[g]
    out, meta = dict(k=kc), {}
    for lab, f, _, _ in codes:
        if lab in NOT_RUN:                                          # listed in the legend, never plotted
            continue
        if not f.exists():
            print("missing", f); continue
        if f.name.startswith("pos_"):                             # particle positions (DISCO-DJ at 256^3): CIC on N^3, window divided out
            import borglike_manticore as BLM
            d = BLM.cic_deconv(np.load(f).astype(np.float64).reshape(-1, 3) % BOX, N)
        else:
            d = np.load(f).astype(np.float64)
        s = d.std()
        meta[lab] = dict(file=str(f), sigma=float(s), skew=float(((d - d.mean()) ** 3).mean() / s ** 3), max=float(d.max()))
        A = np.fft.rfftn(d)[ok]
        pa = np.bincount(idx, wk * abs(A) ** 2, nb)[g]
        x = np.bincount(idx, wk * (A * T.conj()).real, nb)[g]
        out[lab + "|T"], out[lab + "|r"] = np.sqrt(pa / pt) - 1, x / np.sqrt(pa * pt)
        print(f"{lab:24s} sigma {s:.3f} skew {meta[lab]['skew']:+.1f}", flush=True)
    np.savez(REPO / "results" / f"codes_tk_rk_matched{VSUF}{tag}.npz", **out)
    (REPO / "results" / f"codes_tk_rk_matched{VSUF}{tag}.json").write_text(json.dumps(meta, indent=1))
    return out


def label_on_curves(ax, items, xlab, ylim, min_dy):
    """direct labels in the panel's right margin: each at its curve's value at the right edge (k = xlab, clipped into the axes), spread
    vertically by at least min_dy (data units), with a thin leader line from the curve end to the label."""
    from matplotlib.transforms import blended_transform_factory
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    pts = []
    for lab, k, y, col, fs, ls in items:
        m = k <= xlab
        ye = float(np.clip(y[m][-1], ylim[0] + 0.3 * min_dy, ylim[1] - 0.3 * min_dy))
        pts.append([ye, ye, lab, col, fs, ls])
    pts.sort(key=lambda p: p[0])
    for it in range(200):                                            # relax: no two labels closer than min_dy, inside the axes
        moved = False
        for i in range(1, len(pts)):
            d = pts[i][1] - pts[i - 1][1]
            if d < min_dy:
                sh = 0.5 * (min_dy - d)
                pts[i][1] += sh; pts[i - 1][1] -= sh; moved = True
        lo, hi = ylim[0] + 0.5 * min_dy, ylim[1] - 0.5 * min_dy
        if pts[0][1] < lo:
            off = lo - pts[0][1]
            for p in pts: p[1] += off
        if pts[-1][1] > hi:
            off = pts[-1][1] - hi
            for p in pts: p[1] -= off
        if not moved:
            break
    for ye, yl, lab, col, fs, ls in pts:
        ax.plot([1.0, 1.04, 1.10], [ye, ye, yl], transform=tr, color=col, lw=1.1, ls=ls, clip_on=False)
        ax.text(1.12, yl, lab, transform=tr, color=col, fontsize=fs, ha="left", va="center", clip_on=False)


def plot(S, times_panel=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Computer Modern Roman", "DejaVu Serif"],
                         "mathtext.fontset": "cm", "axes.labelsize": 14, "axes.titlesize": 14, "legend.fontsize": 11,
                         "xtick.labelsize": 12, "ytick.labelsize": 12, "xtick.direction": "in", "ytick.direction": "in",
                         "xtick.top": True, "ytick.right": True, "axes.linewidth": 1.2})
    RED = "#c8102e"
    if times_panel == "combined":                               # 2026-11-24: T / r on top, the 1 Gpc/h box costs, the 10 Gpc/h graded lightcone costs
        from hyppm.plotting.style import prd_rc                 # Computer Modern (the project's figure rule since 2026-11-19)
        plt.rcParams.update(prd_rc())
        plt.rcParams.update({"axes.labelsize": 14, "axes.titlesize": 14, "legend.fontsize": 11, "xtick.labelsize": 12, "ytick.labelsize": 12,
                             "xtick.top": True, "ytick.right": True, "axes.linewidth": 1.2})
        fig = plt.figure(figsize=(10.0, 12.0), dpi=300)
        gs = fig.add_gridspec(3, 2, height_ratios=(5.2, 3.0, 3.0), wspace=0.10, hspace=0.40)
        a1, a2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    elif times_panel:                                           # the T / r panels on top, the per-volume times underneath (added below)
        fig = plt.figure(figsize=(10.0, 8.4), dpi=300)
        gs = fig.add_gridspec(2, 2, height_ratios=(4.6, 3.0), wspace=0.36, hspace=0.36)
        a1, a2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    else:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.0, 4.6), dpi=300, gridspec_kw=dict(wspace=0.36))
    k = S["k"]
    XL = (1e-2, 1.0)
    LIM = {"T": ((-0.20, 0.03), [-0.15, -0.10, -0.05, 0.0]), "r": ((0.955, 1.003), [0.96, 0.97, 0.98, 0.99, 1.0])}
    if VAR != "512_1x":                                          # ranges from the data; no tick within 6% of the bottom edge (corner labels)
        from matplotlib.ticker import MaxNLocator
        m = k <= XL[1]
        for key in ("T", "r"):
            ys = [S[f"{c[0]}|{key}"][m] for c in CODES if f"{c[0]}|{key}" in S.files]
            lo, hi = min(y.min() for y in ys), max(y.max() for y in ys)
            if key == "T":
                span = max(hi, 0.0) - lo
                ylo, yhi = lo - 0.12 * span, max(hi, 0.0) + 0.12 * span
            else:
                span = 1.0 - lo
                ylo, yhi = lo - 0.12 * span, 1.0 + 0.06 * span
            ticks = [t for t in MaxNLocator(5).tick_values(ylo, yhi) if ylo + 0.06 * (yhi - ylo) <= t <= yhi]
            LIM[key] = ((ylo, yhi), ticks)
    for ax, key, ylim, refs, ylab, yt in ((a1, "T", LIM["T"][0], (0.0, 0.01, -0.01),
                                             r"$\Delta T/T \equiv \sqrt{P_{\mathrm{model}}(k)\,/\,P_{\mathrm{Quijote}}(k)}\,-\,1$",
                                             LIM["T"][1]),
                                            (a2, "r", LIM["r"][0], (1.0, 0.99), r"$r(k) \equiv P_{\times}(k)\,/\,\sqrt{P_{\mathrm{Quijote}}(k)\,P_{\mathrm{model}}(k)}$",
                                             LIM["r"][1])):
        items = []
        TM = gather_times()
        for lab, f, grey, ls in CODES[::-1]:                         # ours drawn last (on top)
            if f"{lab}|{key}" not in S.files:
                continue
            y = S[f"{lab}|{key}"]
            col = RED if grey is None else str(grey)
            ax.semilogx(k, y, color=col, ls=ls, lw=2.6 if grey is None else 1.7, zorder=5 if grey is None else 3)
            tl = tlab(TM.get(lab, {}))
            if COMBINED and lab in dict((c[0], 1) for c in NBODY):
                nb_ = json.load(open(REPO / "results" / "codes_times_nbody_reference.json")).get(lab.split(" (")[0], {}) \
                    if (REPO / "results" / "codes_times_nbody_reference.json").exists() else {}
                tl = (f"{nb_['node_s'] / 3600:.1f} node-h (CPU)" + ("*" if nb_.get("est") else "")) if nb_.get("node_s") else "CPU"
            items.append((lab + (f", {tl}" if tl else ""), k, y, col, 9.5 if grey is None else 8.5, ls))
        for v in refs:
            ax.axhline(v, color="k" if v in (0.0, 1.0) else "grey", ls="-" if v in (0.0, 1.0) else "--",
                       alpha=0.35 if v in (0.0, 1.0) else 0.6, lw=0.8 if v in (0.0, 1.0) else 0.6)
        ax.set_xlim(XL); ax.set_ylim(ylim); ax.set_yticks(yt); ax.set_xticks([1e-2, 1e-1, 1e0])
        ax.set_box_aspect(1)
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.set_xlabel(r"$k \quad [h\,\mathrm{Mpc}^{-1}]$")
        ax.set_ylabel(ylab)
        if key == "r" and times_panel == "combined":             # 2026-11-26 (user): the r(k) label and tick labels on the panel's right side
            ax.yaxis.set_label_position("right")
            ax.tick_params(axis="y", which="both", labelleft=False, labelright=True)
        if key == "r":                                           # the legend: bottom left of the r(k) panel (user, 2026-11-18)
            from matplotlib.lines import Line2D
            order = [it for lab0, *_ in CODES for it in items if it[0].startswith(lab0)]
            hs = [Line2D([0], [0], color=it[3], ls=it[5], lw=2.6 if it[3] == RED else 1.7) for it in order]
            labs = [it[0] for it in order]
            for c in CODES:                                       # a code that could not run at all: listed, no curve
                if f"{c[0]}|{key}" not in S.files and c[0] in NOT_RUN:
                    hs.append(Line2D([0], [0], color=str(c[2]), ls=c[3], lw=1.7, alpha=0.35)); labs.append(f"{c[0]}, {NOT_RUN[c[0]]}")
            leg = ax.legend(hs, labs, loc="lower left", frameon=False, fontsize=9, handlelength=3.2,
                            title="Codes (steps), forward / gradient", title_fontsize=9.5)
            leg._legend_box.align = "left"
    a1.set_title("Density power spectrum", loc="left", fontsize=11)
    a1.text(0.04, 0.04, CORNER + "\n" + "times: one A100-80GB, ICs excluded", transform=a1.transAxes, ha="left", va="bottom",
            fontsize=10, linespacing=1.4)
    a2.set_title("Density cross correlation", loc="left", fontsize=11)
    suf, odir = VSUF, REPO / "figures"
    if times_panel == "combined":
        times_axes_combined(fig, a1, a2, gs, plt, RED)
        suf, odir = VSUF + "_times_combined", REPO / "code-comp"
    elif times_panel:
        times_axes(fig, a1, a2, gs, plt, RED)
        suf, odir = VSUF + "_times_1gpc", REPO / "code-comp"     # code-comparison figures live in code-comp/ (user, 2026-11-19)
    for ext in ("pdf", "png"):
        plt.savefig(odir / f"codes_Tk_rk_matched{suf}.{ext}", bbox_inches="tight", pad_inches=0.03, dpi=300)
    print("saved", odir / f"codes_Tk_rk_matched{suf}.{{pdf,png}}")


# ---- the per-volume cost panel (2026-11-19, user: "a wide panel aligned underneath showing vertical bars for the times per DESI NGC volume ...";
# then "Use the times from the 5 Gpc cube accounting for aperiodic tiling ... put CPU-h on the same axis in the same panel, label CPU on the bars";
# then "use these numbers and adjust the others to be scaled accordingly and relabeled as 1 Gpc. Always compare like-like without IC generations").
# Per 1 Gpc^3/h^3, in seconds. GPU codes: the 5 Gpc/h cube's GPU-s with each code's aperiodic tiling (results/cube5_extrapolation.json, 512 / Gpc
# 1x: periodic codes core + 125 Mpc/h buffer at their largest tile per A100-80GB, + large-scale correction; their CPU global IC stage NOT
# included) / 125 Gpc^3. Ours: the C = 512 open tile IS 1 Gpc^3 of core (its B = 16 buffer included in the tile), WITHOUT the IC stage, BFC
# pool (gather_times). CPU codes (FastPM, COLA: MPI, one periodic 1 Gpc/h box, no tiling, no adjoint): node-seconds on one Perlmutter CPU node;
# their srun wall includes the IC read + 2LPT + snapshot write (not separable).
def times_axes(fig, a1, a2, gs, plt, RED):
    import matplotlib.colors as mc
    from matplotlib.patches import Patch
    assert VAR == "512_1x", "the per-volume panel uses the 512 / Gpc 1x cube accounting"
    TM = gather_times()
    cube = {r["code"]: r for r in json.load(open(REPO / "results" / "cube5_extrapolation.json"))["table"] if r["config"] == "512_1x"}
    fig.canvas.draw()                                            # the square panels' final positions (box aspect applied)
    p1, p2 = a1.get_position(), a2.get_position()
    pb = gs[1, :].get_position(fig)
    ax = fig.add_axes([p1.x0, pb.y0, p2.x1 - p1.x0, pb.height])
    tint = lambda c, f: mc.to_hex([1 - f * (1 - v) for v in mc.to_rgb(c)])
    fmt = lambda v: f"{v:#.2g}" if v < 10 else f"{v:.0f}"
    sc = 3600.0 / 125.0                                          # cube GPU-h -> GPU-s per Gpc^3
    bars = []
    for lab, f, g, ls in CODES:
        if g is None:                                            # ours: the tile record itself (1 Gpc^3 of core)
            bars.append((lab, RED, TM[lab]["t_forward"], TM[lab]["t_gradient"], False))
        else:
            bars.append((lab, str(g), cube[lab]["fwd_gpu_h"] * sc, cube[lab]["grad_gpu_h"] * sc, False))
    for lab, grey in (("FastPM (16)", "0.35"), ("COLA (20, BORG-like)", "0.6")):
        bars.append((lab, grey, TM[lab]["t_forward"], None, True))
    W = 0.36
    xs = []
    for i, (lab, col, f_, g_, cpu) in enumerate(bars):
        x = i + (0.5 if cpu else 0.0)                           # a gap before the CPU codes
        xs.append(x)
        for dx, v, kind in (((0.0, f_, "f"),) if cpu else ((-W / 2, f_, "f"), (W / 2, g_, "g"))):
            if v is None:
                continue
            ax.bar(x + dx, v, W, color=tint(col, 0.45) if kind == "f" else col, edgecolor=col, lw=1.0, zorder=3)
            ax.text(x + dx, v * 1.12, fmt(v), ha="center", va="bottom", fontsize=8, color=RED if col == RED else "0.2")
            if cpu:
                ax.text(x + dx, 0.75, "CPU", ha="center", va="bottom", fontsize=8.5, color="0.15", fontweight="bold", zorder=4)
    ax.set_yscale("log"); ax.set_ylim(0.5, 2000.0)
    ax.set_xticks(xs)
    ax.set_xticklabels([lab.replace(", BORG-like", "") for lab, *_ in bars], fontsize=10)
    for tl, b in zip(ax.get_xticklabels(), bars):
        tl.set_color(RED if b[1] == RED else "0.15")
    ax.set_xlim(xs[0] - 0.6, xs[-1] + 0.6)
    ax.axvline(0.5 * (xs[3] + xs[4]), color="0.6", lw=0.8, ls=":")
    ax.set_ylabel("GPU-s (CPU node-s)", fontsize=12)
    ax.set_title(r"Cost per 1 Gpc$^3/h^3$, aperiodic tiling included, IC generation excluded", loc="left", fontsize=11)
    ax.tick_params(axis="x", which="both", length=0, top=False)
    ax.tick_params(axis="y", which="both", direction="in", right=True)
    ax.grid(axis="y", which="major", color="0.85", lw=0.6, zorder=0)
    ax.legend(handles=[Patch(facecolor=tint("0.3", 0.45), edgecolor="0.3", label="forward"),
                       Patch(facecolor="0.3", edgecolor="0.3", label="gradient")],
              loc="upper left", frameon=False, fontsize=9, ncol=2, handlelength=1.6)
    print("[cost per Gpc^3, s] " + "; ".join(f"{b[0]} {b[2]:.2f}" + (f" / {b[3]:.2f}" if b[3] else "") for b in bars), flush=True)


# ---- the COMBINED cost panels (2026-11-24, user: "add RAMSES and Gadget to the bars ... a wide panel like now for the 1 Gpc uniform box and
# for a 10 Gpc multiscale lightcone on a new lower wide panel").
ZS = Path("/pscratch/sd/c/cjacobus/hyppm_runs/zoom_suite")
NODE_CORES = 128.0                                             # one Perlmutter node of the runs (2 x 64-core Milan)


def _elapsed(f):
    import re
    if not f.exists():
        return None
    m = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([0-9:.]+)", f.read_text())
    return None if m is None else sum(float(v) * 60 ** i for i, v in enumerate(reversed(m.group(1).split(":"))))


def _gadget_curve(d):
    """(a, cumulative wall seconds) per step of a Gadget-4 run, from its cpu.txt"""
    a, t = [], []
    L = open(d / "output" / "cpu.txt").read().split("\n")
    for i, l in enumerate(L):
        if l.startswith("Step") and i + 2 < len(L) and L[i + 2].startswith("total"):
            a.append(float(l.split("Time:")[1].split(",")[0])); t.append(float(L[i + 2].split()[3]))
    return np.array(a), np.array(t)


def nbody_reference():
    """Gadget-4 (TreePM) and RAMSES (AMR) on the SAME 1 Gpc/h box (Quijote fiducial #0's phases, 512^3 particles, from the 2LPT state at
    a = 0.1; investigations/zoom_suite.py ZS_GIC=hi), CPU node-seconds = wall x ranks / 128 cores. Measured when the run finished; else an
    ESTIMATE (flagged est=True): Gadget-4 from its progress so far and the time-vs-a curve of its finished zoom run; RAMSES from its
    finished zoom run x 8 (the number of fine particles). Also the zoom runs themselves (for the lightcone panel's per-particle scaling)."""
    out = {}
    zg, zr = _elapsed(ZS / "gadget_zoom" / "time.log"), _elapsed(ZS / "ramses_zoom" / "time.log")
    out["zoom"] = dict(gadget_node_s=zg * 80 / NODE_CORES, ramses_node_s=zr * 40 / NODE_CORES, particles=16777216 + 14680064, fine=16777216)
    # MEASURED (batch, slurm/codes_uniform512_{gadget4,ramses}_cpu.sbatch): one whole Perlmutter CPU node (2 x 64-core Milan), 128 ranks,
    # node-seconds = wall. The interactive attempts (gadget_hi / ramses_hi: 64 ranks each on the hyperthreads of a shared GPU node, neither
    # finished) only serve the fallback estimates below.
    def _done(d):
        f = ZS / d / "time.log"
        return _elapsed(f) if f.exists() and "Exit status: 0" in f.read_text() else None
    gb, rb = _done("gadget_hi_batch"), _done("ramses_hi_batch")
    g = _done("gadget_hi")                                     # (the interactive runs were stopped: their time.log is a kill time)
    if gb is not None:
        out["Gadget-4"] = dict(node_s=gb, est=False, note="measured: one CPU node, 128 ranks, uniform 512^3")
    elif g is not None:
        out["Gadget-4"] = dict(node_s=g * 64 / NODE_CORES, est=False, note="measured, 64 ranks")
    else:
        try:
            az, tz = _gadget_curve(ZS / "gadget_zoom"); ah, th = _gadget_curve(ZS / "gadget_hi")
            frac = np.interp(ah[-1], az, tz) / tz[-1]
            out["Gadget-4"] = dict(node_s=th[-1] / frac * 64 / NODE_CORES, est=True,
                                   note=f"unfinished at a = {ah[-1]:.3f} after {th[-1]:.0f} s; total from the zoom run's time-vs-a curve (fraction {frac:.3f})")
        except Exception as e:  # noqa: BLE001
            out["Gadget-4"] = dict(node_s=8 * out["zoom"]["gadget_node_s"], est=True, note=f"zoom run x 8 fine particles ({e!r})")
    r = _elapsed(ZS / "ramses_hi" / "time.log")
    ok = r is not None and "Exit status: 0" in (ZS / "ramses_hi" / "time.log").read_text()
    if rb is not None:
        out["RAMSES"] = dict(node_s=rb, est=False, note="measured: one CPU node, 128 ranks, uniform 512^3")
    elif ok:
        out["RAMSES"] = dict(node_s=r * 64 / NODE_CORES, est=False, note="measured, 64 ranks")
    else:
        # RAMSES's log has no reliable time-vs-a record (a curve built from its coarse-step lines gave a total BELOW the wall time already
        # spent: discarded). Estimate = its finished zoom run x 8 (fine particles), floored by the node-seconds the uniform run has used.
        lg, tl = ZS / "ramses_hi" / "ramses.log", ZS / "ramses_hi" / "time.log"
        used = (_elapsed(tl) or 0.0) * 64 / NODE_CORES
        est8 = 8 * out["zoom"]["ramses_node_s"]
        out["RAMSES"] = dict(node_s=max(est8, used), est=True, lower_bound_used_node_s=used,
                             note=f"zoom run x 8 fine particles = {est8:.0f} node-s; the uniform run (unfinished) had used {used:.0f} node-s")
    (REPO / "results" / "codes_times_nbody_reference.json").write_text(json.dumps(out, indent=1))
    return out


def times_axes_combined(fig, a1, a2, gs, plt, RED):
    import matplotlib.colors as mc
    from matplotlib.patches import Patch
    assert VAR == "512_1x"
    TM = gather_times()
    NB = nbody_reference()
    cube = {r["code"]: r for r in json.load(open(REPO / "results" / "cube5_extrapolation.json"))["table"] if r["config"] == "512_1x"}
    fig.canvas.draw()
    p1, p2 = a1.get_position(), a2.get_position()
    tint = lambda c, f: mc.to_hex([1 - f * (1 - v) for v in mc.to_rgb(c)])
    fmt = lambda v: (f"{v:#.2g}" if v < 10 else (f"{v:.0f}" if v < 1e4 else f"{v:.1e}".replace("e+0", "e")))
    sc = 3600.0 / 125.0
    # (label, colour, forward, gradient, cpu, estimated)
    bars = []
    for lab, f, g, ls in CODES:
        if lab in [c[0] for c in NBODY]:
            continue
        if g is None:
            bars.append([lab, RED, TM[lab]["t_forward"], TM[lab]["t_gradient"], False, False])
        else:
            bars.append([lab, str(g), cube[lab]["fwd_gpu_h"] * sc, cube[lab]["grad_gpu_h"] * sc, False, False])
    for lab, grey in (("FastPM (16)", "0.35"), ("COLA (20, BORG-like)", "0.6")):
        bars.append([lab, grey, TM[lab]["t_forward"], None, True, False])
    bars.append(["RAMSES (AMR)", "0.45", NB["RAMSES"]["node_s"], None, True, NB["RAMSES"]["est"]])
    bars.append(["Gadget-4 (TreePM)", "0.2", NB["Gadget-4"]["node_s"], None, True, NB["Gadget-4"]["est"]])

    def draw(ax, bars, unit, ylim, cpu_y, title, ylabel, labels=("forward", "gradient"), pairs=False, none_txt=None, ylabel_r=None):
        W = 0.36
        xs = []
        for i, (lab, col, f_, g_, cpu, est, *_x) in enumerate(bars):
            x = i + (0.5 if cpu else 0.0)
            xs.append(x)
            ex = _x[0] if _x and isinstance(_x[0], dict) else {}
            for dx, v, kind in (((0.0, f_, "f"),) if (cpu and not pairs) else ((-W / 2, f_, "f"), (W / 2, g_, "g"))):
                if v is None:
                    if pairs and none_txt and kind == "g":
                        ax.text(x + dx, cpu_y * 3.0, none_txt, ha="center", va="bottom", fontsize=7.5, color="0.4", rotation=90)
                    continue
                e_ = est if not isinstance(est, tuple) else est[0 if kind == "f" else 1]
                ax.bar(x + dx, v / unit, W, color=tint(col, 0.45) if kind == "f" else col, edgecolor=col, lw=1.0, zorder=3,
                       hatch="////" if e_ else None, alpha=0.75 if e_ else 1.0)
                if kind == "f" and ex.get("upper"):                 # a dashed bar directly above: the range's upper end
                    ax.bar(x + dx, (ex["upper"] - v) / unit, W, bottom=v / unit, fill=False, edgecolor=col, lw=1.0, ls="--", zorder=3)
                    ax.text(x + dx, ex["upper"] / unit * 1.12, ex.get("upper_label", fmt(ex["upper"] / unit)), ha="center", va="bottom",
                            fontsize=8, color="0.2")
                    ax.text(x + dx, (v * ex["upper"]) ** 0.5 / unit, ex.get("label_f", fmt(v / unit)), ha="center", va="center", fontsize=7.5,
                            color="0.2")                         # inside the dashed range, at its geometric middle
                else:
                    ax.text(x + dx, v / unit * 1.12, (ex.get("label_f") if kind == "f" and ex.get("label_f") else fmt(v / unit) + ("*" if e_ else "")),
                            ha="center", va="bottom", fontsize=8, color=RED if col == RED else "0.2")
                if cpu:
                    ax.text(x + dx, cpu_y, "CPU", ha="center", va="bottom", fontsize=8.5, color="0.15", zorder=4,
                            bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.8))
        ax.set_yscale("log"); ax.set_ylim(*ylim)
        ax.set_xticks(xs)
        ax.set_xticklabels([b[0].replace(", BORG-like", "").replace(" (AMR)", "\n(AMR)").replace(" (TreePM)", "\n(TreePM)") +
                            (("\n" + b[6]) if len(b) > 6 and isinstance(b[6], str) else "") for b in bars], fontsize=9, linespacing=1.15)
        for tl, b in zip(ax.get_xticklabels(), bars):
            tl.set_color(RED if b[1] == RED else "0.15")
        ax.set_xlim(xs[0] - 0.6, xs[-1] + 0.6)
        ncpu0 = next(i for i, b in enumerate(bars) if b[4])
        ax.axvline(0.5 * (xs[ncpu0 - 1] + xs[ncpu0]), color="0.6", lw=0.8, ls=":")
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.tick_params(axis="x", which="both", length=0, top=False)
        ax.tick_params(axis="y", which="both", direction="in", right=ylabel_r is None)
        if ylabel_r:                                             # 2026-11-26 (user): the right side labelled in CPU node units (same scale)
            axr = ax.twinx()
            axr.set_yscale("log"); axr.set_ylim(ax.get_ylim())
            axr.set_ylabel(ylabel_r, fontsize=12)
            axr.tick_params(axis="y", which="both", direction="in")
        ax.grid(axis="y", which="major", color="0.85", lw=0.6, zorder=0)
        ax.legend(handles=[Patch(facecolor=tint("0.3", 0.45), edgecolor="0.3", label=labels[0]), Patch(facecolor="0.3", edgecolor="0.3", label=labels[1]),
                           Patch(facecolor="white", edgecolor="0.3", hatch="////", label="extrapolated*")],
                  loc="upper left", frameon=False, fontsize=9, ncol=3, handlelength=1.6)

    pb = gs[1, :].get_position(fig)
    axA = fig.add_axes([p1.x0, pb.y0, p2.x1 - p1.x0, pb.height])
    draw(axA, bars, 1.0, (0.5, 3e5), 0.75, r"Uniform box: cost per 1 Gpc$^3/h^3$ at $512^3$, aperiodic tiling included, IC generation excluded",
         "GPU-s", ylabel_r="CPU node-s")
    # ---- the graded lightcone: R = 5 Gpc/h, 256 -> 2048 per Gpc/h (DIFFPM_DESIGN.md sec 20). OURS: MEASURED (results/onion_forward_full.json:
    # every tier's IC stage + tile pass, x 4 GPUs; ICs and first-pass compilation INCLUDED, A100-40GB); its gradient = forward x the box's
    # gradient / forward ratio (not run: extrapolated). Codes with zoom / AMR (Gadget-4, RAMSES): the same nested layout, their box cost per
    # particle x 2.60e10 particles (shells without overlap). Uniform-resolution codes (no multi-resolution): the sphere at the FINEST spacing,
    # 2048 per Gpc/h = their cost per Gpc^3 x 64 x 523.6 Gpc^3. All of those are extrapolations (hatched, *).
    # 2026-11-24 (user: "Compare the other non-nested codes at uniform 512. remove IC generation and compilation from our lightcone time"):
    # OURS = the WARM pass of every tier (results/onion_timing_full_tier{i}.json: onion_forward.py ON_TIMING=1 ON_REPS=2 LH_PROF=1), the tile
    # pass minus the tiles' fine IC windows (sections icw.* / f.icwin), the global IC stage not counted, x 4 GPUs. A tier without a timing
    # record falls back to the first full run (ICs + compilation INCLUDED) and the bar is flagged as not like-for-like (hatched).
    on = json.load(open(REPO / "results" / "onion_forward_full.json"))
    ours_f, ours_rec, ours_fallback = 0.0, [], False
    _icw = lambda pr: sum(v for k, v in pr.items() if k.startswith("icw.") or k == "f.icwin")

    def _ic_ref(f_ref, pr):
        """the tiles' IC-window time to subtract: with the async host assembly (LH_FWD_ASYNC, default since 2026-11-24) device waits
        behind the transfers are charged to whatever the main thread syncs on next -- often the IC windows -- so the subtraction uses
        the INLINE run's IC time when it is smaller (conservative: never subtracts more than the uncontended IC windows cost)."""
        v = _icw(pr)
        if f_ref.exists():
            pr0 = json.load(open(f_ref))["passes"][-1].get("prof")
            if pr0:
                v = min(v, _icw(pr0))
        return v
    for i_, t in enumerate(on["tiers"]):
        # every measured configuration of this tier (40 / 80 GB cards, tile cores 256 / 320 / 384; all gated equal, results/gate_onion_tilesize.json):
        # the fastest warm IC-free pass is the tier's cost
        cands = []
        for tg in ("_graded", "_80gb_bfc_c384", "_80gb_bfc_c320", "_80gb_c384", "_80gb_c320", "_c384", "_c320", "_async", ""):
            f_c = REPO / "results" / f"onion_timing_full_tier{i_}{tg}.json"
            pc_ = json.load(open(f_c))["passes"] if f_c.exists() else []
            if len(pc_) >= 2 and "prof" in pc_[-1]:
                own = tg in ("_async", "")
                ic_c = _ic_ref(REPO / "results" / f"onion_timing_full_tier{i_}_a100_40gb.json", pc_[-1]["prof"]) if own else _icw(pc_[-1]["prof"])
                cands.append((pc_[-1]["forward_s"] - ic_c, f_c, ic_c))
        f_t = min(cands)[1] if cands else Path("/nonexistent")
        ps_ = json.load(open(f_t))["passes"] if f_t.exists() else []
        if len(ps_) >= 2 and "prof" in ps_[-1]:
            pr = ps_[-1]["prof"]
            ic_in = min(cands)[2]
            ours_f += 4.0 * (ps_[-1]["forward_s"] - ic_in)
            ours_rec.append(dict(tier=t["n_per_gpc"], record=f_t.name, warm_tile_pass_s=ps_[-1]["forward_s"], ic_windows_in_pass_s=ic_in, first_pass_s=ps_[0]["forward_s"],
                                 ic_stage_warm_s=ps_[-1]["ic_coarse_s"], gpus=json.load(open(f_t)).get("gpus")))
        else:
            ours_fallback = True
            ours_f += 4.0 * (t["passes"][-1]["ic_coarse_s"] + t["passes"][-1]["forward_s"])
            ours_rec.append(dict(tier=t["n_per_gpc"], fallback="first full run: ICs + compilation included"))
    n_zoom = (2560 ** 3 - 768 ** 3) + 2 * (1536 ** 3 - 768 ** 3) + 1536 ** 3                        # nested shells without overlap: 2.60e10
    k_zoom = n_zoom / 512 ** 3
    k_uni = 4.0 / 3.0 * np.pi * 5.0 ** 3                            # the sphere at uniform 512 per Gpc/h: 523.6 Gpc^3
    # OURS at uniform 512 per Gpc/h (user, 2026-11-24: "measure ours at uniform-512 resolution as well"): MEASURED in the same multi-GPU
    # harness -- onion_forward.py ON_LAYOUT=uni512: one 512 tier, 3 Gpc/h box (216 tiles of 256 + 16 + 16), warm pass minus the tiles' IC
    # windows, with the observer at 0 / 1.5 / 3 / 4.5 Gpc/h from the box centre (LH_OBSZ: the chunk-wise stop makes far tiles cheaper).
    # Cost per Gpc^3 c(r) = piecewise linear through the classes at their boxes' mean distance (flat outside), integrated over the sphere.
    def _uni(classes, half, fname, ic_ref):
        """classes of one uniform-512 layout -> (records, GPU-s for the R = 5 Gpc/h sphere); half = the box's half side in Gpc/h"""
        rec_, g_ = [], (np.arange(60) + 0.5) / 60 * 2 * half - half
        for nm, d in classes:
            f_t = next((f for f in (REPO / "results" / fn for fn in fname(nm)) if f.exists()), Path("/nonexistent"))
            ps_ = json.load(open(f_t))["passes"] if f_t.exists() else []
            if len(ps_) >= 2 and "prof" in ps_[-1]:
                pr = ps_[-1]["prof"]
                ic_in = _ic_ref(ic_ref, pr)
                rm = float(np.sqrt(g_[:, None, None] ** 2 + g_[None, :, None] ** 2 + (g_[None, None, :] + d) ** 2).mean())
                rec_.append(dict(cls=nm, record=f_t.name, d_gpc=d, mean_r_gpc=rm, warm_tile_pass_s=ps_[-1]["forward_s"], ic_windows_in_pass_s=ic_in,
                                 ic_stage_warm_s=ps_[-1]["ic_coarse_s"], gpu_s_per_gpc3=4.0 * (ps_[-1]["forward_s"] - ic_in) / (2 * half) ** 3,
                                 gpus=json.load(open(f_t)).get("gpus", [""])[0], sections=pr))
        if len(rec_) < 2:
            return rec_, None
        rr = np.linspace(0.0, 5.0, 2001)
        cr = np.interp(rr, [u["mean_r_gpc"] for u in rec_], [u["gpu_s_per_gpc3"] for u in rec_])
        return rec_, float(np.trapz(4.0 * np.pi * rr ** 2 * cr, rr))
    # tiles of 256 (3 Gpc/h box, 216 tiles; A100-40GB) and tiles of 512 (user: "try ours with the 512^3 chunks/tiles uniform vs DISCO-DJ";
    # uni512big: 4 Gpc/h box, 64 tiles of 512 + 16 + 16; the 80 GB debug jobs' records first, else this node's 40 GB ones). The bar is the
    # 512-tile number when it exists.
    uni256, ours_uni256 = _uni((("d0", 0.0), ("d1p5", 1.5), ("d3", 3.0), ("d4p5", 4.5)), 1.5,
                               lambda nm: (f"onion_timing_uni512_tier0_{nm}v2.json", f"onion_timing_uni512_tier0_{nm}.json"),
                               REPO / "results" / "onion_timing_uni512_tier0_d0inline.json")
    uni512, ours_uni512 = _uni((("d0", 0.0), ("d2p5", 2.5), ("d4p5", 4.5)), 2.0,
                               lambda nm: (f"onion_timing_uni512big_tier0_c512_{nm}_bfc.json", f"onion_timing_uni512big_tier0_c512_{nm}.json",
                                          f"onion_timing_uni512big_tier0_c512_{nm}_a40.json"),
                               Path("/nonexistent"))
    # The PRODUCTION C = 512 open tile per distance class, forward AND gradient MEASURED, IC stage excluded, BFC pool (user, 2026-11-25:
    # "measure ours at 512-uniform"; slurm/tile512_noic_classes.sbatch -> results/bench_lc_chunk512_full_noic_bfc_<class>.json). The
    # R = 5 Gpc/h sphere at uniform 512: the 10^3 grid of 1 Gpc/h tiles around an observer at a tile corner, every tile whose nearest
    # point is within 5 Gpc/h (LH_ACTIVE_R's rule) at the cost of its nearest-distance class (linear between classes, flat beyond them).
    cls = []
    for nm, d in (("d0", 0.0), ("d0p5", 0.5), ("d1", 1.0), ("d2", 2.0), ("d3", 3.0), ("d4", 4.0), ("d4p5", 4.5)):  # (d4p5: forward-only record only)
        # forward + gradient: since 2026-11-28 the coarse long-range source + LH_CT_GPU + the resident layout (DIFFPM_DESIGN.md 21.2) when measured
        f_t = next((f for f in (REPO / "results" / f"bench_lc_chunk512_full_noic_bfc_lpc2_{nm}.json",
                                REPO / "results" / f"bench_lc_chunk512_full_noic_bfc_{nm}.json") if f.exists()), REPO / "results" / "none.json")
        # forward-only program (BENCH_FWD_ONLY: no gradient caches); since 2026-11-26 the coarse long-range source (LH_LP_COARSE=2, the
        # large-run default: DIFFPM_DESIGN.md 20.3) when its record exists
        f_o = next((f for f in (REPO / "results" / f"bench_lc_chunk512_full_noic_bfc_fo_lpc2_{nm}.json",
                                REPO / "results" / f"bench_lc_chunk512_full_noic_bfc_fo_{nm}.json") if f.exists()), REPO / "results" / "none.json")
        if f_t.exists() or f_o.exists():                                                # the like-for-like forward of a forward-only code
            r_ = json.load(open(f_t)) if f_t.exists() else {}
            tf_ = json.load(open(f_o))["t_forward_warm"] if f_o.exists() else r_["t_forward_warm"]
            cls.append(dict(cls=nm, d_gpc=d, t_forward=tf_, forward_only_program=f_o.exists(),
                            t_gradient=(r_["t_forward_warm"] + r_["t_gradient_warm"]) if r_ else None, gpu=r_.get("gpu")))
    tile_f = tile_g = None
    if len(cls) >= 3:
        c1 = np.arange(-5, 5) + 0.0                                  # tile lower corners (Gpc/h), observer at the origin
        lo = np.stack(np.meshgrid(c1, c1, c1, indexing="ij"), -1).reshape(-1, 3)
        dmin = np.sqrt((np.maximum(np.maximum(lo, -(lo + 1.0)), 0.0) ** 2).sum(1))
        dmin = dmin[dmin < 5.0]
        dd = [c["d_gpc"] for c in cls]
        tile_f = float(np.interp(dmin, dd, [c["t_forward"] for c in cls]).sum())
        cg = [c for c in cls if c["t_gradient"] is not None]
        tile_g = float(np.interp(dmin, [c["d_gpc"] for c in cg], [c["t_gradient"] for c in cg]).sum())
        cls.append(dict(tiles=int(len(dmin))))
    uni_rec = dict(tiles256=uni256, tiles256_gpu_s=ours_uni256, tiles512=uni512, tiles512_gpu_s=ours_uni512,
                   tile_classes=cls, tile_classes_gpu_s=dict(forward=tile_f, gradient=tile_g))
    ours_uni, uni_lab = (ours_uni512, "uniform 512\n(512 tiles)") if ours_uni512 is not None else (ours_uni256, "uniform 512")
    # ---- 2026-11-25 (user: "For the 10 Gpc lightcones, measure uniform-512 and nested for the zoom-capable codes, we will plot the lower
    # panel as uniform vs nested rather than forward vs grad"): FORWARD cost of the R = 5 Gpc/h light cone, two bars per code -- uniform 512
    # per Gpc/h over the sphere (523.6 Gpc^3) and the nested 256 -> 2048 onion. Codes without multi-resolution have no nested bar.
    #   ours      uniform: the production C = 512 tile per distance class (measured), else the harness; nested: the onion's tiers (measured)
    #   GPU PM codes, FastPM, COLA: uniform = their measured per-Gpc^3 box cost x 523.6 (scaled, hatched)
    #   Gadget-4 / RAMSES: uniform = measured 512^3 box x 523.6 (scaled); nested = sum over the onion's tiers of (particles) x (the code's
    #   measured cost per particle at that tier's resolution: 256^3 uniform boxes of 256 / RES Gpc/h, slurm/tier_cost_cpu.sbatch), the
    #   256^3 -> 512^3 per-particle ratio calibrated on the 512 tier against the measured 512^3 box. CPU codes are charged for the sphere
    #   only (a periodic run would need the whole 10 Gpc/h cube: x 1.9).
    act = 234.0 / 250.0                                            # the onion root's active tile groups (LH_ACTIVE_R = 5100 Mpc/h)
    NT = {256: act * 2560 ** 3 - 768 ** 3, 512: 1536 ** 3 - 768 ** 3, 1024: 1536 ** 3 - 768 ** 3, 2048: 1536 ** 3}
    tier_nb = {}
    for code, dname in (("Gadget-4", "gadget"), ("RAMSES", "ramses")):
        c_ = {}
        for r_ in (256, 512, 1024, 2048):
            w_ = _elapsed(ZS / "tiercost" / f"{dname}_res{r_}" / "time.log")
            ok_ = w_ is not None and "Exit status: 0" in (ZS / "tiercost" / f"{dname}_res{r_}" / "time.log").read_text()
            if ok_:
                c_[r_] = w_ / 256 ** 3                              # node-s per particle (one whole node)
        pp512 = NB[code]["node_s"] / 512 ** 3
        if len(c_) == 4:
            kap = pp512 / c_[512]
            tier_nb[code] = dict(per_particle_256cubed=c_, calibration_512=kap, nested_node_s=float(kap * sum(NT[r_] * c_[r_] for r_ in NT)), est=True,
                                 note="tiers measured on 256^3 uniform boxes, calibrated to the measured 512^3 box at the 512 tier")
        else:
            tier_nb[code] = dict(per_particle_256cubed=c_, nested_node_s=float(pp512 * sum(NT.values())), est=True,
                                 note="tier runs incomplete: every tier at the measured 512^3 box's cost per particle")
    # the GPU PM codes' uniform-512 light-cone volume ACTUALLY RUN (user, 2026-11-26: "Run the uniform-512 lightcones with the other GPU codes for
    # real, don't extrapolate"): every periodic tile of the R = 5 Gpc/h sphere evolved, warm GPU-s (results/bench_codes_sphere_r5.json)
    _sph = {}
    _fs = REPO / "results" / "bench_codes_sphere_r5.json"
    if _fs.exists():
        for o in json.load(open(_fs)).values():
            if o.get("complete"):
                _sph[o["code"]] = o["gpu_s"]
    lc = []
    for lab, col, f_, g_, cpu, est in bars:
        if col == RED:
            uf = tile_f if tile_f is not None else ours_uni
            lc.append([lab, col, uf, ours_f, False, (uf is None, ours_fallback)])
        elif lab.startswith(("RAMSES", "Gadget")):
            k_ = lab.split(" (")[0]
            lc.append([lab, col, f_ * k_uni, tier_nb[k_]["nested_node_s"], True, (True, True)])
        else:
            real = _sph.get(lab.split(" (")[0])
            if lab.startswith("COLA"):
                # 2026-11-26 (user: "use the production version of sCOLA" -- the Simbelmyne repository is unreachable from NERSC; then "Plot the 690 on
                # the plot with an astrix and add a dashed bar extending directly above to 1400"): sCOLA (Aubin, Leclercq & Lavaux, arXiv:2610.26639)
                # from the PAPER'S RATES, not run: 4.6 CPU-s per million evolved particles per step, 10 steps, 2x PM mesh, scaled to this light cone
                # (7.0e10 particles kept at dx 1.95). 690 CPU-h = their recommended 192/16 tiles (oversimulation 1.59) with their light-cone tile
                # stop (-52%); the dashed extension to 1400 CPU-h ~ the 64/16 tiles as run in the paper (3.38) with the stop, or 192/16 without it.
                # CPU-h -> node-h at 128 cores per Perlmutter CPU node (their hardware differs).
                lc.append(["sCOLA (10)", col, 690.0 * 3600.0 / 128.0, None, True, (True, True),
                           dict(upper=1400.0 * 3600.0 / 128.0, label_f="690*", upper_label="1400 CPU-h")])
                continue
            if real is not None:                                     # ACTUALLY RUN over the sphere's tiles (bench_codes_sphere.py)
                lc.append([lab, col, real, None, cpu, (False, True)])
            else:
                lc.append([lab, col, f_ * k_uni, None, cpu, (True, True)])
    pc = gs[2, :].get_position(fig)
    axB = fig.add_axes([p1.x0, pc.y0, p2.x1 - p1.x0, pc.height])
    gtxt = (f"; ours' gradient at uniform 512: {tile_g / 3600:.2g} GPU-h (measured)" if tile_g is not None else "")
    draw(axB, lc, 3600.0, (0.05, 5e3), 0.075,
         r"Light cone, $R = 5\,h^{-1}$Gpc, forward, IC generation excluded" + gtxt, "GPU-h",
         labels=(r"uniform 512 per $h^{-1}$Gpc", r"nested 256 $\to$ 2048"), pairs=True, none_txt="no zoom", ylabel_r="CPU node-h")
    axB.text(0.0, -0.30, r"* sCOLA (10 steps, 2$\times$ mesh) from the paper's rates (arXiv:2610.26639), not run: 690 CPU-h = 192/16 tiles with the light-cone"
             "\n" r"  tile stop; dashed to 1400 CPU-h = 64/16 tiles (as run in the paper) with the stop, or 192/16 without it; node-h at 128 cores per node",
             transform=axB.transAxes, ha="left", va="top", fontsize=7.5, color="0.3")
    rec = dict(box_per_gpc3_s={b[0]: dict(forward=b[2], gradient=b[3], cpu=b[4], estimated=b[5]) for b in bars},
               lightcone_s={b[0]: dict(uniform512=b[2], nested=b[3], cpu=b[4], estimated=b[5]) for b in lc},
               ours_lightcone_tiers=ours_rec, nbody_tiers=tier_nb, nested_particles=NT, ours_uniform512_classes=uni_rec, lightcone_scaling=dict(uniform_512_box_equivalents=k_uni), nbody_reference=NB)
    (REPO / "results" / "codes_times_combined.json").write_text(json.dumps(rec, indent=1, default=str))
    print("[box, s per Gpc^3] " + "; ".join(f"{b[0]} {b[2]:.3g}" + (f" / {b[3]:.3g}" if b[3] else "") + ("*" if b[5] is True else "") for b in bars), flush=True)
    print("[lightcone, h] " + "; ".join(f"{b[0]} {b[2] / 3600:.3g}" + (f" / {b[3] / 3600:.3g}" if b[3] else "") for b in lc), flush=True)
    print("[n-body reference] " + json.dumps({k: v for k, v in NB.items() if k != "zoom"}), flush=True)


if __name__ == "__main__":
    import os
    if os.environ.get("PLOT_TIMES") == "combined":
        import sys
        sys.path.insert(0, str(REPO))
        nbody_reference()                                        # (the legend reads the record)

        class _S(dict):
            files = property(lambda self: list(self.keys()))
        S_ = _S(np.load(REPO / "results" / f"codes_tk_rk_matched{VSUF}.npz"))
        nb = [c for c in NBODY if c[1].exists()]
        f_nb = REPO / "results" / f"codes_tk_rk_matched{VSUF}_nbody.npz"
        if nb and not (f_nb.exists() and all(f"{c[0]}|T" in np.load(f_nb).files for c in nb)):
            sys.path.insert(0, str(REPO / "investigations"))
            spectra(nb, "_nbody")
        if f_nb.exists():
            S_.update({k: v for k, v in np.load(f_nb).items() if k != "k"})
        plot(S_, times_panel="combined")
    elif os.environ.get("PLOT_TIMES") == "1":                     # cached spectra + the per-volume cost panel: no recompute
        plot(np.load(REPO / "results" / f"codes_tk_rk_matched{VSUF}.npz"), times_panel=True)
    else:
        spectra()
        plot(np.load(REPO / "results" / f"codes_tk_rk_matched{VSUF}.npz"))
