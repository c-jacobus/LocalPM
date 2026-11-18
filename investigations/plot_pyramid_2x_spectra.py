"""P(k) / P_ref - 1 and 1 - r(k) of the 2x-mesh force variants against matched-IC N-body references (2026-11-04, user: "generate figure
showing P(k) and r(k) of each vs Quijote HR and abacus"). Every comparison is the whole periodic box, both fields from the SAME CIC +
window-deconvolution analysis, power and cross-power aggregated per log k shell BEFORE the ratio (CLAUDE.md).
References (each the simulation's own phases):
  * Quijote HR sim 0, 1024^3 Gadget-III, dx 0.98 (our 1024^3 lattice);
  * the same sim at dx 1.95 (its inputs and truth exactly Fourier-truncated to 512, pp_hr0_make_res512.py);
  * Quijote fiducial 512^3 (fid512, dx 1.95) -- a 512^3-particle Gadget run: shown to separate the forward from the reference;
  * AbacusSummit base c000_ph000 at z = 0.2, 1024^3 over 2 Gpc/h (dx 1.95, abacus_hr_prep.py), its ICs CB-normalised as
    SAMPLING_RESULTS 9.74 (psi1 / 1.011618, psi2 / 1.011618^2: sim dir abacus2gcb), the A particle subsample truth (its shot noise,
    P_shot = V / N, subtracted from the reference's auto power in both P and r); the dx 3.9 set (512^3) is kept in the JSON only:
    every code is particle-resolution limited there (bench_codes_matched_ic_abacus.json).
    python plot_pyramid_2x_spectra.py [--plot (re-draw from the JSON)] [--sets key,key (recompute only these)]   -> results/pyramid_2x_spectra.json, figures/pyramid_2x_spectra.{png,pdf}"""
import glob, json, os, sys
from pathlib import Path
import numpy as onp
import scipy.fft as sfft

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_hr_matched")
ARMS = [("conv_ml", "current 2x spec (conv + multilevel)"), ("convf_pyr1.2s", "pyramid short range"),
        ("convf_pyr1.2", "pyramid + merged long range")]
SETS = [
    dict(key="hr1024", title=r"Quijote HR, $dx = 0.98$", d=R / "0", box=1000.0, n=1024, truth="delta_true_1024.npy",
         model="delta_model_b24_g8_mf2_np24_a0.05_{arm}_1024.npy", pshot=0.0),
    dict(key="hr512", title=r"Quijote HR, $dx = 1.95$", d=R / "0", box=1000.0, n=512, truth="delta_true_512.npy",
         model="delta_model_b24_g8_r512_mf2_np24_a0.05_{arm}_512.npy", pshot=0.0),
    dict(key="fid512", title=r"Quijote fid. $512^3$, $dx = 1.95$", d=R / "fid512", box=1000.0, n=512, truth="delta_true_512.npy",
         model="delta_model_b24_g8_mf2_np24_a0.05_{arm}_512.npy", pshot=0.0),
    dict(key="abacus1024", title=r"Abacus c000, $z = 0.2$, $dx = 1.95$", d=R / "abacus2gcb", box=2000.0, n=1024, truth="delta_true_1024_z0.2.npy",
         model="delta_model_b24_g8_mf2_np24_a0.05_{arm}_z0.2_1024.npy", pshot=None, plot=True),
    dict(key="abacus512", title=r"Abacus c000, $z = 0.2$, $dx = 3.9$", d=R / "abacus2g", box=2000.0, n=512, truth="delta_true_512_z0.2.npy",
         model="delta_model_b24_g8_r512_mf2_np24_a0.05_{arm}_z0.2_512.npy", pshot=None, plot=False),
]


def fft(f):
    return sfft.rfftn(onp.asarray(f, onp.float32), workers=os.cpu_count())


def shells(n, box, nb=34):
    k1 = (2 * onp.pi * onp.fft.fftfreq(n, box / n)).astype(onp.float32)
    kz = (2 * onp.pi * onp.fft.rfftfreq(n, box / n)).astype(onp.float32)
    K = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
    w = onp.full(K.shape, 2.0, onp.float32); w[..., 0] = 1.0; w[..., -1] = 1.0
    kf, kn = 2 * onp.pi / box, onp.pi * n / box
    edges = onp.geomspace(kf * 0.999, kn, nb + 1)
    idx = onp.digitize(K, edges) - 1
    return K, w, edges, idx


def binsum(v, idx, nb):
    ok = (idx >= 0) & (idx < nb)
    return onp.bincount(idx[ok], weights=v[ok].astype(onp.float64), minlength=nb)[:nb]


ONLY = sys.argv[sys.argv.index("--sets") + 1].split(",") if "--sets" in sys.argv else None     # recompute only these, keep the rest
JS = REPO / "results" / "pyramid_2x_spectra.json"
out = json.load(open(JS)) if ("--plot" in sys.argv or ONLY) and JS.exists() else {}
for S in ([] if "--plot" in sys.argv else [S_ for S_ in SETS if ONLY is None or S_["key"] in ONLY]):
    tf = S["d"] / S["truth"]
    if not tf.exists():
        print("missing truth", tf); continue
    nb = 34
    K, w, edges, idx = shells(S["n"], S["box"], nb)
    T = fft(onp.load(tf, mmap_mode="r"))
    Nm = binsum(w, idx, nb)
    km = binsum(w * K, idx, nb) / onp.maximum(Nm, 1)
    PT = binsum(w * (T.real ** 2 + T.imag ** 2), idx, nb)
    vol_norm = (S["box"] / S["n"]) ** 3 / S["n"] ** 3                      # sum |d_k|^2 / N_modes * dx^3 / N = P(k)
    pshot = S["pshot"]
    if pshot is None:
        pshot = json.load(open(S["d"] / "truth.json"))["P_shot"]
    PT_c = PT - pshot * Nm / vol_norm                                       # shot noise of a subsample reference, per shell
    rec = dict(title=S["title"], box=S["box"], n=S["n"], P_shot=pshot, k=km.tolist(), n_modes=Nm.tolist(),
               r_noise_floor=(1 - onp.sqrt(onp.clip(PT_c / onp.maximum(PT, 1e-300), 0, 1))).tolist(),
               P_ref=(PT / onp.maximum(Nm, 1) * vol_norm).tolist(), arms={})
    for arm, lab in ARMS:
        mf = S["d"] / S["model"].format(arm=arm)
        if not mf.exists():
            print("missing", mf); continue
        A = fft(onp.load(mf, mmap_mode="r"))
        PA = binsum(w * (A.real ** 2 + A.imag ** 2), idx, nb)
        X = binsum(w * (A.real * T.real + A.imag * T.imag), idx, nb)
        del A
        # P against the shot-noise-subtracted reference; r against the RAW reference (subtracting the expected noise from a noisy
        # cross-correlation overshoots where 1 - r ~ 1e-6) with the subsample's noise floor 1 - sqrt(P_c / P_raw) drawn separately
        rec["arms"][arm] = dict(label=lab, P_ratio_minus_1=(PA / PT_c - 1).tolist(), one_minus_r=(1 - X / onp.sqrt(PA * PT)).tolist())
        print(S["key"], arm, "P-1 at k~0.1/0.3/0.5:", [round(float(onp.interp(k0, km, PA / PT_c - 1)), 4) for k0 in (0.1, 0.3, 0.5)], flush=True)
    del T
    out[S["key"]] = rec
if "--plot" not in sys.argv:
    (REPO / "results" / "pyramid_2x_spectra.json").write_text(json.dumps(out, indent=1))

# ---------------------------------------------------------------- figure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hyppm.plotting import style as ST
ST.use_prd_style(0.85)
cols = [ST.SERIES[0], ST.SERIES[2], ST.SERIES[1]]
order = ["hr1024", "hr512", "abacus1024", "fid512"]
keys = [k_ for k_ in order if k_ in out]
fig, axs = plt.subplots(3, len(keys), figsize=(3.6 * len(keys), 7.6), sharex="col", gridspec_kw=dict(hspace=0.07, wspace=0.30,
                                                                                                     height_ratios=(1.15, 1.0, 0.75)))
for j, key in enumerate(keys):
    rec = out[key]
    k = onp.asarray(rec["k"])
    kmax = 0.8 * onp.pi * rec["n"] / rec["box"]
    sel = (k > 0) & (k <= kmax)
    for (arm, lab), c in zip(ARMS, cols):
        if arm not in rec["arms"]:
            continue
        a = rec["arms"][arm]
        pr = onp.asarray(a["P_ratio_minus_1"])
        axs[0, j].plot(k[sel], 100 * pr[sel], color=c, lw=1.6, label=lab)
        axs[1, j].plot(k[sel], onp.asarray(a["one_minus_r"])[sel], color=c, lw=1.6)
        if "conv_ml" in rec["arms"]:
            base = onp.asarray(rec["arms"]["conv_ml"]["one_minus_r"])[sel]
            s3 = k[sel] > 0.03                                          # below: 1 - r ~ 1e-7, float32 roundoff
            axs[2, j].plot(k[sel][s3], (onp.asarray(a["one_minus_r"])[sel] / base)[s3], color=c, lw=1.6)
    if rec.get("P_shot", 0) > 0:
        fl = onp.asarray(rec["r_noise_floor"])[sel]
        axs[1, j].plot(k[sel], fl, color=ST.MUTED, lw=1.0, ls="--", label="reference shot-noise floor")
        axs[1, j].legend(loc="upper left", fontsize=8)
    axs[0, j].axhline(0, color=ST.MUTED, lw=0.8)
    for y in (-1, 1):
        axs[0, j].axhline(y, color=ST.MUTED, lw=0.6, ls=":")
    axs[0, j].set_title(rec["title"], fontsize=11)
    axs[0, j].set_ylim(-2.5, 0.6)
    axs[2, j].axhline(1, color=ST.MUTED, lw=0.8); axs[2, j].set_ylim(0.9, 1.06)
    axs[1, j].set_yscale("log"); axs[1, j].set_ylim(3e-8, 0.2)
    axs[1, j].axhline(1e-3, color=ST.MUTED, lw=0.6, ls=":")
    for i in range(3):
        axs[i, j].set_xscale("log"); axs[i, j].set_xlim(k[sel][0] * 0.9, kmax)
    axs[2, j].set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
axs[0, 0].set_ylabel(r"$P/P_\mathrm{ref} - 1\ [\%]$")
axs[1, 0].set_ylabel(r"$1 - r(k)$")
axs[2, 0].set_ylabel(r"$(1 - r)\,/\,(1 - r)_\mathrm{current}$")
axs[0, 0].legend(loc="center left", fontsize=8.5)
fig.suptitle(r"2x force mesh, 24 steps from $a = 0.05$: matched-IC forward vs N-body", fontsize=12, y=0.995)
(REPO / "figures").mkdir(exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(REPO / "figures" / f"pyramid_2x_spectra.{ext}", dpi=170, bbox_inches="tight")
print("wrote figures/pyramid_2x_spectra.{png,pdf}")
