"""T(k) of the forward against Abacus on the likelihood's coarse grids, before and after the Laplacian corrections (SAMPLING_RESULTS 9.167 d).

    python plot_pm_field_correction_tk.py   -> figures/pm_field_correction_tk.png, results/pm_field_correction_tk.json

Per pyramid level (7.8 / 15.6 / 31.2 Mpc/h cells): the field transfer T = P_x / P_model of the coarse Abacus field against the coarse model (mean over the 4
held-out boxes, band = their scatter) for no correction, the single kernel 1 + a L and the double kernel 1 + a L + b L^2 (L = the 7-point Laplacian in coarse
cells), with the coefficients chosen two ways from the 15 train boxes: top row = fitted to the measured T(k) itself (every mode up to the coarse Nyquist
weighted equally); middle row = least squares on the coarse FIELD (corr_coarse_mf2.json: the versions of the score test, 9.167 c). Dashed: each kernel's own
symbol. Bottom: 1 - r, which no kernel changes. Colours: the diagrams/ style."""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import cmocean
from pm_field_correction_coarse import pyr, ops, R, TEST, boxes, Z, train   # noqa
ROOT = Path(__file__).resolve().parents[1]; CO = json.loads((R / "corr_coarse_mf2.json").read_text()); BOX = 500.0; bal = cmocean.cm.balance; GREY = "#8c8c8c"
ARMS = [("lap", ["lap"], r"single: $1 + a\,L$", bal(0.70)), ("lap_lap2", ["lap", "lap2"], r"double: $1 + a\,L + b\,L^2$", bal(0.93))]
fig, ax = plt.subplots(3, 3, figsize=(13.5, 9.4), sharex="col", gridspec_kw=dict(height_ratios=[2, 2, 1], hspace=0.07, wspace=0.24)); out = {}
for c, l in enumerate((1, 2, 3)):
    n = 128 // 2 ** l; dx = BOX / n; k1 = 2 * np.pi * np.fft.fftfreq(n, dx); k3 = 2 * np.pi * np.fft.rfftfreq(n, dx); KX, KY, KZ = np.meshgrid(k1, k1, k3, indexing="ij"); KM = np.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)
    lam = 6 - 2 * np.cos(KX * dx) - 2 * np.cos(KY * dx) - 2 * np.cos(KZ * dx); kf = 2 * np.pi / BOX; ED = np.arange(1.5, n // 2 + 1, 2.0) * kf; IB = np.digitize(KM, ED) - 1; nb = len(ED) - 1; ok = (IB >= 0) & (IB < nb)
    W = np.full(KM.shape, 2.0); W[..., 0] = 1; W[..., -1] = 1; NM = np.bincount(IB[ok], W[ok], nb); band = lambda x: np.bincount(IB[ok], (W * x)[ok], nb) / NM; KB = band(KM); L1, L2 = band(lam), band(lam ** 2)
    Y = {b: (pyr(Z[b]["m"].astype(float), l), pyr(Z[b]["d"].astype(float), l)) for b in boxes}; O = {b: ops(Y[b][0]) for b in TEST}

    def meas(b, mm):
        yd = Y[b][1]; Fd, Fm = np.fft.rfftn(yd - yd.mean()), np.fft.rfftn(mm - mm.mean()); Pd, Pm, Px = band(np.abs(Fd) ** 2), band(np.abs(Fm) ** 2), band((Fd * np.conj(Fm)).real); return Px / Pm - 1, 1 - Px / np.sqrt(Pd * Pm)
    Ttr = np.mean([meas(b, Y[b][0])[0] for b in train], 0); T0 = np.array([meas(b, Y[b][0]) for b in TEST]); out[f"L{l}"] = dict(k=KB.tolist(), none=dict(T_minus_1=T0[:, 0].mean(0).tolist(), one_minus_r=T0[:, 1].mean(0).tolist()))
    for row, how in enumerate(("fit_T", "fit_field")):
        a_ = ax[row, c]; a_.fill_between(KB, 100 * (T0[:, 0].mean(0) - T0[:, 0].std(0, ddof=1)), 100 * (T0[:, 0].mean(0) + T0[:, 0].std(0, ddof=1)), color=GREY, alpha=0.2, lw=0); a_.plot(KB, 100 * T0[:, 0].mean(0), color=GREY, lw=2.2, label="no correction")
        for key, keys, lab, col in ARMS:
            if how == "fit_T":                           # the kernel's shell-averaged symbol fitted to the TRAIN boxes' T(k) - 1, weight = modes per shell
                X = np.stack([dict(lap=L1, lap2=L2)[k_] for k_ in keys], 1); co = np.linalg.lstsq(X * np.sqrt(NM)[:, None], Ttr * np.sqrt(NM), rcond=None)[0]
            else:
                co = np.array(CO[f"L{l}"][key]["mean"])
            T = np.array([meas(b, Y[b][0] + sum(a * O[b][k_] for a, k_ in zip(co, keys)))[0] for b in TEST]); m, s = T.mean(0), T.std(0, ddof=1); sym = sum(a * dict(lap=L1, lap2=L2)[k_] for a, k_ in zip(co, keys))
            a_.fill_between(KB, 100 * (m - s), 100 * (m + s), color=col, alpha=0.18, lw=0); a_.plot(KB, 100 * m, color=col, lw=2.2, label=lab); a_.plot(KB, 100 * sym, color=col, ls=(0, (4, 3)), lw=1.2)
            out[f"L{l}"][f"{key}_{how}"] = dict(coef=co.tolist(), T_minus_1=m.tolist(), sd=s.tolist(), kernel_minus_1=sym.tolist(), rms_T_minus_1=float(np.sqrt(np.sum(NM * m ** 2) / NM.sum())))
        a_.axhline(0, color="#1f1f1e", lw=0.8); a_.set_xlim(0, KB[-1] * 1.02)
    out[f"L{l}"]["none"]["rms_T_minus_1"] = float(np.sqrt(np.sum(NM * T0[:, 0].mean(0) ** 2) / NM.sum()))
    ax[2, c].plot(KB, 1e3 * T0[:, 1].mean(0), color="#1f1f1e", lw=2.0); ax[2, c].set_yscale("log"); ax[2, c].set_xlabel(r"$k$ [$h$ Mpc$^{-1}$]", fontsize=12)
    ax[0, c].set_title(f"{dx:.1f} $h^{{-1}}$ Mpc cells (Nyquist $k$ = {np.pi / dx:.2f})", fontsize=12)
ax[0, 0].set_ylabel("coefficients fitted to $T(k)$\n$T(k) - 1$ [%]", fontsize=11); ax[1, 0].set_ylabel("coefficients by least squares on the field\n$T(k) - 1$ [%]", fontsize=11); ax[2, 0].set_ylabel(r"$1 - r$  [$10^{-3}$]", fontsize=11)
ax[0, 0].legend(frameon=False, fontsize=10, loc="upper left")
fig.suptitle("Abacus / forward on the likelihood's coarse grids. Solid: measured on 4 held-out boxes; dashed: the kernel's own symbol", fontsize=11, y=0.93)
fig.savefig(ROOT / "figures" / "pm_field_correction_tk.png", dpi=160, bbox_inches="tight"); (ROOT / "results" / "pm_field_correction_tk.json").write_text(json.dumps(out, indent=1))
for l in (1, 2, 3):
    o = out[f"L{l}"]; print(f"level {l}: rms of T - 1 over the modes up to the coarse Nyquist [%]: " + "; ".join(f"{k_} {100 * v['rms_T_minus_1']:.3f}" for k_, v in o.items() if k_ != "k") + f"; 1 - r at the last shell {1e3 * o['none']['one_minus_r'][-1]:.2f}e-3")
