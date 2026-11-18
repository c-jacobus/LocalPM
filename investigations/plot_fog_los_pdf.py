"""PDF of the LOS FoG displacement and of the total LOS displacement: HEFT particles (bias-weighted, four FoG forms) vs the Abacus HOD galaxies (SAMPLING_RESULTS 9.147).
    python plot_fog_los_pdf.py   (after cosmo3_fog_pdf_dump.py R4D60 / R2D30 and cosmo3_fog_pdf_abacus.py)  -> figures/fog_los_pdf_heft_vs_abacus.png, results/fog_los_pdf_heft_vs_abacus.json
Model: particle i carries weight w_i = sum_k c_k O_k(q_i) (HEFT; can be negative) and a LOS profile of width sigma_i = alpha w(depth_i); the galaxy-weighted
FoG PDF is sum_i w_i K(v / sigma_i) / sigma_i / sum_i w_i. Coefficients: the true-phase refits of 9.145 / 9.146 for each form.
Abacus: centrals have NO FoG displacement by construction (a spike at 0, fraction 1 - f_sat); satellites (v_sat - v_halo)_z (1 + z) / H."""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erf
ROOT = Path(__file__).resolve().parents[1]; L = Path("/pscratch/sd/c/cjacobus/hyppm_runs/jh128_logs/pkc"); RES = ROOT / "results"
ab = np.load(L / "fogpdf_abacus.npz"); fsat = float(ab["fsat"]); P = {t: np.load(L / f"fogpdf_{t}.npz") for t in ("R4D60", "R2D30")}
cm = lambda f, key: np.mean(json.load(open(RES / f))[key[0]][key[1]], 0) if key[0] == "coef" else np.mean([x["c"] for x in json.load(open(RES / f))["res"][key[1]]], 0)
cA = cm("cosmo3_fog_kernel_truephase_kick_fs1.json", ("coef", "0.6")); cB = cm("cosmo3_fog_kernel_truephase_laplace_fs1.json", ("coef", "0.9"))
cC = cm("cosmo3_rsd_forms_truephase_w_R2_D30.json", ("res", "1.2|base")); cD = cm("cosmo3_rsd_forms_truephase_w_R2_D30.json", ("res", "1.6|op:d,d2 split"))
# (label, width set, alpha, kernel, smeared weights, unsmeared weights) ; operators O = [1, delta, delta^2, s^2, lap]
wall = lambda c: (lambda O: 1 + c[0] * O[1] + c[1] * O[2] + c[2] * O[3] + c[3] * O[4])
FORMS = [("production: Gaussian draw, R 16 Mpc/h, D0 60, $\\alpha$ 0.6", "R4D60", 0.6, "gauss", wall(cA), None, "C0"),
         ("exponential profile, $\\alpha$ 0.9", "R4D60", 0.9, "laplace", wall(cB), None, "C1"),
         ("exponential, R 8 Mpc/h, D0 30, $\\alpha$ 1.2", "R2D30", 1.2, "laplace", wall(cC), None, "C2"),
         ("+ split: only a $\\delta^2$-weighted population smeared, $\\alpha$ 1.6", "R2D30", 1.6, "laplace", lambda O: cD[1] * O[1] + cD[3] * O[2], lambda O: 1 + cD[0] * O[1] + cD[2] * O[2] + cD[4] * O[3] + cD[5] * O[4], "C3")]
cE = np.mean([x["c"] for x in json.load(open(RES / "cosmo3_bimodal_truephase_bm_laplace_R2.json"))["res"]["1.1|70.0|30.0|base"]], 0)
FORMS.append(("BIMODAL: satellite probability x one broad width (R 8 Mpc/h, DP 70, WP 30, $\\alpha$ 1.1)", "R2D30", 1.1, "laplace", wall(cE), None, "C4"))
ed = np.arange(-30.25, 30.5, 0.5); vc = 0.5 * (ed[:-1] + ed[1:]); k4 = lambda v, w: float(np.sum(w * v ** 4) / np.sum(w) / (np.sum(w * v ** 2) / np.sum(w)) ** 2 - 3)


def cdf(u, ker):
    return 0.5 * (1 + erf(u / np.sqrt(2))) if ker == "gauss" else np.where(u < 0, 0.5 * np.exp(np.sqrt(2) * np.minimum(u, 0)), 1 - 0.5 * np.exp(-np.sqrt(2) * np.maximum(u, 0)))


def fog_pdf(sig, w, ker):                              # bin-integrated mixture: sigma histogram (fine, log) x kernel CDF differences
    se = np.r_[0, np.geomspace(1e-3, 40, 500)]; sc = np.r_[5e-4, np.sqrt(se[1:-1] * se[2:])]; W = np.histogram(sig, se, weights=w)[0]; out = np.zeros(len(vc))
    for s_, w_ in zip(sc, W):
        if w_ != 0:
            c_ = cdf(ed / s_, ker); out += w_ * (c_[1:] - c_[:-1])
    return out / w.sum()


out = dict(abacus=dict(fsat=fsat, fog_rms_sat=float(ab["fog_sat"].std()), fog_rms_all=float(np.sqrt(fsat) * ab["fog_sat"].std()), bulk_rms=float(ab["bulk"].std()), tot_rms=float(ab["tot"].std())), forms={})
hA = np.histogram(ab["fog_sat"], ed)[0] * fsat / len(ab["fog_sat"]); hA[len(vc) // 2] += 1 - fsat; hS = np.histogram(ab["fog_sat"], ed, density=True)[0] * 0.5; hT = np.histogram(ab["tot"], ed, density=True)[0] * 0.5
fig, ax = plt.subplots(1, 3, figsize=(17.5, 5.6), constrained_layout=True); rng = np.random.default_rng(0)
ax[0].step(vc, hA, where="mid", color="k", lw=1.8, label=f"Abacus galaxies (centrals {1 - fsat:.2f} at 0, satellites rms {ab['fog_sat'].std():.1f})"); ax[1].step(vc, hS, where="mid", color="k", lw=1.8, label="Abacus satellites only"); ax[2].step(vc, hT, where="mid", color="k", lw=1.8, label=f"Abacus galaxies (rms {ab['tot'].std():.2f})")
print(f"Abacus: f_sat {fsat:.3f}; FoG rms satellites {ab['fog_sat'].std():.2f}, all galaxies {np.sqrt(fsat) * ab['fog_sat'].std():.2f}; halo bulk rms {ab['bulk'].std():.2f}; total rms {ab['tot'].std():.2f} Mpc/h; central-bin mass {hA[len(vc) // 2]:.3f}\n")
for lab, ws, al, ker, fs_, fu_, col in FORMS:
    z = P[ws]; O = z["ops"].astype(float); sig = al * z["sig1"].astype(float); vl = z["vlos"].astype(float); w_s = fs_(O); w_u = fu_(O) if fu_ else np.zeros_like(w_s); tot = w_s.sum() + w_u.sum()
    if lab.startswith("BIMODAL"):                     # p_i = sigmoid((depth - 70) / 30), sigma_i = alpha sqrt(depth / 3) (smooth floor / cap as the forward), the rest unsmeared
        dep = z["depth"].astype(float); ps_ = 1 / (1 + np.exp(-(dep - 70.0) / 30.0)); sig = al * np.sqrt(1.5 * np.logaddexp(0, dep / 1.5) / 3); sig = sig / (1 + (sig / 12.0) ** 4) ** 0.25; w_all = w_s; w_s = w_all * ps_; w_u = w_all * (1 - ps_)
    pdf = fog_pdf(sig, w_s, ker) * w_s.sum() / tot; pdf[len(vc) // 2] += w_u.sum() / tot; sm = sig > 0.5; pdf_s = fog_pdf(sig[sm], w_s[sm], ker)
    xi = rng.standard_normal(len(sig)) if ker == "gauss" else rng.laplace(0, 1 / np.sqrt(2), len(sig)); ht = (np.histogram(vl + sig * xi, ed, weights=w_s)[0] + np.histogram(vl, ed, weights=w_u)[0]) / tot
    rms = float(np.sqrt(np.sum(w_s * sig ** 2) / tot)); frac_sm = float(w_s[sm].sum() / tot); rms_sm = float(np.sqrt(np.sum(w_s[sm] * sig[sm] ** 2) / w_s[sm].sum())); vt = vl + sig * xi; rt = float(np.sqrt((np.sum(w_s * vt ** 2) + np.sum(w_u * vl ** 2)) / tot))
    cb = float(np.sqrt((np.sum(w_s * vl ** 2) + np.sum(w_u * vl ** 2)) / tot)); out["forms"][lab] = dict(fog_rms=rms, smeared_fraction=frac_sm, fog_rms_smeared=rms_sm, central_bin=float(pdf[len(vc) // 2]), bulk_rms=cb, tot_rms=rt, neg_weight_fraction=float(np.mean(w_s + w_u < 0)))
    print(f"{lab}\n   galaxy-weighted FoG rms {rms:.2f} (Abacus {np.sqrt(fsat) * ab['fog_sat'].std():.2f}); weight in smeared particles (sigma > 0.5) {frac_sm:.3f} (Abacus f_sat {fsat:.3f}), their rms {rms_sm:.2f} (Abacus satellites {ab['fog_sat'].std():.2f}); "
          f"mass within +-0.25 Mpc/h {pdf[len(vc) // 2]:.3f} (Abacus {hA[len(vc) // 2]:.3f}); weighted bulk rms {cb:.2f} (Abacus haloes {ab['bulk'].std():.2f}); total rms {rt:.2f} (Abacus {ab['tot'].std():.2f}); particles with negative weight {np.mean(w_s + w_u < 0):.3f}")
    ax[0].plot(vc, pdf, color=col, lw=1.3, label=lab); ax[1].plot(vc, pdf_s, color=col, lw=1.3, label=f"smeared particles ($\\sigma_i$ > 0.5): weight {frac_sm:.2f}, rms {rms_sm:.1f}"); ax[2].plot(vc, ht, color=col, lw=1.3, label=f"rms {rt:.2f}")
for a_, t_ in zip(ax, ["FoG displacement, all galaxies / all weighted particles", "FoG displacement, smeared population only (unit area)", "total LOS displacement (bulk + FoG)"]):
    a_.set_yscale("log"); a_.set_xlim(-28, 28); a_.set_ylim(1e-5, 30); a_.set_xlabel(r"LOS displacement  [$h^{-1}$ Mpc]"); a_.set_title(t_, fontsize=10); a_.legend(fontsize=6.0, frameon=False, loc="upper center")
ax[0].set_ylabel("probability per 0.5 $h^{-1}$ Mpc bin"); fig.suptitle("LOS velocity displacement: HEFT particles at the true phases of Abacus ph3001 (bias-weighted) vs Abacus HOD galaxies (highbase c000, z = 0.2, n = 3e-4)", fontsize=10)
fig.savefig(ROOT / "figures" / "fog_los_pdf_heft_vs_abacus.png", dpi=170); (RES / "fog_los_pdf_heft_vs_abacus.json").write_text(json.dumps(out, indent=1)); print("\n-> figures/fog_los_pdf_heft_vs_abacus.png")
