"""SAMPLING_RESULTS 9.83: best practice for the potential-boosted HEFT FoG and its reliable k range, from heft_virial_analyse.py `best` on the 1x
in-loop-PGD forward (redshift space) and its real-space control (same galaxies, no RSD). The FoG-attributable bias at each k_max is the
redshift-space offset MINUS the real-space one (the HEFT galaxy layer's own offset, present without RSD), in physical units.
    python heft_virial_bestpractice_summary.py   -> results/heft_virial_bestpractice.json, figures/heft_virial_bestpractice.{png,pdf}"""
import json
from pathlib import Path
import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm.plotting import style as S
R = Path(__file__).resolve().parents[1] / "results"; FIG = Path(__file__).resolve().parents[1] / "figures"
KS = [0.15, 0.2, 0.25, 0.3, 0.35, 0.4]; TR = dict(s8=0.8079, om=0.31522)
FAMS = [("mix", "Gaussian mixture (production)", S.SERIES[1]), ("k951", r"9.51 kernel ($\delta_L$)", S.SERIES[4]), ("thr", r"threshold on $D_4$", S.SERIES[2]),
        ("thr2", r"threshold on $D_2$", S.SERIES[3]), ("thrb", "threshold on PGD band potential", S.SERIES[0]), ("thrbn", "same, amplitude-normalised depth", S.SERIES[5])]
B = {k: json.load(open(R / f"heft_virial_best_k{k:g}_mf1_pgdlf.json")) for k in KS}; RL = {k: json.load(open(R / f"heft_virial_best_k{k:g}_mf1_pgdlf_real.json")) for k in KS}
out = {}
print("FoG-attributable offset = redshift space - real space, in % of the truth (+- combined fixed-phase sd); alpha profiled / held at the CV pick")
print(f"{'k_max':5s} {'real-space field s8 / Om [%]':>30s} | " + " | ".join(f"{f:>26s}" for f, _, _ in FAMS))
for k in KS:
    rf = RL[k]["families"]["none"]["profiles"]; row = {}
    def pct(d, par):
        return (100 * (d["mean"] - TR[par]) / TR[par], 100 * d["sd"] / TR[par]) if d else (onp.nan, onp.nan)
    rs8, rom = pct(rf["field_s8"], "s8"), pct(rf["field_om"], "om")
    cells = []
    for f, _, _ in FAMS:
        F = B[k]["families"][f]; r = {}
        for kind in ("profiles", "profiles_fixed"):
            for par, ref in (("s8", rs8), ("om", rom)):
                v = pct(F[kind][f"field_{par}"], par); r[f"{kind}_field_{par}"] = [v[0] - ref[0], float(onp.hypot(v[1], ref[1]))]
                p = pct(F[kind][f"pk_{par}"], par); r[f"{kind}_pk_{par}"] = list(p)
        r["rho"] = F["cv"]["rho"]; r["a01"] = F["cv"]["a01"]; r["pick"] = F["pick"]; r["UA"] = F["cv"]["UA"]
        row[f] = r; d1, d2 = r["profiles_field_s8"], r["profiles_field_om"]; cells.append(f"s8 {d1[0]:+5.2f}+-{d1[1]:.2f} Om {d2[0]:+5.2f}+-{d2[1]:.2f}")
    row["real"] = dict(field_s8=list(rs8), field_om=list(rom), rho=RL[k]["families"]["none"]["cv"]["rho"])
    out[k] = row; print(f"{k:5.2f} {rs8[0]:+7.2f}+-{rs8[1]:.2f} / {rom[0]:+6.2f}+-{rom[1]:.2f} | " + " | ".join(cells))
print("\nP(k) (12 boxes, alpha profiled; % of truth +- sd) -- n/a where the alpha envelope has no interior minimum")
for k in KS:
    print(f"{k:5.2f} " + " | ".join(f"{f:5s} s8 {out[k][f]['profiles_pk_s8'][0]:+5.2f}+-{out[k][f]['profiles_pk_s8'][1]:.2f} Om {out[k][f]['profiles_pk_om'][0]:+5.2f}+-{out[k][f]['profiles_pk_om'][1]:.2f}" for f, _, _ in FAMS))
json.dump({str(k): v for k, v in out.items()}, open(R / "heft_virial_bestpractice.json", "w"), indent=1)
# figure
S.use_prd_style(0.85); fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
for j, par, lab in ((0, "s8", r"$\sigma_8$"), (1, "om", r"$\Omega_m$")):
    a = ax[j]
    for i, (f, l, c) in enumerate(FAMS):
        y = onp.array([out[k][f][f"profiles_field_{par}"] for k in KS]); a.errorbar(onp.array(KS) + 0.004 * (i - 2), y[:, 0], yerr=y[:, 1], color=c, marker="o", ms=4, lw=1.4, label=l)
    a.axhline(0, color=S.INK, lw=0.8); a.set_xlabel(r"$k_{\max}$ [$h$/Mpc]"); a.set_ylabel(f"field {lab}: redshift $-$ real space [%]")
    if j == 0:
        a.legend(fontsize=8)
a = ax[2]; KC = onp.load("/pscratch/sd/c/cjacobus/hyppm_runs/heft_virial_mf1_pgdlf/meta.npz")["KC"]; k4 = 0.4
rr = onp.array(out[k4]["real"]["rho"])
for f, l, c in FAMS:
    a.plot(KC, onp.array(out[k4][f]["rho"]) / rr, color=c, lw=1.6, label=l)
a.axhline(1, color=S.INK, lw=0.8); a.set_xlabel(r"$k$ [$h$/Mpc]"); a.set_ylabel(r"$P_{\rm err}$ redshift / real space (test boxes)"); a.set_ylim(0.97, 1.08)
fig.suptitle("Potential-boosted HEFT FoG, 1x mesh + in-loop PGD, 12 Abacus boxes at fixed phases (alpha profiled; field: 7 held-out boxes)", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.94))
for e in ("png", "pdf"):
    fig.savefig(FIG / f"heft_virial_bestpractice.{e}", dpi=140)
print("-> figures/heft_virial_bestpractice.{png,pdf}, results/heft_virial_bestpractice.json")
