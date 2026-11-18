"""P/P_Q - 1 and 1 - r vs Quijote fid512 for the AMR emulation arms against the full 1x / 2x / 4x short-range meshes (2026-11-10; quijote_hr_matched_forward.py
QH_AMR, slurm/amr_emulation.sbatch). Also prints the fraction of the full-mesh gain each arm recovers per band: (m_arm - m_1x) / (m_full - m_1x),
m = |P/P_Q - 1| and 1 - r, against 2x for the 2x arms and 4x for arms that reach 4x.
    python plot_amr_emulation.py -> figures/amr_emulation_pk_rk.png, results/amr_emulation_summary.json"""
import json
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
BASE = "b24_g8{mf}{np}_a0.1_convf_lp2{amr}"
ARMS = [  # label, mf, amr suffix, full reference for the recovery fraction, style
    ("1x", "", "", None, dict(color="0.55", lw=2.0)),
    ("2x full", "_mf2", "", None, dict(color="0.25", lw=2.0)),
    ("4x full", "_mf4", "", None, dict(color="k", lw=2.0)),
    ("AMR 2x, 5% blocks (2LPT)", "", "_amr0.05", "2x full", dict(color="#9ecae1", lw=1.4)),
    ("AMR 2x, 10% (2LPT)", "", "_amr0.10", "2x full", dict(color="#4292c6", lw=1.4)),
    ("AMR 2x, 15% (2LPT)", "", "_amr0.15", "2x full", dict(color="#2171b5", lw=1.4)),
    ("AMR 2x, 20% (2LPT)", "", "_amr0.20", "2x full", dict(color="#08306b", lw=1.4)),
    ("AMR 2x, 10% (live mask)", "", "_amr0.10live", "2x full", dict(color="#4292c6", lw=1.4, ls="--")),
    ("AMR 2x 10% + 4x 5% (2LPT)", "", "_amr0.10-0.05", "4x full", dict(color="#e6550d", lw=1.4)),
    ("AMR 2x 15% + 4x 5% (2LPT)", "", "_amr0.15-0.05", "4x full", dict(color="#a63603", lw=1.4)),
    ("AMR 4x direct, 10% (2LPT)", "", "_amr0.10d4", "4x full", dict(color="#fd8d3c", lw=1.4, ls=":")),
    ("AMR 2x, 10%, mom.-cons. (2LPT)", "", "_amr0.10sym", "2x full", dict(color="#31a354", lw=1.6)),
    ("AMR 2x, 15%, mom.-cons. (2LPT)", "", "_amr0.15sym", "2x full", dict(color="#006d2c", lw=1.6)),
    ("AMR 2x, 20%, mom.-cons. (2LPT)", "", "_amr0.20sym", "2x full", dict(color="#00441b", lw=1.6)),
    ("1x, 24 steps", "", "_np24", None, dict(color="0.55", lw=2.0, ls="--")),
    ("2x full, 24 steps", "_mf2", "_np24", None, dict(color="0.25", lw=2.0, ls="--")),
    ("4x full, 24 steps", "_mf4", "_np24", None, dict(color="k", lw=2.0, ls="--")),
    ("AMR 2x, 10%, 8-cell taper", "", "_amr0.10t9", "2x full", dict(color="#6a51a3", lw=2.0)),
    ("AMR 2x, 20%, 8-cell taper", "", "_amr0.20t9", "2x full", dict(color="#3f007d", lw=2.0)),
    ("AMR 2x, 10%, mom.-cons., 8-cell taper", "", "_amr0.10symt9", "2x full", dict(color="#74c476", lw=2.0, ls="--")),
    ("AMR 2x, 100% (= 2x check)", "", "_amr1.0", "2x full", dict(color="#bdbdbd", lw=1.0, ls=":")),
    ("AMR 2x, 10%, 24 steps", "", "_np24|_amr0.10", None, dict(color="#4292c6", lw=1.4, ls="-.")),
    ("AMR 2x 10% + 4x 5%, 24 steps", "", "_np24|_amr0.10-0.05", None, dict(color="#e6550d", lw=1.6, ls="-.")),
    ("AMR 2x 20% + 4x 10%, 24 steps", "", "_np24|_amr0.20-0.10", None, dict(color="#a63603", lw=1.6, ls="-.")),
    ("AMR 4x direct 10%, 24 steps", "", "_np24|_amr0.10d4", None, dict(color="#fd8d3c", lw=1.4, ls="-.")),
]
rec = {}
for lab, mf, amr, ref, _ in ARMS:
    f = REPO / "results" / f"quijote_hr_matched_fid512_{BASE.format(mf=mf, np=amr.split('|')[0] if amr.startswith('_np24') else '', amr=(amr.split('|')[1] if '|' in amr else '') if amr.startswith('_np24') else amr)}.json"
    if f.exists():
        rec[lab] = json.loads(f.read_text())["shells"]
    else:
        print(f"[plot] missing {lab}: {f.name}")
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for lab, mf, amr, ref, st in ARMS:
    if lab not in rec:
        continue
    sh = rec[lab]
    k = onp.sqrt([s["k_lo"] * s["k_hi"] if s["k_lo"] > 0 else s["k_hi"] / 2 for s in sh])
    k = onp.asarray([onp.sqrt(max(s["k_lo"], 1e-3) * s["k_hi"]) for s in sh])
    ax[0].plot(k, [s["P_ratio_minus_1"] for s in sh], label=lab, **st)
    if "1x" in rec:
        ax[1].plot(k, [s["one_minus_r"] / s0["one_minus_r"] for s, s0 in zip(sh, rec["1x"])], label=lab, **st)
ax[0].axhline(0, color="0.8", lw=0.8)
ax[0].set(xscale="log", xlabel="k [h/Mpc]", ylabel="P / P_Quijote - 1", xlim=(0.02, 1.7), ylim=(-0.25, 0.05))
ax[1].axhline(1, color="0.8", lw=0.8)
ax[1].set(xscale="log", xlabel="k [h/Mpc]", ylabel="(1 - r) / (1 - r)$_{1x, 12\\,steps}$", xlim=(0.02, 1.7), ylim=(0.5, 4.5))
ax[1].legend(fontsize=7, frameon=False, loc="upper left")
fig.suptitle("Block-refined force mesh (emulated) vs full 1x / 2x / 4x meshes -- Quijote fid512 matched ICs, C = 256 tiles, 12 steps", fontsize=9)
fig.tight_layout()
out = REPO / "figures" / "amr_emulation_pk_rk.png"
fig.savefig(out, dpi=140)
print("[plot] wrote", out)

# markdown table of the science bands
BI = [3, 4, 5, 6, 7, 8]
if rec:
    any_ = next(iter(rec.values()))
    hdr = " | ".join(f"{any_[i]['k_lo']:.2f}-{any_[i]['k_hi']:.2f}" for i in BI)
    print("\n| arm | P/P_Q - 1 at k " + hdr + " | 1 - r at k " + hdr + " |")
    print("|---|" + "---|" * (2 * len(BI)))
    for lab, *_ in ARMS:
        if lab in rec:
            sh = rec[lab]
            print(f"| {lab} | " + " | ".join(f"{100 * sh[i]['P_ratio_minus_1']:+.1f}%" for i in BI) + " | " +
                  " | ".join(f"{sh[i]['one_minus_r']:.1e}" for i in BI) + " |")
# recovery fractions per band
summ = {}
if "1x" in rec:
    one = rec["1x"]
    for lab, mf, amr, ref, _ in ARMS:
        if lab not in rec or ref is None or ref not in rec:
            continue
        rows = []
        for s1, sa, sf in zip(one, rec[lab], rec[ref]):
            dp = abs(s1["P_ratio_minus_1"]) - abs(sf["P_ratio_minus_1"])
            dr = s1["one_minus_r"] - sf["one_minus_r"]
            rows.append(dict(k_lo=s1["k_lo"], k_hi=s1["k_hi"],
                             P_gain=(abs(s1["P_ratio_minus_1"]) - abs(sa["P_ratio_minus_1"])) / dp if abs(dp) > 2e-3 else None,
                             r_gain=(s1["one_minus_r"] - sa["one_minus_r"]) / dr if abs(dr) > 0.05 * s1["one_minus_r"] else None))
        summ[lab] = dict(reference=ref, bands=rows)
    print("[plot] fraction of the full-mesh gain recovered (P | 1-r) per band k_lo-k_hi:")
    print("  " + " ".join(f"{s['k_lo']:.2f}-{s['k_hi']:.2f}".rjust(13) for s in one))
    for lab, v in summ.items():
        print(f"  {lab:28s} vs {v['reference']}")
        print("  " + " ".join((f"{b['P_gain']:+.2f}" if b['P_gain'] is not None else "  -  ").rjust(6) + "|" +
                              (f"{b['r_gain']:+.2f}" if b['r_gain'] is not None else "  -  ").ljust(6) for b in v["bands"]))
(REPO / "results" / "amr_emulation_summary.json").write_text(json.dumps(dict(shells=rec, recovery=summ), indent=1))
