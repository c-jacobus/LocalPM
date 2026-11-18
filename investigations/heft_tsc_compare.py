"""REALISTIC_HALO_MODEL.md 7.42: HEFT + FoG on a TSC N-body vs CIC -- coefficients at k_max 0.2 (bias scans) and the held-
coefficient scores at the Abacus true ICs (C = P_md / P_mm, r_raw, s = model-error variance / noise), per sample, side by
side: the CIC baseline (7.40 / 7.41), the CIC coefficients on TSC dynamics (the dynamics change alone), and the TSC refit.
numpy only.  python heft_tsc_compare.py  -> results/heft_tsc_compare.json + printed table"""
import json
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "results"
SCANS = dict(lrg=("hbs2_lrg_raw", "hbs3_lrg_tsc"), satrich=("hbs2_sat_raw", "hbs3_sat_tsc"),
             bgsany=("hbs2_bgsany_raw", "hbs3_bgsany_tsc"))
SCORES = dict(lrg=("lrg_held02_newdyn", "lrg_held02_ciccoef_tsc", "lrg_held02_tsc"),
              satrich=("satrich_held02_cube_cic", "satrich_held02_ciccoef_tsc", "satrich_held02_tsc"),
              bgsany=("bgsany_held02_newdyn", "bgsany_held02_ciccoef_tsc", "bgsany_held02_tsc"))


def row02(tag):
    f = RES / f"heft_biasscan_{tag}.json"
    if not f.exists():
        return None
    r = [r for r in json.load(open(f))["variants"]["plain"] if abs(r["kmax"] - 0.2) < 1e-9][0]
    return dict(c=[round(v, 4) for v in r["c"][:5]], f_s=r["f_s"], sigma_1=r["sigma_1"])


def score(tag):
    f = RES / f"tracer_stoch_{tag}.json"
    if not f.exists():
        return None
    d = json.load(open(f))
    return dict(gbar=d["gbar"], k=[round(0.5 * (r["k_lo"] + r["k_hi"]), 3) for r in d["rows"]],
                C=[r["C_md_over_mm"] for r in d["rows"]], r=[r["r_raw"] for r in d["rows"]],
                s=[r["P_stoch_over_noise"] for r in d["rows"]])


out = {}
for s in SCANS:
    cic, tsc = (row02(t) for t in SCANS[s])
    sc = {lab: score(t) for lab, t in zip(("cic", "ciccoef_on_tsc", "tsc"), SCORES[s])}
    out[s] = dict(coef_cic=cic, coef_tsc=tsc, scores=sc)
    print(f"\n=== {s}: k_max 0.2 coefficients  CIC {cic}\n{'':>17}TSC {tsc}")
    ref = next((v for v in sc.values() if v), None)
    if ref is None:
        continue
    print("  k      " + " ".join(f"{k:6.3f}" for k in ref["k"]))
    for lab, v in sc.items():
        if v is None:
            print(f"  {lab:16s} (missing)"); continue
        for q in ("C", "r", "s"):
            print(f"  {lab[:12]:12s} {q:2s} " + " ".join(f"{x:6.3f}" for x in v[q]))
(RES / "heft_tsc_compare.json").write_text(json.dumps(out, indent=1))
print("\n->", RES / "heft_tsc_compare.json")
