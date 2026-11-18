"""SAMPLING_RESULTS 9.85: does profiling (marginalising) the in-loop PGD strength g absorb the field-level sigma_8 offset of 9.83?
Reads heft_analyse `best` JSONs (rows: -ln L per variant per theta, P(k) as 0.5 chi^2 with a COMMON variance factor) for g = 0.3 / 0.6 / 0.9 / 1.2,
redshift space and the real-space control. Width alpha profiled continuously (quadratic in alpha) at each g; g profiled by a quadratic over the
four g at each theta; then the theta profiles.   python heft_virial_gprof.py KCUT  -> results/heft_virial_gprof_k{K}.json"""
import json, sys
from pathlib import Path
import numpy as onp
R = Path(__file__).resolve().parents[1] / "results"; K = float(sys.argv[1]); GS = [0.3, 0.6, 0.9, 1.2]; TR = dict(s8=0.8079, om=0.31522)
tag = lambda g: "_mf1_pgdlf" if g == 0.6 else f"_mf1_pgdlf_g{g:g}"
RS = {g: json.load(open(R / f"heft_virial_best_k{K:g}{tag(g)}.json"))["rows"] for g in GS}
RL = {g: json.load(open(R / f"heft_virial_best_k{K:g}{tag(g)}_real.json"))["rows"] for g in GS}
TH = json.load(open(R / f"heft_virial_theta_k0.3_mf1_pgdlf.json"))["rows"]["none"] if (R / "heft_virial_theta_k0.3_mf1_pgdlf.json").exists() else None
import glob
THV = {Path(f).name.split("_ph")[0][len("theta_"):]: onp.load(f)["theta"] for f in glob.glob("/pscratch/sd/c/cjacobus/hyppm_runs/heft_virial_mf1_pgdlf/theta_*_ph3001.npz")}
FAM = {"thrb": ["thrb_d30_a1.05", "thrb_d30_a1.2", "thrb_d30_a1.35"], "thr": ["thr_d90_a0.6", "thr_d90_a0.75", "thr_d90_a0.9"], "k951": ["k951_free"], "mix": ["mix_s10_f0.2"], "none": ["none"]}


def qmin(xs, us, lo, hi):
    xs, us = onp.asarray(xs, float), onp.asarray(us, float)
    if len(xs) >= 3:
        c = onp.polyfit(xs, us, 2)
        if c[0] > 0:
            x0 = onp.clip(-c[1] / (2 * c[0]), lo, hi); return float(onp.polyval(c, x0)), float(x0)
    j = int(onp.argmin(us)); return float(us[j]), float(xs[j])


def env(rows, vs, nk, key):
    al = [float(v.split("_a")[1]) if "_a" in v else 0.0 for v in vs]
    return qmin(al, [rows[v][nk][key] for v in vs], min(al) - 0.1, max(al) + 0.1)[0] if len(vs) >= 3 else min(rows[v][nk][key] for v in vs)


def profile(U, idx, pre, par):
    ks = [k for k in U if k == "truth" or k.startswith(pre)]; x = onp.array([THV[k][idx] for k in ks]); y = onp.array([U[k] for k in ks]); o = onp.argsort(x); x, y = x[o], y[o]
    jm = int(onp.argmin(y)); lo, hi = max(0, jm - 2), min(len(x), jm + 3); a, b, c = onp.polyfit(x[lo:hi], y[lo:hi], 2)
    if a <= 0:
        return None
    m = -b / (2 * a); sd = 1 / onp.sqrt(2 * a); return dict(pct=float(100 * (m - TR[par]) / TR[par]), sd_pct=float(100 * sd / TR[par]), pull=float((m - TR[par]) / sd), edge=bool(jm in (0, len(x) - 1)))


out = {}
pts = list(RS[0.6]["none"].keys())
print(f"k_max {K}: field (7 held-out boxes) and P(k) (12 boxes); % of truth (pull); g = in-loop PGD strength")
for f, vs in FAM.items():
    r = {}
    for key in ("field", "pk"):
        for space, D in (("rsd", RS), ("real", RL)):
            if space == "real" and f != "none":
                continue
            vv = vs if space == "rsd" else ["none"]
            Ug = {g: {nk: env(D[g], vv, nk, key) for nk in pts} for g in GS}
            prof_g = {nk: qmin(GS, [Ug[g][nk] for g in GS], 0.15, 1.5) for nk in pts}
            for mode, U in (("g0.6", Ug[0.6]), ("gprof", {nk: prof_g[nk][0] for nk in pts})):
                for par, idx, pre in (("s8", 1, "s8"), ("om", 0, "om")):
                    r[f"{space}_{key}_{mode}_{par}"] = profile(U, idx, pre, par)
            r[f"{space}_{key}_gbest_truth"] = prof_g["truth"][1]; r[f"{space}_{key}_U_truth_by_g"] = [Ug[g]["truth"] for g in GS]
    out[f] = r
RN = out["none"]
fm = lambda d: "     n/a      " if d is None else f"{d['pct']:+6.2f} ({d['pull']:+5.1f}){'*' if d['edge'] else ' '}"
print(f"{'':6s} {'':6s} | {'field s8':>16s} {'field Om':>16s} | {'P(k) s8':>16s} {'P(k) Om':>16s} | best g at truth (field, P(k))")
for f in FAM:
    r = out[f]
    for mode in ("g0.6", "gprof"):
        print(f"{f:6s} {mode:6s} | {fm(r[f'rsd_field_{mode}_s8'])} {fm(r[f'rsd_field_{mode}_om'])} | {fm(r[f'rsd_pk_{mode}_s8'])} {fm(r[f'rsd_pk_{mode}_om'])} | "
              f"{r['rsd_field_gbest_truth']:.2f}, {r['rsd_pk_gbest_truth']:.2f}" if mode == "gprof" else f"{f:6s} {mode:6s} | {fm(r[f'rsd_field_{mode}_s8'])} {fm(r[f'rsd_field_{mode}_om'])} | {fm(r[f'rsd_pk_{mode}_s8'])} {fm(r[f'rsd_pk_{mode}_om'])} |")
for mode in ("g0.6", "gprof"):
    print(f"REAL   {mode:6s} | {fm(RN[f'real_field_{mode}_s8'])} {fm(RN[f'real_field_{mode}_om'])} | best g at truth (real field) {RN['real_field_gbest_truth']:.2f}" if mode == "gprof" else f"REAL   {mode:6s} | {fm(RN[f'real_field_{mode}_s8'])} {fm(RN[f'real_field_{mode}_om'])}")
print("field -ln L at the truth by g (0.3, 0.6, 0.9, 1.2), relative to g 0.6:")
for f in FAM:
    u = onp.array(out[f]["rsd_field_U_truth_by_g"]); print(f"  {f:6s} {onp.round(u - u[1], 0).tolist()}")
u = onp.array(RN["real_field_U_truth_by_g"]); print(f"  real   {onp.round(u - u[1], 0).tolist()}")
json.dump(out, open(R / f"heft_virial_gprof_k{K:g}.json", "w"), indent=1)
