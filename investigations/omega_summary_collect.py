"""Collect the numbers behind the sampling-pipeline summary (SAMPLING_RESULTS 9.17-9.41) from the saved chain states -> results/omega_summary_numbers.json.
CPU only; read-only on the chains. Convention: burn-in max(100, 30%) of the post-release trajectories; release = the first move of Omega_m."""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from omega_chain_diag import tau_int  # noqa: E402

R = "/pscratch/sd/c/cjacobus/hyppm_runs"
OUT = "/global/u1/c/cjacobus/LocalPM/results"
TRUE = 0.3175


def hist(tag, c):
    f = f"{R}/omega_hmc_{tag}/chain{c}/state.npz"
    if not os.path.exists(f):
        return None
    return json.loads(str(np.load(f, allow_pickle=True)["hist"]))


def trace(tag, c):
    h = hist(tag, c)
    if h is None:
        return None
    i0 = next((i for i, r in enumerate(h) if r["om"] != h[0]["om"]), len(h))
    return dict(start=h[0]["om"], release=i0, n=len(h), om=[r["om"] for r in h[i0:]], stein0=[r["stein"][0] for r in h[i0:] if r.get("stein")])


def stats(tag, c):
    t = trace(tag, c)
    if t is None or len(t["om"]) < 150:
        return dict(tag=tag, chain=c, start=None if t is None else t["start"], post=0 if t is None else len(t["om"]), usable=False)
    om = np.array(t["om"]); nb = max(100, int(0.3 * len(om))); x = om[nb:]; tau = tau_int(x)
    return dict(tag=tag, chain=c, start=t["start"], post=len(om), usable=True, mean=float(x.mean()), sd=float(x.std()), tau=float(tau), ess=float(len(x) / tau),
                half1=float(x[:len(x) // 2].mean()), half2=float(x[len(x) // 2:].mean()))


def scoreruns(tag):
    out = {}
    for f in sorted(glob.glob(f"{R}/omega_hmc_{tag}/chain0/tiscore2_*.npz")):
        if "_snap" in f:
            continue
        z = np.load(f); a = z["a"]; w = 25
        x = a[-100:]; tau = tau_int(x)
        out[f"{float(z['om']):.4f}"] = dict(n=len(a), a25=[float(a[i:i + w].mean()) for i in range(0, len(a) - w + 1, w)], last100=float(x.mean()),
                                            se=float(x.std() / np.sqrt(len(x) / tau)), acc_last=float(z["acc"][-100:].mean()))
    return out


res = dict(true=TRUE)
# 1. the defect and the fix, same mock (seed 0, S3): state-built shear vs partial coordinates (old forward both)
res["shear"] = {f"c{c}": trace("per128s3x", c) for c in range(4)}
res["shear_truth"] = trace("per128s3x_truth", 0)
res["partial"] = {f"c{c}": trace("per128s3p", c) for c in range(4)}
# 2. truth-free, coefficients held
tf = {"HEFT": {2: [("msh_s2", 0)], 3: [("msh_s3", 0)], 4: [("msh_s4", 0)], 5: [("msh_s5", 2)], 6: [("msh_s6", 0)], 7: [("msh_s7", 2)], 8: [("msh_s8", 2)]},
      "S3": {0: [("jt128s3split", 0), ("jt128s3split", 2)], 1: [("mss3_s1", 0), ("mss3_s1", 2)], 5: [("mss3_s5", 0), ("mss3_s5", 2)], 6: [("mss3_s6", 0), ("mss3_s6", 2)],
             7: [("mss3_s7", 0), ("mss3_s7", 2)], 8: [("mss3_s8", 0), ("mss3_s8", 2)]}}
res["truthfree"] = {tr: {str(s): [stats(*c) for c in cs] for s, cs in seeds.items()} for tr, seeds in tf.items()}
# 3. the score test
res["score"] = {k: scoreruns(k) for k in ("ti2h_s2", "ti2p_s2", "ti2w_s2", "ti2w1_s2", "ti2p3_s5")}
# 4. bias-marginalised field chains
res["bm_chains"] = {k: trace(*k.split("/")) for k in ("mshbm_s2/0", "mshbm_s2/2", "mshbm_s3/0", "mshbm_s3/2", "mshb1_s2/2", "mshb1_s3/2", "ms3bph_s5/0", "ms3bph_s5/2")}
# 5. 256^3
res["c256"] = {f"c{c}": trace("ms3bp256_s5", c) for c in range(4)}
# 6. P(k) JSONs
pk = {}
for tag, tr, kk in (("heft_r128_b250", "HEFT 250", range(5)), ("heft_r256_b500", "HEFT 500", range(5)), ("s3_r128_b250", "S3 250", range(8))):
    rows = []
    for k in kk:
        f = f"{OUT}/omega_pksbib_{tag}_m{k}_phys.json"
        if os.path.exists(f):
            d = json.load(open(f)); rows.append(dict(mock=k, held=d["held"]["mean"], held_sd=d["held"]["sd"], free=d["free"]["mean"], free_sd=d["free"]["sd"], rhat=d["free"]["rhat"], c=d["free"]["c_mean"]))
    pk[tr] = rows
res["pk"] = pk
json.dump(res, open(f"{OUT}/omega_summary_numbers.json", "w"), default=float)

print("== truth-free, held c")
for tr, seeds in res["truthfree"].items():
    off = []
    for s, cs in seeds.items():
        use = [c for c in cs if c["usable"]]
        print(tr, "seed", s, " | ".join(f"c{c['chain']} from {c['start'] if c['start'] is None else round(c['start'], 3)}: " + (f"{c['mean']:.4f}+-{c['sd']:.4f} n{c['post']} ESS{c['ess']:.0f} ({c['half1']:.3f}/{c['half2']:.3f})" if c["usable"] else f"post {c['post']} unusable") for c in cs))
        if use:
            off.append(np.mean([c["mean"] for c in use]) - TRUE)
    off = np.array(off); print(f"  {tr}: mean offset {off.mean():+.4f} +- {off.std(ddof=1) / np.sqrt(len(off)):.4f} ({len(off)} seeds, sd {off.std(ddof=1):.4f})")
print("== score, last 100")
for k, v in res["score"].items():
    print(k, {o: (d["n"], round(d["last100"]), round(d["se"]), round(d["acc_last"], 2)) for o, d in v.items()})
print("== marg chains")
for k, v in res["bm_chains"].items():
    if v and v["om"]:
        om = np.array(v["om"]); print(k, "start", round(v["start"], 3), "rel", v["release"], "post", len(om), "max", round(om.max(), 3), "last100", round(om[-100:].mean(), 4), "+-", round(om[-100:].std(), 4), "stein0", round(float(np.nanmean(v["stein0"][-100:])), 2))
print("== pk")
for k, v in pk.items():
    if v:
        print(k, "held", round(np.mean([r["held"] for r in v]), 4), "free", round(np.mean([r["free"] for r in v]), 4), "sd", round(np.mean([r["free_sd"] for r in v]), 4))
