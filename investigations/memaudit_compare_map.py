"""Before/after comparison of two MAP driver runs (same config): U per iteration, start Fisher, final state, memory."""
import json, re, sys
from pathlib import Path
import numpy as onp
A, B = sys.argv[1], sys.argv[2]
G = Path("/pscratch/sd/c/cjacobus/hyppm_runs/speed_gate"); R = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
def its(tag):
    return [float(m.group(1)) for m in re.finditer(r"^it \d+ .* U ([-0-9.e+]+) ", open(G / f"{tag}_map.log").read(), re.M)]
def mem(tag):
    a = onp.loadtxt(G / f"{tag}_map.samples", usecols=(1, 2))
    return float(a[:, 0].max() / 2 ** 20), float(a[:, 1].max() / 1024), float(a[:, 0].mean() / 2 ** 20), float(a[:, 1].mean() / 1024)
def wall(tag):
    t = onp.loadtxt(G / f"{tag}_map.samples", usecols=(0,)); return float(t[-1] - t[0])
out = {}
uA, uB = its(A), its(B)
out["U_per_iteration"] = dict(before=uA, after=uB, max_rel=max(abs(a - b) / abs(a) for a, b in zip(uA, uB)))
fA = json.load(open(R / f"lightcone_map_sharded_{A}_map" / "fisher_start.json"))
fB = json.load(open(R / f"lightcone_map_sharded_{B}_map" / "fisher_start.json"))
out["start_fisher"] = dict(before=[f["F"] for f in fA], after=[f["F"] for f in fB],
                           max_rel=max(abs(a["F"] - b["F"]) / abs(a["F"]) for a, b in zip(fA, fB)))
sA = sorted((R / f"lightcone_map_sharded_{A}_map" / "state").glob("state_r0*.npy"))
sB = sorted((R / f"lightcone_map_sharded_{B}_map" / "state").glob("state_r0*.npy"))
if sA and sB:
    import os
    xa = onp.load(max(sA, key=os.path.getmtime)); xb = onp.load(max(sB, key=os.path.getmtime))
    out["final_state"] = dict(max_rel=float(abs(xa - xb).max() / abs(xa).max()), rms_rel=float(onp.sqrt(((xa - xb) ** 2).mean() / (xa ** 2).mean())))
for t in (A, B):
    h, g, hm, gm = mem(t)
    out[f"mem_{t}"] = dict(host_peak_GiB=h, gpu_peak_GiB=g, host_mean_GiB=hm, gpu_mean_GiB=gm, wall_s=wall(t))
print(json.dumps(out, indent=1))
json.dump(out, open(G / f"compare_{A}_{B}.json", "w"), indent=1)
