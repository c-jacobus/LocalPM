"""Gate: the onion with EVERY tier's noise on demand (ON_BLOCK_NOISE=1: root BlockNoise, finer tiers ComposedNoise) against the old host path
fed the SAME noise (ON_BLOCK_NOISE=host: the providers materialised on the host, synth_blocked + whole-box arrays), pilot layout, float64.
Threshold rel rms 1e-6 (the GPU atomic deposits are not bit-reproducible run to run).
Per tier: the saved light-cone matter fields compared cell by cell (max |diff|, rel rms) and the absolute moments of each.
    python gate_onion_provider.py [host_dir prov_dir] -> results/gate_onion_provider.json"""
import json, sys
from pathlib import Path
import numpy as onp
REPO = Path(__file__).resolve().parents[1]
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs/onion")
A, B = (Path(sys.argv[1]), Path(sys.argv[2])) if len(sys.argv) > 2 else (R / "bn_gate_host", R / "bn_gate_prov")
out = {}
for t in range(8):
    fa, fb = A / f"tier{t}_matter.npy", B / f"tier{t}_matter.npy"
    if not (fa.exists() and fb.exists()):
        continue
    a, b = onp.load(fa).astype(onp.float64), onp.load(fb).astype(onp.float64)
    d = b - a
    mom = lambda x: dict(mean=float(x.mean()), sigma=float(x.std()), skew=float((((x - x.mean()) / x.std()) ** 3).mean()), max=float(x.max()))
    out[f"tier{t}"] = dict(n=a.shape[0], max_abs=float(abs(d).max()), rel_rms=float(onp.sqrt((d ** 2).mean() / a.var())), host=mom(a), provider=mom(b))
    print(t, out[f"tier{t}"], flush=True)
rA = json.load(open(A / "onion_record.json")); rB = json.load(open(B / "onion_record.json"))
out["wavelet_provider"] = [t.get("wavelet") for t in rB["tiers"]]
out["noise_moments"] = dict(host=[t.get("noise") for t in rA["tiers"]], provider=[t.get("noise") for t in rB["tiers"]])
ok = all(v["rel_rms"] < 1e-6 for k, v in out.items() if k.startswith("tier")) and len([k for k in out if k.startswith("tier")]) >= 2
out["verdict"] = "PASS" if ok else "FAIL"
print(out["verdict"])
(REPO / "results" / "gate_onion_provider.json").write_text(json.dumps(out, indent=1))
