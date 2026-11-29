"""hyppm/lightcone/nested.py on several MPI ranks against ONE process (DIFFPM_DESIGN.md 14.3): the same global parameters and cotangents
(functions of a seed, cropped to each rank's blocks), fields and parameter gradients saved per rank; `compare` assembles them and compares
with the one-process run (the other code path: no frames, jitted wavelet glue).

    python tests/diffpm/nested_mp_check.py run TAG                                   (one process)
    LH_DIST=1 LH_TRANSPORT=mpi srun -n 4 ... python tests/diffpm/nested_mp_check.py run TAG     (NMP_GRID=2,2,1)
    python tests/diffpm/nested_mp_check.py compare TAG_MP TAG_ONE
"""
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "investigations"))
import numpy as onp

OUT = Path(os.environ.get("NMP_DIR", "/pscratch/sd/c/cjacobus/hyppm_runs/nested_mp"))
OUT.mkdir(parents=True, exist_ok=True)
C = int(os.environ.get("NMP_C", 128))
NG = [2 * C, 2 * C]                                     # global cells per side of the two tiers
if sys.argv[1] == "compare":
    a_tag, b_tag = sys.argv[2], sys.argv[3]
    rec = {}
    for name, shp in (("g0", (NG[0],) * 3), ("g1", (NG[1],) * 3), ("m0", (NG[0],) * 3), ("m1", (NG[1],) * 3), ("gP0", (NG[0],) * 3), ("gP1", (7,) + (NG[1] // 2,) * 3)):
        full = {}
        for tag in (a_tag, b_tag):
            A = onp.zeros(shp, onp.float64)
            for f in sorted(OUT.glob(f"{tag}_r*.npz")):
                z = onp.load(f)
                o = z["o_" + name]
                blk = z[name]
                sl = tuple(slice(int(o[i]), int(o[i]) + blk.shape[-3 + i]) for i in range(3))
                A[(Ellipsis,) + sl] = blk
            full[tag] = A
        d, r = full[a_tag] - full[b_tag], full[b_tag]
        rec[name] = dict(rel_rms=float(onp.sqrt((d ** 2).mean() / (r ** 2).mean())), max_abs=float(abs(d).max()), ref_rms=float(onp.sqrt((r ** 2).mean())))
    print("[nmp] " + a_tag + " vs " + b_tag + ", rel rms: " + "  ".join(f"{k} {v['rel_rms']:.2e}" for k, v in rec.items()), flush=True)
    (REPO / "results" / f"gate_nested_mp_{a_tag}_vs_{b_tag}.json").write_text(json.dumps(rec, indent=1))
    sys.exit()
tag = sys.argv[2]
import jax
import jax.numpy as jnp
from hyppm.lightcone import nested as NS

grid = tuple(int(v) for v in os.environ["NMP_GRID"].split(",")) if os.environ.get("NMP_GRID") else None
M = NS.Nested([NS.TierSpec(256, C, 2, buffer=8, ghost=8), NS.TierSpec(512, C, 2, buffer=16, ghost=16, offset=(C // 2,) * 3)], grid=grid)
rank = M.tiers[0]["DI"].RANK
rng = onp.random.default_rng(21)
Pg = [rng.standard_normal((NG[0],) * 3, dtype=onp.float32), rng.standard_normal((7,) + (NG[1] // 2,) * 3, dtype=onp.float32)]
Wg = [rng.standard_normal((n,) * 3, dtype=onp.float32) * 1e-3 for n in NG]
po, ps = M.param_origins(), M.param_shapes()
crop = lambda a, o, n: a[(Ellipsis,) + tuple(slice(o[i], o[i] + n[-3 + i]) for i in range(3))]
P = [crop(Pg[i], po[i], ps[i]) for i in range(2)]
out = M.forward(P)
oo = [tuple(t["own_o"]) for t in M.tiers]
on = [tuple(t["own_n"]) for t in M.tiers]
cts = [crop(Wg[i], oo[i], on[i]) for i in range(2)]
g = M.vjp(cts)
sv = {}
for i in range(2):
    sv[f"g{i}"], sv[f"o_g{i}"] = onp.asarray(out[i][0]), onp.asarray(oo[i])
    sv[f"m{i}"], sv[f"o_m{i}"] = onp.asarray(out[i][1]), onp.asarray(oo[i])
    sv[f"gP{i}"], sv[f"o_gP{i}"] = onp.asarray(g[i]), onp.asarray(po[i])
onp.savez(OUT / f"{tag}_r{rank}.npz", **sv)
m1 = onp.asarray(out[1][1], onp.float64)
print(f"[nmp r{rank}] {tag}: owned blocks {on} at {oo}; tier 1 matter sigma/mean {m1.std() / m1.mean():.3f} (owned block); "
      f"grad norms {[float(onp.sqrt((onp.asarray(x, onp.float64) ** 2).sum())) for x in g]}", flush=True)
