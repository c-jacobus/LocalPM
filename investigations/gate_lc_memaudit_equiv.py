"""Equivalence gate for the 2x-mesh memory work (2026-11-04, PM_CONVOLUTION_DESIGN.md "Memory of the 2x mesh"): the full lightcone model
(FFT-free ICs, N-body, crossing, PGD, HEFT painting) on one chunk, forward fields and gradient, under whatever switches the environment
sets; a second mode compares saved runs. The reference is the ORIGINAL path, every memory switch off:
    LH_PYR_PERCOMP=0 LH_PYR_DG=0 LH_QGRAPH=0 LH_LCCACHE_PARK=0 LH_BWD_SPLIT=0 LH_BLC_RECOMP=0 LH_BWD_LATE_SPLIT=0 LH_BWD_DONATE=0 PYR_STREAM=0
(the no-negative-load Pallas passes and the in-graph IC masks / PGD weights have no switch: they are exact by their own gates). Run the
reference twice to measure the float32 atomic-scatter floor; a change passes if it differs from the reference no more than the
reference differs from itself.
    LH_NCH=1 LH_NDEV=1 LH_DEVCACHE=lite LH_TRACER=heft LH_LR=lptbc CH_GHOST=8 LH_MF=2 BENCH_C=128 python gate_lc_memaudit_equiv.py run OUT.npz
    python gate_lc_memaudit_equiv.py compare NEW.npz REF.npz REF2.npz   -> results/gate_lc_memaudit_equiv.json (appended by label)"""
import json, os, sys
from pathlib import Path
import numpy as onp

if sys.argv[1] == "compare":
    a, b, c = (onp.load(f) for f in sys.argv[2:5])
    r = lambda x, y: float(onp.sqrt(((x - y) ** 2).mean() / (y ** 2).mean()))
    cos = lambda x, y: float((x * y).sum() / onp.sqrt((x * x).sum() * (y * y).sum()))
    rec = {k: dict(new_vs_ref=r(a[k], b[k]), ref_rerun=r(c[k], b[k])) for k in ("g", "m", "ge")}
    rec["ge_cosine_new"], rec["ge_cosine_ref_rerun"] = cos(a["ge"], b["ge"]), cos(c["ge"], b["ge"])
    rec["pass"] = all(rec[k]["new_vs_ref"] <= 1.5 * rec[k]["ref_rerun"] + 1e-7 for k in ("g", "m", "ge"))
    for k in ("g", "m", "ge"):
        print(f"{k:3s} new vs reference {rec[k]['new_vs_ref']:.2e}   reference rerun {rec[k]['ref_rerun']:.2e}")
    print(f"ge cosine new {rec['ge_cosine_new']:.7f}, reference rerun {rec['ge_cosine_ref_rerun']:.7f}; PASS {rec['pass']}")
    out = Path(__file__).resolve().parents[1] / "results" / "gate_lc_memaudit_equiv.json"
    allr = json.loads(out.read_text()) if out.exists() else {}
    allr[os.environ.get("GATE_LABEL", Path(sys.argv[2]).stem)] = rec
    out.write_text(json.dumps(allr, indent=1))
    sys.exit(0)

from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402
import jax  # noqa: E402

Mdl = LH.build(int(os.environ.get("BENCH_C", 128)), int(os.environ.get("BENCH_B", 24)))
eps = jax.random.normal(jax.random.PRNGKey(0), Mdl["shape"], LH.DT)
ct = jax.random.normal(jax.random.PRNGKey(1), Mdl["shape"], LH.DT) * 1e-3
g, m, cache = Mdl["forward"](eps, keep=True)
ge = Mdl["grad_through"](eps, ct, cache)
onp.savez(sys.argv[2], g=onp.asarray(g), m=onp.asarray(m), ge=onp.asarray(ge))
print("saved", sys.argv[2], flush=True)
