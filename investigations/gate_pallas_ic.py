"""Gate + timing of the Pallas major-axis passes in the FFT-free IC's fine synthesis and its explicit transpose (SEPCONV_PALLAS=1,
2026-10-24) against sepconv's XLA passes, at the production pass-2 windows (C = 256: 450^3, C = 512: 706^3, the module's slabs):
values, compiled time, compiled temp memory.   python gate_pallas_ic.py  -> results/gate_pallas_ic.json"""
import json, os, time
from pathlib import Path
import numpy as onp
import jax, jax.numpy as jnp
from hyppm.ic import fftfree_ic_chunked as FIC

F = FIC.load_fits(1000.0 / 512)
DT, HF = FIC.DT, FIC.HF
rec = {}


def timeit(f, *a, n=3):
    jf = jax.jit(f); o = jf(*a); jax.block_until_ready(o); b = 1e9
    for _ in range(n):
        t0 = time.time(); o = jf(*a); jax.block_until_ready(o); b = min(b, time.time() - t0)
    ma = jf.lower(*a).compile().memory_analysis()
    return o, b, ma.temp_size_in_bytes / 2 ** 30


for C in [int(v) for v in os.environ.get("GI_C", "256,512").split(",")]:
    nR = C + 2 * FIC.E1
    nslab = max(1, (nR + 2 * HF) // 352)
    nslab_b = max(nslab, -(-(nR + 2 * HF) // 400))
    fine = FIC.fine_linear(F["spec"], HF)
    e2 = jax.random.normal(jax.random.PRNGKey(0), (nR + 2 * HF,) * 3, DT)
    fwd = lambda e: FIC.slab_valid(fine, e, HF, nslab)
    ct = {k: jax.random.normal(jax.random.PRNGKey(i + 1), v.shape, DT) for i, (k, v) in enumerate(jax.eval_shape(fwd, e2).items())}
    T = lambda c: FIC.slab_valid_T(fine.T, e2.shape, c, HF, nslab_b)
    out = {}
    for v in ("0", "1"):
        os.environ["SEPCONV_PALLAS"] = v
        of, tf, mf = timeit(lambda e: FIC.slab_valid(fine, e, HF, nslab), e2)       # a fresh closure: traced under this setting
        ot, tt, mt = timeit(lambda c: FIC.slab_valid_T(fine.T, e2.shape, c, HF, nslab_b), ct)
        out[v] = (of, ot)
        rec[f"C{C}_pallas{v}"] = dict(fwd_ms=tf * 1e3, fwd_temp_gib=mf, T_ms=tt * 1e3, T_temp_gib=mt)
        print(f"C {C} (window {nR + 2 * HF}^3, slabs {nslab}/{nslab_b}) SEPCONV_PALLAS={v}: fine synthesis {tf * 1e3:.0f} ms (temp {mf:.2f} GiB), "
              f"transpose {tt * 1e3:.0f} ms (temp {mt:.2f} GiB)", flush=True)
    rel = lambda a, b: float(jnp.max(jnp.abs(a - b)) / jnp.max(jnp.abs(b)))
    rf = {k: rel(out["1"][0][k], out["0"][0][k]) for k in out["0"][0]}
    rt = rel(out["1"][1], out["0"][1])
    rec[f"C{C}_maxrel"] = dict(fwd=rf, T=rt)
    print(f"   max rel diff: forward {rf}, transpose {rt:.1e}", flush=True)
    l = sum(float(jnp.sum(ct[k].astype(jnp.float64) * out["1"][0][k])) for k in ct)
    r = float(jnp.sum(e2.astype(jnp.float64) * out["1"][1]))
    rec[f"C{C}_dot_test_pallas"] = abs(l - r) / abs(l)
    print(f"   Pallas pair dot-product test rel {abs(l - r) / abs(l):.1e}", flush=True)
    del e2, ct, out
(Path(__file__).resolve().parents[1] / "results" / "gate_pallas_ic.json").write_text(json.dumps(rec, indent=1))
