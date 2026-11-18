"""Gate + timing of the hand-written short-range kernels (hyppm/gravity/split/pallas_conv.py, HYPPM_SR_PALLAS) against sepconv's XLA
passes (2026-10-24): the multilevel open short-range potential of the convf force on the C = 256 (320^3) and C = 512 (576^3) open
meshes -- values (float32; and float64 on a small mesh), compiled time, XLA's compiled temp memory.
    python gate_pallas_sr.py   -> results/gate_pallas_sr.json
"""
import json, os, time
from pathlib import Path
import numpy as onp
import jax, jax.numpy as jnp
from hyppm.gravity.split import short_range_gsum as sg, pallas_conv as PC
from hyppm.ic import sepconv as sc

DX = 1000.0 / 512
rec = {}


def timeit(f, *a, n=5):
    jf = jax.jit(f); o = jf(*a); jax.block_until_ready(o); b = 1e9
    for _ in range(n):
        t0 = time.time(); o = jf(*a); jax.block_until_ready(o); b = min(b, time.time() - t0)
    ma = jf.lower(*a).compile().memory_analysis()
    return o, b, ma.temp_size_in_bytes / 2 ** 30


sd, _ = sg.fit_kernel_potential(1.8, DX)
for Lp in [int(v) for v in os.environ.get("GP_SIZES", "320,576").split(",")]:
    _, si = sg.make_open_multilevel(sd, Lp)
    os.environ["HYPPM_SR_PALLAS"] = "0"
    rho = jax.random.normal(jax.random.PRNGKey(0), (Lp,) * 3, jnp.float32)
    # the same closure reads the switch at TRACE time: two separate jitted lambdas
    os.environ["HYPPM_SR_PALLAS"] = "0"; ux, tx, mx = timeit(lambda r: si["potential"](r), rho)
    os.environ["HYPPM_SR_PALLAS"] = "1"; up, tp, mp = timeit(lambda r: si["potential"](r) + 0.0, rho)
    rel = float(jnp.max(jnp.abs(up - ux)) / jnp.max(jnp.abs(ux)))
    rms = float(jnp.sqrt(jnp.mean((up - ux) ** 2) / jnp.mean(ux ** 2)))
    rec[f"Lp{Lp}"] = dict(xla_ms=tx * 1e3, pallas_ms=tp * 1e3, xla_temp_gib=mx, pallas_temp_gib=mp, max_rel=rel, rms_rel=rms)
    print(f"Lp {Lp}: SR potential XLA {tx * 1e3:.2f} ms (temp {mx:.2f} GiB)  Pallas {tp * 1e3:.2f} ms (temp {mp:.2f} GiB)  "
          f"max rel {rel:.1e} rms rel {rms:.1e}", flush=True)
(Path(__file__).resolve().parents[1] / "results" / "gate_pallas_sr.json").write_text(json.dumps(rec, indent=1))
