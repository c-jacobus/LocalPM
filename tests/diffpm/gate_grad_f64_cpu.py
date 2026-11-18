"""End-to-end gradient of the production model in FLOAT64 on the CPU (2026-11-16): the tight check the float32 GPU finite
differences cannot give (they are noise-limited at 0.4-2%: DIFFPM_DESIGN.md section 7).

The engine's working dtypes (chunk_hmc_mosaic.DT and fftfree_ic_chunked.DT, float32) are switched to float64 BEFORE the lightcone module is imported; a small
tile (GATE_C, default 32) wrapping onto itself; L(eps) = <ct, out(eps)> with a fixed cotangent; central differences along one white
and one smooth direction at several steps against <grad L, v>. Lightcone mode by default; SNAPSHOT=1 installs the snapshot overrides
(flat sky, single epoch, Abacus cosmology: hyppm/lightcone/snapshot_overrides.py) first.

    JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 CH_DX=3.90625 CH_GHOST=4 GATE_C=32 GATE_B=8 LH_TRACER=none LH_NCH=1 LH_NDEV=1 LH_LR=lptbc \
        python tests/diffpm/gate_grad_f64_cpu.py [tag]      -> results/gate_diffpm_grad_f64_<tag>.json
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")
import numpy as onp
import jax
import jax.numpy as jnp

assert jax.config.jax_enable_x64
from hyppm.lightcone import chunk_hmc_mosaic as M

M.DT = jnp.float64
from hyppm.ic import fftfree_ic_chunked as FIC  # noqa: E402

FIC.DT = jnp.float64                                   # the IC stage has its own working dtype
from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402

assert LH.DT == jnp.float64
SNAP = os.environ.get("SNAPSHOT", "0") == "1"
if SNAP:
    from hyppm.lightcone import snapshot_overrides as SO
    SO.apply()
C, B = int(os.environ.get("GATE_C", 32)), int(os.environ.get("GATE_B", 16))
Mdl = LH.build(C, B)
shape = Mdl["shape"]
rng = onp.random.default_rng(5)
eps = jnp.asarray(rng.standard_normal(shape))


def smooth(x, R):
    k = [2 * onp.pi * onp.fft.fftfreq(n, LH.DX) for n in shape[:-1]] + [2 * onp.pi * onp.fft.rfftfreq(shape[-1], LH.DX)]
    K2 = k[0][:, None, None] ** 2 + k[1][None, :, None] ** 2 + k[2][None, None, :] ** 2
    return onp.fft.irfftn(onp.fft.rfftn(x) * onp.exp(-0.5 * K2 * R ** 2), s=shape, axes=(0, 1, 2))


R_S = 4 * LH.DX
ct = jnp.asarray(smooth(rng.standard_normal(shape), R_S) * 1e-2)
out = lambda e: Mdl["forward"](e)[0]
Lf = lambda e: float(jnp.sum(out(e) * ct))
g, m, cache = Mdl["forward"](eps, keep=True)
print(f"[f64] dtypes: out {g.dtype}, matter {m.dtype}", flush=True)
mm = onp.asarray(m, onp.float64)
ge = onp.asarray(Mdl["grad_through"](eps, ct, cache), onp.float64)
del cache
rec = dict(C=C, B=B, dx=LH.DX, tracer=LH.TRACER_KIND, snapshot=SNAP, dtype=str(g.dtype), physics=__import__("hyppm.physics", fromlist=["x"]).MODE,
           matter_sigma_over_mean=float(mm.std() / mm.mean()), matter_max_over_mean=float(mm.max() / mm.mean()), rows=[])
print(f"[f64] evolved matter sigma {rec['matter_sigma_over_mean']:.3f} max {rec['matter_max_over_mean']:.0f}", flush=True)
for name, v in (("white", rng.standard_normal(shape)), ("smooth", smooth(rng.standard_normal(shape), R_S))):
    an = float((ge * v).sum())
    vj = jnp.asarray(v)
    for h in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
        hh = h * (1.0 if name == "white" else 1.0 / v.std())          # the same rms perturbation per cell for both directions
        fd = (Lf(eps + hh * vj) - Lf(eps - hh * vj)) / (2 * hh)
        rec["rows"].append(dict(direction=name, h_rms=h, analytic=an, fd=fd, rel=abs(fd - an) / abs(an)))
        print(f"[f64] {name:6s} h {h:.0e}: analytic {an:+.10e} fd {fd:+.10e} rel {rec['rows'][-1]['rel']:.2e}", flush=True)
rec["best_rel"] = {n: min(r["rel"] for r in rec["rows"] if r["direction"] == n) for n in ("white", "smooth")}
rec["passed"] = bool(max(rec["best_rel"].values()) < 1e-5)
print(f"[f64] best rel: {rec['best_rel']} -> {'PASS' if rec['passed'] else 'FAIL'} (bound 1e-5)", flush=True)
tag = sys.argv[1] if len(sys.argv) > 1 else f"n{int(round(1000 / LH.DX))}_c{C}_{LH.TRACER_KIND}{'_snap' if SNAP else ''}"
(Path(__file__).resolve().parents[2] / "results" / f"gate_diffpm_grad_f64_{tag}.json").write_text(json.dumps(rec, indent=1))
