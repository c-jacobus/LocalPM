"""Gate of hyppm/ic/wavelet.py (DIFFPM_DESIGN.md section 14, step 2), float64 on the CPU:
  (1) the scaling coefficients ARE restriction.restrict (the engine's coarse noise)            <= 1e-12
  (2) synthesize(analyze(x)) = x and analyze(synthesize(c)) = c  (W^T W = W W^T = I)            <= 1e-12
  (3) dot test <W x, c> = <x, W^T c>                                                            <= 1e-12
  (4) whiteness: every sub-band of unit white noise has unit variance (within sampling error)
  (5) a truncated field (finest details dropped) restricts to the SAME coarser coefficients     <= 1e-12
    JAX_PLATFORMS=cpu python tests/diffpm/wavelet_check.py     -> results/gate_wavelet.json
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_ENABLE_X64", "1")
import numpy as onp
import jax
import jax.numpy as jnp

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from hyppm.ic import wavelet as wv, restriction as rs  # noqa: E402

N, L = int(os.environ.get("WV_N", 64)), int(os.environ.get("WV_L", 2))
shape = (N, N + 16, N - 16)                                   # non-cubic on purpose
x = jax.random.normal(jax.random.PRNGKey(3), shape, jnp.float64)
rel = lambda a, b: float(jnp.max(jnp.abs(a - b)) / jnp.max(jnp.abs(b)))
flat = lambda c, det: jnp.concatenate([c.ravel()] + [d.ravel() for d in det])

c, det = wv.analyze(x, L)
rec = dict(shape=list(shape), levels=L, dtype=str(x.dtype))
rec["scaling_vs_restrict"] = rel(c, rs.restrict(x, "coif3", L))
rec["synth_of_analyze"] = rel(wv.synthesize(c, det), x)
c2 = jax.random.normal(jax.random.PRNGKey(4), c.shape, jnp.float64)
d2 = [jax.random.normal(jax.random.PRNGKey(5 + i), d.shape, jnp.float64) for i, d in enumerate(det)]
y2 = wv.synthesize(c2, d2)
ca, da = wv.analyze(y2, L)
rec["analyze_of_synth"] = rel(flat(ca, da), flat(c2, d2))
lhs, rhs = float(jnp.vdot(flat(c, det), flat(c2, d2))), float(jnp.vdot(x, y2))
rec["dot_test"] = abs(lhs - rhs) / abs(rhs)
rec["norm_ratio_minus_1"] = float(jnp.vdot(flat(c, det), flat(c, det)) / jnp.vdot(x, x) - 1)
rec["subband_var"] = dict(scaling=float(jnp.var(c)), details=[[float(jnp.var(d[b])) for b in range(7)] for d in det])
xt = wv.synthesize(c, [None] + det[1:])                      # the finest details dropped: a region one tier coarser
ct, dt = wv.analyze(xt, L)
rec["truncated_keeps_coarser"] = rel(flat(ct, dt[1:]), flat(c, det[1:]))
rec["truncated_finest_is_zero"] = float(jnp.max(jnp.abs(dt[0])))
ana, syn = jax.jit(lambda a: wv.analyze(a, L)), jax.jit(lambda a, b: wv.synthesize(a, b))
jax.block_until_ready(ana(x)); jax.block_until_ready(syn(c, det))
t = time.perf_counter(); jax.block_until_ready(ana(x)); t1 = time.perf_counter(); jax.block_until_ready(syn(c, det)); t2 = time.perf_counter()
rec["time_s"] = dict(analyze=t1 - t, synthesize=t2 - t1, device=str(jax.devices()[0]))
tol = 1e-12 if x.dtype == jnp.float64 else 2e-5
rec["passed"] = bool(max(rec["scaling_vs_restrict"], rec["synth_of_analyze"], rec["analyze_of_synth"], rec["dot_test"],
                         abs(rec["norm_ratio_minus_1"]), rec["truncated_keeps_coarser"], rec["truncated_finest_is_zero"]) < tol)
print("[wavelet] " + "  ".join(f"{k} {v:.1e}" for k, v in rec.items() if isinstance(v, float)), flush=True)
print(f"[wavelet] sub-band variances: scaling {rec['subband_var']['scaling']:.3f}, finest details "
      + " ".join(f"{v:.3f}" for v in rec["subband_var"]["details"][0]) + f"; {'PASS' if rec['passed'] else 'FAIL'}", flush=True)
(REPO / "results" / os.environ.get("WV_OUT", "gate_wavelet.json")).write_text(json.dumps(rec, indent=1))
assert rec["passed"]

# ---- the tile-window form: coefficient windows (cut with wrap from the periodic arrays) -> a fine window, vs the periodic synthesis
def cut(a, s0, s1, shp):
    ix = [onp.arange(s0[i], s1[i]) % shp[i] for i in range(3)]
    return a[..., ix[0][:, None, None], ix[1][None, :, None], ix[2][None, None, :]]


lo, n = (-5, 13, 30), (40, 37, 22)                              # crosses the periodic boundary; odd starts and sizes
boxes = wv.window_boxes(lo, n, L)
dw = [cut(det[l], *boxes[l], det[l].shape[1:]) for l in range(L)]
cw = cut(c, *boxes[-1], c.shape)
xw = wv.synthesize_window(cw, dw, lo, n)
ref = cut(x, lo, tuple(a + b for a, b in zip(lo, n)), x.shape)
rec["window_vs_periodic"] = rel(xw, ref)
rec["window_reach"] = list(wv.reach())
rec["window_coeff_halo_cells"] = [[int(lo[i] // 2 ** (l + 1) - boxes[l][0][i]) for i in range(3)] for l in range(L)]
print(f"[wavelet] window form vs periodic {rec['window_vs_periodic']:.1e}; reach (dmax, dmin) {rec['window_reach']}; coefficient halo per "
      f"level (cells of that level, low side) {rec['window_coeff_halo_cells']}", flush=True)
rec["passed"] = bool(rec["passed"] and rec["window_vs_periodic"] < tol)
(REPO / "results" / os.environ.get("WV_OUT", "gate_wavelet.json")).write_text(json.dumps(rec, indent=1))
assert rec["passed"]
