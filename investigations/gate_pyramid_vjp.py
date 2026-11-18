"""Gate + benchmark of the pyramid short range's fast path (pyramid_sr.make_fast: Pallas forward, hand-coded adjoint; 2026-11-04).
Correctness at n0 = 160 (float32): fast forward vs the XLA reference (pyramid_sr.make + force_from), the dot-product test of the
hand-coded transpose <F_bar, A(x, e)> = <A^T F_bar, (x, e)>, and the transpose vs jax.vjp of the XLA reference. Timing at the
production 2x mesh of a C = 256 + 24 chunk (n0 = 640): forward and forward + VJP of
  * the current multilevel short range (make_open_multilevel), XLA, VJP by autodiff;
  * the same with its explicit transpose -S (sum_a D_a g_a) as the lightcone convf uses it, XLA and HYPPM_SR_PALLAS;
  * the pyramid, XLA, VJP by autodiff;
  * the pyramid fast path (Pallas + hand adjoint), with the long range merged (extra).
    python gate_pyramid_vjp.py   -> results/gate_pyramid_vjp.json"""
import json, os, sys, time
from pathlib import Path
import numpy as onp
import jax
import jax.numpy as jnp
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm.gravity.split import short_range_gsum as sg, pyramid_sr as PY

DX = 1000 / 1024
h0 = DX / 2
sd, _ = sg.fit_kernel_potential(3.6, h0)
dtaps = sd[1]
rec = {}


def rel(a, b):
    return float(jnp.sqrt(jnp.sum((a - b) ** 2) / jnp.sum(b ** 2)))


# ---- correctness, n0 = 160
n0 = 160
fast, fi = PY.make_fast(sd, n0)
pot, pi = PY.make(sd, n0)
k1, k2, k3 = jax.random.split(jax.random.PRNGKey(0), 3)
x = jax.random.normal(k1, (n0,) * 3, jnp.float32)
e = 0.1 * jax.random.normal(k2, fi["extra_shape"], jnp.float32)
Fb = jax.random.normal(k3, (3,) + (n0,) * 3, jnp.float32)
ref = lambda xx, ee: PY.force_from(pot(xx, extra=ee), dtaps, pi["out_halo"])
F_ref, F_fast = ref(x, e), fast(x, e)
rec["fwd_fast_vs_xla"] = rel(F_fast, F_ref)
_, vj = jax.vjp(fast, x, e)
xb, eb = vj(Fb)
lhs = float(jnp.sum(Fb.astype(jnp.float64) * F_fast.astype(jnp.float64)))
rhs = float(jnp.sum(xb.astype(jnp.float64) * x) + jnp.sum(eb.astype(jnp.float64) * e))
rec["dot_test_rel"] = abs(lhs - rhs) / abs(lhs)
_, vr = jax.vjp(ref, x, e)
xr, er = vr(Fb)
rec["vjp_rho_fast_vs_autodiff_xla"] = rel(xb, xr)
rec["vjp_extra_fast_vs_autodiff_xla"] = rel(eb, er)
print("[gate n0=160]", json.dumps(rec), flush=True)


if os.environ.get("GV_TIMING", "1") == "0":
    sys.exit(0)
# ---- timing, n0 = 640
def tm(f, *a, reps=5):
    jf = jax.jit(f)
    try:
        r = jf(*a); jax.block_until_ready(r)
    except Exception as ex:
        print("   failed:", repr(ex)[:160], flush=True)
        return float("nan"), float("nan")
    b = 1e9
    for _ in range(reps):
        t0 = time.time(); jax.block_until_ready(jf(*a)); b = min(b, time.time() - t0)
    try:
        temp = jf.lower(*a).compile().memory_analysis().temp_size_in_bytes / 2 ** 30
    except Exception:
        temp = float("nan")
    return b * 1e3, temp


n0 = 640
x = jax.random.normal(k1, (n0,) * 3, jnp.float32)
Fb = jax.random.normal(k3, (3,) + (n0,) * 3, jnp.float32)
T = {}


def fv(f, *args):                 # forward, and forward + VJP wrt every argument
    def both(*a):
        o, vj = jax.vjp(f, *a)
        return vj(Fb)
    return tm(f, *args), tm(both, *args)


for pal in ("0", "1"):
    os.environ["HYPPM_SR_PALLAS"] = pal
    mlf, mli = sg.make_open_multilevel(sd, n0)
    potm, derm = mli["potential"], mli["deriv"]

    def ml_T(g):                  # the explicit transpose the lightcone convf uses: -S (sum_a D_a g_a), zero-padded derivative
        return -potm(sum(derm(g[a], a) for a in range(3)))

    if pal == "0":
        T["multilevel_xla_autodiff"] = fv(mlf, x)
    T[f"multilevel_explicitT_{'pallas' if pal == '1' else 'xla'}"] = (tm(mlf, x), tm(lambda xx: (mlf(xx), ml_T(Fb)), x))
os.environ["HYPPM_SR_PALLAS"] = "0"
pot, pi = PY.make(sd, n0)
e = 0.1 * jax.random.normal(k2, pi["sizes"][1:2] * 3, jnp.float32) if False else 0.1 * jax.random.normal(k2, (n0 // 2 + 32,) * 3, jnp.float32)
T["pyramid_xla_autodiff"] = fv(lambda xx, ee: PY.force_from(pot(xx, extra=ee), dtaps, pi["out_halo"]), x, e)
fast, fi = PY.make_fast(sd, n0)
T["pyramid_fast_handadjoint"] = fv(fast, x, e)
for k, ((tf, mf), (tb, mb)) in T.items():
    print(f"  {k:40s} forward {tf:6.1f} ms (temp {mf:5.2f} GiB)   forward + VJP {tb:6.1f} ms (temp {mb:5.2f} GiB)", flush=True)
rec["timing_n640"] = {k: dict(fwd_ms=v[0][0], fwd_temp_gib=v[0][1], fwd_vjp_ms=v[1][0], fwd_vjp_temp_gib=v[1][1]) for k, v in T.items()}
rec["gpu"] = jax.devices()[0].device_kind
(Path(__file__).resolve().parents[1] / "results" / "gate_pyramid_vjp.json").write_text(json.dumps(rec, indent=1))
