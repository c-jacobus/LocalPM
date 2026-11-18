"""Gate + timing of the cascade fine IC synthesis (hyppm/ic/sepconv_cascade.py) against the production sepconv.synthesize_fine and
its hand-written transpose (fftfree_ic_chunked.fine_linear), 2026-11-15: white noise on a (N + 2 halo)^3 window;
  k-resolved P_new / P_ref - 1 and 1 - r of delta and psi (the WHOLE band to Nyquist), the max pointwise difference,
  the transpose dot-product test, warm times of forward and transpose (both operators: the main one and the psi_2 one).
    GATE_N=256 python gate_ic_cascade.py -> results/gate_ic_cascade_n{N}.json"""
import json, os, time
from pathlib import Path
import numpy as onp
import jax, jax.numpy as jnp
from hyppm.ic import sepconv as sc, sepconv_cascade as SC, fftfree_ic_chunked as FIC

N = int(os.environ.get("GATE_N", 256))
F = FIC.load_fits(1.953125)
REC = dict(N=N, sepconv_pallas=os.environ.get("SEPCONV_PALLAS", "0"))


def tm(f, *a, rep=3):
    r = f(*a); jax.block_until_ready(r); best = 1e30
    for _ in range(rep):
        t = time.time(); r = f(*a); jax.block_until_ready(r); best = min(best, time.time() - t)
    return r, best


def bands(a, b):
    A, Bf = onp.fft.rfftn(onp.asarray(a, onp.float64)), onp.fft.rfftn(onp.asarray(b, onp.float64))
    n = a.shape[0]
    k1 = onp.fft.fftfreq(n) * 2; kr = onp.fft.rfftfreq(n) * 2          # in units of k_Nyq
    K = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kr[None, None, :] ** 2)
    out = []
    for lo, hi in ((0, 0.2), (0.2, 0.4), (0.4, 0.65), (0.65, 0.85), (0.85, 1.0), (1.0, 1.8)):
        m = (K > lo) & (K <= hi)
        pa, pb, x = (abs(A[m]) ** 2).sum(), (abs(Bf[m]) ** 2).sum(), (A[m] * Bf[m].conj()).real.sum()
        out.append((lo, hi, float(pa / pb - 1), float(1 - x / onp.sqrt(pa * pb))))
    return out


for name, spec, halo, fields in (("main", F["spec"], FIC.HF, ("delta", "psi")), ("psi2", F["pspec"], FIC.HP, ("psi",))):
    eps = jax.random.normal(jax.random.PRNGKey(1), (N + 2 * halo,) * 3, jnp.float32)
    prog = SC.build(spec, halo, fields, exact=os.environ.get("GATE_ZF", "0") != "1")
    print(f"[cascade] {name}: exact {prog['exact']} trunc {prog['trunc']:.3f} zero-fill passes {prog['zero_fill_passes']}", flush=True)
    sc.CASCADE = "0"                                    # this gate's reference is the ORIGINAL pass list, whatever the default
    ref_f = FIC.fine_linear(spec, halo, fields)
    new_f = jax.jit(lambda e: SC.forward(e, prog))
    r, t_ref = tm(jax.jit(ref_f), eps)
    v, t_new = tm(new_f, eps)
    rec = dict(tap_passes_ref=sum((3 if cd and "delta" in fields else 0) * len(g) + (8 if cp else 0) * len(g) - (2 * len(g) if cd and cp and "delta" in fields else 0)
                                  for g, cd, cp in zip(spec.g_taps, spec.c_delta, spec.c_phi)), tap_passes_new=prog["tap_passes"],
               t_forward_ref=t_ref, t_forward_new=t_new)
    for fld in fields:
        a, b = (v[fld], r[fld]) if fld == "delta" else (v[fld][0], r[fld][0])
        rec[f"{fld}_max_abs_over_std"] = float(jnp.max(jnp.abs(a - b)) / jnp.std(b))
        rec[f"{fld}_rms_rel"] = float(jnp.linalg.norm((a - b).astype(jnp.float64)) / jnp.linalg.norm(b.astype(jnp.float64)))
        rec[f"{fld}_bands_kNyq"] = bands(a, b)
        print(f"[cascade] {name} {fld}: max |d| / std {rec[fld + '_max_abs_over_std']:.2e}  rms rel {rec[fld + '_rms_rel']:.2e}  " +
              "  ".join(f"[{lo:g}-{hi:g}] {p:+.1e} {q:.1e}" for lo, hi, p, q in rec[f"{fld}_bands_kNyq"]), flush=True)
    ct = {f: jax.random.normal(jax.random.PRNGKey(2 + i), r[f].shape, jnp.float32) for i, f in enumerate(fields)}
    new_T = jax.jit(lambda c: SC.transpose(eps.shape, c, prog))
    ref_T = jax.jit(lambda c: ref_f.T(eps.shape, c))
    gT, tT_new = tm(new_T, ct)
    _, tT_ref = tm(ref_T, ct)
    lhs = sum(float(jnp.sum(ct[f].astype(jnp.float64) * v[f])) for f in fields)
    rhs = float(jnp.sum(gT.astype(jnp.float64) * eps))
    rec.update(t_transpose_ref=tT_ref, t_transpose_new=tT_new, dot_rel=abs(lhs - rhs) / abs(lhs))
    print(f"[cascade] {name}: tap-passes {rec['tap_passes_ref']} -> {rec['tap_passes_new']}; forward {1e3 * t_ref:.0f} -> {1e3 * t_new:.0f} ms; "
          f"transpose {1e3 * tT_ref:.0f} -> {1e3 * tT_new:.0f} ms; transpose dot test rel {rec['dot_rel']:.1e}", flush=True)
    REC[name] = rec
    del eps, r, v, gT, ct
(Path(__file__).resolve().parents[1] / "results" / f"gate_ic_cascade_n{N}{os.environ.get('GATE_TAG', '')}.json").write_text(json.dumps(REC, indent=1))
