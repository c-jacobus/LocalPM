"""DIFFPM_DESIGN.md 14.2, the nesting gate through the FULL forward (ICs + 2LPT start + long range + N-body + lightcone crossing + matter
painting): an inner box that is periodic only as bookkeeping, with the OUTER box's IR fields, against the outer periodic box at the same
tier (the exact reference for the inner region). Same observer (both boxes centred on it). See gate_nested_ic.py for the IC-only version.

  NEST=outer : forward on the outer box; saves the noise, the IR fields and the lightcone matter field.
  NEST=inner : the inner box (half the side, centred): noise = the outer noise on its region, IR fields = the outer ones on its region
               (HYPPM_IC_IR_EXT=1; NEST_INT=1 = its own IR level). Matter field vs the outer box's by distance to the inner box's nearest
               face: rms of the difference / rms of the field, and the correlation coefficient, per distance shell; plus the absolute
               check of the reference (sigma, skewness, max of delta).
"""
import json
import os
from pathlib import Path

import numpy as onp
from hyppm.lightcone import lightcone_hmc_mosaic as LH
from hyppm import physics as PH
from hyppm.ic import fftfree_ic_chunked as FIC, irlevel as IL, restriction as RS
import jax
import jax.numpy as jnp

MODE = os.environ["NEST"]
SAVE = Path(os.environ.get("NEST_DIR", "/pscratch/sd/c/cjacobus/hyppm_runs/nested_ic"))
SAVE.mkdir(parents=True, exist_ok=True)
C, B = int(os.environ.get("GATE_C", 256)), int(os.environ.get("GATE_B", 16))
Mdl = LH.build(C, B)
shape = Mdl["shape"]
N = shape[0]
assert shape[0] == shape[1] == shape[2], shape
h = LH.DX
if MODE == "outer":
    eps = (onp.load(os.environ["NEST_EPS"]) if os.environ.get("NEST_EPS") else onp.asarray(jax.random.normal(jax.random.PRNGKey(7), shape, LH.DT)))
    assert eps.shape == tuple(shape), (eps.shape, shape)
    g, m = Mdl["forward"](jnp.asarray(eps))[:2]
    m = onp.asarray(m, onp.float32)
    Fq = FIC.load_fits(h)
    irf, _ = IL.make_on_coarse(tuple(n // 4 for n in shape), Fq["ir"], LH.DT)
    ird, irp = (onp.asarray(v) for v in jax.jit(irf)(RS.restrict(jnp.asarray(eps), "coif3", 2).astype(LH.DT)))
    ir2 = onp.zeros_like(ird)
    if Fq["ir"].get("c2_band"):
        _, icc = Mdl["ic_groups"](jnp.asarray(eps))
        irf2, _ = IL.make_on_coarse2(tuple(n // 4 for n in shape), Fq["ir"], LH.DT)
        ir2 = onp.asarray(jax.jit(irf2)(jnp.asarray(icc["g2"])))
        del icc
    _x = dict(g=onp.asarray(g, onp.float32)) if os.environ.get("LH_TRACER", "none") != "none" else {}      # the tracer field too
    onp.savez(SAVE / f"outer_fwd_n{N}{os.environ.get('NEST_TAG', '')}.npz", eps=eps, m=m, ird=ird, irp=irp, ir2=ir2, **_x)
    d = m / m.mean() - 1
    print(f"[nestf] outer {N}^3 saved: matter mean {m.mean():.5f}; ABSOLUTE: sigma(delta) {d.std():.3f}, skewness {float((d ** 3).mean() / d.std() ** 3):+.2f}, "
          f"max delta {d.max():.1f}", flush=True)
else:
    _f = SAVE / f"outer_fwd_n{os.environ.get('NEST_OUTER', 2 * N)}.npz"
    if os.environ.get("NEST_WAIT"):                       # started alongside the outer run: wait for a FRESH file
        import time
        _t0 = time.time()
        while not (_f.exists() and _f.stat().st_mtime > _t0 - 60 and time.time() - _f.stat().st_mtime > 20):
            time.sleep(10)
    o = onp.load(_f)
    off = int(os.environ.get("NEST_OFF", N // 2))
    assert off % 16 == 0
    sl = (slice(off, off + N),) * 3
    internal = os.environ.get("NEST_INT", "0") == "1"
    if not internal:
        assert FIC.IR_EXT["on"], "run the inner box with HYPPM_IC_IR_EXT=1 (or NEST_INT=1)"
        cs = (slice(off // 4, (off + N) // 4),) * 3
        _nt = int(os.environ.get("NEST_TAPER", 12))                 # coarse cells (7.8 Mpc/h each): 12 = 94 Mpc/h, inside the apron
        _q = onp.load(os.environ["NEST_FIELDS"]) if os.environ.get("NEST_FIELDS") else o      # IR fields from another root (a coarser tier)
        FIC.IR_EXT["fields"] = tuple(IL.taper_box(v, _nt) if _nt else v for v in (_q["ird"][cs], _q["irp"][cs]))
        FIC.IR_EXT["fields2"] = IL.taper_box(_q["ir2"][cs], _nt) if _nt else _q["ir2"][cs]
    g, m = Mdl["forward"](jnp.asarray(o["eps"][sl]))[:2]
    m = onp.asarray(m, onp.float64)
    r = o["m"][sl].astype(onp.float64)
    i = onp.arange(N)
    d1 = onp.minimum(i, N - 1 - i)
    D = onp.minimum.reduce(onp.meshgrid(d1, d1, d1, indexing="ij"))
    edges = [e for e in [0, 8, 16, 32, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256] if e <= N // 2]
    rec = dict(N=N, off=off, dx=h, internal_ir=internal, ic_ir=int(PH.ic_ir()), spectrum=PH.spectrum_tag(h), mean_inner=float(m.mean()), mean_ref=float(r.mean()),
               profile=[])
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (D >= lo) & (D < hi)
        a, b = m[s], r[s]
        rec["profile"].append(dict(d_lo_mpc=lo * h, d_hi_mpc=hi * h, rel_rms=float(onp.sqrt(((a - b) ** 2).mean() / ((b - b.mean()) ** 2).mean())),
                                   one_minus_r=float(1 - onp.corrcoef(a, b)[0, 1]), mean_ratio_minus_1=float(a.mean() / b.mean() - 1)))
    print(f"[nestf] inner {N}^3 in the outer, {'INTERNAL IR level' if internal else 'OUTER IR fields'}: matter by distance to the inner face "
          f"(Mpc/h: rel rms | 1 - r | mean ratio - 1): " + "  ".join(
              f"{p['d_lo_mpc']:.0f}-{p['d_hi_mpc']:.0f}: {p['rel_rms']:.1e} | {p['one_minus_r']:.1e} | {p['mean_ratio_minus_1']:+.1e}" for p in rec["profile"]), flush=True)
    tag = os.environ.get("GATE_TAG", f"n{int(round(1000 / h))}_N{N}_{'int' if internal else 'ext'}_ir{rec['ic_ir']}")
    (Path(__file__).resolve().parents[1] / "results" / f"gate_nested_fwd_{tag}.json").write_text(json.dumps(rec, indent=1))
