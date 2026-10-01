"""Measured (not extrapolated) cost of the global levels at survey scale (user plan, step B).

6 Gpc/h at h_lo = 7.8125 Mpc/h is a 768^3 coarse grid. Times one coarse field (delta or phi) with the
production settings (float32, Tucker-12 K_B, 12 V-cycles, poles applied sequentially -- the batched
form does not fit at 768^3, N3) for:
  * the 20-pole baseline (the N3 production operator),
  * the band refit of the three-level scheme (irlevel.fit_coarse_band, k_s = 0.03: 8 poles),
and the IR level on a 12 Gpc/h box (6 Gpc/h survey + 3 Gpc/h margin each side) at h_ir = 15.625
Mpc/h: one 768^3 real FFT pair per field, plus the restriction/prolongation to and from the coarse
grid. Default (BFC) allocator: the platform allocator distorts timings (FFT_FREE_IC_RESULTS.md).

    CUDA_VISIBLE_DEVICES=1 python investigations/coarse_6gpc_timing.py
"""
import json
import os
import sys
import time

import numpy as onp
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hyppm.ic import gauss_fit as gf, multilevel as ml, irlevel as il, restriction as rs  # noqa: E402

N = 768
CO = dict(rmax=200.0, dr=6.0, screen_min=5.0, poles_per_decade=3, corner_weight=0.3)
REPO = os.path.join(os.path.dirname(__file__), "..")


def timed(f, *a, reps=2):
    jax.block_until_ready(f(*a))
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        jax.block_until_ready(f(*a))
        ts.append(time.perf_counter() - t)
    return float(onp.median(ts))


def main():
    pk = gf.load_pk()
    fd, fp = gf.fits_from_ledger(0.25, key="G1_profile")
    h = fd.h
    km = onp.pi / (4 * h)
    specs = {"baseline_20pole": ml.fit_coarse("phi", fd, fp, pk, k_max=km, **CO),
             "band_ks0.03_ppd5": il.fit_coarse_band("phi", fd, fp, pk, 0.03, k_max=km, **dict(CO, poles_per_decade=5))}
    x = jax.random.normal(jax.random.PRNGKey(0), (N,) * 3, jnp.float32)
    out = {}
    for name, sp in specs.items():
        f = jax.jit(lambda e, sp=sp: ml.apply_coarse(e, sp, 12, batched=False, kernel_rank=12))
        t = timed(f, x)
        out[name] = dict(poles=len(sp.poles), seconds_per_field=t)
        print(f"{name}: {len(sp.poles)} poles, {t:.2f} s per field at {N}^3", flush=True)
    # IR level: 12 Gpc/h at h_ir = 15.625 -> 768^3 IR grid (the coarse grid of a 12 Gpc box would be
    # 1536^3; only the IR FFT itself is timed here, plus one restriction/prolongation level at 768^3)
    ir = il.IRSpec(h_fine=h, k_s=0.03, levels_ir=1)
    sd, spp = il.ir_symbols(N, ir, pk)
    g = jax.jit(lambda e: (il.apply_ir(e, sd), il.apply_ir(e, spp)))
    t_ir = timed(g, x)
    r = jax.jit(lambda e: rs.restrict(e, "coif3", 1))
    t_r = timed(r, x)
    y = r(x)
    pl = jax.jit(lambda c: rs.prolong_dual(c, "coif3", 1, (N,) * 3))
    t_p = timed(pl, y)
    out["ir_12gpc_h15.6"] = dict(grid=N, fft_pair_two_fields_s=t_ir, restrict_1level_768_s=t_r,
                                 prolong_1level_to_768_s=t_p)
    print(f"IR level, 12 Gpc/h at h_ir = 15.6 ({N}^3): delta+phi FFT pair {t_ir:.3f} s; one restriction "
          f"level at {N}^3 {t_r:.3f} s, prolongation {t_p:.3f} s", flush=True)
    with open(f"{REPO}/results/ic_gate_coarse_6gpc_timing.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
