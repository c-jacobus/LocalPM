"""Gate for hyppm.gravity.split.multilevel_conv (2026-10-23): the multilevel open convolution against the SAME Gaussian sum applied
by FFT on a box large enough that nothing wraps (so the reference is the exact free-space convolution of the window's source).
Source: white noise in the n^3 window smoothed by sigma_a (a deposit-like spectrum), plus a mass-neutral pair of point masses.
Reports the rms and max error of phi and of -grad phi (4th-order differences) inside the window, and per-|k| band of the force.
    python gate_multilevel_conv.py   -> results/gate_multilevel_conv.json
"""
import json, sys, time
from pathlib import Path
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm.gravity.split import multilevel_conv as ML

out = {}
import os
RLO = [float(v) for v in os.environ.get('ML_RLO', '1.5,2.0,2.5').split(',')]
for n, s0, smax_fac, rlo in [(88, 1.73, 1.0, x) for x in RLO]:
    h0 = 1.0
    S, W = ML.tail_gaussians(s0 * h0, smax_fac * n * h0)
    apply, info = ML.make(n, h0, S, W, P=24, s_ratio_lo=rlo)
    rng = onp.random.default_rng(1)
    r = rng.standard_normal((n,) * 3)
    k1 = 2 * onp.pi * onp.fft.fftfreq(n)
    K2 = k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k1[None, None, :] ** 2
    r = onp.real(onp.fft.ifftn(onp.fft.fftn(r) * onp.exp(-0.5 * K2 * 0.5 ** 2)))
    r -= r.mean()
    r[n // 3, n // 2, n // 2] += 50.0; r[2 * n // 3, n // 2, n // 3] -= 50.0
    fj = jax.jit(apply); phi = onp.asarray(fj(jnp.asarray(r))); t0 = time.time(); phi = onp.asarray(fj(jnp.asarray(r))); t1 = time.time() - t0
    M = int(4 * smax_fac * n * 2 + n)                      # no wrap: 4 s_max on each side
    M += M % 2
    big = onp.zeros((M,) * 3, onp.float32); o = (M - n) // 2
    big[o:o + n, o:o + n, o:o + n] = r
    kb = 2 * onp.pi * onp.fft.fftfreq(M)
    Kb2 = kb[:, None, None] ** 2 + kb[None, :, None] ** 2 + kb[None, None, :] ** 2
    Wd, Sd = W, S
    sym = -(Wd[None, :] * onp.exp(-0.5 * onp.sqrt(Kb2).reshape(-1, 1) ** 2 * Sd[None, :] ** 2)).sum(1).reshape(Kb2.shape)
    ref = onp.real(onp.fft.ifftn(onp.fft.fftn(big) * sym))[o:o + n, o:o + n, o:o + n]
    def grad4(p):
        g = []
        for a in range(3):
            g.append((onp.roll(p, 2, a) - 8 * onp.roll(p, 1, a) + 8 * onp.roll(p, -1, a) - onp.roll(p, -2, a)) / 12)
        return onp.stack(g)[:, 4:-4, 4:-4, 4:-4]
    Fm, Fr = grad4(phi), grad4(ref)
    rec = dict(info=info, t_first_call_s=t1, phi_rms_rel=float(onp.sqrt(((phi - ref) ** 2).mean() / (ref ** 2).mean())),
               force_rms_rel=float(onp.sqrt(((Fm - Fr) ** 2).sum() / (Fr ** 2).sum())),
               force_max_rel=float(onp.abs(Fm - Fr).max() / onp.abs(Fr).max()))
    print(f"rlo {rlo}: n {n} s0 {s0} s_max {smax_fac} n h0: {info['n_gauss']} Gaussians on {info['levels']} levels {info['per_level']}, sizes {info['sizes']}; "
          f"phi rms rel {rec['phi_rms_rel']:.2e}; force rms rel {rec['force_rms_rel']:.2e}, max rel {rec['force_max_rel']:.2e}", flush=True)
    out[f"n{n}_smax{smax_fac}_rlo{rlo}"] = rec
json.dump(out, open(Path(__file__).resolve().parents[1] / "results" / "gate_multilevel_conv.json", "w"), indent=1)
