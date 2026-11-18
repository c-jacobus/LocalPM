"""Gate + timing (2026-10-23): sg.make_open_multilevel (wide Gaussians on coarser levels) vs sg.force_open_potential (all on the
fine mesh), same fitted kernel, open mesh. Source: a CIC deposit of a displaced lattice (a clustered, deposit-like field).
    CUDA_VISIBLE_DEVICES=3 python gate_short_range_multilevel.py   -> results/gate_short_range_multilevel.json
"""
import json, sys, time
from pathlib import Path
import numpy as onp
import jax
import jax.numpy as jnp
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm.gravity.split import short_range_gsum as sg
from hyppm.paint_gather import scatter_multi_scan

out = {}
for lab, n, h, alpha in (("dx1.95_1x (fid512)", 320, 1000 / 512, 1.8), ("dx0.98_1x (HR)", 320, 1000 / 1024, 1.8),
                         ("dx0.98_2x (HR MF=2)", 640, 1000 / 2048, 3.6)):
    sd, _ = sg.fit_kernel_potential(alpha, h)
    force_ml, info = sg.make_open_multilevel(sd, n)
    rng = onp.random.default_rng(0)
    nl = n // (2 if n == 640 else 1)
    q = (onp.stack(onp.meshgrid(*[onp.arange(nl)] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5) * (n * h / nl)
    k1 = 2 * onp.pi * onp.fft.fftfreq(nl, n * h / nl)
    psi = []
    for a in range(3):                                       # a smooth random displacement, rms ~ 3 Mpc/h
        g = onp.fft.fftn(rng.standard_normal((nl,) * 3)) * onp.exp(-0.5 * (k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k1[None, None, :] ** 2) * 6.0 ** 2)
        f = onp.real(onp.fft.ifftn(g)); psi.append(f / f.std() * 3.0)
    pos = onp.mod(q + onp.stack(psi, -1).reshape(-1, 3), n * h).astype(onp.float32)
    m = scatter_multi_scan(jnp.asarray(pos), jnp.ones((pos.shape[0], 1), jnp.float32), n, n * h, 2 ** 21, 2)[0].reshape((n,) * 3)
    rho = (m * (n ** 3 / pos.shape[0]) - 1.0).astype(jnp.float32)
    f_ref = jax.jit(lambda r: sg.force_open_potential(r, sd))
    f_ml = jax.jit(force_ml)
    a = f_ref(rho).block_until_ready(); b = f_ml(rho).block_until_ready()
    def tm(f):
        ts = []
        for _ in range(3):
            t0 = time.time(); f(rho).block_until_ready(); ts.append(time.time() - t0)
        return min(ts)
    t_ref, t_ml = tm(f_ref), tm(f_ml)
    a, b = onp.asarray(a, onp.float64), onp.asarray(b, onp.float64)
    c = slice(24, n - 24)
    err = float(onp.sqrt(((a - b)[:, c, c, c] ** 2).sum() / (a[:, c, c, c] ** 2).sum()))
    rec = dict(info={k: v for k, v in info.items() if k in ("levels", "per_level", "fine_sigmas_h", "moved_sigmas_h", "fine_taps", "fine_halo", "sizes")},
               force_rms_rel_interior=err, t_allfine_s=t_ref, t_multilevel_s=t_ml, speedup=t_ref / t_ml)
    out[lab] = rec
    print(f"{lab}: n {n}; fine sigmas/h {[round(x, 1) for x in info['fine_sigmas_h']]} moved {[round(x, 1) for x in info['moved_sigmas_h']]} "
          f"on levels {info.get('per_level')}; force rms rel {err:.2e}; all-fine {t_ref * 1e3:.0f} ms, multilevel {t_ml * 1e3:.0f} ms, x{t_ref / t_ml:.2f}", flush=True)
json.dump(out, open(Path(__file__).resolve().parents[1] / "results" / "gate_short_range_multilevel.json", "w"), indent=1)
