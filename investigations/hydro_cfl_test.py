"""Courant factor of the gas schedule vs accuracy and cost (FLUID_RESULTS sec 19.6): the TNG 96-step fit at 256^3 run with cfl = 0.45
(default) and larger values; Strang pair count, forward time, and the change of every observable the fit uses vs cfl 0.45: total-matter /
gas / pressure power and their cross-correlation r(k), the gas phase fractions -- compared with the model's distance to the codes.

usage: python hydro_cfl_test.py [CFL ...]  -> results/gate_hydro_cfl.json
"""
from __future__ import annotations

import json
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as onp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camels_fit_subgrid as cf  # noqa: E402
import camels_phase_shocks as ps  # noqa: E402
from hyppm.fluid import subgrid_model as sm, cosmo_gas as cg  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "results", "gate_hydro_cfl.json")


def run(cfl, u):
    t0 = time.time()
    m = sm.Model(n=256, n_steps=96, fp=cf.fiducial(), dtype=jnp.float32, cfl=cfl, theta0=sm.to_theta(u))
    ts = time.time() - t0
    f = jax.jit(lambda u: m.forward(sm.to_theta(u)))
    o = f(u); jax.block_until_ready(o)
    t0 = time.time(); o = f(u); jax.block_until_ready(o); tf = time.time() - t0
    tot = (1 - m.fbar) * o["dm"] + m.fbar * o["gas"]
    rho = onp.asarray(o["gas"], float); T = onp.asarray(o["P"], float) / rho * float(cg.conv(m.C, 1.0)) * 0.59 / 8.2544e-3
    rs, Ts, _ = ps._prep(rho, rho * T, onp.zeros((3,) + rho.shape))
    return m, dict(tot=onp.asarray(tot), gas=onp.asarray(o["gas"]), P=onp.asarray(o["P"]), courant=float(jnp.max(o["courant"])),
                   phases=ps.phases(rs, Ts)), dict(n_sub_sum=int(sum(m.sched.n_sub)), t_forward_s=tf, t_schedule_s=ts)


def cross(m, a, b, e):
    pa, pb = m.band_power(jnp.asarray(a), e), m.band_power(jnp.asarray(b), e)
    A = jnp.fft.rfftn(jnp.asarray(a) / a.mean() - 1); B = jnp.fft.rfftn(jnp.asarray(b) / b.mean() - 1)
    k = m.kmag if hasattr(m, "kmag") else None
    return onp.asarray(pb / pa)


def main(cfls):
    fits = json.load(open(cf.OUT))
    u = {k: jnp.asarray(v, jnp.float32) for k, v in fits["TNG_s96"]["best_u"].items()}
    rec = json.load(open(OUT)) if os.path.exists(OUT) else {}
    m0, ref, c0 = run(0.45, u)
    e = m0.band_edges(kmax=8.0)
    kc = onp.sqrt(e[:-1] * e[1:])
    rec["0.45"] = dict(**c0, courant=ref["courant"], phases=ref["phases"])
    print(f"[cfl 0.45] pairs {c0['n_sub_sum']}, forward {c0['t_forward_s']:.1f} s, max courant {ref['courant']:.2f}, phases {ref['phases']}", flush=True)
    kf = onp.fft.fftfreq(256, 25 / 256) * 2 * onp.pi
    kz = onp.fft.rfftfreq(256, 25 / 256) * 2 * onp.pi
    kk = onp.sqrt(kf[:, None, None] ** 2 + kf[None, :, None] ** 2 + kz[None, None, :] ** 2)
    for cfl in cfls:
        m, o, c = run(cfl, u)
        r = {}
        for q in ("tot", "gas", "P"):
            A = onp.fft.rfftn(ref[q] / ref[q].mean() - 1); B = onp.fft.rfftn(o[q] / o[q].mean() - 1)
            ratio, rr = [], []
            for lo, hi in zip(e[:-1], e[1:]):
                s = (kk >= lo) & (kk < hi)
                paa, pbb, pab = (abs(A[s]) ** 2).sum(), (abs(B[s]) ** 2).sum(), (A[s] * B[s].conj()).real.sum()
                ratio.append(pbb / paa); rr.append(pab / onp.sqrt(paa * pbb))
            r[q] = dict(P_ratio=ratio, r=rr)
        rec[str(cfl)] = dict(**c, courant=o["courant"], phases=o["phases"], k=kc.tolist(), vs_045={q: {kk_: list(map(float, v)) for kk_, v in d.items()} for q, d in r.items()})
        print(f"[cfl {cfl}] pairs {c['n_sub_sum']} (x{c0['n_sub_sum'] / c['n_sub_sum']:.2f} fewer), forward {c['t_forward_s']:.1f} s, max courant {o['courant']:.2f}; phases {o['phases']}", flush=True)
        for q in ("tot", "gas", "P"):
            print(f"   {q:4s} P/P_0.45 " + " ".join(f"{k_:.1f}:{v:.3f}" for k_, v in zip(kc, r[q]['P_ratio'])) + " | 1-r " +
                  " ".join(f"{1 - v:.1e}" for v in r[q]["r"]), flush=True)
        json.dump(rec, open(OUT + ".tmp", "w"), indent=1); os.replace(OUT + ".tmp", OUT)


if __name__ == "__main__":
    main([float(x) for x in sys.argv[1:]] or [0.6, 0.8])
