"""Gates of the sec 14 opt-in physics (cooling, kinetic feedback, bubbles, convolution RT). CPU, float64. FLUID_RESULTS sec 14.

S1 cooling: implicit step vs an explicit fine-step integration (stiff and non-stiff), IFT gradient vs finite differences,
   photo-ionised equilibrium; S2 kinetic channel: momentum conserved to roundoff, kinetic energy = event energy (gas at rest);
S3 RT: uniform emissivity -> Gamma = nbar_V sigma_bar lambda (the absolute optically-thin answer, near + far parts);
S4 bubbles: x_ion in [0, 1], 1 inside sources, monotone in zeta.
-> results/gate_gas_subgrid.json
"""
from __future__ import annotations

import json
import math
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")
import jax
import jax.numpy as jnp
import numpy as onp

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from hyppm.fluid import cooling as cl, feedback as fbm, reionization as ri  # noqa: E402

OUT = os.path.join(ROOT, "results", "gate_gas_subgrid.json")
rec = {}


def s1():
    a, h, ob, om = 0.25, 0.6711, 0.049, 0.3
    out = {}
    for name, dt_yr, rho, T0, g12 in (("hot_halo_nonstiff", 1e7, 1e3, 1e6, 0.0), ("dense_stiff", 3e8, 1e4, 1e6, 0.0),
                                      ("igm_uvb", 3e8, 1.0, 100.0, 0.86)):
        cc = cl.cool_consts(a, dt_yr, ob, h, om, 0.098, n_j=0.0)
        T1 = float(cl.cool_step(jnp.asarray([rho]), jnp.asarray([T0]), jnp.asarray([g12]), cc)[0])
        # reference: explicit RK with 20000 sub-steps of the same ODE du/dt = net_rate
        n = 200000
        dts = cc.dt_s / n

        def body(_, u):
            T = jnp.maximum(u / cc.u_per_T, 1.0)
            return jnp.maximum(u + dts * cl.net_rate(jnp.asarray(rho), T, jnp.asarray(g12), cc), cc.u_per_T)
        Tref = float(jax.jit(lambda u: jax.lax.fori_loop(0, n, body, u))(jnp.asarray(cc.u_per_T * T0))) / cc.u_per_T
        out[name] = dict(T_implicit=T1, T_reference=Tref)
        print(f"[S1] {name}: implicit-Euler T {T1:.4g} K, fine explicit T {Tref:.4g} K", flush=True)
    # IFT gradient vs FD in (rho, T0)
    cc = cl.cool_consts(a, 1e7, ob, h, om, 0.098, n_j=0.0)
    f = lambda r, t: cl.cool_step(r[None], t[None], jnp.asarray([0.3]), cc)[0]
    r0, t0 = jnp.asarray(300.0), jnp.asarray(3e5)
    gr, gt = jax.grad(f, (0, 1))(r0, t0)
    e = 1e-4
    fr = (f(r0 * (1 + e), t0) - f(r0 * (1 - e), t0)) / (2 * e * r0)
    ft = (f(r0, t0 * (1 + e)) - f(r0, t0 * (1 - e))) / (2 * e * t0)
    out["grad"] = dict(dT_drho=[float(gr), float(fr)], dT_dT0=[float(gt), float(ft)])
    print(f"[S1] gradient d T1/d rho {float(gr):.5g} vs FD {float(fr):.5g}; d T1/d T0 {float(gt):.5g} vs FD {float(ft):.5g}", flush=True)
    rec["S1_cooling"] = out


def s2():
    n = 16
    key = jax.random.PRNGKey(1)
    rho = jnp.exp(0.5 * jax.random.normal(key, (n,) * 3))
    U = jnp.zeros((6, n, n, n)).at[0].set(rho).at[4].set(rho * 1.0).at[5].set(rho ** (1 - 5 / 3) * 1.0)
    fp = fbm.FeedbackParams(mode="mean", dT_kin=1e8)
    sc = fbm.StepConsts(0.5, 1e8, 1e4, 1e-29)
    m = rho * 0.049 * fbm.RHO_C0 * 0.1 ** 3 / 0.67
    E = jnp.zeros_like(rho).at[3, 4, 5].set(1e3).at[10, 2, 7].set(2e3)
    U1, d = fbm._kinetic(U, E, m, key, fp, sc, 0.1, 0.049, 0.67, 5 / 3, 0.59, 1e50)
    dp = float(jnp.max(jnp.abs(U1[1:4].sum((1, 2, 3)))))
    rec["S2_kinetic"] = dict(net_momentum=dp, E_budget=float(d["E_budget"]), E_injected=float(d["E_injected"]))
    print(f"[S2] kinetic: net momentum {dp:.2e} (sum |mom| {float(jnp.abs(U1[1:4]).sum()):.3g}); event energy {float(d['E_budget']):.5g}, "
          f"kinetic energy added {float(d['E_injected']):.5g} (1e50 erg)", flush=True)


def s3():
    n = 64
    nl = ri.n_levels_for(n, n)
    out = {}
    for lam in (3.0, 20.0, 200.0):
        w, err = ri.fit_kernel(n, nl, lam)
        nd = jnp.ones((n,) * 3)
        dxp = 1.0
        near = ri.gamma12_conv(nd, w, dxp, nl) * 1e-12
        far = ri.SIGMA_BAR * max(lam - float(w.sum()), 0.0) / dxp ** 2          # as feedback._sec14_consts
        tot = float(jnp.mean(near)) + far
        exact = ri.SIGMA_BAR * lam / dxp ** 2
        # point source: radial profile of the near operator vs the kernel, photon-weighted
        rc, H, cnt = ri.level_responses(n, nl)
        rr = onp.maximum(rc, 0.5); K = onp.exp(-rr / lam) / (4 * math.pi * rr ** 2)
        K[0] = lam * (1 - math.exp(-(3 / (4 * math.pi)) ** (1 / 3) / lam))
        K = K * lam * (1 - math.exp(-(n / 2 - 0.5) / lam)) / float(K @ cnt)
        fit = w.ravel() @ H[:, :len(cnt)]
        c = cnt * K; m = c > 1e-3 * c.max()
        rel = onp.abs(fit / K - 1)
        out[f"lam{lam}"] = dict(uniform_ratio=tot / exact, near_fraction=float(jnp.mean(near)) / exact, fit_budget_err=err,
                                shell_max_err=float(rel[m].max()), shell_photon_weighted_err=float((rel * c).sum() / c.sum()))
        print(f"[S3] lambda {lam} cells: uniform Gamma / (nbar sigma lambda) = {tot / exact:.4f} (near part {out[f'lam{lam}']['near_fraction']:.3f}); "
              f"point source kernel per shell max err {rel[m].max():.3f}, photon-weighted {(rel * c).sum() / c.sum():.4f}", flush=True)
    rec["S3_rt_uniform"] = out


def s4():
    n = 32
    x = jnp.zeros((n,) * 3).at[8, 8, 8].set(1.0)
    rho = 1.0 + 3e3 * ri.readback_sum(ri.pyramid(x, 1), jnp.asarray([1.0]))
    s = jax.nn.sigmoid((jnp.log(rho) - math.log(200.0)) / 0.5)
    xs = [ri.ionized_fraction(rho, s, z, ri.n_levels_for(n, 16)) for z in (1.0, 10.0, 100.0)]
    fr = [float(jnp.mean(v > 0.5)) for v in xs]
    rec["S4_bubbles"] = dict(volume_ionized=fr, min=float(min(v.min() for v in xs)), max=float(max(v.max() for v in xs)),
                             source_cell=float(xs[1][8, 8, 8]))
    print(f"[S4] bubbles: ionised volume {fr} for zeta 1 / 10 / 100; range [{rec['S4_bubbles']['min']:.3g}, "
          f"{rec['S4_bubbles']['max']:.3g}]", flush=True)


if __name__ == "__main__":
    s1(); s2(); s3(); s4()
    json.dump(rec, open(OUT, "w"), indent=1)
    print("->", OUT)
