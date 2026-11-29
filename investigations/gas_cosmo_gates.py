"""Gates for the cosmological Godunov gas + DM (hyppm/fluid/cosmo_gas.py). documentation/FLUID_RESULTS.md sec 9.

G1  background: uniform gas, T(a = 1) / T(a = 0.1) = (0.1)^2 for gamma = 5/3 (absolute: adiabatic cooling of the IGM).
G2  linear Jeans filtering: amp 0.01 field, hot gas (T = 1e8 K at a = 0.1, cooling as a^-2), gas / DM growth vs the linear
    two-fluid ODE in D-time (same equations, standard Jeans scale k_J = a sqrt(4 pi G rho_m) / c_s) at every k.
G3  realistic z = 0 box (T_ini = 10 K at z = 9): absolute checks (sigma_8 of the linear field, DM skewness, gas temperatures
    in Kelvin), conservation, gas vs DM power, the shock-heated fraction.
G4  cost: DM-only vs DM + gas, forward and gradient, wall time and peak memory, each in its own process. Budget (user):
    DM + gas <= 3x DM alone.
G5  gradient vs central finite differences (float64, small box).

usage: python gas_cosmo_gates.py G1|G2|G3|G4|G5 [RES]      -> results/gate_cosmo_gas.json, figures/cosmo_gas_*.png
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import math

import numpy as onp

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "gate_cosmo_gas.json")
BOX = float(os.environ.get("GC_BOX", 500.0))
A_INI, GAMMA = 0.1, 5.0 / 3.0
GASR = int(os.environ.get("GC_GASR", 1))                       # gas mesh = force mesh / GASR
GSRC = os.environ.get("GC_GSRC", "pc")                         # coarse-gas gravity source (cosmo_gas.run gas_src)
N_STEPS = int(os.environ.get("GC_NSTEPS", 8))


def _save(key, rec):
    d = json.load(open(OUT)) if os.path.exists(OUT) else {}
    d[key] = rec
    json.dump(d, open(OUT + ".tmp", "w"), indent=1, default=float)
    os.replace(OUT + ".tmp", OUT)


def _setup(res, amp=1.0, T_ini=10.0, seed=1, f64=False):
    import jax
    if f64:
        jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from diffpm.cosmology import Cosmology, QUIJOTE_FIDUCIAL
    from diffpm.power import PowerSpectrum
    from diffpm import bullfrog as bf
    from hyppm.fluid import ics, godunov as gd, pressureless as pl, cosmo_gas as cg
    cosmo = Cosmology(QUIJOTE_FIDUCIAL)
    dt_ = jnp.float64 if f64 else jnp.float32
    dx = BOX / res; shape = (res,) * 3
    pk = PowerSpectrum.load(os.path.join(ROOT, "diffpm", "data", "pk_quijote_fiducial_camb_cb.npz"))
    dL = ics.gaussian_delta(shape, dx, pk, seed=seed) * amp
    psi1, psi2 = ics.lpt2(dL, dx)
    D0, D20, dD20 = bf.initial_momentum_coeff(cosmo, A_INI)
    x0, p0 = ics.particles_2lpt(psi1, psi2, dx, D0, D20, dD20)
    x0, p0 = jnp.asarray(x0, dt_), jnp.asarray(p0, dt_)
    gshape = tuple(n // GASR for n in shape); gdx = dx * GASR
    rho0 = pl.density_contrast_particles(x0, gshape, gdx) + 1.0
    mom0 = pl.cic_deposit(x0, p0, gshape, gdx) * (math.prod(gshape) / x0.shape[0])
    hp = gd.GodunovParams(shape=gshape, dx=gdx, gamma=GAMMA)
    eh = cg.ehat_from_T(cosmo, T_ini, A_INI, GAMMA)
    P = (GAMMA - 1.0) * eh * rho0 ** GAMMA                         # ADIABATIC start (uniform entropy, T ~ rho^(gamma - 1)); a
                                                                    # uniform T (P ~ rho) seeds an entropy mode (G2, sec 9)
    U0 = gd.from_primitive(rho0, mom0 / rho0[None], P.astype(dt_), hp)
    fb = QUIJOTE_FIDUCIAL.Omega_b / QUIJOTE_FIDUCIAL.Omega_m
    return dict(cosmo=cosmo, dx=dx, shape=shape, dL=dL, x0=x0, p0=p0, U0=U0, fb=fb, pk=pk, hp=hp)


# ------------------------------------------------------------------ G1

def g1():
    import jax, jax.numpy as jnp
    from hyppm.fluid import godunov as gd, cosmo_gas as cg
    from diffpm.cosmology import Cosmology, QUIJOTE_FIDUCIAL
    cosmo = Cosmology(QUIJOTE_FIDUCIAL)
    res = 8; dx = BOX / res; shape = (res,) * 3
    hp = gd.GodunovParams(shape=shape, dx=dx, gamma=GAMMA)
    T0 = 1e4
    U0 = gd.from_primitive(jnp.ones(shape), jnp.zeros((3,) + shape), jnp.full(shape, (GAMMA - 1) * cg.ehat_from_T(cosmo, T0, A_INI)), hp)
    sched = cg.make_schedule(cosmo, A_INI, 1.0, N_STEPS, 3)
    out = cg.run(sched, dx, shape, f_gas=1.0, U0=U0)
    _, _, P, _ = gd.prim(out["U"], hp)
    T1 = float(cg.T_from_ehat(cosmo, float(P.mean()) / (GAMMA - 1), 1.0))
    rec = dict(T_ini=T0, a_ini=A_INI, T_end=T1, ratio=T1 / T0, expected=A_INI ** 2, rel_err=(T1 / T0) / A_INI ** 2 - 1)
    rec["pass"] = abs(rec["rel_err"]) < 1e-4
    print("[G1]", rec, flush=True)
    _save("G1_background", rec)


# ------------------------------------------------------------------ G2

def linear_ode(cosmo, k, T_ini, fb, D_end=1.0):
    """linear two-fluid growth in D (DM c, gas g), growing-mode start at a_ini. Returns delta_g / delta_c at D_end."""
    from scipy.integrate import solve_ivp
    from hyppm.fluid import cosmo_gas as cg
    D0 = float(cosmo.Dplus(A_INI))
    eh0 = cg.ehat_from_T(cosmo, T_ini, A_INI, GAMMA)

    def rhs(D, y):
        dc, tc, dg, tg = y
        a = float(cosmo.a_of_D(onp.asarray([D]))[0])
        f = float(cosmo.growth_rate(a))
        gfac = 1.5 * float(cosmo.Omega_m_of_a(a)) / f ** 2
        dtot = (1 - fb) * dc + fb * dg
        Phat0 = (GAMMA - 1) * eh0 * cg.bg_factor(cosmo, D0, D, GAMMA)
        return [-tc, -(gfac / D) * (tc + dtot / D), -tg, -(gfac / D) * (tg + dtot / D) + GAMMA * Phat0 * k ** 2 * dg]

    sol = solve_ivp(rhs, (D0, D_end), [D0, -1.0, D0, -1.0], rtol=1e-8, atol=1e-10, method="LSODA")
    dc, _, dg, _ = sol.y[:, -1]
    return dg / dc


def g2(res=128):
    import jax, jax.numpy as jnp
    from hyppm.fluid import pressureless as pl, cosmo_gas as cg
    import fluid_gates as fg
    T_ini = 1e8
    S = _setup(res, amp=0.01, T_ini=T_ini)
    sched, _ = cg.resolve_substeps(S["cosmo"], A_INI, 1.0, N_STEPS, S["dx"], S["shape"], f_gas=S["fb"], x0=S["x0"], pi0=S["p0"],
                                   U0=S["U0"], gas_r=GASR, gas_src=GSRC)
    out = jax.jit(lambda x, p, U: cg.run(sched, S["dx"], S["shape"], f_gas=S["fb"], x0=x, pi0=p, U0=U, gas_r=GASR, gas_src=GSRC))(S["x0"], S["p0"], S["U0"])
    dc = onp.asarray(pl.density_contrast_particles(out["x"], S["shape"], S["dx"]))
    dg = onp.asarray(out["U"][0]) - 1.0
    sp = fg._pk_cross(dc, dg, S["dx"])
    ratio_sim = sp["Pab"] / sp["Paa"]                            # <dg dc> / <dc dc>: the gas / DM transfer
    # discrete-operator k for the ODE: the Laplacian the solver effectively applies is the 3-point one along each axis;
    # use the isotropic estimate k_eff^2 = sum (2 - 2 cos(k dx)) / dx^2 averaged over the shell (~ k^2 (1 - (k dx)^2 / 20))
    keff = sp["k"] * onp.sqrt(onp.maximum(1 - (sp["k"] * S["dx"]) ** 2 / 20.0, 0.0))
    ratio_ode = onp.array([linear_ode(S["cosmo"], kk, T_ini, S["fb"]) for kk in keff])
    a_ = 1.0
    cs_end = onp.sqrt(GAMMA * cg.KB_OVER_MP * T_ini * A_INI ** 2 / cg.MU)
    kJ_end = a_ * onp.sqrt(1.5 * S["cosmo"].params.Omega_m * 100.0 ** 2) / cs_end
    rec = dict(res=res, T_ini=T_ini, n_sub=list(sched.n_sub), k=sp["k"].tolist(), ratio_sim=ratio_sim.tolist(),
               ratio_ode=ratio_ode.tolist(), kJ_z0=float(kJ_end), max_courant=float(out["courant"].max()))
    sel = sp["k"] < 0.5
    rec["max_abs_diff_k_lt_0.5"] = float(onp.max(onp.abs(ratio_sim[sel] - ratio_ode[sel])))
    rec["pass"] = rec["max_abs_diff_k_lt_0.5"] < 0.02
    for i in range(0, len(sp["k"]), 3):
        print(f"[G2] k={sp['k'][i]:.3f}: sim {ratio_sim[i]:.4f}  ode {ratio_ode[i]:.4f}", flush=True)
    print(f"[G2] n_sub {sched.n_sub}; k_J(z=0) = {kJ_end:.3f} h/Mpc; max |sim - ode| at k < 0.5: {rec['max_abs_diff_k_lt_0.5']:.4f}"
          f" pass {rec['pass']}", flush=True)
    rec["n_steps"] = N_STEPS
    _save(f"G2_jeans_res{res}_nsteps{N_STEPS}", rec)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from hyppm.plotting.style import prd_rc
    plt.rcParams.update(prd_rc())
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.semilogx(sp["k"], ratio_ode, "k--", lw=0.8, label="linear theory")
    ax.semilogx(sp["k"], ratio_sim, lw=1.0, label="simulation")
    ax.axvline(kJ_end, c="0.6", lw=0.5)
    ax.set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$"); ax.set_ylabel(r"$\delta_{\rm gas}/\delta_{\rm DM}$"); ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "figures", "cosmo_gas_jeans.png"), dpi=180)


# ------------------------------------------------------------------ G3

def g3(res=128):
    import jax, jax.numpy as jnp
    from hyppm.fluid import pressureless as pl, cosmo_gas as cg, godunov as gd
    import fluid_gates as fg
    S = _setup(res)
    s8, s8e = fg._sigma_R_grid(S["dL"], S["dx"]), fg._sigma_R_expected(S["pk"], S["shape"], S["dx"])
    print(f"[G3] RES {res}: linear sigma_8 {s8:.4f} vs band-limited {s8e:.4f}", flush=True)
    assert abs(s8 / s8e - 1) < 0.05
    t0 = time.time()
    sched, _ = cg.resolve_substeps(S["cosmo"], A_INI, 1.0, N_STEPS, S["dx"], S["shape"], f_gas=S["fb"], x0=S["x0"], pi0=S["p0"],
                                   U0=S["U0"], gas_r=GASR, gas_src=GSRC)
    t_sched = time.time() - t0
    out = jax.jit(lambda x, p, U: cg.run(sched, S["dx"], S["shape"], f_gas=S["fb"], x0=x, pi0=p, U0=U, gas_r=GASR, gas_src=GSRC))(S["x0"], S["p0"], S["U0"])
    dm = jax.jit(lambda x, p: cg.run(sched, S["dx"], S["shape"], f_gas=0.0, x0=x, pi0=p))(S["x0"], S["p0"])
    dc = onp.asarray(pl.density_contrast_particles(out["x"], S["shape"], S["dx"]))
    dDM = onp.asarray(pl.density_contrast_particles(dm["x"], S["shape"], S["dx"]))
    U = out["U"]
    rho, v, P, _ = gd.prim(U, S["hp"])
    rho_n, P_n = onp.asarray(rho), onp.asarray(P)
    T = cg.T_from_ehat(S["cosmo"], P_n / ((GAMMA - 1) * rho_n), 1.0)
    w = rho_n / rho_n.sum()
    st = lambda d: dict(sigma=float(d.std()), skew=float(((d - d.mean()) ** 3).mean() / d.std() ** 3), max=float(d.max()))
    rec = dict(res=res, box=BOX, n_sub=list(sched.n_sub), t_schedule=t_sched, sigma8_lin=s8, sigma8_expected=s8e,
               dm_stats=st(dDM), gas_stats=st(rho_n - 1.0),
               T_massweighted_K=float((w * T).sum()), T_median_K=float(onp.median(T)), T_max_K=float(T.max()),
               frac_mass_T_gt_1e5=float(w[T > 1e5].sum()), frac_mass_T_gt_1e7=float(w[T > 1e7].sum()),
               gas_mass_err=float(rho_n.mean() - 1.0),
               momentum_total=[float(a) for a in ((1 - S["fb"]) * onp.asarray(out["pi"]).mean(0)
                                                  + S["fb"] * onp.asarray(U[1:4]).reshape(3, -1).mean(1))],
               pi_rms=float(onp.sqrt((onp.asarray(out["pi"]) ** 2).mean())), max_courant=float(out["courant"].max()))
    gdx = S["dx"] * GASR
    dcg = onp.asarray(pl.density_contrast_particles(out["x"], S["hp"].shape, gdx))   # DM on the gas mesh, for gas vs DM
    spec = {"gas_vs_dm_same_run": fg._pk_cross(dcg, rho_n - 1.0, gdx), "dm_with_gas_vs_dm_only": fg._pk_cross(dDM, dc, S["dx"])}
    rec["spectra"] = {k: {a: onp.asarray(b).tolist() for a, b in v.items()} for k, v in spec.items()}
    for name, s in spec.items():
        sel = sorted({int(onp.argmin(onp.abs(s["k"] - kr))) for kr in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5) if kr < s["k"][-1]})
        print(f"[G3] {name:22s}", " ".join(f"k={s['k'][i]:.3f}: {s['ratio'][i]:.4f}/r{s['r'][i]:.4f}" for i in sel), flush=True)
    print("[G3]", {k: v for k, v in rec.items() if k != "spectra"}, flush=True)
    rec["gas_r"] = GASR; rec["gas_src"] = GSRC
    _save(f"G3_box_res{res}_gasr{GASR}" + ("" if GSRC == "pc" else f"_{GSRC}"), rec)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from hyppm.plotting.style import prd_rc
    plt.rcParams.update(prd_rc())
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.5))
    rg = res // GASR
    sl = slice(rg // 2 - 1, rg // 2 + 1)
    for a, f, ttl, norm, cm in ((ax[0], 1 + dcg, r"DM", LogNorm(1e-1, 1e2), "magma"), (ax[1], rho_n, r"gas", LogNorm(1e-1, 1e2), "magma"),
                                (ax[2], T, r"gas $T$ [K]", LogNorm(1e2, 1e8), "inferno")):
        a.imshow(onp.mean(f[:, :, sl], 2).T, origin="lower", norm=norm, cmap=cm, interpolation="nearest")
        a.set_title(ttl); a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "figures", f"cosmo_gas_slices_res{res}_gasr{GASR}.png"), dpi=180)


# ------------------------------------------------------------------ G4 (cost)

def g4_one(res, mode):
    import jax, jax.numpy as jnp
    from hyppm.fluid import pressureless as pl, cosmo_gas as cg, godunov as gdm
    gdm.SWEEP_ADJ = os.environ.get("GC_SWEEP_ADJ", "1") == "1"
    gdm.SWEEP_PALLAS = os.environ.get("GC_SWEEP_PALLAS", "auto")
    cg.PAIR_REMAT = os.environ.get("GC_PAIR_REMAT", "1") == "1"
    S = _setup(res)
    if mode == "dm":
        sched = cg.make_schedule(S["cosmo"], A_INI, 1.0, N_STEPS, 1)
        fwd = jax.jit(lambda x, p: cg.run(sched, S["dx"], S["shape"], f_gas=0.0, x0=x, pi0=p)["x"])
        args = (S["x0"], S["p0"])
        loss = lambda x, p: jnp.mean(pl.density_contrast_particles(cg.run(sched, S["dx"], S["shape"], f_gas=0.0, x0=x, pi0=p)["x"],
                                                                   S["shape"], S["dx"]) ** 2)
        gfun = jax.jit(jax.grad(loss, argnums=1))
    else:
        sched, _ = cg.resolve_substeps(S["cosmo"], A_INI, 1.0, N_STEPS, S["dx"], S["shape"], f_gas=S["fb"], x0=S["x0"],
                                       pi0=S["p0"], U0=S["U0"], gas_r=GASR, gas_src=GSRC)
        fwd = jax.jit(lambda x, p, U: cg.run(sched, S["dx"], S["shape"], f_gas=S["fb"], x0=x, pi0=p, U0=U, gas_r=GASR, gas_src=GSRC)["U"])
        args = (S["x0"], S["p0"], S["U0"])

        def loss(x, p, U):
            o = cg.run(sched, S["dx"], S["shape"], f_gas=S["fb"], x0=x, pi0=p, U0=U, gas_r=GASR, gas_src=GSRC)
            return jnp.mean(pl.density_contrast_particles(o["x"], S["shape"], S["dx"]) ** 2) + jnp.mean(o["U"][0] ** 2)
        gfun = jax.jit(jax.grad(loss, argnums=(1, 2)))
    o = fwd(*args); jax.block_until_ready(o)
    t0 = time.time(); o = fwd(*args); jax.block_until_ready(o); t_f = time.time() - t0
    st = jax.devices()[0].memory_stats() or {}
    pk_f = st.get("peak_bytes_in_use", 0) / 2 ** 30
    rec = dict(res=res, mode=mode, n_sub=list(sched.n_sub), t_forward=t_f, peak_gib_forward=pk_f, sweep_adj=gdm.SWEEP_ADJ, sweep_pallas=gdm.SWEEP_PALLAS,
               pair_remat=cg.PAIR_REMAT)
    try:
        g = gfun(*args); jax.block_until_ready(g)
        t0 = time.time(); g = gfun(*args); jax.block_until_ready(g); rec["t_gradient"] = time.time() - t0
        rec["grad_finite"] = bool(all(bool(jnp.all(jnp.isfinite(a))) for a in jax.tree_util.tree_leaves(g)))
        rec["peak_gib_gradient"] = (jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / 2 ** 30
    except Exception as e:                                            # noqa: BLE001
        rec["gradient_error"] = str(e).splitlines()[0][:200]
    print(json.dumps(rec))


def g4():
    for res in [int(r) for r in os.environ.get("GC_G4RES", "128,256").split(",")]:
        recs = {}
        for mode in ("dm", "gas"):
            r = subprocess.run([sys.executable, __file__, "G4one", str(res), mode], capture_output=True, text=True,
                               env=dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false"))
            line = [l for l in r.stdout.splitlines() if l.startswith("{")]
            recs[mode] = json.loads(line[-1]) if line else dict(failed=r.stderr[-800:])
            print(f"[G4] res {res} {mode}:", recs[mode], flush=True)
        if "t_forward" in recs["dm"] and "t_forward" in recs["gas"]:
            recs["ratio_forward"] = recs["gas"]["t_forward"] / recs["dm"]["t_forward"]
            if "t_gradient" in recs["dm"] and "t_gradient" in recs["gas"]:
                recs["ratio_gradient"] = recs["gas"]["t_gradient"] / recs["dm"]["t_gradient"]
            print(f"[G4] res {res}: DM+gas / DM forward {recs.get('ratio_forward')}, gradient {recs.get('ratio_gradient')}", flush=True)
        _save(f"G4_cost_res{res}_gasr{GASR}" + ("" if GSRC == "pc" else f"_{GSRC}")
              + f"_adj{os.environ.get('GC_SWEEP_ADJ', '1')}_premat{os.environ.get('GC_PAIR_REMAT', '1')}"
              + f"_pallas{os.environ.get('GC_SWEEP_PALLAS', 'auto')}", recs)


# ------------------------------------------------------------------ G5

def g5():
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from hyppm.fluid import pressureless as pl, cosmo_gas as cg
    global BOX
    BOX = 200.0
    S = _setup(16, f64=True, T_ini=1e6)
    sched = cg.make_schedule(S["cosmo"], A_INI, 1.0, 4, 2)
    rng = onp.random.default_rng(3)
    w = jnp.asarray(rng.standard_normal(S["shape"]))

    def loss(p, U):
        o = cg.run(sched, S["dx"], S["shape"], f_gas=S["fb"], x0=S["x0"], pi0=p, U0=U)
        return jnp.sum(w * o["U"][0]) + jnp.sum(w * o["U"][4]) + jnp.sum(w * pl.density_contrast_particles(o["x"], S["shape"], S["dx"]))

    gp, gU = jax.jit(jax.grad(loss, argnums=(0, 1)))(S["p0"], S["U0"])
    dp = jnp.asarray(rng.standard_normal(S["p0"].shape)) * 0.01
    dU = jnp.asarray(rng.standard_normal(S["U0"].shape)) * 1e-3 * S["U0"]
    ad = float(jnp.sum(gp * dp) + jnp.sum(gU * dU))
    lj = jax.jit(loss); rows = []
    for eps in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
        fd = (float(lj(S["p0"] + eps * dp, S["U0"] + eps * dU)) - float(lj(S["p0"] - eps * dp, S["U0"] - eps * dU))) / (2 * eps)
        rows.append(dict(eps=eps, rel=abs(fd - ad) / abs(ad))); print("[G5]", rows[-1], flush=True)
    _save("G5_fdcheck_f64", dict(rows=rows, pass_=bool(min(r["rel"] for r in rows) < 1e-6)))


if __name__ == "__main__":
    cmd = sys.argv[1]
    res = int(sys.argv[2]) if len(sys.argv) > 2 else 128
    if cmd == "G4one":
        g4_one(res, sys.argv[3])
    else:
        dict(G1=g1, G2=lambda: g2(res), G3=lambda: g3(res), G4=g4, G5=g5)[cmd]()
