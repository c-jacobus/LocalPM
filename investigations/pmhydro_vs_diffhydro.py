"""PM hydro (hyppm/fluid/pmhydro.py) vs DiffHydro (Horowitz et al., arXiv:2512.13403; public code, MIT, cloned to
/pscratch/sd/c/cjacobus/ext_codes/DiffHydro_public at commit 9e2fdf5) on shock fronts: accuracy against exact solutions, forward
speed, gradient cost and memory. documentation/FLUID_RESULTS.md sec 8.

Both codes float32 on one A100-80GB, gamma = 1.4, periodic unit box. DiffHydro runs its paper-benchmark scheme (App. B): MUSCL +
Van Leer limiter, HLLC (Davis wave speeds), unsplit RK2 (method of lines). Its cell spacing is 1 code unit, so lengths are
mapped to cells with time unchanged (v x N, P and energy density x N^2).

Protocol (identical for both): an adaptive CFL timestep schedule is built by a host loop of jitted single steps, then REPLAYED as
a fixed dt array in each code's differentiable loop (ours: `pmhydro.run`, scan + two-level checkpoint; DiffHydro:
`hydro.evolve_with_dt_schedule`, fori_loop + per-step jax.checkpoint). Timings are warm (second call), schedule building excluded.

  python pmhydro_vs_diffhydro.py sod                     1-D double Sod tube, both codes, N = 200 / 400 / 800
  python pmhydro_vs_diffhydro.py sedov CODE N [PPC]      3-D Sedov-Taylor blast, one config (CODE = ours | dh)  -> one JSON line
  python pmhydro_vs_diffhydro.py all                     every config in its own process (clean peak memory) -> results JSON
  python pmhydro_vs_diffhydro.py fdcheck                 our gradient vs central finite differences (float64, small Sedov)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import numpy as onp

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DH_PATH = "/pscratch/sd/c/cjacobus/ext_codes/DiffHydro_public"
OUT = os.path.join(ROOT, "results", "gate_pmhydro_vs_diffhydro.json")
G = 1.4
SED_E, SED_RHO0, SED_P0, SED_R_END = 1.0, 1.0, 1e-5, 0.3
SED_SIG = 1.5                                   # energy injected as a Gaussian of 1.5 cells (both codes; a 1-cell point source
                                                # drives a grid-axis cross in the particle code)
SMOOTH = int(os.environ.get("PVD_SMOOTH", "0"))  # pressure smoothing passes of the PM hydro (HydroParams.smooth)
CFL_OURS, CFL_DH = 0.3, 0.4                     # ours: dt = 0.3 dx / (c + |v|)_max ; DiffHydro: its default eq.cfl over sum of axes


def _save(key, rec):
    d = json.load(open(OUT)) if os.path.exists(OUT) else {}
    d[key] = rec
    json.dump(d, open(OUT + ".tmp", "w"), indent=1, default=float)
    os.replace(OUT + ".tmp", OUT)


def _peak_gib():
    import jax
    st = jax.devices()[0].memory_stats() or {}
    return st.get("peak_bytes_in_use", 0) / 2 ** 30


# ------------------------------------------------------------------ Sedov setup and analysis

def gauss_weights(N, centre_idx_offset):
    """normalised Gaussian (sigma SED_SIG cells, periodic) on the N^3 cells, centred on cell N//2 of a code whose cell i sits
    at i + centre_idx_offset (in cells)."""
    i = onp.arange(N)
    d = onp.mod(i - N // 2 + N / 2, N) - N / 2
    g1 = onp.exp(-0.5 * (d / SED_SIG) ** 2)
    w = g1[:, None, None] * g1[None, :, None] * g1[None, None, :]
    return w / w.sum()


def sedov_t_end():
    from shock_exact import SedovExact
    sx = SedovExact(G)
    return (SED_R_END / sx.xi0) ** 2.5 * (SED_RHO0 / SED_E) ** 0.5, sx


def sedov_analysis(rho, centre, dx, t, sx):
    """rho (N^3) at cell centres i*dx + off; centre = explosion position -> L1, shock radius, anisotropy, peak."""
    from scipy.ndimage import map_coordinates
    N = rho.shape[0]
    ax = onp.arange(N) * dx
    d = [onp.mod(ax - c + 0.5, 1.0) - 0.5 for c in centre]
    r = onp.sqrt(d[0][:, None, None] ** 2 + d[1][None, :, None] ** 2 + d[2][None, None, :] ** 2)
    re, _, _ = sx.profile(r, t, SED_E, SED_RHO0)
    R = sx.radius(t, SED_E, SED_RHO0)
    sel = r < 1.25 * R
    L1 = float(onp.mean(onp.abs(rho[sel] - re[sel])))
    edges = onp.arange(0, 0.46, dx / 2)
    idx = onp.digitize(r.ravel(), edges) - 1
    prof = onp.array([rho.ravel()[idx == i].mean() if onp.any(idx == i) else onp.nan for i in range(len(edges) - 1)])
    rc = 0.5 * (edges[1:] + edges[:-1])
    R_peak = float(rc[onp.nanargmax(prof)])
    # per-ray shock radius along 26 directions (periodic trilinear sampling)
    dirs = [onp.array(v, float) / onp.linalg.norm(v) for v in
            [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)]]
    rr = onp.linspace(0, 0.45, 900)
    radii = []
    for e in dirs:
        pts = [(centre[k] + rr * e[k]) / dx for k in range(3)]
        prof_r = map_coordinates(rho, pts, order=1, mode="grid-wrap")
        radii.append(rr[onp.argmax(prof_r)])
    radii = onp.asarray(radii)
    return dict(L1_rho=L1, R_exact=float(R), R_peak_avg=R_peak, R_rays_mean=float(radii.mean()),
                R_rays_std_over_mean=float(radii.std() / radii.mean()), rho_peak_avg=float(onp.nanmax(prof)),
                rho_peak_exact=(G + 1) / (G - 1), profile_r=rc.tolist(), profile=onp.nan_to_num(prof).tolist())


# ------------------------------------------------------------------ ours

def ours_sedov(N, ppc=1, do_grad=True):
    import jax
    import jax.numpy as jnp
    sys.path.insert(0, ROOT)
    from hyppm.fluid import pmhydro as ph
    t_end, sx = sedov_t_end()
    dx = 1.0 / N
    o = (onp.arange(N * ppc) + 0.5) / ppc * dx - 0.5 * dx                 # cell i centred at i dx
    X = onp.stack(onp.meshgrid(o, o, o, indexing="ij"), -1).reshape(-1, 3)
    jit_ = float(os.environ.get("PVD_JITTER", "0"))                    # random initial displacement, in particle spacings
    if jit_:
        X = X + onp.random.default_rng(0).uniform(-0.5, 0.5, X.shape) * jit_ * dx / ppc
    X = onp.mod(X, 1.0)
    m = onp.full(len(X), SED_RHO0 * dx ** 3 / ppc ** 3)
    u = onp.full(len(X), SED_P0 / ((G - 1) * SED_RHO0))
    c = N // 2
    cell = onp.mod(onp.rint(X / dx).astype(int), N)                     # the cell each particle sits in (cell i centred at i dx)
    wcell = gauss_weights(N, 0.0)
    mcell = onp.zeros((N, N, N)); onp.add.at(mcell, tuple(cell.T), m)
    u += SED_E * wcell[tuple(cell.T)] / mcell[tuple(cell.T)]
    x, v, uu, mm = [jnp.asarray(a, jnp.float32) for a in (X, onp.zeros_like(X), u, m)]
    hp = ph.HydroParams(shape=(N, N, N), dx=dx, gamma=G, smooth=SMOOTH)
    E0 = float(jnp.sum(mm * uu))
    # schedule
    step = jax.jit(ph.make_step(mm, hp))
    carry = jax.jit(lambda a, b, cc: ph.init_carry(a, b, cc, mm, hp))(x, v, uu)
    _, _, sig, _ = jax.jit(lambda a, b, cc: ph.rates(a, b, cc, mm, hp))(x, v, uu)
    dts, t, sig = [], 0.0, float(sig)
    t0 = time.time()
    while t < t_end * (1 - 1e-7):
        dt = min(CFL_OURS * dx / (sig + float(jnp.max(jnp.abs(carry[1]))) + 1e-30), t_end - t)
        carry, cour = step(carry, jnp.float32(dt))
        sig = float(cour) * dx / dt - float(jnp.max(jnp.abs(carry[1])))
        dts.append(dt); t += dt
    t_sched = time.time() - t0
    dts = onp.asarray(dts)
    fwd = jax.jit(lambda a, b, cc: ph.run(a, b, cc, mm, dts, hp))
    out = fwd(x, v, uu); jax.block_until_ready(out)
    t0 = time.time(); out = fwd(x, v, uu); jax.block_until_ready(out); t_fwd = time.time() - t0
    x1, v1, u1, cour = out
    _, _, M = ph.mesh_fields(x1, v1, u1, mm, hp)
    rho = onp.asarray(M[0])
    E1 = float(jnp.sum(0.5 * mm * jnp.sum(v1 ** 2, 1)) + jnp.sum(mm * u1))
    rec = dict(code="ours (PM hydro, staggered, CIC)", N=N, ppc=ppc, smooth=SMOOTH, jitter=float(os.environ.get("PVD_JITTER", "0")), n_particles=int(len(X)), steps=len(dts), t_end=t_end,
               t_schedule=t_sched, t_forward=t_fwd, ms_per_step=1e3 * t_fwd / len(dts), max_courant=float(cour.max()),
               energy_rel_err=(E1 - E0) / E0, momentum=[float(a) for a in jnp.sum(mm[:, None] * v1, 0)],
               peak_gib_forward=_peak_gib(), **sedov_analysis(rho, [c * dx] * 3, dx, t_end, sx))
    if do_grad:
        def loss(u0):
            a, b, cc, _ = ph.run(x, v, u0, mm, dts, hp)
            _, _, MM = ph.mesh_fields(a, b, cc, mm, hp)
            return jnp.mean(MM[0] ** 2)
        g = jax.jit(jax.grad(loss))
        try:
            gg = g(uu); jax.block_until_ready(gg)
            t0 = time.time(); gg = g(uu); jax.block_until_ready(gg); rec["t_gradient"] = time.time() - t0
            rec["grad_finite"] = bool(jnp.all(jnp.isfinite(gg)))
            rec["peak_gib_gradient"] = _peak_gib()
        except Exception as e:                                        # noqa: BLE001 -- record OOM etc.
            rec["gradient_error"] = str(e).splitlines()[0][:200]
    return rec


# ------------------------------------------------------------------ DiffHydro

def _dh_sim(N, shape=None):
    sys.path.insert(0, DH_PATH)
    import diffhydro as dh
    eq = dh.equationmanager.EquationManager()
    eq.mesh_shape = list(shape or (N, N, N)); eq.gamma = G; eq.cfl = CFL_DH; eq.box_size = (1.0, 1.0, 1.0)
    solver = dh.HLLC(equation_manager=eq, signal_speed=dh.signal_speed_Davis)
    cf = dh.ConvectiveFlux(eq, solver, dh.MUSCL3(limiter="VANLEER"))
    return dh.hydro(n_super_step=1, fluxes=[cf], use_mol=True), cf


def dh_sedov(N, do_grad=True):
    import jax
    import jax.numpy as jnp
    t_end, sx = sedov_t_end()
    sim, cf = _dh_sim(N)
    c = N // 2
    # unit mapping to DiffHydro's dx = 1: "space" (default) lengths in cells, time unchanged -> v x N, P / energy density x N^2
    # (hot-cell energy density ~ E N^5); "time": lengths in cells, velocities unchanged -> time x N, energy density x N^3.
    mp = os.environ.get("PVD_DH_MAP", "space")
    sP, sT = (N ** 2, 1.0) if mp == "space" else (1.0, float(N))
    U = onp.zeros((5, N, N, N), onp.float32)
    U[0] = SED_RHO0
    U[4] = SED_P0 * sP / (G - 1)
    U[4] += SED_E * gauss_weights(N, 0.5) * N ** 3 * sP             # energy density E w / dx^3 (x the mapping factor)
    U = jnp.asarray(U)
    E0 = float(jnp.sum(U[4])) / (N ** 3 * sP)
    tstep = jax.jit(cf.timestep)
    hstep = jax.jit(lambda f, dt: sim._hydrostep(0, (f, {}), dt)[0])
    dts, t, f = [], 0.0, U
    t0 = time.time()
    while t < t_end * sT * (1 - 1e-7):
        dt = min(float(tstep(f)), t_end * sT - t)
        f = hstep(f, jnp.float32(dt)); dts.append(dt); t += dt
    t_sched = time.time() - t0
    dts = onp.asarray(dts)
    fwd = jax.jit(lambda U: sim.evolve_with_dt_schedule(U, {}, dts)[0])
    out = fwd(U); jax.block_until_ready(out)
    t0 = time.time(); out = fwd(U); jax.block_until_ready(out); t_fwd = time.time() - t0
    rho = onp.asarray(out[0])
    E1 = float(jnp.sum(out[4])) / (N ** 3 * sP)
    rec_map = mp
    # DiffHydro cell i is centred at (i + 0.5) dx: shift the analysis grid by half a cell (centre given in the same frame)
    rec = dict(code="DiffHydro (MUSCL-VanLeer + HLLC, RK2)", N=N, n_cells=N ** 3, unit_map=rec_map, any_nan=bool(onp.isnan(rho).any()), steps=len(dts), t_end=t_end,
               t_schedule=t_sched, t_forward=t_fwd, ms_per_step=1e3 * t_fwd / len(dts), energy_rel_err=(E1 - E0) / E0,
               peak_gib_forward=_peak_gib(), **sedov_analysis(rho, [c / N] * 3, 1.0 / N, t_end, sx))
    if do_grad:
        def loss(U0):
            return jnp.mean(sim.evolve_with_dt_schedule(U0, {}, dts)[0][0] ** 2)
        g = jax.jit(jax.grad(loss))
        try:
            gg = g(U); jax.block_until_ready(gg)
            t0 = time.time(); gg = g(U); jax.block_until_ready(gg); rec["t_gradient"] = time.time() - t0
            rec["grad_finite"] = bool(jnp.all(jnp.isfinite(gg)))
            rec["peak_gib_gradient"] = _peak_gib()
        except Exception as e:                                        # noqa: BLE001
            rec["gradient_error"] = str(e).splitlines()[0][:200]
    return rec


# ------------------------------------------------------------------ Sod (both codes, one process)

def gd_sedov(N, do_grad=True):
    """Godunov grid (hyppm/fluid/godunov.py): split MUSCL-Hancock + HLLC; cell i centred at i dx (as ours)."""
    import jax
    import jax.numpy as jnp
    sys.path.insert(0, ROOT)
    from hyppm.fluid import godunov as gd
    t_end, sx = sedov_t_end()
    dx = 1.0 / N
    lim = os.environ.get("PVD_GD_LIM", "vanleer")
    cfl = float(os.environ.get("PVD_GD_CFL", "0.8"))
    hp = gd.GodunovParams(shape=(N, N, N), dx=dx, gamma=G, limiter=lim)
    rho = jnp.full((N, N, N), SED_RHO0, jnp.float32)
    eden = SED_P0 / (G - 1) + SED_E * gauss_weights(N, 0.0) / dx ** 3
    U = gd.from_primitive(rho, jnp.zeros((3, N, N, N), jnp.float32), jnp.asarray((G - 1) * eden, jnp.float32), hp)
    E0 = float(jnp.sum(U[4])) * dx ** 3
    pair = jax.jit(lambda U, dt: gd.strang_pair(U, dt, hp))
    sig = jax.jit(lambda U: gd.max_signal(U, hp))
    dts, t, f = [], 0.0, U
    t0 = time.time()
    while t < t_end * (1 - 1e-7):
        dt = min(cfl * dx / float(sig(f)), 0.5 * (t_end - t))
        f = pair(f, jnp.float32(dt)); dts.append(dt); t += 2 * dt
    t_sched = time.time() - t0
    dts = onp.asarray(dts)
    fwd = jax.jit(lambda U: gd.run(U, dts, hp))
    out = fwd(U); jax.block_until_ready(out)
    t0 = time.time(); out = fwd(U); jax.block_until_ready(out); t_fwd = time.time() - t0
    Uf, cour = out
    rho_f = onp.asarray(Uf[0])
    E1 = float(jnp.sum(Uf[4])) * dx ** 3
    rec = dict(code=f"Godunov grid (split MUSCL-Hancock {lim} + HLLC)", N=N, n_cells=N ** 3, steps=2 * len(dts),
               steps_note="sweep-triples (each Strang pair = 2 steps of dt)", t_end=t_end, t_schedule=t_sched, t_forward=t_fwd,
               ms_per_step=1e3 * t_fwd / (2 * len(dts)), max_courant=float(cour.max()), energy_rel_err=(E1 - E0) / E0,
               any_nan=bool(onp.isnan(rho_f).any()), peak_gib_forward=_peak_gib(),
               **sedov_analysis(rho_f, [N // 2 * dx] * 3, dx, t_end, sx))
    if do_grad:
        def loss(U0):
            return jnp.mean(gd.run(U0, dts, hp)[0][0] ** 2)
        g = jax.jit(jax.grad(loss))
        try:
            gg = g(U); jax.block_until_ready(gg)
            t0 = time.time(); gg = g(U); jax.block_until_ready(gg); rec["t_gradient"] = time.time() - t0
            rec["grad_finite"] = bool(jnp.all(jnp.isfinite(gg)))
            rec["peak_gib_gradient"] = _peak_gib()
        except Exception as e:                                        # noqa: BLE001
            rec["gradient_error"] = str(e).splitlines()[0][:200]
    return rec


def sod():
    import jax
    import jax.numpy as jnp
    sys.path.insert(0, ROOT)
    from hyppm.fluid import pmhydro as ph
    from shock_exact import sod_exact
    T = 0.1

    def exact(xc):
        r1, v1, p1, _ = sod_exact(xc, T, x0=0.75)
        r2, v2, p2, _ = sod_exact(xc, T, left=(0.125, 0, 0.1), right=(1, 0, 1), x0=0.25)
        L = xc < 0.5
        return onp.where(L, r2, r1), onp.where(L, v2, v1), onp.where(L, p2, p1)

    rows, prof = [], {}
    for N in (200, 400, 800):
        dx = 1.0 / N
        dts = onp.full(int(onp.ceil(T / (0.3 * dx / 2.5))), 0.0); dts[:] = T / len(dts)
        for ppc in (1, 4, 16):
            xs = onp.mod((onp.arange(N * ppc) + 0.5) / ppc * dx - 0.5 * dx, 1.0)
            ins = (xs > 0.25) & (xs < 0.75)
            r0 = onp.where(ins, 1.0, 0.125); p0 = onp.where(ins, 1.0, 0.1)
            x = jnp.asarray(onp.stack([xs, 0 * xs, 0 * xs], 1), jnp.float32)
            m = jnp.asarray(r0 * dx ** 3 / ppc, jnp.float32); u = jnp.asarray(p0 / ((G - 1) * r0), jnp.float32)
            hp = ph.HydroParams(shape=(N, 1, 1), dx=dx, gamma=G, smooth=SMOOTH)
            x1, v1, u1, cour = jax.jit(lambda a, b: ph.run(a, jnp.zeros_like(a), b, m, dts, hp))(x, u)
            _, _, M = ph.mesh_fields(x1, v1, u1, m, hp); M = onp.asarray(M).reshape(5, -1)
            xc = onp.arange(N) * dx; re, ve, pe = exact(xc)
            rho = M[0]; P = (G - 1) * M[4]; w = M[1] / onp.maximum(rho, 1e-30)
            rows.append(dict(code="ours", N=N, ppc=ppc, L1_rho=float(onp.mean(abs(rho - re))), L1_P=float(onp.mean(abs(P - pe))),
                             L1_v=float(onp.mean(abs(w - ve))), steps=len(dts), max_courant=float(cour.max())))
            prof[f"ours_N{N}_ppc{ppc}"] = (xc.tolist(), rho.tolist())
        from hyppm.fluid import godunov as gd
        for lim in ("vanleer", "mc"):
            hpg = gd.GodunovParams(shape=(N, 1, 1), dx=dx, gamma=G, limiter=lim)
            xc = onp.arange(N) * dx; ins = (xc > 0.25) & (xc < 0.75)
            U = gd.from_primitive(jnp.asarray(onp.where(ins, 1.0, 0.125)[:, None, None], jnp.float32),
                                  jnp.zeros((3, N, 1, 1), jnp.float32),
                                  jnp.asarray(onp.where(ins, 1.0, 0.1)[:, None, None], jnp.float32), hpg)
            npair = int(onp.ceil(T / (2 * 0.8 * dx / 2.5)))
            Uf, cour = jax.jit(lambda U: gd.run(U, onp.full(npair, T / (2 * npair)), hpg))(U)
            r, vv, P, _ = gd.prim(Uf, hpg)
            r, w, P = onp.asarray(r).ravel(), onp.asarray(vv[0]).ravel(), onp.asarray(P).ravel()
            re, ve, pe = exact(xc)
            rows.append(dict(code=f"godunov_{lim}", N=N, L1_rho=float(onp.mean(abs(r - re))), L1_P=float(onp.mean(abs(P - pe))),
                             L1_v=float(onp.mean(abs(w - ve))), steps=2 * npair, max_courant=float(cour.max())))
            prof[f"gd{lim}_N{N}"] = (xc.tolist(), r.tolist())
        sim, _ = _dh_sim(N, (N, 1, 1))
        xc = (onp.arange(N) + 0.5) / N; ins = (xc > 0.25) & (xc < 0.75)
        U = onp.zeros((5, N, 1, 1)); U[0, :, 0, 0] = onp.where(ins, 1.0, 0.125)
        U[4, :, 0, 0] = onp.where(ins, 1.0, 0.1) * N ** 2 / (G - 1)
        f = onp.asarray(jax.jit(lambda U: sim.evolve_with_dt_schedule(U, {}, dts)[0])(jnp.asarray(U, jnp.float32)))
        r = f[0, :, 0, 0]; w = f[1, :, 0, 0] / r / N; P = (G - 1) * (f[4, :, 0, 0] - 0.5 * f[1, :, 0, 0] ** 2 / r) / N ** 2
        re, ve, pe = exact(xc)
        rows.append(dict(code="DiffHydro", N=N, L1_rho=float(onp.mean(abs(r - re))), L1_P=float(onp.mean(abs(P - pe))),
                         L1_v=float(onp.mean(abs(w - ve))), steps=len(dts)))
        prof[f"dh_N{N}"] = (xc.tolist(), r.tolist())
        for rw in rows[-6:]:
            print("[sod]", {k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in rw.items()}, flush=True)
    _save(f"sod_double_T0.1_smooth{SMOOTH}", dict(rows=rows))
    _fig_sod(prof, exact)


def _fig_sod(prof, exact):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, ROOT)
    from hyppm.plotting.style import prd_rc
    plt.rcParams.update(prd_rc())
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    xe = onp.linspace(0.5, 1.0, 3000)
    for a, keys, title in ((ax[0], ("ours_N400_ppc1", "ours_N400_ppc4", "ours_N400_ppc16"), r"PM hydro, $N=400$"),
                           (ax[1], ("dh_N200", "dh_N400", "dh_N800"), r"DiffHydro")):
        a.plot(xe, exact(xe)[0], "k--", lw=0.8, label="exact")
        for k in keys:
            xc, r = prof[k]
            parts = k.split("_")[1:]
            lab = ", ".join([rf"$N={p[1:]}$" if p.startswith("N") else rf"{p[3:]} / cell" for p in parts])
            a.plot(xc, r, lw=0.9, label=lab)
        a.set_xlim(0.55, 1.0); a.set_title(title); a.set_xlabel(r"$x$"); a.legend(frameon=False, fontsize=6)
    ax[0].set_ylabel(r"$\rho$")
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "figures", f"pmhydro_vs_diffhydro_sod_smooth{SMOOTH}.png"), dpi=180)


# ------------------------------------------------------------------ gradient check (ours, float64)

def fdcheck():
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    sys.path.insert(0, ROOT)
    from hyppm.fluid import pmhydro as ph
    N = 16; dx = 1.0 / N
    o = onp.arange(N) * dx
    X = onp.stack(onp.meshgrid(o, o, o, indexing="ij"), -1).reshape(-1, 3) + 0.013    # off-lattice: no tie in floor()
    m = jnp.full(len(X), dx ** 3); rng = onp.random.default_rng(0)
    u0 = jnp.asarray(1.0 + 0.3 * rng.random(len(X))); v0 = jnp.asarray(0.1 * rng.standard_normal(X.shape))
    hp = ph.HydroParams(shape=(N, N, N), dx=dx, gamma=G)
    dts = onp.full(20, 0.002)
    w = jnp.asarray(rng.standard_normal((N, N, N)))

    def loss(u, v):
        a, b, c, _ = ph.run(jnp.asarray(X), v, u, m, dts, hp)
        _, _, M = ph.mesh_fields(a, b, c, m, hp)
        return jnp.sum(w * M[0]) + jnp.sum(w * M[4])

    gu, gv = jax.jit(jax.grad(loss, argnums=(0, 1)))(u0, v0)
    du, dv = jnp.asarray(rng.standard_normal(u0.shape)), jnp.asarray(rng.standard_normal(v0.shape))
    ad = float(jnp.sum(gu * du) + jnp.sum(gv * dv))
    lj = jax.jit(loss)
    rows = []
    for eps in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
        fd = (float(lj(u0 + eps * du, v0 + eps * dv)) - float(lj(u0 - eps * du, v0 - eps * dv))) / (2 * eps)
        rows.append(dict(eps=eps, rel=abs(fd - ad) / abs(ad)))
        print("[fd]", rows[-1], flush=True)
    _save("fdcheck_ours_f64", dict(N=N, steps=len(dts), rows=rows, pass_=bool(min(r["rel"] for r in rows) < 1e-6)))
    # the Godunov grid, same test: random smooth-ish state, 6 Strang pairs, loss on density and energy
    from hyppm.fluid import godunov as gd
    hpg = gd.GodunovParams(shape=(N, N, N), dx=dx, gamma=G)
    rho0 = jnp.asarray(1.0 + 0.3 * rng.random((N, N, N))); P0 = jnp.asarray(1.0 + 0.3 * rng.random((N, N, N)))
    vel0 = jnp.asarray(0.3 * rng.standard_normal((3, N, N, N)))
    U0 = gd.from_primitive(rho0, vel0, P0, hpg)
    dtg = onp.full(6, 0.3 * dx / float(gd.max_signal(U0, hpg)))
    lg = lambda U: jnp.sum(w * gd.run(U, dtg, hpg)[0][0]) + jnp.sum(w * gd.run(U, dtg, hpg)[0][4])
    gU = jax.jit(jax.grad(lg))(U0)
    dU = jnp.asarray(rng.standard_normal(U0.shape)) * 1e-2 * U0
    ad = float(jnp.sum(gU * dU)); lj2 = jax.jit(lg); rows = []
    for eps in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
        fd = (float(lj2(U0 + eps * dU)) - float(lj2(U0 - eps * dU))) / (2 * eps)
        rows.append(dict(eps=eps, rel=abs(fd - ad) / abs(ad))); print("[fd godunov]", rows[-1], flush=True)
    _save("fdcheck_godunov_f64", dict(N=N, pairs=len(dtg), rows=rows, pass_=bool(min(r["rel"] for r in rows) < 1e-6)))


def figs():
    """Sedov radial profiles (angle-averaged) of every recorded config against the exact solution."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, ROOT)
    from hyppm.plotting.style import prd_rc
    plt.rcParams.update(prd_rc())
    d = json.load(open(OUT))
    t_end, sx = sedov_t_end()
    rr = onp.linspace(0, 0.45, 2000)
    Ns = sorted({v["N"] for k, v in d.items() if k.startswith("sedov") and "N" in v})
    fig, ax = plt.subplots(1, len(Ns), figsize=(2.4 * len(Ns), 2.6), sharey=True)
    for a, N in zip(onp.atleast_1d(ax), Ns):
        a.plot(rr, sx.profile(rr, t_end)[0], "k--", lw=0.8, label="exact")
        for k, v in sorted(d.items()):
            if k.startswith("sedov") and v.get("N") == N and "profile" in v:
                lab, col = (("DiffHydro", "C0") if "_dh_" in k else
                            (("PM hydro, 1 / cell", "C1") if v.get("ppc") == 1 else ("PM hydro, 8 / cell", "C2")))
                a.plot(v["profile_r"], v["profile"], lw=0.9, label=lab, color=col)
        a.set_title(rf"$N = {N}$"); a.set_xlabel(r"$r$"); a.set_xlim(0, 0.42)
        a.legend(frameon=False, fontsize=5)
    onp.atleast_1d(ax)[0].set_ylabel(r"$\langle\rho\rangle(r)$"); onp.atleast_1d(ax)[0].legend(frameon=False, fontsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "figures", "pmhydro_vs_diffhydro_sedov.png"), dpi=180)


# ------------------------------------------------------------------ driver

def run_all():
    py = sys.executable
    cfgs = [("dh", 64, []), ("ours", 64, ["1"]), ("ours", 64, ["2"]), ("dh", 128, []), ("ours", 128, ["1"]),
            ("ours", 128, ["2"]), ("dh", 256, []), ("ours", 256, ["1"])]
    for code, N, extra in cfgs:
        tag = f"sedov_{code}_N{N}" + (f"_ppc{extra[0]}" if extra else "")
        print(f"== {tag}", flush=True)
        r = subprocess.run([py, __file__, "sedov", code, str(N)] + extra, capture_output=True, text=True,
                           env=dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false"))
        if True:
            line = [l for l in r.stdout.splitlines() if l.startswith("{")]
            if line:
                rec = json.loads(line[-1])
                _save(tag, rec)
                print({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in rec.items() if not k.startswith("profile")}, flush=True)
            else:
                print("FAILED:", r.stderr[-1500:], flush=True)
                _save(tag, dict(failed=r.stderr[-1500:]))


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    cmd = sys.argv[1]
    if cmd == "sod":
        sod()
    elif cmd == "fdcheck":
        fdcheck()
    elif cmd == "all":
        run_all()
    elif cmd == "figs":
        figs()
    elif cmd == "sedov":
        code, N = sys.argv[2], int(sys.argv[3])
        dograd = os.environ.get("PVD_GRAD", "1") == "1"
        rec = (ours_sedov(N, int(sys.argv[4]) if len(sys.argv) > 4 else 1, dograd) if code == "ours" else
               gd_sedov(N, dograd) if code == "gd" else dh_sedov(N, dograd))
        print(json.dumps(rec, default=float))
