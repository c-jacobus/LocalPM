"""Gates for the pressureless-fluid prototype (hyppm/fluid). documentation/FLUID_RESULTS.md.

F1  1-D Zel'dovich pancake, pure-fluid universe, vs the EXACT cell-averaged solution (absolute: rho in units of the mean,
    u in Mpc/h per unit D) at 4 resolutions -> convergence order; the particle run of the same wave must be exact (it checks
    the force normalisation of the kick, which the fluid shares).
F2  3-D two-species box at z = 0: conservation (mass, total momentum) to roundoff; absolute calibration of the linear field
    (sigma_8 vs the band-limited table value) and of the evolved field (sigma, skewness, max delta); k-resolved P / r of the
    fluid vs the particles and of the particles with vs without the fluid.
F3  reverse-mode gradient through the fluid (IC -> final fluid density) vs a central finite difference.

usage:  python fluid_gates.py [F1] [F2] [F3]     (env FG_RES3 = 3-D grid, default 128; FG_BOX3 = 3-D box, default 500)
writes results/gate_fluid_prototype.json and figures/fluid_prototype_*.png
"""
from __future__ import annotations

import json
import os
import sys
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from diffpm.cosmology import Cosmology, QUIJOTE_FIDUCIAL
from diffpm.power import PowerSpectrum
from hyppm.fluid import pressureless as pl
from hyppm.fluid import ics

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "results", "gate_fluid_prototype.json")
COSMO = Cosmology(QUIJOTE_FIDUCIAL)
A_INI, N_STEPS = 0.1, 8
FLUX = os.environ.get("FG_FLUX", "muscl")                    # fluid advection flux for F1 / F2 (pressureless.advect)


def _save(key, rec):
    d = json.load(open(OUT)) if os.path.exists(OUT) else {}
    d[key] = rec
    tmp = OUT + ".tmp"
    json.dump(d, open(tmp, "w"), indent=1, default=float)
    os.replace(tmp, OUT)


# ------------------------------------------------------------------ F1

def _pancake_exact(N, L, amp, D):
    """cell averages of rho and rho u at growth D for psi(q) = -(amp/k) sin(kq) (delta_L = amp cos kq), before crossing."""
    k = 2 * onp.pi / L
    dx = L / N
    faces = (onp.arange(N + 1) - 0.5) * dx
    q = faces.copy()
    for _ in range(60):                                          # Newton: q - (D amp/k) sin kq = x
        q = q - (q - D * amp / k * onp.sin(k * q) - faces) / (1 - D * amp * onp.cos(k * q))
    rho = onp.diff(q) / dx
    P = amp / k ** 2 * onp.cos(k * q)                             # antiderivative of psi
    mom = onp.diff(P) / dx
    return rho, mom


def gate_f1():
    for D_end in (0.5, 1.0):
        _gate_f1(D_end)


def _gate_f1(D_end):
    L, amp = 100.0, 0.8                                          # crossing at D = 1.25: rho_max(D = 1) = 5 (point value)
    rec = dict(L=L, amp=amp, D_cross=1 / amp, D_end=D_end, flux=FLUX, rows=[])
    figdat = {}
    a_end = float(COSMO.a_of_D(onp.asarray([D_end]))[0])
    for N in (64, 128, 256, 512):
        dx = L / N
        shape = (N, 1, 1)
        sched0 = pl.make_schedule(COSMO, A_INI, a_end, N_STEPS, 1)
        D0 = float(sched0.all_D[0])
        r0, m0 = _pancake_exact(N, L, amp, D0)
        u_sum = amp / (2 * onp.pi / L) * 1.0 / (1 - D0 * amp)    # max |u| incl. its growth: psi_max (u is constant on a fluid element)
        n_sub = pl.suggest_n_sub(sched0.ddrift1, u_sum, dx, courant=0.5, growth=1.0)
        sched = sched0._replace(n_sub=n_sub)
        rho0 = jnp.asarray(r0.reshape(shape))
        mom0 = jnp.zeros((3,) + shape).at[0].set(m0.reshape(shape))
        out = jax.jit(lambda r, m: pl.run(sched, dx, shape, f_fluid=1.0, rho0=r, mom0=m, flux=FLUX))(rho0, mom0)
        rho = onp.asarray(out["rho"]).ravel()
        mom = onp.asarray(out["mom"][0]).ravel()
        D_end = float(sched.all_D[-1])
        re, me = _pancake_exact(N, L, amp, D_end)
        # particles, one per cell: x = q + D psi exactly (ZA = 2LPT in 1-D; BullFrog is exact for it)
        q = (onp.arange(N) * dx)
        psi = -(amp / (2 * onp.pi / L)) * onp.sin(2 * onp.pi / L * q)
        x0 = onp.stack([onp.mod(q + D0 * psi, L), onp.zeros(N), onp.zeros(N)], 1)
        p0 = onp.stack([psi, onp.zeros(N), onp.zeros(N)], 1)
        op = jax.jit(lambda x, p: pl.run(sched._replace(n_sub=1), dx, shape, f_fluid=0.0, x0=x, pi0=p))(jnp.asarray(x0), jnp.asarray(p0))
        xp = onp.asarray(op["x"][:, 0]); pp = onp.asarray(op["pi"][:, 0])
        dxp = onp.mod(xp - (q + D_end * psi) + L / 2, L) - L / 2
        row = dict(N=N, dx=dx, n_sub=n_sub, cfl_max=float(onp.max(out["cfl_max"])),
                   mass_err=float(rho.mean() - 1.0), mom_mean=float(mom.mean()),
                   L1_rho=float(onp.mean(onp.abs(rho - re))), Linf_rho=float(onp.max(onp.abs(rho - re))),
                   rho_max=float(rho.max()), rho_max_exact_cellavg=float(re.max()),
                   L1_mom=float(onp.mean(onp.abs(mom - me))), mom_scale=float(onp.max(onp.abs(me))),
                   particles_maxdx=float(onp.max(onp.abs(dxp))), particles_maxdpi=float(onp.max(onp.abs(pp - psi))))
        rec["rows"].append(row)
        print("[F1]", {k: (f"{v:.3e}" if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        figdat[N] = (rho, re, mom, me)
    rows = rec["rows"]
    rec["order_L1_rho"] = [float(onp.log2(rows[i]["L1_rho"] / rows[i + 1]["L1_rho"])) for i in range(len(rows) - 1)]
    rec["order_L1_mom"] = [float(onp.log2(rows[i]["L1_mom"] / rows[i + 1]["L1_mom"])) for i in range(len(rows) - 1)]
    rec["order_particles_dx"] = [float(onp.log2(rows[i]["particles_maxdx"] / rows[i + 1]["particles_maxdx"])) for i in range(len(rows) - 1)]
    # pass = a convergent FIRST-ORDER scheme: mass exact, Courant <= 1, L1 errors of rho and rho u fall by >= 2^0.5 per
    # doubling on the finest pair, particles (the CIC-PM reference) first order. The pointwise peak is reported, not gated.
    rec["pass"] = bool(all(abs(r["mass_err"]) < 1e-12 for r in rows) and all(r["cfl_max"] <= 1.0 for r in rows)
                       and rec["order_L1_rho"][-1] > 0.5 and rec["order_L1_mom"][-1] > 0.5 and rec["order_particles_dx"][-1] > 0.9)
    print(f"[F1] D_end {D_end:.3f}: order L1(rho):", rec["order_L1_rho"], " L1(mom):", rec["order_L1_mom"],
          " particles:", rec["order_particles_dx"], " pass:", rec["pass"])
    _save(f"F1_pancake_D{D_end:.1f}" + f"_{FLUX}", rec)
    _fig_f1(figdat, L, D_end)


def _fig_f1(figdat, L, D_end):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from hyppm.plotting.style import prd_rc
    plt.rcParams.update(prd_rc())
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for N, (rho, re, mom, me) in sorted(figdat.items()):
        x = (onp.arange(N) - N // 2) * L / N                      # peak (q = 0) centred
        ax[0].plot(x, onp.roll(rho, N // 2), lw=0.9, label=rf"$N={N}$")
        ax[1].plot(x, onp.roll(mom, N // 2), lw=0.9)
    N = max(figdat); x = (onp.arange(N) - N // 2) * L / N
    ax[0].plot(x, onp.roll(figdat[N][1], N // 2), "k--", lw=0.8, label="exact")
    ax[1].plot(x, onp.roll(figdat[N][3], N // 2), "k--", lw=0.8)
    ax[0].set_xlim(-12, 12); ax[1].set_xlim(-L / 2, L / 2)
    ax[0].set_xlabel(r"$x\ [h^{-1}\mathrm{Mpc}]$"); ax[1].set_xlabel(r"$x\ [h^{-1}\mathrm{Mpc}]$")
    ax[0].set_ylabel(r"$\rho/\bar\rho$"); ax[1].set_ylabel(r"$\rho u/\bar\rho\ [h^{-1}\mathrm{Mpc}]$")
    ax[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", f"fluid_prototype_pancake_D{D_end:.1f}_{FLUX}.png"), dpi=180)


# ------------------------------------------------------------------ F2

KBIN = 2 * onp.pi / 500.0                                      # fixed bin width (2 pi / 500 Mpc/h): same bins at every RES
K_REPORT = (0.04, 0.1, 0.2, 0.3, 0.5)


def _pk_cross(a, b, dx):
    shape = a.shape
    fa, fb = onp.fft.rfftn(a), onp.fft.rfftn(b)
    kx, ky, kz = ics._kvecs(shape, dx)
    k = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    w = onp.ones_like(k); w[..., 1:-1] = 2.0                      # rfft half-plane multiplicity
    kf = 2 * onp.pi / (shape[0] * dx); kn = onp.pi / dx
    edges = onp.arange(0.5 * KBIN, kn + KBIN, KBIN); nbins = len(edges) - 1
    idx = onp.digitize(k.ravel(), edges) - 1
    vol = onp.prod(shape) * dx ** 3; norm = dx ** 6 / vol
    out = dict(k=[], Pab=[], Paa=[], Pbb=[], n=[])
    for i in range(nbins):
        s = idx == i
        if not s.any():
            continue
        ww = w.ravel()[s]
        out["k"].append(float(onp.sum(ww * k.ravel()[s]) / ww.sum()))
        out["Pab"].append(float(onp.sum(ww * (fa.ravel()[s] * onp.conj(fb.ravel()[s])).real) / ww.sum() * norm))
        out["Paa"].append(float(onp.sum(ww * onp.abs(fa.ravel()[s]) ** 2) / ww.sum() * norm))
        out["Pbb"].append(float(onp.sum(ww * onp.abs(fb.ravel()[s]) ** 2) / ww.sum() * norm))
        out["n"].append(int(ww.sum()))
    o = {k_: onp.asarray(v) for k_, v in out.items()}
    o["r"] = o["Pab"] / onp.sqrt(o["Paa"] * o["Pbb"])
    o["ratio"] = o["Pbb"] / o["Paa"]
    return o


def _sigma_R_grid(delta, dx, R=8.0):
    shape = delta.shape
    kx, ky, kz = ics._kvecs(shape, dx)
    k = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    x = k * R
    W = onp.where(x > 0, 3 * (onp.sin(x) - x * onp.cos(x)) / onp.where(x > 0, x, 1) ** 3, 1.0)
    return float(onp.std(onp.fft.irfftn(onp.fft.rfftn(delta) * W, s=shape)))


def _sigma_R_expected(pk, shape, dx, R=8.0):
    """band-limited expectation: the table's sigma_R over THIS grid's modes (calibration.expected_sigma_R's idea, DJ-free)."""
    kx, ky, kz = ics._kvecs(shape, dx)
    k = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    w = onp.ones_like(k); w[..., 1:-1] = 2.0; w[k == 0] = 0
    x = k * R
    W = onp.where(x > 0, 3 * (onp.sin(x) - x * onp.cos(x)) / onp.where(x > 0, x, 1) ** 3, 1.0)
    V = onp.prod(shape) * dx ** 3
    return float(onp.sqrt(onp.sum(w * pk(onp.where(k > 0, k, 1.0)) * W ** 2) / V))


def _stats(d):
    d = onp.asarray(d).ravel()
    s = d.std()
    return dict(sigma=float(s), skew=float(onp.mean((d - d.mean()) ** 3) / s ** 3), max=float(d.max()),
                frac_gt10=float(onp.mean(d > 10)))


def gate_f2():
    res = int(os.environ.get("FG_RES3", 128)); box = float(os.environ.get("FG_BOX3", 500.0))
    dx = box / res; shape = (res,) * 3
    pk = PowerSpectrum.load(os.path.join(ROOT, "diffpm", "data", "pk_quijote_fiducial_camb_cb.npz"))
    amp = float(os.environ.get("FG_AMP", 1.0))                    # < 1: near-linear control (diffusion ~ |u| switched off)
    dL = ics.gaussian_delta(shape, dx, pk, seed=1) * amp
    s8, s8e = _sigma_R_grid(dL, dx), _sigma_R_expected(pk, shape, dx) * amp
    print(f"[F2] RES {res} box {box} dx {dx:.3f}: linear sigma_8 {s8:.4f} vs band-limited table {s8e:.4f} "
          f"(ratio {s8 / s8e:.4f}; full cosmology {QUIJOTE_FIDUCIAL.sigma8})", flush=True)
    assert abs(s8 / s8e - 1) < 0.1, "linear-field amplitude miscalibrated"
    psi1, psi2 = ics.lpt2(dL, dx)
    from diffpm import bullfrog as bf
    D0, D20, dD20 = bf.initial_momentum_coeff(COSMO, A_INI)
    x0, p0 = ics.particles_2lpt(psi1, psi2, dx, D0, D20, dD20)
    x0j, p0j = jnp.asarray(x0), jnp.asarray(p0)
    rho0 = pl.density_contrast_particles(x0j, shape, dx) + 1.0     # fluid IC: CIC of the same 2LPT lattice (see doc: CIC window)
    mom0 = pl.cic_deposit(x0j, p0j, shape, dx) * (res ** 3 / x0.shape[0])
    u0 = onp.asarray(mom0 / rho0[None])
    u_sum = float(onp.max(onp.sum(onp.abs(u0), axis=0)))
    sched0 = pl.make_schedule(COSMO, A_INI, 1.0, N_STEPS, 1)
    n_sub = int(os.environ.get("FG_NSUB", 0)) or pl.suggest_n_sub(sched0.ddrift1, u_sum, dx, courant=0.4, growth=5.0)
    sched = sched0._replace(n_sub=n_sub)
    fb = QUIJOTE_FIDUCIAL.Omega_b / QUIJOTE_FIDUCIAL.Omega_m
    print(f"[F2] max sum|u| at IC {u_sum:.2f} Mpc/h per unit D -> n_sub {n_sub} per half drift; f_fluid {fb:.4f}", flush=True)
    rec = dict(res=res, box=box, amp=amp, flux=FLUX, dx=dx, n_sub=n_sub, f_fluid=fb, sigma8_lin=s8, sigma8_lin_expected=s8e)

    runs = {}
    t = time.time()
    runs["P"] = jax.jit(lambda x, p: pl.run(sched, dx, shape, f_fluid=0.0, x0=x, pi0=p))(x0j, p0j)
    jax.block_until_ready(runs["P"]["x"]); rec["t_particles"] = time.time() - t
    t = time.time()
    runs["PF"] = jax.jit(lambda x, p, r, m: pl.run(sched, dx, shape, f_fluid=fb, x0=x, pi0=p, rho0=r, mom0=m, flux=FLUX))(x0j, p0j, rho0, mom0)
    jax.block_until_ready(runs["PF"]["rho"]); rec["t_two_species"] = time.time() - t
    t = time.time()
    runs["F"] = jax.jit(lambda r, m: pl.run(sched, dx, shape, f_fluid=1.0, rho0=r, mom0=m, flux=FLUX))(rho0, mom0)
    jax.block_until_ready(runs["F"]["rho"]); rec["t_fluid"] = time.time() - t

    dP = onp.asarray(pl.density_contrast_particles(runs["P"]["x"], shape, dx))
    dPF_c = onp.asarray(pl.density_contrast_particles(runs["PF"]["x"], shape, dx))
    dPF_f = onp.asarray(runs["PF"]["rho"]) - 1.0
    dF = onp.asarray(runs["F"]["rho"]) - 1.0
    dPF_tot = (1 - fb) * dPF_c + fb * dPF_f
    for k_, v in (("cfl_PF", runs["PF"]["cfl_max"]), ("cfl_F", runs["F"]["cfl_max"])):
        rec[k_] = [float(c) for c in onp.asarray(v)]
    rec["mass_err_fluid_PF"] = float(onp.asarray(runs["PF"]["rho"]).mean() - 1.0)
    rec["min_rho_PF"] = float(onp.asarray(runs["PF"]["rho"]).min())
    p_tot0 = onp.asarray(pl.total_momentum(fb, p0j, mom0))
    p_tot1 = onp.asarray(pl.total_momentum(fb, runs["PF"]["pi"], runs["PF"]["mom"]))
    p_rms = float(onp.sqrt(onp.mean(onp.asarray(runs["PF"]["pi"]) ** 2)))
    rec["momentum_tot_ini"] = p_tot0.tolist(); rec["momentum_tot_end"] = p_tot1.tolist(); rec["pi_rms_end"] = p_rms
    rec["stats_particles_only"] = _stats(dP); rec["stats_PF_particles"] = _stats(dPF_c)
    rec["stats_PF_fluid"] = _stats(dPF_f); rec["stats_fluid_only"] = _stats(dF); rec["stats_PF_total"] = _stats(dPF_tot)
    for k_ in ("stats_particles_only", "stats_PF_particles", "stats_PF_fluid", "stats_fluid_only"):
        print(f"[F2] {k_:24s}", {a: f"{b:.4g}" for a, b in rec[k_].items()}, flush=True)
    print(f"[F2] fluid mass err {rec['mass_err_fluid_PF']:.2e}, min rho {rec['min_rho_PF']:.2e}; total momentum "
          f"{p_tot0} -> {p_tot1} (pi rms {p_rms:.3g}); max Courant PF {max(rec['cfl_PF']):.3f} F {max(rec['cfl_F']):.3f}; "
          f"times P/PF/F {rec['t_particles']:.1f}/{rec['t_two_species']:.1f}/{rec['t_fluid']:.1f} s", flush=True)

    spec = {}
    spec["fluid_vs_dm_in_PF"] = _pk_cross(dPF_c, dPF_f, dx)
    spec["dm_PF_vs_dm_P"] = _pk_cross(dP, dPF_c, dx)
    spec["total_PF_vs_dm_P"] = _pk_cross(dP, dPF_tot, dx)
    spec["fluid_only_vs_dm_P"] = _pk_cross(dP, dF, dx)
    rec["spectra"] = {k_: {a: onp.asarray(b).tolist() for a, b in v.items()} for k_, v in spec.items()}
    for name, s in spec.items():
        sel = sorted({int(onp.argmin(onp.abs(s["k"] - kr))) for kr in K_REPORT if kr < s["k"][-1]})
        print(f"[F2] {name:20s}", " ".join(f"k={s['k'][i]:.3f}: P_b/P_a={s['ratio'][i]:.4f} r={s['r'][i]:.4f}" for i in sel), flush=True)
    st = rec["stats_PF_fluid"]
    rec["pass_conservation"] = bool(abs(rec["mass_err_fluid_PF"]) < 1e-10 and onp.max(onp.abs(p_tot1)) < 1e-10 * max(p_rms, 1)
                                    and max(rec["cfl_PF"]) <= 1.0 and rec["min_rho_PF"] >= 0)
    rec["pass_calibration"] = bool(abs(s8 / s8e - 1) < 0.02 and (amp < 1 or rec["stats_particles_only"]["skew"] > 3))
    # accuracy target: the fluid tracks the DM it shares ICs and gravity with to 1% in P at the two lowest bins (linear scales)
    fr = spec["fluid_vs_dm_in_PF"]
    rec["pass_lowk_1pct"] = bool(onp.all(onp.abs(fr["ratio"][:2] - 1) < 0.01))
    print("[F2] conservation:", rec["pass_conservation"], " calibration:", rec["pass_calibration"],
          " fluid/DM within 1% at k <", f"{fr['k'][1]:.3f}:", rec["pass_lowk_1pct"])
    _save(f"F2_box_res{res}_L{int(box)}_amp{amp:g}_{FLUX}", rec)
    _fig_f2(spec, dP, dPF_f, dF, dx, res, amp)


def _fig_f2(spec, dP, dPF_f, dF, dx, res, amp):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from hyppm.plotting.style import prd_rc
    plt.rcParams.update(prd_rc())
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
    lab = dict(fluid_vs_dm_in_PF=r"fluid / DM (same run)", dm_PF_vs_dm_P=r"DM with fluid / DM only",
               total_PF_vs_dm_P=r"total with fluid / DM only", fluid_only_vs_dm_P=r"pure fluid / DM only")
    for name, s in spec.items():
        ax[0].semilogx(s["k"], s["ratio"], label=lab[name]); ax[1].semilogx(s["k"], 1 - s["r"])
    ax[0].axhline(1, c="k", lw=0.5); ax[0].set_ylim(0, 1.15); ax[1].set_yscale("log")
    ax[0].set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$"); ax[1].set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
    ax[0].set_ylabel(r"$P_b/P_a$"); ax[1].set_ylabel(r"$1-r$")
    ax[0].legend(frameon=False, fontsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "figures", f"fluid_prototype_pk_res{res}_amp{amp:g}_{FLUX}.png"), dpi=180)
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.5))
    sl = slice(res // 2 - 2, res // 2 + 2)
    for a, d, t in zip(ax, (dP, dPF_f, dF), (r"DM only", r"fluid (with DM)", r"pure fluid")):
        im = onp.mean(1 + d[:, :, sl], axis=2)
        a.imshow(onp.maximum(im, 1e-2).T, origin="lower", norm=LogNorm(1e-1, 1e2), cmap="magma", interpolation="nearest")
        a.set_title(t); a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "figures", f"fluid_prototype_slices_res{res}_amp{amp:g}_{FLUX}.png"), dpi=180)


# ------------------------------------------------------------------ F3

def gate_f3():
    res, box = 32, 200.0
    dx = box / res; shape = (res,) * 3
    pk = PowerSpectrum.load(os.path.join(ROOT, "diffpm", "data", "pk_quijote_fiducial_camb_cb.npz"))
    dL = jnp.asarray(ics.gaussian_delta(shape, dx, pk, seed=3))
    from diffpm import bullfrog as bf
    D0, D20, dD20 = bf.initial_momentum_coeff(COSMO, A_INI)
    sched = pl.make_schedule(COSMO, A_INI, 1.0, N_STEPS, 6)
    fb = QUIJOTE_FIDUCIAL.Omega_b / QUIJOTE_FIDUCIAL.Omega_m
    k = onp.sqrt(sum(a ** 2 for a in onp.meshgrid(*[2 * onp.pi * onp.fft.fftfreq(res, dx)] * 3, indexing="ij")))
    wgt = jnp.asarray(onp.random.default_rng(5).standard_normal(shape))

    def ic_spectral(d):                                           # 1LPT in jnp (differentiable); psi_2 omitted for the gradient check
        kx, ky, kz = [jnp.asarray(a) for a in ics._kvecs(shape, dx)]
        k2 = kx ** 2 + ky ** 2 + kz ** 2
        inv = jnp.where(k2 > 0, -1.0 / jnp.where(k2 > 0, k2, 1.0), 0.0)
        f = inv * jnp.fft.rfftn(d)
        psi = jnp.stack([jnp.fft.irfftn(-1j * kk * f, s=shape) for kk in (kx, ky, kz)]).reshape(3, -1).T
        q = jnp.asarray(ics.lattice(shape, dx))
        return jnp.mod(q + D0 * psi, box), psi

    def loss(d):
        x, p = ic_spectral(d)
        rho = pl.density_contrast_particles(x, shape, dx) + 1.0
        mom = pl.cic_deposit(x, p, shape, dx)
        out = pl.run(sched, dx, shape, f_fluid=fb, x0=x, pi0=p, rho0=rho, mom0=mom, flux=FLUX)
        return jnp.sum(wgt * jnp.log1p(out["rho"])) / res ** 3

    g = jax.jit(jax.grad(loss))(dL)
    v = jnp.asarray(onp.random.default_rng(7).standard_normal(shape)) * 0.01 * jnp.std(dL)
    lj = jax.jit(loss)
    rows = []
    for eps in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7):    # large eps crosses CIC / upwind / LIMITER switches (dense): agreement only as eps -> 0
        fd = (lj(dL + eps * v) - lj(dL - eps * v)) / (2 * eps)
        ad = jnp.sum(g * v)
        rows.append(dict(eps=eps, fd=float(fd), ad=float(ad), rel=float(abs(fd - ad) / abs(ad))))
        print("[F3]", rows[-1], flush=True)
    rec = dict(res=res, box=box, rows=rows, pass_=bool(min(r["rel"] for r in rows[-2:]) < 1e-5))
    print("[F3] pass:", rec["pass_"])
    _save(f"F3_gradient_{FLUX}", rec)


if __name__ == "__main__":
    which = sys.argv[1:] or ["F1", "F2", "F3"]
    for w in which:
        dict(F1=gate_f1, F2=gate_f2, F3=gate_f3)[w]()
