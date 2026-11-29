"""Field-level benchmark of the cosmological Godunov gas (hyppm/fluid/cosmo_gas.py) against RAMSES (uniform grid, MUSCL-Hancock +
HLLC) and Gadget-4 (SPH), from IDENTICAL initial conditions. FLUID_RESULTS sec 11.

  export RES          (CPU) the shared IC: white noise drawn at 512^3, the RES^3 field = its exact Fourier truncation (shared
                      phases across resolutions); 2LPT at a = 0.1; gas = CIC of the same lattice, adiabatic, T = 10 K at the mean;
                      SPH gas on the lattice offset by half a cell (2LPT evaluated there by an exact spectral shift).
                      Written in the RAMSES frame (cell i centred at (i + 1/2) dx = our i dx + dx/2: everything translated by
                      +dx/2), the format of ref_hydro_ics.py.  -> /pscratch/.../ext_codes/refruns/ics/quijote_L500_res{RES}.npz
  ours RES GASR SRC   (GPU) our DM + gas forward from the same IC -> z = 0 fields  -> hyppm_runs/gasbench/ours_res{RES}_gasr{GASR}_{SRC}.npz
  compare RES         every available z = 0 output -> P(k) ratios, r(k), temperature statistics
                      -> results/gate_gas_refbench.json, code-comp/gas_refbench_*.png
Fields compared on the RES^3 mesh of our cell convention (i dx): DM = CIC of particles; gas density = cells (grid codes) or CIC
of SPH particle masses; temperature = mass-weighted per cell. Higher-resolution runs are brought to RES only by EXACT Fourier
truncation (CLAUDE.md: never oversample onto a common mesh).
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

import numpy as onp

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
BOX, A_INI, T_INI, GAMMA, MU = 500.0, 0.1, 10.0, 5.0 / 3.0, 0.59
ICDIR = "/pscratch/sd/c/cjacobus/ext_codes/refruns/ics"
RUNDIR = "/pscratch/sd/c/cjacobus/hyppm_runs/gasbench"
OUT = os.path.join(ROOT, "results", "gate_gas_refbench.json")
FIGDIR = os.path.join(ROOT, "code-comp")
NOISE_RES = 512


def _cosmo():
    from diffpm.cosmology import Cosmology, QUIJOTE_FIDUCIAL
    return Cosmology(QUIJOTE_FIDUCIAL), QUIJOTE_FIDUCIAL


def vel_factor(cosmo, a):
    """v_pec [km/s] = a Ddot pi, Ddot = D f H, pi = dx/dD [Mpc/h per unit D]."""
    return float(a * cosmo.Dplus(a) * cosmo.growth_rate(a) * 100.0 * cosmo.E(a))


def linear_field(res, seed=11):
    """delta_L (unit growth) at res^3, from 512^3 white noise by exact Fourier truncation."""
    from diffpm.power import PowerSpectrum
    from hyppm.fluid import ics
    pk = PowerSpectrum.load(os.path.join(ROOT, "diffpm", "data", "pk_quijote_fiducial_camb_cb.npz"))
    dx0 = BOX / NOISE_RES
    d512 = ics.gaussian_delta((NOISE_RES,) * 3, dx0, pk, seed=seed)
    if res == NOISE_RES:
        return d512, pk
    F = onp.fft.fftn(d512)
    h = res // 2
    idx = onp.r_[0:h, NOISE_RES - h:NOISE_RES]
    G = F[onp.ix_(idx, idx, idx)] * (res / NOISE_RES) ** 3
    # Nyquist planes of the small grid: keep them real-symmetric by zeroing (they are ambiguous after truncation)
    G[h, :, :] = 0; G[:, h, :] = 0; G[:, :, h] = 0
    return onp.fft.ifftn(G).real, pk


def _shift_field(f, s, dx):
    """f(q + s) for a periodic field sampled at q = i dx (exact spectral shift)."""
    from hyppm.fluid import ics
    kx, ky, kz = ics._kvecs(f.shape, dx)
    ph = onp.exp(1j * (kx * s[0] + ky * s[1] + kz * s[2]))
    return onp.fft.irfftn(onp.fft.rfftn(f) * ph, s=f.shape)


def export(res):
    from diffpm import bullfrog as bf
    from hyppm.fluid import ics
    cosmo, P = _cosmo()
    dx = BOX / res
    dL, pk = linear_field(res)
    psi1, psi2 = ics.lpt2(dL, dx)
    D0, D20, dD20 = bf.initial_momentum_coeff(cosmo, A_INI)
    vf = vel_factor(cosmo, A_INI)
    x, p = ics.particles_2lpt(psi1, psi2, dx, D0, D20, dD20)
    # gas cells = CIC deposit of the SAME lattice (our cell convention), adiabatic temperature
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from hyppm.fluid import pressureless as pl
    xj, pj = jnp.asarray(x), jnp.asarray(p)
    rho = onp.asarray(pl.density_contrast_particles(xj, (res,) * 3, dx)) + 1.0
    mom = onp.asarray(pl.cic_deposit(xj, pj, (res,) * 3, dx)) * (res ** 3 / x.shape[0])
    vel_cells = mom / rho[None] * vf
    T_cells = T_INI * rho ** (GAMMA - 1.0)
    # SPH gas: lattice offset by half a cell, 2LPT evaluated there
    s = onp.full(3, 0.5 * dx)
    q1 = onp.stack([_shift_field(psi1[a], s, dx) for a in range(3)])
    q2 = onp.stack([_shift_field(psi2[a], s, dx) for a in range(3)])
    xg, pg = ics.particles_2lpt(q1, q2, dx, D0, D20, dD20)
    xg = onp.mod(xg + s, BOX)
    # translate everything by +dx/2 into the RAMSES frame (cell i centred at (i + 1/2) dx)
    sh = 0.5 * dx
    os.makedirs(ICDIR, exist_ok=True)
    path = os.path.join(ICDIR, f"quijote_L{int(BOX)}_res{res}.npz")
    onp.savez(path, boxsize=BOX, a_ini=A_INI, res=res, dm_pos=onp.mod(x + sh, BOX), dm_vel=p * vf,
              gas_pos=onp.mod(xg + sh, BOX), gas_vel=pg * vf, gas_rho_cells=rho, gas_vel_cells=vel_cells, gas_T_cells=T_cells,
              Omega_m=P.Omega_m, Omega_b=P.Omega_b, h=P.h, mu=MU, frame_shift=sh)
    # absolute checks of the shared IC (READ FIRST rule)
    import fluid_gates as fg
    s8 = fg._sigma_R_grid(dL, dx); s8e = fg._sigma_R_expected(pk, (res,) * 3, dx)
    print(f"[export] res {res}: sigma_8(lin) {s8:.4f} vs band-limited {s8e:.4f}; rms v_dm {onp.sqrt((p ** 2).sum(1).mean()) * vf:.1f} "
          f"km/s at z = 9; gas rho range {rho.min():.3f}..{rho.max():.3f}; -> {path}", flush=True)


def ours(res, gas_r, src, n_steps=8):
    import jax
    import jax.numpy as jnp
    from hyppm.fluid import cosmo_gas as cg, godunov as gd, pressureless as pl
    cosmo, P = _cosmo()
    d = onp.load(os.path.join(ICDIR, f"quijote_L{int(BOX)}_res{res}.npz"))
    dx = BOX / res
    sh = float(d["frame_shift"])
    vf = vel_factor(cosmo, A_INI)
    x0 = jnp.asarray(onp.mod(d["dm_pos"] - sh, BOX), jnp.float32)
    p0 = jnp.asarray(d["dm_vel"] / vf, jnp.float32)
    gshape = (res // gas_r,) * 3
    gdx = dx * gas_r
    rho0 = pl.density_contrast_particles(x0, gshape, gdx) + 1.0
    mom0 = pl.cic_deposit(x0, p0, gshape, gdx) * ((res // gas_r) ** 3 / x0.shape[0])
    lim = os.environ.get("GB_LIM", "vanleer")
    pl.GRAD_ORDER = int(os.environ.get("GB_GRAD", "2"))
    gd.ETA1 = float(os.environ.get("GB_ETA1", gd.ETA1))
    hp = gd.GodunovParams(shape=gshape, dx=gdx, gamma=GAMMA, limiter=lim)
    eh = cg.ehat_from_T(cosmo, T_INI, A_INI, GAMMA)
    U0 = gd.from_primitive(rho0, mom0 / rho0[None], ((GAMMA - 1) * eh * rho0 ** GAMMA).astype(jnp.float32), hp)
    fb = P.Omega_b / P.Omega_m
    # feedback (hyppm/fluid/feedback.py): GB_FB = stochastic | soft | mean (unset: none); GB_FB_EPS = eps_star; GB_FB_SEED; GB_FB_AGN=0/1
    fbp, fbc, fbtag = None, None, ""
    if os.environ.get("GB_FB"):
        from hyppm.fluid import feedback as fbm
        fbp = fbm.FeedbackParams(mode=os.environ["GB_FB"], seed=int(os.environ.get("GB_FB_SEED", 0)),
                                 eps_star=float(os.environ.get("GB_FB_EPS", 0.01)), agn=os.environ.get("GB_FB_AGN", "1") == "1",
                                 log10_mmin=float(os.environ.get("GB_FB_MMIN", 10.5)), log10_magn=float(os.environ.get("GB_FB_MAGN", 12.5)),
                                 eps_sn=float(os.environ.get("GB_FB_ESN", 1.0)), eps_rf=float(os.environ.get("GB_FB_ERF", 0.015)))
        fbtag = (f"_fb{fbp.mode}_eps{fbp.eps_star:g}" + ("" if fbp.agn else "_noagn") + ("" if fbp.seed == 0 else f"_s{fbp.seed}")
                 + ("" if (fbp.log10_mmin, fbp.log10_magn) == (10.5, 12.5) else f"_m{fbp.log10_mmin:g}-{fbp.log10_magn:g}")
                 + ("" if (fbp.eps_sn, fbp.eps_rf) == (1.0, 0.015) else f"_esn{fbp.eps_sn:g}_erf{fbp.eps_rf:g}"))
    t0 = time.time()
    sched, _ = cg.resolve_substeps(cosmo, A_INI, 1.0, n_steps, dx, (res,) * 3, f_gas=fb, x0=x0, pi0=p0, U0=U0, gas_r=gas_r, gas_src=src,
                                   limiter=lim, feedback=fbp, omega_b=P.Omega_b, h=P.h)
    if fbp is not None:
        from diffpm.power import PowerSpectrum
        pk = PowerSpectrum.load(os.path.join(ROOT, "diffpm", "data", "pk_quijote_fiducial_camb_cb.npz"))
        fbc = fbm.step_consts(cosmo, sched, cg.conv, dx=gdx, fp=fbp, pk=pk)
    run = jax.jit(lambda x, p, U: cg.run(sched, dx, (res,) * 3, f_gas=fb, x0=x, pi0=p, U0=U, gas_r=gas_r, gas_src=src,
                                         limiter=lim, feedback=fbp, fb_consts=fbc, omega_b=P.Omega_b, h=P.h))
    o = run(x0, p0, U0); jax.block_until_ready(o["U"])
    t1 = time.time(); o = run(x0, p0, U0); jax.block_until_ready(o["U"]); t_fwd = time.time() - t1
    rho, v, Pg, _ = gd.prim(o["U"], hp)
    T = cg.T_from_ehat(cosmo, onp.asarray(Pg) / ((GAMMA - 1) * onp.asarray(rho)), 1.0)
    vf1 = vel_factor(cosmo, 1.0)
    os.makedirs(RUNDIR, exist_ok=True)
    path = os.path.join(RUNDIR, f"ours_res{res}_gasr{gas_r}_{src}" + ("" if n_steps == 8 else f"_np{n_steps}")
                        + ("" if lim == "vanleer" else f"_{lim}") + ("" if pl.GRAD_ORDER == 2 else f"_grad{pl.GRAD_ORDER}")
                        + ("" if gd.ETA1 == 1e-3 else f"_eta{gd.ETA1:g}") + fbtag + ".npz")
    extra = {}
    if fbp is not None:
        extra = {f"fb_{k}": onp.asarray(v_) for k, v_ in o["feedback"].items()}
        extra.update(fb_a_mid=onp.array([c.a_mid for c in fbc]), fb_dt_yr=onp.array([c.dt_yr for c in fbc]),
                     fb_a_edges=onp.asarray(sched.all_a))
        ms = extra["fb_m_star"]; dt = extra["fb_dt_yr"]
        vol = (BOX / P.h) ** 3
        print("[fb] SFRD [M_sun/yr/Mpc^3] per step:", " ".join(f"z={1 / a - 1:.2f}:{m / t / vol:.3g}" for a, m, t in
                                                            zip(extra["fb_a_mid"], ms, dt)), flush=True)
        print(f"[fb] stars formed {ms.sum() / vol:.3g} M_sun/Mpc^3; E_SN {extra['fb_E_sn_injected'].sum():.3g}e50 erg "
              f"(budget {extra['fb_E_sn_budget'].sum():.3g}e50), E_AGN {extra.get('fb_E_agn_injected', onp.zeros(1)).sum():.3g}e50 erg "
              f"(budget {extra.get('fb_E_agn_budget', onp.zeros(1)).sum():.3g}e50); "
              f"events SN {extra['fb_n_sn_events'].sum():.0f}, AGN {extra.get('fb_n_agn_events', onp.zeros(1)).sum():.0f}", flush=True)
    onp.savez(path, dm_pos=onp.asarray(o["x"]), dm_vel=onp.asarray(o["pi"]) * vf1, gas_rho=onp.asarray(rho), gas_T=T,
              gas_vel=onp.asarray(v) * vf1, gas_res=res // gas_r, n_sub=onp.asarray(sched.n_sub), t_forward=t_fwd, **extra)
    print(f"[ours] res {res} gas_r {gas_r} {src}: n_sub {sched.n_sub}, forward {t_fwd:.2f} s (schedule pass {t1 - t0 - t_fwd:.1f} s) -> {path}",
          flush=True)


# ------------------------------------------------------------------ comparison

def _cic(pos, res, w=None):
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from hyppm.fluid import pressureless as pl
    dx = BOX / res
    pos = jnp.asarray(onp.mod(onp.asarray(pos, onp.float64), BOX))
    wt = jnp.ones(pos.shape[0]) if w is None else jnp.asarray(w)
    return onp.asarray(pl.cic_deposit(pos, wt, (res,) * 3, dx))


def _truncate(f, res):
    """exact Fourier truncation of a periodic field to res^3 (CLAUDE.md: the only way to bring resolutions together)."""
    n = f.shape[0]
    if n == res:
        return f
    F = onp.fft.fftn(f)
    h = res // 2
    idx = onp.r_[0:h, n - h:n]
    G = F[onp.ix_(idx, idx, idx)] * (res / n) ** 3
    G[h, :, :] = 0; G[:, h, :] = 0; G[:, :, h] = 0
    return onp.fft.ifftn(G).real


def load_fields(res):
    """-> {name: dict(dm, gas, T_mw (mass-weighted T per cell), gas_mass_frac_T)} on the res^3 mesh (our cell convention)."""
    from ref_hydro_ics import read_ramses_output, read_gadget4_snapshot
    out = {}
    for path in sorted(glob.glob(os.path.join(RUNDIR, f"ours_res{res}_gasr*.npz"))):
        d = onp.load(path)
        name = os.path.basename(path)[:-4]
        dm = _cic(d["dm_pos"], res); dm = dm / dm.mean()
        g = d["gas_rho"]; T = d["gas_T"]
        if g.shape[0] != res:                                    # coarse gas: compare at its own mesh for gas, DM at res
            out[name] = dict(dm=dm, gas=None, gas_native=g, T_native=T, T=T, w=g)
        else:
            out[name] = dict(dm=dm, gas=g / g.mean(), T=T, w=g)
    for rd in sorted(glob.glob("/pscratch/sd/c/cjacobus/ext_codes/refruns/bench_ramses_res*")):
        if not os.path.isdir(rd) or int(rd.rsplit("res", 1)[1]) < res:
            continue
        r = read_ramses_output(rd)
        n = r["rho_code"].shape[0] if "rho_code" in r else None
        sh = BOX / n / 2
        dm = _cic(r["dm_pos"] - sh, n); dm = dm / dm.mean()
        g = r["delta_b1"] if "delta_b1" in r else r["rho_code"] / r["rho_code"].mean()
        g = g / g.mean()
        T = r["T"]
        rec = dict(dm=_truncate(dm, res), gas=_truncate(g, res), T=T, w=g, native=n)
        out[os.path.basename(rd)] = rec
    for gdir in sorted(glob.glob("/pscratch/sd/c/cjacobus/ext_codes/refruns/bench_gadget_res*")):
        if not os.path.isdir(gdir) or int(gdir.rsplit("res", 1)[1]) < res:
            continue
        snaps = sorted(glob.glob(os.path.join(gdir, "output", "snapshot_*.hdf5")) + glob.glob(os.path.join(gdir, "snapshot_*.hdf5")))
        if not snaps:
            continue
        s = read_gadget4_snapshot(snaps[-1])
        if abs(float(s["a"]) - 1.0) > 1e-3:
            continue
        n = int(round(len(s["dm_pos"]) ** (1 / 3)))
        sh = BOX / n / 2
        dm = _cic(s["dm_pos"] - sh, n); dm = dm / dm.mean()
        m = s["gas_mass"] if onp.ndim(s["gas_mass"]) else onp.full(len(s["gas_pos"]), float(s["gas_mass"]))
        gm = _cic(s["gas_pos"] - sh, n, m); g = gm / gm.mean()
        Tm = _cic(s["gas_pos"] - sh, n, m * s["T"])
        T = onp.where(gm > 0, Tm / onp.where(gm > 0, gm, 1), 0.0)
        out[os.path.basename(gdir)] = dict(dm=_truncate(dm, res), gas=_truncate(g, res), T=T, w=g, native=n,
                                           T_particles=s["T"], m_particles=m)
    return out


def _tstats(T, w):
    w = w / w.sum()
    return dict(T_mw=float((w * T).sum()), f_gt_1e5=float(w[T > 1e5].sum()), f_gt_1e7=float(w[T > 1e7].sum()),
                T_max=float(T.max()))


def compare(res):
    import fluid_gates as fg
    F = load_fields(res)
    dx = BOX / res
    ref = next((k for k in F if k.startswith("bench_ramses_res") and F[k].get("native", 0) > res), None) or \
        next((k for k in F if k.startswith("bench_ramses_res")), None)
    rec = dict(res=res, ref=ref, codes=sorted(F), stats={}, spectra={})
    for k, v in F.items():
        if "T_particles" in v:
            st = _tstats(v["T_particles"], v["m_particles"])
        else:
            st = _tstats(onp.asarray(v["T"]).ravel(), onp.asarray(v["w"]).ravel())
        d = v["dm"] - 1
        st.update(dm_sigma=float(d.std()), dm_skew=float(((d - d.mean()) ** 3).mean() / d.std() ** 3), dm_max=float(d.max()))
        rec["stats"][k] = st
        print(f"[cmp] {k:34s}", {a: f"{b:.4g}" for a, b in st.items()}, flush=True)
    if ref:
        for k, v in F.items():
            if k == ref:
                continue
            s_dm = fg._pk_cross(F[ref]["dm"] - 1, v["dm"] - 1, dx)
            rec["spectra"][f"dm:{k}"] = {a: onp.asarray(b).tolist() for a, b in s_dm.items()}
            line = f"[cmp] DM  {k:30s} vs {ref}: " + " ".join(f"k={s_dm['k'][i]:.2f} P {s_dm['ratio'][i]:.3f} r {s_dm['r'][i]:.4f}"
                                                         for i in sorted({int(onp.argmin(abs(s_dm['k'] - q))) for q in (0.05, 0.1, 0.2, 0.3, 0.5)}))
            print(line, flush=True)
            if v.get("gas") is not None:
                s_g = fg._pk_cross(F[ref]["gas"] - 1, v["gas"] - 1, dx)
                rec["spectra"][f"gas:{k}"] = {a: onp.asarray(b).tolist() for a, b in s_g.items()}
                print(f"[cmp] GAS {k:30s} vs {ref}: " + " ".join(f"k={s_g['k'][i]:.2f} P {s_g['ratio'][i]:.3f} r {s_g['r'][i]:.4f}"
                      for i in sorted({int(onp.argmin(abs(s_g['k'] - q))) for q in (0.05, 0.1, 0.2, 0.3, 0.5)})), flush=True)
    # each code's OWN gas / DM power and r (the low-k gas "bias" question), and same-resolution pairs vs RAMSES at this res
    same = f"bench_ramses_res{res}"
    for k, v in F.items():
        if v.get("gas") is None:
            continue
        s_in = fg._pk_cross(v["dm"] - 1, v["gas"] - 1, dx)
        rec["spectra"][f"gas_over_dm:{k}"] = {a: onp.asarray(b).tolist() for a, b in s_in.items()}
        print(f"[cmp] gas/DM within {k:28s}: " + " ".join(f"k={s_in['k'][i]:.3f} P {s_in['ratio'][i]:.4f} r {s_in['r'][i]:.4f}"
              for i in sorted({int(onp.argmin(abs(s_in['k'] - q))) for q in (0.016, 0.03, 0.05, 0.1, 0.3, 0.5)})), flush=True)
    if same in F and same != ref:
        for k, v in F.items():
            if k == same or k == ref or v.get("native", res) != res and not k.startswith("ours"):
                continue
            for kind in ("dm", "gas"):
                if v.get(kind) is None:
                    continue
                s_ = fg._pk_cross(F[same][kind] - 1, v[kind] - 1, dx)
                rec["spectra"][f"{kind}_vs_same:{k}"] = {a: onp.asarray(b).tolist() for a, b in s_.items()}
                print(f"[cmp] {kind.upper():3s} {k:30s} vs {same}: " + " ".join(f"k={s_['k'][i]:.2f} P {s_['ratio'][i]:.3f} r {s_['r'][i]:.4f}"
                      for i in sorted({int(onp.argmin(abs(s_['k'] - q))) for q in (0.05, 0.1, 0.2, 0.3, 0.5)})), flush=True)
    d = json.load(open(OUT)) if os.path.exists(OUT) else {}
    d[f"compare_res{res}"] = rec
    json.dump(d, open(OUT + ".tmp", "w"), indent=1, default=float); os.replace(OUT + ".tmp", OUT)
    _fig(rec, F, res)


def _fig(rec, F, res):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from hyppm.plotting.style import prd_rc
    plt.rcParams.update(prd_rc())
    os.makedirs(FIGDIR, exist_ok=True)
    fig, ax = plt.subplots(2, 2, figsize=(7.0, 5.0), sharex=True)
    for key, s in rec["spectra"].items():
        kind, name = key.split(":", 1)
        if kind not in ("dm", "gas"):
            continue
        row = 0 if kind == "dm" else 1
        ax[row, 0].semilogx(s["k"], s["ratio"], lw=0.9, label=name)
        ax[row, 1].semilogx(s["k"], onp.maximum(1 - onp.asarray(s["r"]), 1e-6), lw=0.9, label=name)
    for r_, t in ((0, "DM"), (1, "gas")):
        ax[r_, 0].axhline(1, c="k", lw=0.5); ax[r_, 0].set_ylabel(rf"$P/P_{{\rm ref}}$ ({t})"); ax[r_, 1].set_yscale("log")
        ax[r_, 1].set_ylabel(rf"$1-r$ ({t})")
    ax[1, 0].set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$"); ax[1, 1].set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
    ax[0, 0].legend(frameon=False, fontsize=5); ax[0, 0].set_title(rf"reference: {rec['ref']}", fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIGDIR, f"gas_refbench_pk_res{res}.png"), dpi=180)
    names = [k for k in F if F[k].get("gas") is not None or F[k].get("gas_native") is not None]
    fig, ax = plt.subplots(2, len(names), figsize=(2.3 * len(names), 4.6), squeeze=False)
    for j, k in enumerate(names):
        g = F[k]["gas"] if F[k].get("gas") is not None else F[k]["gas_native"]
        T = F[k]["T"] if F[k].get("gas") is not None else F[k]["T_native"]
        n = g.shape[0]; sl = slice(n // 2 - 1, n // 2 + 1)
        ax[0, j].imshow(onp.maximum(g[:, :, sl].mean(2), 1e-2).T, origin="lower", norm=LogNorm(1e-1, 1e2), cmap="magma")
        T_ = onp.asarray(T)
        if T_.ndim == 3:
            ax[1, j].imshow(onp.maximum(T_[:, :, sl].mean(2), 1).T, origin="lower", norm=LogNorm(1e2, 1e8), cmap="inferno")
        ax[0, j].set_title(k.replace("_", " "), fontsize=6)
        for a in ax[:, j]:
            a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(); fig.savefig(os.path.join(FIGDIR, f"gas_refbench_slices_res{res}.png"), dpi=160)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "export":
        export(int(sys.argv[2]))
    elif cmd == "ours":
        ours(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 8)
    elif cmd == "compare":
        compare(int(sys.argv[2]))
