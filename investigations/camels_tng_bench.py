"""Field-level benchmark of the gas + stochastic-feedback model against CAMELS IllustrisTNG CV_0 (the 'true target', user
2026-11-21), from that simulation's OWN initial phases. FLUID_RESULTS sec 13.

Target: CAMELS IllustrisTNG CV_0 (25 Mpc/h, 256^3 CDM + 256^3 gas, full TNG cooling / star formation / SN + AGN feedback) and its
DM-only twin IllustrisTNG_DM CV_0 (same ICs). Public data (Flatiron), downloaded to /pscratch/sd/c/cjacobus/ext_data/camels.
Cosmology: Omega_m 0.3, Omega_b 0.049, h 0.6711, n_s 0.9624, sigma_8 0.8.

  ics              linear field from the 2LPTic ICs (z = 127): particle ID -> lattice (tiles of the 2 x 64^3 CDM+B dummy glass, x-major;
                   gas at the integer lattice, CDM at +dx/2), psi = x - q, delta_L = -div psi / D(a_ic) (SPECTRAL divergence);
                   OUR FRAME = the CDM lattice (TNG positions - dx/2). Absolute check: sigma_8 vs the band-limited CAMELS input spectrum.
  truth            TNG z = 0 gas (mass, T from u and x_e), DM, stars (+ formation times -> the box's star-formation history), and the
                   DM-only twin, CIC-deposited on our 256^3 mesh.
  ours TAG         our DM + gas from 2LPT at A_INI with N_STEPS BullFrog steps (env CB_*), optional feedback (env GB_FB*, as gas_refbench).
  compare          field-level metrics -> results/gate_camels_tng.json, code-comp/camels_tng_*.png
"""
from __future__ import annotations

import glob
import json
import os
import struct
import sys
import time

import numpy as onp

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
DATA = "/pscratch/sd/c/cjacobus/ext_data/camels"
RUNDIR = "/pscratch/sd/c/cjacobus/hyppm_runs/camels_tng"
OUT = os.path.join(ROOT, "results", "gate_camels_tng.json")
BOX, N = 25.0, 256
DX = BOX / N
GAMMA, MU = 5.0 / 3.0, 0.59
A_INI = float(os.environ.get("CB_AINI", 0.02))
N_STEPS = int(os.environ.get("CB_NSTEPS", 48))


def cosmo():
    from diffpm.cosmology import Cosmology, CosmoParams
    P = CosmoParams(h=0.6711, Omega_m=0.3, Omega_b=0.049, n_s=0.9624, sigma8=0.8)
    return Cosmology(P), P


def _save(key, rec):
    d = json.load(open(OUT)) if os.path.exists(OUT) else {}
    d[key] = rec
    json.dump(d, open(OUT + ".tmp", "w"), indent=1, default=float)
    os.replace(OUT + ".tmp", OUT)


def _read_gadget1(fn):
    f = open(fn, "rb")

    def rec():
        n = struct.unpack("i", f.read(4))[0]
        d = f.read(n)
        assert struct.unpack("i", f.read(4))[0] == n
        return d
    h = rec()
    npart = onp.frombuffer(h[0:24], onp.uint32)
    a = struct.unpack("d", h[72:80])[0]
    box = struct.unpack("d", h[128:136])[0]
    pos = onp.frombuffer(rec(), onp.float32).reshape(-1, 3).astype(onp.float64)
    vel = onp.frombuffer(rec(), onp.float32).reshape(-1, 3).astype(onp.float64)
    ids = onp.frombuffer(rec(), onp.uint32).astype(onp.int64)
    return npart, a, box, pos, vel, ids


def ics(ic_dir="TNG_CV0/ICs", out="dL_unit_256.npy"):
    """ic_dir relative to DATA (sec 21: the CAMELS 1P set = seed 67, `1P_ICs` -> dL_unit_256_1P.npy)."""
    from hyppm.fluid import ics as fics
    import fluid_gates as fg
    C, P = cosmo()
    pos, ids, a_ic = [], [], None
    nfile = len(glob.glob(os.path.join(DATA, ic_dir, "ics.*")))
    for k in range(nfile):
        npart, a_ic, box, p, v, i = _read_gadget1(os.path.join(DATA, ic_dir, f"ics.{k}"))
        pos.append(p[npart[0]:] / 1e3); ids.append(i[npart[0]:])            # CDM only, Mpc/h
    pos, ids = onp.concatenate(pos), onp.concatenate(ids)
    G = 64
    n3 = G ** 3
    id0 = ids - 1
    tile, rem = id0 // (2 * n3), id0 % (2 * n3)
    assert onp.all(rem // n3 == 1), "not all CDM"
    g = rem % n3
    ix = (tile // 16) * G + g // (G * G)
    iy = ((tile // 4) % 4) * G + (g // G) % G
    iz = (tile % 4) * G + g % G
    q = (onp.stack([ix, iy, iz], 1) + 0.5) * DX                            # CDM lattice
    d = (pos - q + BOX / 2) % BOX - BOX / 2
    psi = onp.zeros((3, N, N, N))
    for a in range(3):
        psi[a][ix, iy, iz] = d[:, a]
    D_ic = float(C.Dplus(a_ic))
    kx, ky, kz = fics._kvecs((N,) * 3, DX)
    div = sum(onp.fft.irfftn(1j * kk * onp.fft.rfftn(psi[a]), s=(N,) * 3) for a, kk in enumerate((kx, ky, kz)))
    dL = -div / D_ic                                                         # unit growth (2LPT term ~ D/127: negligible)
    # absolute check against CAMELS' own input spectrum (k [h/Mpc], P [(Mpc/h)^3] at z = 0)
    t = onp.loadtxt(os.path.join(DATA, ic_dir, "Pk_m_z=0.000.txt"))
    from scipy.interpolate import interp1d
    lp = interp1d(onp.log(t[:, 0]), onp.log(t[:, 1]), bounds_error=False, fill_value="extrapolate")
    pk = lambda k: onp.exp(lp(onp.log(k)))
    s8, s8e = fg._sigma_R_grid(dL, DX), fg._sigma_R_expected(pk, (N,) * 3, DX)
    s1, s1e = fg._sigma_R_grid(dL, DX, R=1.0), fg._sigma_R_expected(pk, (N,) * 3, DX, R=1.0)
    print(f"[ics] a_ic {a_ic:.5f} (z {1 / a_ic - 1:.1f}), D_ic {D_ic:.5f}; |psi| rms {onp.sqrt((d ** 2).sum(1).mean()) * 1e3:.1f} kpc/h; "
          f"sigma_8(lin) {s8:.4f} vs band-limited input {s8e:.4f} (ratio {s8 / s8e:.4f}); sigma_1Mpc {s1:.4f} vs {s1e:.4f}", flush=True)
    # mode-count-aware band check (CLAUDE.md calibration rule): sigma_8 in a 25 Mpc/h box rests on a handful of modes near
    # k_f = 0.25 h/Mpc (Rayleigh-sampled amplitudes) -- a scalar 5% tolerance there is cosmic variance, not calibration
    kx, ky, kz = fics._kvecs((N,) * 3, DX)
    kk = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    wgt = onp.ones_like(kk); wgt[..., 1:-1] = 2.0; wgt[kk == 0] = 0
    Pf = onp.abs(onp.fft.rfftn(dL)) ** 2 * DX ** 6 / BOX ** 3
    edges = onp.geomspace(2 * onp.pi / BOX, onp.pi / DX, 13)
    bands = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (kk >= lo) & (kk < hi) & (wgt > 0)
        nm = wgt[m].sum()
        ratio = (wgt[m] * Pf[m]).sum() / (wgt[m] * pk(kk[m])).sum()
        tol = max(0.10, 3 * onp.sqrt(2.0 / nm))
        bands.append(dict(k_lo=lo, k_hi=hi, n_modes=nm, ratio=ratio, tol=tol, ok=bool(abs(ratio - 1) < tol)))
    print("[ics] P_field / P_input per band: " + " ".join(f"k {b_['k_lo']:.2f}-{b_['k_hi']:.2f}: {b_['ratio']:.3f} (tol {b_['tol']:.2f}, "
          f"{int(b_['n_modes'])} modes)" for b_ in bands), flush=True)
    assert all(b_["ok"] for b_ in bands), "linear field amplitude miscalibrated (band check)"
    os.makedirs(RUNDIR, exist_ok=True)
    onp.save(os.path.join(RUNDIR, out), dL.astype(onp.float32))
    _save("ics" if out == "dL_unit_256.npy" else f"ics_{out}", dict(a_ic=a_ic, D_ic=D_ic, sigma8=s8, sigma8_expected=s8e, sigma1=s1, sigma1_expected=s1e, bands=bands,
                      psi_rms_kpc=float(onp.sqrt((d ** 2).sum(1).mean()) * 1e3)))


def _cic(pos, w=None):
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from hyppm.fluid import pressureless as pl
    p = jnp.asarray(onp.mod(onp.asarray(pos, onp.float64), BOX))
    wt = jnp.ones(p.shape[0]) if w is None else jnp.asarray(w, jnp.float64)
    return onp.asarray(pl.cic_deposit(p, wt, (N,) * 3, DX))


SUITES = {"TNG": ("TNG_CV0", "TNGDM_CV0", "truth_tng_cv0.npz"), "SIMBA": ("SIMBA_CV0", "SIMBADM_CV0", "truth_simba_cv0.npz"),
          "Astrid": ("Astrid_CV0", "AstridDM_CV0", "truth_astrid_cv0.npz")}     # CV_0 of all three: same 2LPTic ICs (seed 1, sec 16)
# sec 21: the CAMELS 1P set (seed 67): <code>_1P_<run> = (hydro run, that code's DM-only 1P fiducial, truth file)
for _c in ("TNG", "SIMBA", "Astrid"):
    for _r in ["p1_0"] + [f"p{_p}_{_v}" for _p in (3, 4, 5, 6) for _v in ("n2", "n1", "1", "2")]:
        SUITES[f"{_c}_1P_{_r}"] = (f"{_c}_1P_{_r}", f"{_c}DM_1P_p1_0", f"truth_{_c.lower()}_1p_{_r}.npz")


def truth(suite="TNG"):
    """z = 0 gas / DM / stars / BHs and the DM-only twin of one CAMELS suite, CIC on our 256^3 mesh (our frame: positions - dx / 2)."""
    sys.path.insert(0, "/pscratch/sd/c/cjacobus/ext_codes/pylib")    # hdf5plugin only (Blosc filter of the DM-only twin snapshot)
    import hdf5plugin  # noqa: F401
    import h5py
    C, P = cosmo()
    dfull, ddmo, fout = SUITES[suite]
    sh = 0.5 * DX
    f = h5py.File(os.path.join(DATA, dfull, "snapshot_090.hdf5"), "r")
    hd = dict(f["Header"].attrs)
    a = float(onp.ravel(hd["Time"])[0])
    gpos = f["PartType0/Coordinates"][:] / 1e3 - sh
    gm = f["PartType0/Masses"][:].astype(onp.float64)
    u = f["PartType0/InternalEnergy"][:].astype(onp.float64)                 # (km/s)^2
    xe = f["PartType0/ElectronAbundance"][:].astype(onp.float64)
    XH = 0.76
    mu = 4.0 / (1 + 3 * XH + 4 * XH * xe)
    T = (GAMMA - 1) * u * 1e10 * mu * 1.67262e-24 / 1.380649e-16
    dpos = f["PartType1/Coordinates"][:] / 1e3 - sh
    mt = float(onp.ravel(hd["MassTable"])[1])
    dmass = onp.full(len(dpos), mt) if mt > 0 else f["PartType1/Masses"][:].astype(onp.float64)
    has_s = "PartType4" in f and f["PartType4/Masses"].shape[0] > 0
    spos = f["PartType4/Coordinates"][:] / 1e3 - sh if has_s else onp.zeros((0, 3))
    sm = f["PartType4/Masses"][:].astype(onp.float64) if has_s else onp.zeros(0)
    tkey = next((k for k in ("GFM_StellarFormationTime", "StellarFormationTime") if has_s and k in f["PartType4"]), None)
    sft = f[f"PartType4/{tkey}"][:].astype(onp.float64) if tkey else onp.zeros(0)
    bh = f["PartType5/BH_Mass"][:].astype(onp.float64) if "PartType5" in f else onp.zeros(0)
    fd = h5py.File(os.path.join(DATA, ddmo, "snapshot_090.hdf5"), "r")
    dmo = fd["PartType1/Coordinates"][:] / 1e3 - sh
    gas = _cic(gpos, gm); Tm = _cic(gpos, gm * T); dm = _cic(dpos, dmass); st = _cic(spos, sm) if len(sm) else 0 * gas
    # thermal energy density (gamma - 1) sum m u / V: the mu-FREE pressure (sec 16). gas x T_mw weights cold neutral gas (mu 1.22) twice
    # per unit internal energy relative to our fixed-mu convention -- a flat -25% "pressure" power offset that was a definition mismatch
    Pu = _cic(gpos, gm * u)
    gvel = f["PartType0/Velocities"][:].astype(onp.float64) if "Velocities" in f["PartType0"] else None   # km/s (x sqrt(a) = 1 at z = 0)
    gmom = onp.stack([_cic(gpos, gm * gvel[:, i]) for i in range(3)]).astype(onp.float32) if gvel is not None else onp.zeros(1)
    dmo_f = _cic(dmo)
    tot_mass = gas.sum() + dm.sum() + st.sum() + bh.sum()
    Tcell = onp.where(gas > 0, Tm / onp.where(gas > 0, gas, 1), 0.0)
    os.makedirs(RUNDIR, exist_ok=True)
    onp.savez(os.path.join(RUNDIR, fout), a=a, gas=gas, dm=dm, stars=st, T_mw=Tcell, dmo=dmo_f, Pu=Pu, gmom=gmom,
              m_gas=gm.sum(), m_dm=dm.sum(), m_star=sm.sum(), m_bh=bh.sum(), sft=sft[sft > 0], sm=sm[sft > 0])
    print(f"[truth {suite}] a {a:.4f}; mass fractions gas {gm.sum() / tot_mass:.4f} DM {dm.sum() / tot_mass:.4f} stars {sm.sum() / tot_mass:.4f} "
          f"BH {bh.sum() / tot_mass:.2e} (cosmic baryon fraction {P.Omega_b / P.Omega_m:.4f}); rho_* "
          f"{sm.sum() * 1e10 / P.h / (BOX / P.h) ** 3:.3g}, rho_BH {bh.sum() * 1e10 / P.h / (BOX / P.h) ** 3:.3g} M_sun/Mpc^3; gas T_mw "
          f"{(gm * T).sum() / gm.sum():.3g} K, f(T>1e5) {gm[T > 1e5].sum() / gm.sum():.3f}, f(T>1e7) {gm[T > 1e7].sum() / gm.sum():.3f}",
          flush=True)


def ours(tag):
    import jax
    import jax.numpy as jnp
    from diffpm import bullfrog as bf
    from hyppm.fluid import cosmo_gas as cg, godunov as gd, pressureless as pl, ics as fics
    C, P = cosmo()
    dL = onp.load(os.path.join(RUNDIR, "dL_unit_256.npy")).astype(onp.float64)
    psi1, psi2 = fics.lpt2(dL, DX)
    D0, D20, dD20 = bf.initial_momentum_coeff(C, A_INI)
    x0, p0 = fics.particles_2lpt(psi1, psi2, DX, D0, D20, dD20)
    x0, p0 = jnp.asarray(x0, jnp.float32), jnp.asarray(p0, jnp.float32)
    shape = (N,) * 3
    lim = os.environ.get("GB_LIM", "minmod")
    pl.GRAD_ORDER = int(os.environ.get("GB_GRAD", "4"))
    gd.ETA1 = float(os.environ.get("GB_ETA1", gd.ETA1))
    hp = gd.GodunovParams(shape=shape, dx=DX, gamma=GAMMA, limiter=lim)
    rho0 = pl.density_contrast_particles(x0, shape, DX) + 1.0
    mom0 = pl.cic_deposit(x0, p0, shape, DX) * (N ** 3 / x0.shape[0])
    eh = cg.ehat_from_T(C, 10.0 * (A_INI / 0.1) ** -2, A_INI, GAMMA)     # adiabatic IGM: 10 K at z = 9, scaled as a^-2
    U0 = gd.from_primitive(rho0, mom0 / rho0[None], ((GAMMA - 1) * eh * rho0 ** GAMMA).astype(jnp.float32), hp)
    fbar = P.Omega_b / P.Omega_m
    fbp, fbc = None, None
    if os.environ.get("GB_FB"):
        from hyppm.fluid import feedback as fbm
        fbp = fbm.FeedbackParams(mode=os.environ["GB_FB"], seed=int(os.environ.get("GB_FB_SEED", 0)),
                                 eps_star=float(os.environ.get("GB_FB_EPS", 0.01)), agn=os.environ.get("GB_FB_AGN", "1") == "1",
                                 sf_model=os.environ.get("GB_FB_SF", "thresh"), delta_star=float(os.environ.get("GB_FB_DSTAR", 100)),
                                 delta_agn=float(os.environ.get("GB_FB_DAGN", 1000)),
                                 eps_sn=float(os.environ.get("GB_FB_ESN", 1.0)), eps_rf=float(os.environ.get("GB_FB_ERF", 0.015)),
                                 quench=os.environ.get("GB_FB_QUENCH", "1") == "1", eps_z_slope=float(os.environ.get("GB_FB_BETA", 0.0)),
                                 # sec 14 opt-ins
                                 cooling=os.environ.get("GB_FB_COOL", "0") == "1", n_jeans=float(os.environ.get("GB_FB_NJ", 1.0)),
                                 uvb=os.environ.get("GB_FB_UVB", "none"), zeta=float(os.environ.get("GB_FB_ZETA", 30.0)),
                                 f_esc=float(os.environ.get("GB_FB_FESC", 0.1)), eps_kin=float(os.environ.get("GB_FB_EKIN", 0.0)),
                                 sn_kin_frac=float(os.environ.get("GB_FB_SNKIN", 0.0)),
                                 dT_kin=float(os.environ.get("GB_FB_DTKIN", 10 ** 8.0)),
                                 dT_kin_sn=float(os.environ.get("GB_FB_DTKSN", 0.0)), f_bh=float(os.environ.get("GB_FB_FBH", 1e-3)),
                                 agn_switch=os.environ.get("GB_FB_SWITCH", "0") == "1",
                                 log10_m_kin=float(os.environ.get("GB_FB_LMKIN", 12.2)))
    t0 = time.time()
    sched, _ = cg.resolve_substeps(C, A_INI, 1.0, N_STEPS, DX, shape, f_gas=fbar, x0=x0, pi0=p0, U0=U0, limiter=lim,
                                   feedback=fbp, omega_b=P.Omega_b, h=P.h)
    if fbp is not None:
        fbc = fbm.step_consts(C, sched, cg.conv, fp=fbp, dx_cells_mpc=DX, n_cells=N)
    run = jax.jit(lambda x, p, U: cg.run(sched, DX, shape, f_gas=fbar, x0=x, pi0=p, U0=U, limiter=lim, feedback=fbp, fb_consts=fbc,
                                         omega_b=P.Omega_b, h=P.h))
    o = run(x0, p0, U0); jax.block_until_ready(o["U"])
    t1 = time.time(); o = run(x0, p0, U0); jax.block_until_ready(o["U"]); t_fwd = time.time() - t1
    rho, v, Pg, _ = gd.prim(o["U"], hp)
    T = cg.T_from_ehat(C, onp.asarray(Pg) / ((GAMMA - 1) * onp.asarray(rho)), 1.0)
    extra = {}
    if fbp is not None:
        extra = {f"fb_{k}": onp.asarray(v_) for k, v_ in o["feedback"].items()}
        extra.update(fb_a_mid=onp.array([c.a_mid for c in fbc]), fb_dt_yr=onp.array([c.dt_yr for c in fbc]))
    path = os.path.join(RUNDIR, f"ours_{tag}.npz")
    onp.savez(path, dm_pos=onp.asarray(o["x"]), gas_rho=onp.asarray(rho), gas_T=T, n_sub=onp.asarray(sched.n_sub), t_forward=t_fwd,
              a_ini=A_INI, n_steps=N_STEPS, **extra)
    msg = ""
    if fbp is not None:
        vol = (BOX / P.h) ** 3
        msg = f"; stars {extra['fb_m_star'].sum() / vol:.3g} M_sun/Mpc^3"
    print(f"[ours] {tag}: a_ini {A_INI} steps {N_STEPS} n_sub {sched.n_sub}; forward {t_fwd:.2f} s (schedule {t1 - t0 - t_fwd:.0f} s){msg}",
          flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "ics":
        ics(*sys.argv[2:4])
    elif cmd == "truth":
        truth(sys.argv[2] if len(sys.argv) > 2 else "TNG")
    elif cmd == "ours":
        ours(sys.argv[2])


# ------------------------------------------------------------------ comparison

def _tstats(T, w):
    w = w / w.sum()
    return dict(T_mw=float((w * T).sum()), f_gt_1e5=float(w[T > 1e5].sum()), f_gt_1e7=float(w[T > 1e7].sum()))


def _band(s, ks=(0.5, 1, 2, 4, 8, 16)):
    return {f"{q:g}": (float(s["ratio"][int(onp.argmin(abs(s["k"] - q)))]), float(s["r"][int(onp.argmin(abs(s["k"] - q)))])) for q in ks}


def _pk(a, b):
    """P_b / P_a and r(a, b), log bins over the box (fluid_gates._pk_cross uses 2 pi / 500 linear bins: too coarse here)."""
    from hyppm.fluid import ics as fics
    fa, fb = onp.fft.rfftn(a), onp.fft.rfftn(b)
    kx, ky, kz = fics._kvecs(a.shape, DX)
    k = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    w = onp.ones_like(k); w[..., 1:-1] = 2.0; w[k == 0] = 0
    edges = onp.geomspace(2 * onp.pi / BOX, onp.pi / DX, 25)
    idx = onp.digitize(k.ravel(), edges) - 1
    out = {q: [] for q in ("k", "Pab", "Paa", "Pbb")}
    wr, kr = w.ravel(), k.ravel()
    for i in range(len(edges) - 1):
        s = (idx == i) & (wr > 0)
        if not s.any():
            continue
        ww = wr[s]
        out["k"].append((ww * kr[s]).sum() / ww.sum())
        out["Pab"].append((ww * (fa.ravel()[s] * onp.conj(fb.ravel()[s])).real).sum() / ww.sum())
        out["Paa"].append((ww * onp.abs(fa.ravel()[s]) ** 2).sum() / ww.sum())
        out["Pbb"].append((ww * onp.abs(fb.ravel()[s]) ** 2).sum() / ww.sum())
    o = {q: onp.asarray(v) for q, v in out.items()}
    o["r"] = o["Pab"] / onp.sqrt(o["Paa"] * o["Pbb"])
    o["ratio"] = o["Pbb"] / o["Paa"]
    return o


def compare():
    C, P = cosmo()
    fbar = P.Omega_b / P.Omega_m
    t = onp.load(os.path.join(RUNDIR, "truth_tng_cv0.npz"))
    mass_tot = t["gas"] + t["dm"] + t["stars"]
    tot_T = mass_tot / mass_tot.mean()
    gas_T = t["gas"] / t["gas"].mean()
    dmo = t["dmo"] / t["dmo"].mean()
    press_T = t["gas"] * t["T_mw"]; press_T = press_T / press_T.mean()
    S_tng = _pk(dmo - 1, tot_T - 1)
    rec = dict(truth=dict(**_tstats(t["T_mw"].ravel(), t["gas"].ravel()),
                          S_k={"k": S_tng["k"].tolist(), "ratio": S_tng["ratio"].tolist(), "r": S_tng["r"].tolist()},
                          stellar_mass_density=float(t["m_star"] * 1e10 / P.h / (BOX / P.h) ** 3)), runs={})
    print("[cmp] TNG S(k) = P_TNG/P_DMO:", " ".join(f"k={a}: {b[0]:.3f} (r {b[1]:.4f})" for a, b in _band(S_tng).items()), flush=True)
    print("[cmp] TNG gas:", {k: f"{v:.3g}" for k, v in _tstats(t["T_mw"].ravel(), t["gas"].ravel()).items()}, flush=True)
    base = os.path.join(RUNDIR, "ours_nofb.npz")
    tot0 = None
    if os.path.exists(base):
        b = onp.load(base)
        dm0 = _cic(b["dm_pos"]); dm0 = dm0 / dm0.mean()
        g0 = b["gas_rho"] / b["gas_rho"].mean()
        tot0 = (1 - fbar) * dm0 + fbar * g0
    only = os.environ.get("CB_TAGS")                     # comma-separated subset (default: every run)
    paths = sorted(glob.glob(os.path.join(RUNDIR, "ours_*.npz")))
    if only:
        paths = [os.path.join(RUNDIR, f"ours_{t}.npz") for t in only.split(",")]
    for path in paths:
        name = os.path.basename(path)[5:-4]
        d = onp.load(path)
        dm = _cic(d["dm_pos"]); dm = dm / dm.mean()
        g = d["gas_rho"] / d["gas_rho"].mean()
        tot = (1 - fbar) * dm + fbar * g
        press = d["gas_rho"] * d["gas_T"]; press = press / press.mean()
        r = dict(T=_tstats(d["gas_T"].ravel(), d["gas_rho"].ravel()), t_forward=float(d["t_forward"]))
        sp = {"dm_vs_dmo": _pk(dmo - 1, dm - 1), "tot_vs_tng": _pk(tot_T - 1, tot - 1), "gas_vs_tng": _pk(gas_T - 1, g - 1),
              "pressure_vs_tng": _pk(press_T - 1, press - 1)}
        if tot0 is not None and name != "nofb":
            sp["S_ours"] = _pk(tot0 - 1, tot - 1)
        r["bands"] = {k: _band(v) for k, v in sp.items()}
        r["spectra"] = {k: {q: onp.asarray(v[q]).tolist() for q in ("k", "ratio", "r")} for k, v in sp.items()}
        if "fb_m_star" in d:
            r["stellar_mass_density_formed"] = float(d["fb_m_star"].sum() / (BOX / P.h) ** 3)
        rec["runs"][name] = r
        print(f"[cmp] {name}: T {', '.join(f'{k} {v:.3g}' for k, v in r['T'].items())}; forward {r['t_forward']:.2f} s"
              + (f"; stars formed {r['stellar_mass_density_formed']:.3g} M_sun/Mpc^3" if "stellar_mass_density_formed" in r else ""), flush=True)
        for k, v in r["bands"].items():
            print(f"      {k:16s} " + " ".join(f"k={a}: {b[0]:.3f}/r {b[1]:.4f}" for a, b in v.items()), flush=True)
    if only:
        prev = json.load(open(OUT)).get("compare", {}) if os.path.exists(OUT) else {}
        prev.setdefault("runs", {}).update(rec["runs"]); prev["truth"] = rec["truth"]; rec = prev
    _save("compare", rec)
    if not only:
        _figs(rec, t)


def _figs(rec, t):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from hyppm.plotting.style import prd_rc
    plt.rcParams.update(prd_rc())
    os.makedirs(os.path.join(ROOT, "code-comp"), exist_ok=True)
    fig, ax = plt.subplots(2, 2, figsize=(7.0, 5.0), sharex=True, layout="constrained")
    S = rec["truth"]["S_k"]
    ax[0, 0].semilogx(S["k"], S["ratio"], "k-", lw=1.4, label="TNG / TNG-DMO")
    for name, r in rec["runs"].items():
        sp = r["spectra"]
        if "S_ours" in sp:
            ax[0, 0].semilogx(sp["S_ours"]["k"], sp["S_ours"]["ratio"], lw=0.9, label=name)
        ax[0, 1].semilogx(sp["dm_vs_dmo"]["k"], sp["dm_vs_dmo"]["ratio"], lw=0.9, label=name)
        ax[1, 0].semilogx(sp["gas_vs_tng"]["k"], sp["gas_vs_tng"]["ratio"], lw=0.9, label=name)
        ax[1, 1].semilogx(sp["gas_vs_tng"]["k"], sp["gas_vs_tng"]["r"], lw=0.9, label=name)
    ax[0, 0].set_ylabel(r"$S(k)=P_{\rm hydro}/P_{\rm DM\,only}$"); ax[0, 1].set_ylabel(r"$P_{\rm DM}^{\rm ours}/P^{\rm TNG\,DMO}$")
    ax[1, 0].set_ylabel(r"$P_{\rm gas}^{\rm ours}/P_{\rm gas}^{\rm TNG}$"); ax[1, 1].set_ylabel(r"$r_{\rm gas}(k)$ vs TNG")
    for a in ax.ravel():
        a.axhline(1, c="0.5", lw=0.5)
    for a in ax[1]:
        a.set_xlabel(r"$k\ [h\,{\rm Mpc}^{-1}]$")
    ax[0, 0].legend(frameon=False, fontsize=5)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(ROOT, "code-comp", f"camels_tng_pk.{ext}"), dpi=200)


if __name__ == "__main__" and sys.argv[1] == "compare":
    compare()
