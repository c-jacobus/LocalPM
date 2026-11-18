"""REALISTIC_HALO_MODEL.md -- field-level validation of the tracer models on AbacusSummit, out of sample.

The question: given the TRUE initial conditions, which galaxy model -- HEFT, the production spherical-collapse
ladder with its frozen Quijote coefficients ("SC fixed"), or the new layered model (S2: profiled mass hats + O_1;
S3: hats x central/satellite with a z-scaled virial FoG) -- best predicts a galaxy field it was NOT calibrated on?

* Truth: AbacusSummit_small_c000_ph30xx (500 Mpc/h periodic, 1728^3, m_p 2.1e9 Msun/h, Planck18 cosmology -- a
  different simulation code, cosmology and halo finder from the Quijote calibration), CompaSO haloes at z = 0.2.
  Galaxies are painted with a Zheng+07 HOD: centrals at the halo L2 centre with its L2 velocity, satellites on
  randomly chosen 3%-subsample PARTICLES of the host with their own velocities (real intra-halo dispersion, real
  profiles). Two targets: `bgs` (central-dominated, BGS-like) and `sat` (satellite-rich, like the calibration HOD).
  Redshift space along z.
* Model input: Abacus's own `ic_dens_N576` for that box (z = 99), Fourier-truncated to 256^3 (dx = 1.953 Mpc/h, the
  tracer's calibration dx), scaled to unit growth with OUR growth function in Abacus's cosmology; Zel'dovich ICs,
  BullFrog PM to z = 0.2 (`run_no_split_at_s`, s = 8), the ladder gated on delta_L D(0.2)/D(1).
* Every model's linear coefficients are fit on TRAIN boxes (k in (0, K_FIT]) and scored on TEST boxes, per k shell:
  P_err = <|T - sum c O|^2> / P_shot and r(k). Absolute checks per box (CLAUDE.md READ FIRST): sigma_8 of delta_L vs
  this grid's band-limited prediction in Abacus's cosmology; skewness of the evolved matter vs the cosmology floor.

    python abacus_tracer_validation.py build PHASE      (one box -> $SCRATCH/hyppm_runs/abacus_tracer_val/ph{PHASE}.npz)
    python abacus_tracer_validation.py fit TRAIN TEST   (e.g. 3000,3001,3002 3003,3004,3005 -> results/abacus_tracer_val*.json/png)
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

ABA = "/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit"
OUT = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_tracer_val")
RES_DIR = Path(__file__).resolve().parents[1] / "results"
BOX, RES = 500.0, int(os.environ.get("AV_RES", 256))      # AV_RES=512: the 2x test (REALISTIC_HALO_MODEL 7.55); files tagged
DX = BOX / RES
RTAG = "" if RES == 256 else f"_r{RES}"
Z = 0.2
A_END = 1.0 / (1.0 + Z)
H0, OB, OC, ONU, NS, S8 = 67.36, 0.02237, 0.12, 0.0006442, 0.9649, 0.8079       # AbacusSummit c000 (Planck18)
H = H0 / 100
COSMO = dict(Omega_c=(OC + ONU) / H ** 2, Omega_b=OB / H ** 2, h=H, n_s=NS, sigma8=S8)
OM = (OC + ONU + OB) / H ** 2
E_Z = float(onp.sqrt(OM * (1 + Z) ** 3 + 1 - OM))
RSD_FAC = (1 + Z) / (100.0 * E_Z)                       # Mpc/h per km/s (comoving v / (aH))
WORDER = 2                                               # CIC (CLAUDE.md: CIC deposition only); TSC's scatter wants 11 GiB at 256^3
NBAR = 3.0e-4
HODS = {   # Zheng+07; log M_min solved per box for NBAR; (sigma_logM, log M1 - log Mmin, alpha)
    "bgs": (0.25, 1.30, 1.00),
    "sat": (0.25, 0.55, 1.05),                           # f_sat ~0.3, the Quijote calibration HOD's
}
log = lambda *a: print(*a, flush=True)


def kgrid(res=RES, box=BOX):
    kx = 2 * onp.pi * onp.fft.fftfreq(res, box / res)
    kz = 2 * onp.pi * onp.fft.rfftfreq(res, box / res)
    return kx[:, None, None], kx[None, :, None], kz[None, None, :]


# ============================================================================== stage 1: one box
def load_ic(ph):
    import asdf
    import abacusnbody.data.asdf  # noqa: F401 -- blosc
    fn = f"{ABA}/ic/small/AbacusSummit_small_c000_ph{ph}/ic_dens_N576.asdf"
    with asdf.open(fn, lazy_load=False) as af:
        d = onp.asarray(af.tree["data"]["density"], dtype=onp.float64)
    n = d.shape[0]
    # exact Fourier truncation 576 -> 256 (CLAUDE.md: bring resolutions together only this way); Nyquist planes zeroed
    dk = onp.fft.rfftn(d)
    h = RES // 2
    sel = onp.r_[0:h, n - h:n]
    dk = dk[sel][:, sel][:, :, :h + 1] * (RES / n) ** 3
    dk[h, :, :] = 0
    dk[:, h, :] = 0
    dk[:, :, h] = 0
    return onp.fft.irfftn(dk, s=(RES,) * 3)


def halo_catalog(ph):
    from abacusnbody.data.compaso_halo_catalog import CompaSOHaloCatalog
    cat = CompaSOHaloCatalog(f"{ABA}/small/AbacusSummit_small_c000_ph{ph}/halos/z{Z:.3f}",
                             fields=["N", "x_L2com", "v_L2com", "npstartA", "npoutA"],
                             subsamples=dict(A=True, rv=True), cleaned=False)
    mp = float(cat.header["ParticleMassHMsun"])
    hal = cat.halos
    M = onp.asarray(hal["N"], onp.float64) * mp
    x = (onp.asarray(hal["x_L2com"], onp.float64) + 0.5 * BOX) % BOX
    v = onp.asarray(hal["v_L2com"], onp.float64)
    ps, pn = onp.asarray(hal["npstartA"], onp.int64), onp.asarray(hal["npoutA"], onp.int64)
    sp = (onp.asarray(cat.subsamples["pos"], onp.float64) + 0.5 * BOX) % BOX
    sv = onp.asarray(cat.subsamples["vel"], onp.float64)
    return M, x, v, ps, pn, sp, sv, mp


def hod_galaxies(kind, M, x, v, ps, pn, sp, sv, seed):
    from scipy.special import erf
    from scipy.optimize import brentq
    sig, dl1, alpha = HODS[kind]
    lM = onp.log10(onp.maximum(M, 1.0))

    def mean_n(lmin):
        nc = 0.5 * (1 + erf((lM - lmin) / sig))
        ns = nc * onp.clip((M - 10 ** lmin) / 10 ** (lmin + dl1), 0, None) ** alpha
        return nc, ns
    lmin = brentq(lambda l: sum(a.sum() for a in mean_n(l)) / BOX ** 3 - NBAR, 11.0, 14.5)
    nc, ns = mean_n(lmin)
    rng = onp.random.default_rng(seed)
    cen = rng.random(len(M)) < nc
    nsat = rng.poisson(ns)
    nsat[pn == 0] = 0
    hs_idx = onp.repeat(onp.arange(len(M)), nsat)
    pick = ps[hs_idx] + (rng.random(len(hs_idx)) * pn[hs_idx]).astype(onp.int64)
    pos = onp.concatenate([x[cen], sp[pick]])
    vel = onp.concatenate([v[cen], sv[pick]])
    s = pos.copy()
    s[:, 2] = (s[:, 2] + vel[:, 2] * RSD_FAC) % BOX
    f_sat = len(pick) / max(len(pos), 1)
    log(f"  HOD {kind}: log M_min {lmin:.3f}, {cen.sum()} centrals + {len(pick)} satellites (f_sat {f_sat:.3f}), "
        f"n {len(pos) / BOX ** 3:.2e}")
    return s, dict(log_Mmin=float(lmin), f_sat=float(f_sat), n_gal=int(len(pos)))


KAPPAS = [float(v) for v in os.environ.get("AV_KAPPAS", "0.5,1,2").split(",") if v]


def tidal_s2(f, dx):
    """s^2 = sum_ij (T_ij - delta_ij tr T / 3)^2 = (2/3) I1^2 - 2 I2 of the tidal tensor T_ij = d_i d_j lap^-1 f
    (HEFT's O_s2 definition), on f's own periodic grid. Validation only (a periodic test box, FFT allowed); the
    production form uses the smoothed psi_1 cascades with local stencils (REALISTIC_HALO_MODEL.md Layer 1)."""
    n = f.shape[0]
    k1 = 2 * onp.pi * jnp.fft.fftfreq(n, dx)
    kz = 2 * onp.pi * jnp.fft.rfftfreq(n, dx)
    kv = [k1[:, None, None], k1[None, :, None], kz[None, None, :]]
    k2 = kv[0] ** 2 + kv[1] ** 2 + kv[2] ** 2
    fk = jnp.fft.rfftn(f) / jnp.where(k2 > 0, k2, 1.0)
    T = {(i, j): jnp.fft.irfftn(kv[i] * kv[j] * fk, s=f.shape) for i in range(3) for j in range(i, 3)}
    tr = T[(0, 0)] + T[(1, 1)] + T[(2, 2)]
    out = sum((T[(i, i)] - tr / 3) ** 2 for i in range(3))
    return out + 2 * (T[(0, 1)] ** 2 + T[(0, 2)] ** 2 + T[(1, 2)] ** 2)


def crossings_shear(dLz, lad, tau, kappa):
    """first-crossing probabilities with a PER-SITE barrier B_l(q) = delta_c + kappa s_l^2(q) / delta_c (v3 sec 3.4's
    A9 amendment): `hs.survival_totals` + `hs.first_crossing_iter` with the scalar barrier replaced by an array.
    kappa = 0 is the production SC barrier exactly. Yields (level, p_l, delta_l)."""
    from hyppm.tracer import halo_surrogate as hs
    from jax.scipy.special import log_ndtr
    outs, out = [], dLz
    for lv in lad.levels:
        out = hs.smooth_passes(out, lv.a, lv.n_pass)
        outs.append((lv, out))
        if lv.decimate_after:
            out = hs.decimate(out)
    B = {lv.index: hs.DELTA_C + kappa * tidal_s2(o, lad.dx_at(lv.n_dec)) / hs.DELTA_C for lv, o in outs}
    T = {}
    for lv, o in outs:
        T[lv.n_dec] = T.get(lv.n_dec, 0.0) + log_ndtr(-(o - B[lv.index]) / tau[lv.index])
    for nd in (sorted(T, reverse=True)[:-1] if len(T) > 1 else []):
        T[nd - 1] = T.get(nd - 1, 0.0) + hs.prolong(T[nd])
    run = {}
    for lv, o in outs:
        z = (o - B[lv.index]) / tau[lv.index]
        run[lv.n_dec] = run.get(lv.n_dec, 0.0) + log_ndtr(-z)
        yield lv, jnp.exp(log_ndtr(z) + T[lv.n_dec] - run[lv.n_dec]), o


def build(ph, s4=False):
    from discodj import DiscoDJ
    from hyppm import hyperbolic, calibration
    from hyppm.tracer import halo_surrogate as hs
    from hyppm.tracer import hs_collapse_anneal as A
    from hyppm.ic.local_2lpt import fft_2lpt_psi1
    from hyppm.inference import heft_common as hc
    from hyppm.inference.heft_rsd_forward import build_q_grid
    from hyppm.inference.heft_common import wrap_pm_diff
    from hyppm.paint import deposit_plain
    from hyppm.run_no_split_smooth import run_no_split_at_s
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import heft_operators as hops
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOX, cosmo=COSMO, precision="double").with_timetables() \
        .with_linear_ps(transfer_function="Eisenstein-Hu")
    cosmo = dj.cosmo
    a_ic = 1.0 / 100.0                                   # Abacus ic_dens epoch, z_init = 99
    dL = load_ic(ph) * float(cosmo.Dplus(1.0)) / float(cosmo.Dplus(a_ic))   # unit growth (z = 0 linear)
    # ---- ABSOLUTE check 1: sigma_8 of delta_L against THIS grid's band-limited prediction in Abacus's cosmology
    kx, ky, kz = kgrid()
    kmag = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    p_t = onp.asarray(dj.evaluate_linear_ps(1.0, jnp.asarray(onp.where(kmag > 0, kmag, 1.0))))
    p_t = onp.where(kmag > 0, p_t, 0.0)
    s8 = float(calibration.sigma_R(dL, BOX, 8.0))
    s8e = float(calibration.expected_sigma_R(p_t, BOX, 8.0))
    log(f"[ph{ph}] sigma_8(delta_L) {s8:.4f}, band-limited expected {s8e:.4f} (ratio {s8 / s8e:.3f}); "
        f"cosmology sigma_8 {S8}  ({time.time() - t0:.0f}s)")
    assert 0.85 < s8 / s8e < 1.15, "IC amplitude miscalibrated"
    # ---- forward: Zel'dovich ICs, BullFrog PM to z = 0.2 (float32: every model compared shares this one forward;
    #      float64 at 256^3 wants a 19.6 GiB buffer, more than one 40 GB GPU can spare beside a running MAP)
    q = build_q_grid(RES, BOX).reshape(-1, 3)
    psi1 = fft_2lpt_psi1(jnp.asarray(dL), BOX).reshape(-1, 3)
    tau = float(hyperbolic.critical_damping(1.0, 2 * 2 * onp.pi / BOX))
    out = run_no_split_at_s(cosmo, q, psi1, 0.0, BOX, RES, hc.A_INI, A_END, 8, cs=1.0, tau=tau, dtype_num=32,
                            worder=WORDER, n_max=8)
    psi = onp.asarray(wrap_pm_diff(out["pos"] - q, BOX))
    x = (onp.asarray(q) + psi) % BOX
    vpar = onp.asarray(out["pi"])[:, 2] * float(A_END * cosmo.Dplusda(A_END))
    s = x.copy()
    s[:, 2] = (s[:, 2] + vpar) % BOX
    m = onp.asarray(deposit_plain(jnp.asarray(x), jnp.ones((len(x), 1)), RES, BOX, worder=WORDER))
    dm = m / m.mean() - 1
    sk = float(((dm - dm.mean()) ** 3).mean() / dm.std() ** 3)
    floor = float(calibration.floor_from_target(p_t, BOX)) * float(cosmo.Dplus(A_END) / cosmo.Dplus(1.0))
    log(f"[ph{ph}] evolved matter z={Z}: sigma {dm.std():.3f} skew {sk:+.2f} max {dm.max():.0f} "
        f"(cosmology floor {floor:.2f})  ({time.time() - t0:.0f}s)")
    assert sk > floor, "evolved field not nonlinear"
    dep = lambda pos, w: onp.asarray(deposit_plain(jnp.asarray(pos), jnp.asarray(w).reshape(-1, 1), RES, BOX,
                                                   worder=WORDER)).astype(onp.float32)
    if s4:
        from hyppm.tracer import halo_surrogate as hs
        from hyppm.tracer import hs_collapse_anneal as A
        Bb, tau_l, masses, bvec, sig_los, gamma = A.load_collapse_config()
        lad = hs.build_ladder(DX, RES)
        dLz = jnp.asarray(dL * float(cosmo.Dplus(A_END) / cosmo.Dplus(1.0)))
        kzf = onp.broadcast_to(kz, (RES, RES, RES // 2 + 1))
        efac = E_Z ** (0.3361 - 1.0) / A_END
        f4 = {}
        for kap in KAPPAS:
            for L, p_l, d_l in crossings_shear(dLz, lad, tau_l, kap):
                if L.index not in A.LEVELS:
                    continue
                w = p_l * hs.peak_weight(d_l, lad.dx_at(L.n_dec), mode="hessian", sharp=1.0)
                if L.n_dec:
                    w = hs.prolong(w, L.n_dec) / (8.0 ** L.n_dec)
                w = onp.asarray(w).reshape(-1) * bvec[f"C{L.index}"]
                base = dep(s, w)
                f4[f"C{L.index}_cen_k{kap:g}"] = base
                f4[f"C{L.index}_sat_k{kap:g}"] = onp.fft.irfftn(onp.fft.rfftn(base) * onp.exp(
                    -0.5 * (kzf * sig_los[L.index] / gamma * efac) ** 2), s=(RES,) * 3).astype(onp.float32)
            log(f"[ph{ph}] S4 kappa {kap:g}: total collapse weight " +
                f"{sum(float(f4[f'C{l}_cen_k{kap:g}'].sum()) for l in A.LEVELS):.4e}  ({time.time() - t0:.0f}s)")
        onp.savez(OUT / f"ph{ph}_s4.npz", **f4)
        log(f"[ph{ph}] saved {OUT / f'ph{ph}_s4.npz'}  ({time.time() - t0:.0f}s)")
        return
    fields = {"O_1_rsd": dep(s, onp.ones(len(s)))}
    # ---- HEFT (5 Lagrangian operators at Lambda = k_Nyq/2, advected to redshift space)
    ops = hops.build_operators(dL * float(cosmo.Dplus(A_END) / cosmo.Dplus(1.0)), BOX, 0.5 * onp.pi / DX)
    for nm in hops.OPERATOR_NAMES:
        fields["H_" + nm] = dep(s, ops[nm].reshape(-1))
    del ops
    # ---- the collapse ladder (production weights: SC barrier, measured tau, Hessian peak weight)
    Bb, tau_l, masses, bvec, sig_los, gamma = A.load_collapse_config()
    lad = hs.build_ladder(DX, RES)
    dLz = jnp.asarray(dL * float(cosmo.Dplus(A_END) / cosmo.Dplus(1.0)))
    tot = hs.survival_totals(dLz, lad, Bb, tau_l)
    kzf = onp.broadcast_to(kz, (RES, RES, RES // 2 + 1))
    sadd = {l: sig_los[l] / gamma for l in A.LEVELS}
    efac = E_Z ** (0.3361 - 1.0) / A_END                # S3's epoch factor at z = 0.2
    for L, p_l, d_l in hs.first_crossing_iter(dLz, lad, Bb, tau_l, tot):
        if L.index not in A.LEVELS:
            continue
        w = p_l * hs.peak_weight(d_l, lad.dx_at(L.n_dec), mode="hessian", sharp=1.0)
        if L.n_dec:
            w = hs.prolong(w, L.n_dec) / (8.0 ** L.n_dec)
        w = onp.asarray(w).reshape(-1) * bvec[f"C{L.index}"]
        base = dep(s, w)
        fk = onp.fft.rfftn(base)
        sm = lambda sg: onp.fft.irfftn(fk * onp.exp(-0.5 * (kzf * sg) ** 2), s=(RES,) * 3).astype(onp.float32)
        fields[f"C{L.index}_cen"] = base
        fields[f"C{L.index}_old"] = sm(sig_los[L.index])              # production: sqrt(f_sat) sigma_add (z = 0)
        fields[f"C{L.index}_sat"] = sm(sadd[L.index] * efac)          # S3: full sigma_add at the epoch
    log(f"[ph{ph}] model operators built ({len(fields)} fields)  ({time.time() - t0:.0f}s)")
    # ---- targets
    M, hx, hv, ps, pn, sp, sv, mp = halo_catalog(ph)
    log(f"[ph{ph}] CompaSO: {len(M)} haloes (m_p {mp:.3e}), {len(sp)} subsample particles  ({time.time() - t0:.0f}s)")
    meta = dict(phase=ph, sigma8=s8, sigma8_expected=s8e, skew=sk, skew_floor=floor)
    for kind in HODS:
        sg, info = hod_galaxies(kind, M, hx, hv, ps, pn, sp, sv, seed=int(ph) * 7 + len(kind))
        fields["T_" + kind] = dep(sg, onp.ones(len(sg)))
        meta["hod_" + kind] = info
    onp.savez(OUT / f"ph{ph}.npz", meta=json.dumps(meta), **fields)
    log(f"[ph{ph}] saved {OUT / f'ph{ph}.npz'}  ({time.time() - t0:.0f}s)")


# ============================================================================== stage 2: out-of-sample fit + score
LEV = list(range(4, 14))
K_FIT = float(os.environ.get("AV_KFIT", 0.4))
K_SC = 0.8
EDGES = onp.array([0.0126, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8])


def hats(nb):
    lv = onp.asarray(LEV, float)
    if nb >= len(LEV):
        return onp.eye(len(LEV))
    nodes = onp.linspace(lv[0], lv[-1], nb)
    return onp.maximum(0.0, 1.0 - onp.abs(lv[None, :] - nodes[:, None]) / (nodes[1] - nodes[0]))


def models():
    """name -> list of channels; a channel is a list of (field, weight). All coefficients are fit (linear)."""
    m = {}
    m["HEFT"] = [[("H_" + n, 1.0)] for n in ("O_1", "O_delta", "O_delta2", "O_s2", "O_lap")]
    m["SC fixed (production)"] = [[(f"C{l}_old", 1.0) for l in LEV]]
    for nb in (3, 10):
        B = hats(nb)
        m[f"S2: {nb} hats + O_1"] = [[(f"C{l}_old", B[j, i]) for i, l in enumerate(LEV) if B[j, i] > 0]
                                     for j in range(nb)] + [[("O_1_rsd", 1.0)]]
        m[f"S3: {nb} hats x cen/sat + O_1"] = ([[(f"C{l}_cen", B[j, i]) for i, l in enumerate(LEV) if B[j, i] > 0]
                                               for j in range(nb)]
                                              + [[(f"C{l}_sat", B[j, i]) for i, l in enumerate(LEV) if B[j, i] > 0]
                                                 for j in range(nb)] + [[("O_1_rsd", 1.0)]])
    if os.environ.get("AV_S4", "0") == "1":
        for kap in KAPPAS:
            for nb in (3, 10):
                B = hats(nb)
                m[f"S4: {nb} hats x cen/sat + O_1, kappa {kap:g}"] = (
                    [[(f"C{l}_cen_k{kap:g}", B[j, i]) for i, l in enumerate(LEV) if B[j, i] > 0] for j in range(nb)]
                    + [[(f"C{l}_sat_k{kap:g}", B[j, i]) for i, l in enumerate(LEV) if B[j, i] > 0] for j in range(nb)]
                    + [[("O_1_rsd", 1.0)]])
    return m


def box_modes(ph, names):
    z = dict(onp.load(OUT / f"ph{ph}.npz"))
    if (OUT / f"ph{ph}_s4.npz").exists():
        z.update(dict(onp.load(OUT / f"ph{ph}_s4.npz")))
    kx, ky, kz = kgrid()
    kmag = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    wH = onp.full(kz.shape[-1], 2.0)
    wH[0] = 1.0
    wH[-1] = 1.0
    wH = onp.broadcast_to(wH[None, None, :], kmag.shape)
    sel = (kmag > 0) & (kmag <= K_SC)
    F = {}
    for n in names:
        f = z[n].astype(onp.float64)
        if n.startswith("T_"):
            F[n + "_N"] = float(f.sum())
            f = f / f.mean() - 1.0
        F[n] = onp.fft.rfftn(f)[sel] / RES ** 3            # delta_k / N_cells
    s2 = lambda k: onp.sin(0.5 * k * DX) ** 2
    cic = lambda k: 1 - 2.0 / 3.0 * s2(k)                     # aliased CIC window^2 sum, per axis (shot noise)
    F["_k"], F["_w"], F["_ctsc"] = kmag[sel], wH[sel], (cic(kx) * cic(ky) * cic(kz))[sel]
    F["_meta"] = json.loads(str(z["meta"]))
    return F


def fit(train, test):
    mods = models()
    fnames = sorted({f for ch in sum(mods.values(), []) for f, _ in ch})
    tnames = ["T_" + k for k in HODS]
    boxes = {ph: box_modes(ph, fnames + tnames) for ph in train + test}
    log(f"[fit] train {train} test {test}; K_FIT {K_FIT}; {len(mods)} models")
    for ph in train + test:
        mt = boxes[ph]["_meta"]
        log(f"  ph{ph}: sigma_8 {mt['sigma8']:.4f}/{mt['sigma8_expected']:.4f}, skew {mt['skew']:+.1f} (floor "
            f"{mt['skew_floor']:.2f}); " + ", ".join(f"{k} f_sat {mt['hod_' + k]['f_sat']:.2f}" for k in HODS))
    chan = lambda F, ch: sum(w * F[f] for f, w in ch)
    res = dict(train=train, test=test, K_FIT=K_FIT, edges=EDGES.tolist(), targets={})
    for t in tnames:
        res["targets"][t] = {}
        for mn, chs in mods.items():
            A_ = onp.zeros((len(chs), len(chs)))
            b_ = onp.zeros(len(chs))
            for ph in train:
                F = boxes[ph]
                fw = F["_w"] * (F["_k"] <= K_FIT)
                O = [chan(F, ch) for ch in chs]
                for i in range(len(chs)):
                    b_[i] += (fw * (O[i] * F[t].conj()).real).sum()
                    for j in range(i, len(chs)):
                        A_[i, j] = A_[j, i] = A_[i, j] + (fw * (O[i] * O[j].conj()).real).sum()
            c = onp.linalg.solve(A_ + 1e-10 * onp.trace(A_) / len(chs) * onp.eye(len(chs)), b_)
            Pe = onp.zeros(len(EDGES) - 1); Pt = onp.zeros_like(Pe); Pm = onp.zeros_like(Pe); X = onp.zeros_like(Pe)
            Ps = onp.zeros_like(Pe); nm = onp.zeros_like(Pe)
            per_box = {}
            for ph in test:
                F = boxes[ph]
                mdl = sum(ci * chan(F, ch) for ci, ch in zip(c, chs))
                r_ = F[t] - mdl
                ib = onp.digitize(F["_k"], EDGES) - 1
                ok = (ib >= 0) & (ib < len(Pe))
                bc = lambda v: onp.bincount(ib[ok], (F["_w"] * v)[ok], len(Pe))
                Pe += bc(abs(r_) ** 2); Pt += bc(abs(F[t]) ** 2); Pm += bc(abs(mdl) ** 2)
                X += bc((mdl * F[t].conj()).real)
                Ps += bc(F["_ctsc"] / F[t + "_N"]); nm += bc(onp.ones_like(F["_k"]))
                band = (F["_k"] > 0.1) & (F["_k"] <= 0.4)
                per_box[ph] = float((F["_w"] * abs(r_) ** 2)[band].sum() / (F["_w"] * F["_ctsc"] / F[t + "_N"])[band].sum())
            res["targets"][t][mn] = dict(n_par=len(chs), coef=c.tolist(), Perr_over_Pshot=(Pe / Ps).tolist(),
                                          band_0p1_0p4_per_box=per_box,
                                          r=(X / onp.sqrt(Pt * Pm)).tolist(), T=(X / Pm).tolist())
            log(f"  {t} {mn:32s} ({len(chs):2d} par) P_err/P_shot " +
                " ".join(f"{v:5.2f}" for v in Pe / Ps) + " | r " + " ".join(f"{v:.3f}" for v in X / onp.sqrt(Pt * Pm)))
    # per-test-box consistency: the band-averaged (0.1 < k <= 0.4) residual of each model relative to HEFT and to the
    # production ladder, box by box -- the improvement must hold in EVERY independent box, not just in the pool
    for t in tnames:
        d = res["targets"][t]
        for ref in ("HEFT", "SC fixed (production)"):
            for mn in d:
                if mn == ref:
                    continue
                rr = onp.array([d[mn]["band_0p1_0p4_per_box"][ph] / d[ref]["band_0p1_0p4_per_box"][ph] for ph in test])
                d[mn].setdefault("band_ratio_vs", {})[ref] = dict(mean=float(rr.mean()), std=float(rr.std(ddof=1)) if len(rr) > 1 else 0.0,
                                                                 min=float(rr.min()), max=float(rr.max()))
                log(f"  {t} {mn:40s} / {ref:22s}: band 0.1-0.4 per box " + " ".join(f"{v:.3f}" for v in rr)
                    + f"  -> {rr.mean():.3f} +- {rr.std(ddof=1) / onp.sqrt(len(rr)) if len(rr) > 1 else 0:.3f}")
    tag = os.environ.get("AV_TAG", "")
    (RES_DIR / f"abacus_tracer_val{tag}.json").write_text(json.dumps(res, indent=1))
    plot_fit(res, tag)


def plot_fit(res, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {"HEFT": "#2a78d6", "SC fixed (production)": "#eb6834", "S2: 3 hats + O_1": "#eda100",
            "S2: 10 hats + O_1": "#e87ba4", "S3: 3 hats x cen/sat + O_1": "#1baf7a", "S3: 10 hats x cen/sat + O_1": "#008300"}
    ed = onp.array(res["edges"])
    kc = onp.sqrt(ed[:-1] * ed[1:])
    fig, ax = plt.subplots(2, len(res["targets"]), figsize=(6.5 * len(res["targets"]), 8.5), squeeze=False)
    for j, (t, d) in enumerate(res["targets"].items()):
        for mn, v in d.items():
            ax[0, j].semilogx(kc, v["Perr_over_Pshot"], "-o", ms=4, lw=2, color=cols.get(mn, "0.4"), label=f"{mn} ({v['n_par']})")
            ax[1, j].semilogx(kc, onp.array(v["Perr_over_Pshot"]) / onp.array(d["HEFT"]["Perr_over_Pshot"]), "-o",
                              ms=4, lw=2, color=cols.get(mn, "0.4"))
        ax[0, j].axhline(1, color="0.6", lw=1)
        ax[1, j].axhline(1, color="0.6", lw=1)
        ax[0, j].axvline(res["K_FIT"], color="0.8", lw=1, ls="--")
        ax[1, j].axvline(res["K_FIT"], color="0.8", lw=1, ls="--")
        ax[0, j].set(title=f"target {t[2:]}: out-of-sample residual power (test boxes)", ylabel=r"$P_{\rm err}/P_{\rm shot}$")
        ax[1, j].set(xlabel="k [h/Mpc]", ylabel=r"$P_{\rm err}$ / $P_{\rm err}$(HEFT)")
        ax[0, j].legend(frameon=False, fontsize=8)
        for a in ax[:, j]:
            a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"AbacusSummit 500 Mpc/h boxes, z = 0.2, redshift space: coefficients fit on {len(res['train'])} boxes, "
                 f"scored on {len(res['test'])} independent boxes")
    fig.tight_layout()
    fig.savefig(RES_DIR / f"abacus_tracer_val{tag}.png", dpi=130)
    log(f"[fit] -> {RES_DIR / f'abacus_tracer_val{tag}.png'}")


def slices(tag, ph, target="T_bgs", R=3.0):
    """real-space picture of 7.7 on one TEST box: the target galaxies and the out-of-sample model fields (train-fit
    coefficients), smoothed R Mpc/h, a 10 Mpc/h slab (z = redshift-space axis vertical), and the residuals."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        import cmocean
        cm = cmocean.cm.balance
    except Exception:
        cm = "RdBu_r"
    res = json.loads((RES_DIR / f"abacus_tracer_val{tag}.json").read_text())
    z = dict(onp.load(OUT / f"ph{ph}.npz"))
    mods = models()
    kx, ky, kz = kgrid()
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    sm = lambda f: onp.fft.irfftn(onp.fft.rfftn(f) * onp.exp(-0.5 * k2 * R ** 2), s=f.shape)
    T = z[target].astype(onp.float64)
    T = T / T.mean() - 1.0
    show = {"target galaxies (Abacus HOD)": T}
    for mn in ("HEFT", "SC fixed (production)", "S3: 3 hats x cen/sat + O_1"):
        c = res["targets"][target][mn]["coef"]
        fld = sum(ci * sum(w * z[f].astype(onp.float64) for f, w in ch) for ci, ch in zip(c, mods[mn]))
        F = onp.fft.rfftn(fld)
        F[0, 0, 0] = 0.0                                  # the mean is not fit (k = 0 excluded)
        show[mn] = onp.fft.irfftn(F, s=fld.shape)
    n_sl = int(round(10.0 / DX))
    i0 = RES // 2
    cut = lambda f: sm(f)[i0:i0 + n_sl].mean(0)            # (y, z): z = the redshift-space axis
    panels = {k: cut(v) for k, v in show.items()}
    vmax = float(onp.percentile(onp.abs(panels["target galaxies (Abacus HOD)"]), 99.5))
    fig, ax = plt.subplots(2, 4, figsize=(20, 10.4))
    for j, (k, v) in enumerate(panels.items()):
        ax[0, j].imshow(v.T, origin="lower", extent=[0, BOX, 0, BOX], cmap=cm, vmin=-vmax, vmax=vmax)
        ax[0, j].set_title(k if j == 0 else f"{k} (out of sample)", fontsize=10)
        if j:
            rr = panels["target galaxies (Abacus HOD)"] - v
            ax[1, j].imshow(rr.T, origin="lower", extent=[0, BOX, 0, BOX], cmap=cm, vmin=-vmax, vmax=vmax)
            ax[1, j].set_title(f"target - {k.split(':')[0]}: rms {rr.std():.3f}", fontsize=10)
    ax[1, 0].axis("off")
    ax[1, 0].text(0.02, 0.6, f"AbacusSummit small ph{ph} (a TEST box)\nz = 0.2, redshift space along the\nvertical axis; "
                  f"{R:g} Mpc/h smoothing,\n10 Mpc/h slab; coefficients fit on\nthe {len(res['train'])} training boxes", fontsize=11)
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout()
    fig.savefig(RES_DIR / f"abacus_tracer_val{tag}_slices_ph{ph}_{target[2:]}.png", dpi=110)
    log(f"-> {RES_DIR / f'abacus_tracer_val{tag}_slices_ph{ph}_{target[2:]}.png'}")


def slices_fog(tag, ph, target="T_sat", zoom=160.0, slab=6.0):
    """FoG view of 7.7: NATIVE resolution (no smoothing; 1.95 Mpc/h CIC cells), a thin slab, redshift-space axis
    vertical; full box on top, a zoom on the richest region below. Target vs the out-of-sample models."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import SymLogNorm
    from matplotlib.patches import Rectangle
    res = json.loads((RES_DIR / f"abacus_tracer_val{tag}.json").read_text())
    z = dict(onp.load(OUT / f"ph{ph}.npz"))
    mods = models()
    T = z[target].astype(onp.float64)
    T = T / T.mean() - 1.0
    show = {"target galaxies (Abacus HOD)": T}
    for mn in ("HEFT", "SC fixed (production)", "S3: 3 hats x cen/sat + O_1"):
        c = res["targets"][target][mn]["coef"]
        fld = sum(ci * sum(w * z[f].astype(onp.float64) for f, w in ch) for ci, ch in zip(c, mods[mn]))
        show[mn] = fld - fld.mean()
    n_sl = max(1, int(round(slab / DX)))
    # the slab through the richest structure (largest smoothed target overdensity), and a zoom box centred on it
    kx, ky, kz = kgrid()
    Ts = onp.fft.irfftn(onp.fft.rfftn(T) * onp.exp(-0.5 * (kx ** 2 + ky ** 2 + kz ** 2) * 4.0 ** 2), s=T.shape)
    ix, iy, iz = onp.unravel_index(onp.argmax(Ts), T.shape)
    i0 = int(onp.clip(ix - n_sl // 2, 0, RES - n_sl))
    panels = {k: v[i0:i0 + n_sl].mean(0) for k, v in show.items()}      # (y, z): z = redshift-space axis
    nz = int(zoom / DX)
    y0, z0 = (int(onp.clip(c - nz // 2, 0, RES - nz)) for c in (iy, iz))
    norm = SymLogNorm(linthresh=1.0, vmin=-1.0, vmax=float(onp.percentile(panels["target galaxies (Abacus HOD)"], 99.9)))
    fig, ax = plt.subplots(2, 4, figsize=(20, 10.6))
    for j, (k, v) in enumerate(panels.items()):
        for row, (sl, ext) in enumerate(((onp.s_[:, :], [0, BOX, 0, BOX]),
                                         (onp.s_[y0:y0 + nz, z0:z0 + nz], [y0 * DX, (y0 + nz) * DX, z0 * DX, (z0 + nz) * DX]))):
            ax[row, j].imshow(v[sl].T, origin="lower", extent=ext, cmap="magma", norm=norm, interpolation="nearest")
            ax[row, j].set_xlabel(r"$y\ [h^{-1}{\rm Mpc}]$")
        ax[0, j].add_patch(Rectangle((y0 * DX, z0 * DX), nz * DX, nz * DX, fill=False, ec="#2a78d6", lw=1.5))
        ax[0, j].set_title(k if j == 0 else f"{k}\n(out of sample)", fontsize=10)
    ax[0, 0].set_ylabel(r"$s_z\ [h^{-1}{\rm Mpc}]$  (line of sight)")
    ax[1, 0].set_ylabel(r"$s_z\ [h^{-1}{\rm Mpc}]$  (line of sight)")
    fig.suptitle(f"Fingers of God, AbacusSummit small ph{ph} (a TEST box), target '{target[2:]}', z = 0.2: native "
                 f"{DX:.2f} Mpc/h cells, {n_sl * DX:.0f} Mpc/h slab, LOS vertical; bottom: {zoom:g} Mpc/h zoom (blue box)")
    fig.tight_layout()
    out = RES_DIR / f"abacus_tracer_val{tag}_fog_ph{ph}_{target[2:]}.png"
    fig.savefig(out, dpi=110)
    log(f"-> {out}")


def calib_hod(train, test, target="T_bgs", c0_mat=0.1, fsat0=0.30):
    """REALISTIC_HALO_MODEL.md 7.17: calibrate the 5-parameter hod shape (LA_TRACER_PARAM=hod) on Abacus galaxies with
    TRUE ICs -- the simulation-calibrated theta the real-data MAP holds. Channels: C4..C13 central, C4..C13 satellite,
    O_1, with the lightcone's reference c0 (central 1 - fsat0, satellite fsat0, O_1 c0_mat) defining the reference
    shares R; the model contrast is (sum c_i G_i) / Ntot - 1 with the total fixed, fit to the target contrast at
    0 < k <= K_FIT, summed over the train boxes; scored on the test boxes. theta is dimensionless (relative to R), so
    it carries over to the lightcone geometry."""
    from scipy.optimize import minimize
    names = [f"C{l}_cen" for l in LEV] + [f"C{l}_sat" for l in LEV] + ["O_1_rsd"]
    nb = len(LEV)
    c0 = onp.concatenate([onp.full(nb, 1 - fsat0), onp.full(nb, fsat0), [c0_mat]])
    x = onp.linspace(-1, 1, nb)
    boxes = {}
    for ph in train + test:
        z = onp.load(OUT / f"ph{ph}.npz")
        gm = onp.array([float(z[n].mean()) for n in names])
        F = box_modes(ph, names + [target])
        boxes[ph] = (F, gm)
    gch = onp.mean([boxes[ph][1] for ph in train], axis=0)
    Ntot = float(c0 @ gch)
    n0 = c0 * gch / Ntot
    R = onp.concatenate([n0[:nb] + n0[nb:2 * nb], n0[-1:]])
    sig = lambda v: 1 / (1 + onp.exp(-v))

    def c_of(th):
        a1, a2, b0, be, lm = th
        u = onp.concatenate([R[:nb] * onp.exp(a1 * x + a2 * x ** 2), [R[-1] * onp.exp(lm)]])
        W = u / u.sum()
        f = sig(b0 + onp.exp(be) * x)
        return Ntot * onp.concatenate([W[:nb] * (1 - f), W[:nb] * f, W[-1:]]) / gch

    def stats(phs):
        A = onp.zeros((len(names), len(names))); b = onp.zeros(len(names))
        for ph in phs:
            F = boxes[ph][0]
            fw = F["_w"] * (F["_k"] <= K_FIT)
            O = [F[n] / Ntot for n in names]
            for i in range(len(names)):
                b[i] += (fw * (O[i] * F[target].conj()).real).sum()
                for j in range(i, len(names)):
                    A[i, j] = A[j, i] = A[i, j] + (fw * (O[i] * O[j].conj()).real).sum()
        return A, b
    A, b = stats(train)

    def fobj(th):
        c = c_of(th)
        return 0.5 * c @ A @ c - b @ c
    best = None
    for st in ([0, 0, onp.log(fsat0 / (1 - fsat0)), 0, 0], [0.5, 0, -2, 0.5, -1], [-0.5, 0, -1, -0.5, 1]):
        r = minimize(fobj, onp.asarray(st, float), method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-5, fatol=1e-8))
        r = minimize(fobj, r.x, method="BFGS")
        if best is None or r.fun < best.fun:
            best = r
    th = best.x
    c = c_of(th)
    f = sig(th[2] + onp.exp(th[3]) * x)
    # out-of-sample check: P_err / P_shot of the hod model vs the reference c0 on the test boxes
    out = dict(target=target, train=train, test=test, theta_cal=th.tolist(), c_cal=c.tolist(), c0=c0.tolist(),
               fsat_by_level=f.tolist(), R=R.tolist(), gch=gch.tolist(), Ntot=Ntot, c0_mat=c0_mat, fsat0=fsat0)
    for lab, cv in (("hod_cal", c), ("reference_c0", c0)):
        Pe = Ps = 0.0
        for ph in test:
            F = boxes[ph][0]
            band = (F["_k"] > 0.1) & (F["_k"] <= 0.4)
            mdl = sum(cv[i] * F[n] / Ntot for i, n in enumerate(names))
            Pe += (F["_w"] * abs(F[target] - mdl) ** 2)[band].sum()
            Ps += (F["_w"] * F["_ctsc"] / F[target + "_N"])[band].sum()
        out[f"Perr_over_Pshot_{lab}"] = float(Pe / Ps)
    log(f"[calib_hod] {target}: theta_cal {' '.join(f'{v:+.4f}' for v in th)}; f_sat by level {' '.join(f'{v:.2f}' for v in f)}; "
        f"O_1 {c[-1]:.3f}; test P_err/P_shot (0.1-0.4): hod {out['Perr_over_Pshot_hod_cal']:.3f}, reference c0 "
        f"{out['Perr_over_Pshot_reference_c0']:.3f}")
    (RES_DIR / f"tracer_calib_abacus_{target[2:]}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2])
    elif sys.argv[1] == "build_s4":
        build(sys.argv[2], s4=True)
    elif sys.argv[1] == "calib_hod":
        calib_hod(sys.argv[2].split(","), sys.argv[3].split(","), *(sys.argv[4:5] or []))
    elif sys.argv[1] == "fog":
        slices_fog(sys.argv[2], sys.argv[3], *(sys.argv[4:5] or []))
    elif sys.argv[1] == "slices":
        slices(sys.argv[2], sys.argv[3], *(sys.argv[4:5] or []))
    elif sys.argv[1] == "plot":
        plot_fit(json.loads((RES_DIR / f"abacus_tracer_val{sys.argv[2]}.json").read_text()), sys.argv[2])
    elif sys.argv[1] == "fit":
        fit(sys.argv[2].split(","), sys.argv[3].split(","))
