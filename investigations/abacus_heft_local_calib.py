"""Calibrate the LOCAL HEFT + FoG mixture tracer (`hyppm/tracer/heft_local.py`, the production `LH_TRACER=heft` option)
on the AbacusSummit small boxes at the TRUE ICs -- REALISTIC_HALO_MODEL.md 7.22.

Same setup as the production ladder's snapshot calibration (`abacus_lrg_tracer_calib.py`, imported for its overrides:
z = 0.5, ATLAS LRG target 'T_lrg' or AL_SAMPLE=bgs, RSD along axis 2, dx = 1.953, BullFrog s = 8 float32 forward):
the operators are built by the SAME function the production paint calls, so the coefficients mean the same thing in
both places. Fit: 5 linear coefficients profiled on every point of a (f_s, sigma) grid, TRAIN boxes at k <= K_FIT;
scored out of sample (P_err/P_shot and r(k)) on TEST boxes.

    python abacus_heft_local_calib.py build PH [PH ...]     (GPU or CPU; -> <AV.OUT>/heftloc_ph{P}.npz)
    python abacus_heft_local_calib.py fit TRAIN TEST        (CPU -> results/heft_local_calib_<sample>.json)
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import abacus_lrg_tracer_calib  # noqa: E402,F401  -- installs the z = 0.5 / LRG (or BGS) overrides on AV
import abacus_tracer_validation as AV  # noqa: E402

SAMPLE = list(AV.HODS)[0]
K_FIT = float(os.environ.get("HL_KFIT", 0.4))
SIGMAS = onp.array([0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12])
FSATS = onp.round(onp.arange(0.0, 0.61, 0.05), 3)
log = AV.log


def build(ph):
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from discodj import DiscoDJ
    from hyppm import hyperbolic, calibration
    from hyppm.ic.local_2lpt import fft_2lpt_psi1
    from hyppm.inference import heft_common as hc
    from hyppm.inference.heft_rsd_forward import build_q_grid
    from hyppm.paint import deposit_plain
    from hyppm.run_no_split_smooth import run_no_split_at_s
    from hyppm.tracer import heft_local as HL
    out = AV.OUT / f"heftloc_ph{ph}.npz"
    if out.exists():
        log(f"[hl] {out} exists"); return
    t0 = time.time()
    dj = DiscoDJ(dim=3, res=AV.RES, boxsize=AV.BOX, cosmo=AV.COSMO, precision="double").with_timetables() \
        .with_linear_ps(transfer_function="Eisenstein-Hu")
    cosmo = dj.cosmo
    dL = AV.load_ic(ph) * float(cosmo.Dplus(1.0)) / float(cosmo.Dplus(1.0 / 100.0))
    kx, ky, kz = AV.kgrid()
    kmag = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    p_t = onp.where(kmag > 0, onp.asarray(dj.evaluate_linear_ps(1.0, jnp.asarray(onp.where(kmag > 0, kmag, 1.0)))), 0.0)
    s8, s8e = float(calibration.sigma_R(dL, AV.BOX, 8.0)), float(calibration.expected_sigma_R(p_t, AV.BOX, 8.0))
    log(f"[hl ph{ph}] ABSOLUTE: sigma_8(delta_L) {s8:.4f} vs band-limited {s8e:.4f} (ratio {s8 / s8e:.3f})")
    assert 0.85 < s8 / s8e < 1.15
    q = build_q_grid(AV.RES, AV.BOX).reshape(-1, 3)
    psi1 = fft_2lpt_psi1(jnp.asarray(dL), AV.BOX)
    tau = float(hyperbolic.critical_damping(1.0, 2 * 2 * onp.pi / AV.BOX))
    o = run_no_split_at_s(cosmo, q, psi1.reshape(-1, 3), 0.0, AV.BOX, AV.RES, hc.A_INI, AV.A_END, 8, cs=1.0, tau=tau,
                          dtype_num=32, worder=AV.WORDER, n_max=8)
    x = onp.asarray(o["pos"], onp.float64) % AV.BOX
    s = x.copy()
    s[:, 2] = (s[:, 2] + onp.asarray(o["pi"])[:, 2] * float(AV.A_END * cosmo.Dplusda(AV.A_END))) % AV.BOX
    m = onp.asarray(deposit_plain(jnp.asarray(x), jnp.ones((len(x), 1)), AV.RES, AV.BOX, worder=AV.WORDER))
    dm = m / m.mean() - 1
    sk = float(((dm - dm.mean()) ** 3).mean() / dm.std() ** 3)
    floor = float(calibration.floor_from_target(p_t, AV.BOX)) * float(cosmo.Dplus(AV.A_END) / cosmo.Dplus(1.0))
    log(f"[hl ph{ph}] ABSOLUTE: evolved matter z={AV.Z}: sigma {dm.std():.3f} skew {sk:+.2f} (floor {floor:.2f})")
    assert sk > floor
    g = float(cosmo.Dplus(AV.A_END) / cosmo.Dplus(1.0))
    ops = HL.operators(jnp.asarray(dL), psi1, AV.DX)
    f = {}
    for i, nm in enumerate(HL.NAMES):
        w = onp.asarray(ops[i]).reshape(-1) * g ** HL.GROWTH_POW[i]
        f["L_" + nm] = onp.asarray(deposit_plain(jnp.asarray(s), jnp.asarray(w).reshape(-1, 1), AV.RES, AV.BOX,
                                                 worder=AV.WORDER)).astype(onp.float32)
    z = onp.load(AV.OUT / f"ph{ph}.npz")
    f["T_" + SAMPLE] = z["T_" + SAMPLE]
    meta = dict(phase=ph, sigma8=s8, sigma8_expected=s8e, skew=sk, skew_floor=floor, growth=g)
    onp.savez(out, meta=json.dumps(meta), **f)
    log(f"[hl ph{ph}] saved {out} ({time.time() - t0:.0f}s)")


def modes(ph, kmax):
    z = onp.load(AV.OUT / f"heftloc_ph{ph}.npz")
    kx, ky, kz = AV.kgrid()
    kmag = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    sel = (kmag > 0) & (kmag <= kmax)
    wH = onp.full(AV.RES // 2 + 1, 2.0); wH[0] = wH[-1] = 1.0
    F = dict(_k=kmag[sel], _kpar=onp.broadcast_to(onp.abs(kz), kmag.shape)[sel],
             _w=onp.broadcast_to(wH[None, None, :], kmag.shape)[sel])
    s2 = lambda k: onp.sin(0.5 * k * AV.DX) ** 2
    cic = lambda k: 1 - 2.0 / 3.0 * s2(k)
    F["_cic"] = (cic(kx) * cic(ky) * cic(kz))[sel]
    from hyppm.tracer.heft_local import NAMES
    for nm in NAMES:
        F[nm] = onp.fft.rfftn(z["L_" + nm].astype(onp.float64))[sel] / AV.RES ** 3
    T = z["T_" + SAMPLE].astype(onp.float64)
    F["T_N"] = float(T.sum())
    F["T"] = onp.fft.rfftn(T / T.mean() - 1.0)[sel] / AV.RES ** 3
    return F


def fit(train, test):
    from hyppm.tracer.heft_local import NAMES
    tr = [modes(ph, K_FIT) for ph in train]
    te = [modes(ph, 0.8) for ph in test]
    K = lambda F, fs, sg: (1 - fs) + fs * onp.exp(-0.5 * (F["_kpar"] * sg) ** 2)

    def lsq(fs, sg):
        A = onp.zeros((5, 5)); b = onp.zeros(5); tt = 0.0
        for F in tr:
            w = F["_w"] * (F["_k"] <= K_FIT)
            O = [K(F, fs, sg) * F[n] for n in NAMES]
            A += onp.array([[(w * (oi * oj.conj()).real).sum() for oj in O] for oi in O])
            b += onp.array([(w * (oi * F["T"].conj()).real).sum() for oi in O])
            tt += (w * abs(F["T"]) ** 2).sum()
        c = onp.linalg.solve(A + 1e-10 * onp.trace(A) / 5 * onp.eye(5), b)
        return c, float(tt - c @ b)
    grid = onp.array([[lsq(fs, sg)[1] if (fs > 0 or j == 0) else onp.nan for j, sg in enumerate(SIGMAS)] for fs in FSATS])
    grid[0, 1:] = grid[0, 0]
    i, j = onp.unravel_index(onp.nanargmin(grid), grid.shape)
    fs, sg = float(FSATS[i]), float(SIGMAS[j])
    out = dict(sample=SAMPLE, z=AV.Z, train=train, test=test, K_FIT=K_FIT, edges=AV.EDGES.tolist(), names=list(NAMES),
               grid=grid.tolist(), fsats=FSATS.tolist(), sigmas=SIGMAS.tolist(), fits={})
    E_a = AV.E_Z
    fogfac = E_a ** (0.3361 - 1.0) / AV.A_END
    for lab, (f_, s_) in (("HEFT_local", (0.0, 0.0)), ("HEFT_local_FoG", (fs, sg))):
        c, _ = lsq(f_, s_)
        ib_tot = {}
        for F in te:
            mdl = K(F, f_, s_) * sum(ci * F[n] for ci, n in zip(c, NAMES))
            r = F["T"] - mdl
            ib = onp.digitize(F["_k"], AV.EDGES) - 1
            ok = (ib >= 0) & (ib < len(AV.EDGES) - 1)
            bc = lambda v: onp.bincount(ib[ok], (F["_w"] * v)[ok], len(AV.EDGES) - 1)
            for q, v in (("Pe", abs(r) ** 2), ("Ps", F["_cic"] / F["T_N"]), ("X", (mdl * F["T"].conj()).real),
                         ("Pt", abs(F["T"]) ** 2), ("Pm", abs(mdl) ** 2)):
                ib_tot[q] = ib_tot.get(q, 0) + bc(v)
        rk = ib_tot["X"] / onp.sqrt(ib_tot["Pt"] * ib_tot["Pm"])
        pe = ib_tot["Pe"] / ib_tot["Ps"]
        out["fits"][lab] = dict(coef=c.tolist(), f_s=f_, sigma=s_, sigma_at_a1=s_ / fogfac if s_ else 0.0,
                                r=rk.tolist(), Perr_over_Pshot=pe.tolist())
        log(f"[hl fit] {SAMPLE} {lab:15s} f_s {f_:.2f} sigma {s_:g} (a=1: {s_ / fogfac if s_ else 0:.2f}) c "
            + " ".join(f"{v:+.4f}" for v in c) + "\n  r(k) " + " ".join(f"{v:.3f}" for v in rk)
            + "\n  P_err/P_shot " + " ".join(f"{v:.2f}" for v in pe))
    # the production ladder's own out-of-sample numbers for the same boxes, if recorded, for comparison
    (AV.RES_DIR / f"heft_local_calib_{SAMPLE}.json").write_text(json.dumps(out, indent=1))
    log(f"[hl fit] -> {AV.RES_DIR / f'heft_local_calib_{SAMPLE}.json'}")


if __name__ == "__main__":
    if sys.argv[1] == "build":
        for ph in sys.argv[2:]:
            build(ph)
    elif sys.argv[1] == "fit":
        fit(sys.argv[2].split(","), sys.argv[3].split(","))
