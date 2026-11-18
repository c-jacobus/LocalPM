"""SNAPSHOT_HALO_MAP.md test suite (gates before any MAP; JSON to results/gate_snapshot_*.json).

  T4 tracer   python snapshot_halo_tests.py tracer      (CPU) the calibrated PRODUCTION halo model (LRG, z = 0.5) vs the
              Abacus LRG counts at the TRUE ICs of the HELD-OUT small boxes: <1 + delta_g> in bins of matter density
              (7.8 Mpc/h smoothing), model / data within 10% in every bin with >= 100 voxels -- the check that exposed
              HEFT's 1.45x overshoot at cluster densities (2026-10-05).
  T2/T3 fwd   python snapshot_halo_tests.py fwd         (GPU) the snapshot forward under the overrides: sigma_8 of its
              delta_L against ABACUS's band-limited prediction (absolute); the evolved matter field's power against the
              Abacus N-body truth cube's (a different realisation: compared within cosmic variance) and its skewness;
              the redshift-space monopole / real-space ratio at low k against Kaiser with Abacus f(z = 0.5).
"""
import json
import os
import sys
from pathlib import Path

import numpy as onp

RES_DIR = Path(__file__).resolve().parents[1] / "results"
log = lambda *a: print(*a, flush=True)


def tracer():
    from scipy.ndimage import gaussian_filter
    Z = Path(os.environ.get("SN_ZDIR", "/pscratch/sd/c/cjacobus/hyppm_runs/abacus_tracer_val_z0p5"))
    cal = json.load(open(RES_DIR / os.environ.get("SN_CAL", "tracer_calib_abacus_lrg.json")))
    TGT = os.environ.get("SN_TARGET", "T_lrg")
    LEV = list(range(4, 14))
    names = [f"C{l}_cen" for l in LEV] + [f"C{l}_sat" for l in LEV] + ["O_1_rsd"]
    c, Ntot = onp.asarray(cal["c_cal"]), float(cal["Ntot"])
    edges = [-1, 0, 1, 3, 6, 12, 1e9]
    out = {}
    for ph in cal["test"] + cal["train"]:
        z = onp.load(Z / f"ph{ph}.npz")
        mdl = sum(ci * z[n].astype(onp.float64) for ci, n in zip(c, names)) / Ntot          # 1 + delta_g (model)
        T = z[TGT].astype(onp.float64); dat = T / T.mean()                             # 1 + delta_g (data)
        m = z["O_1_rsd"].astype(onp.float64); dm = m / m.mean() - 1
        R = 7.8 / 1.953125
        ms, ds, gs = (gaussian_filter(f, R, mode="wrap") for f in (dm, dat, mdl))
        rows = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            k = (ms >= lo) & (ms < hi)
            if k.sum() >= 100:
                rows.append(dict(lo=lo, hi=hi, n=int(k.sum()), data=float(ds[k].mean()), model=float(gs[k].mean()),
                                 ratio=float(gs[k].mean() / ds[k].mean())))
        role = "TEST" if ph in cal["test"] else "train"
        out[ph] = dict(role=role, rows=rows, mean_model=float(mdl.mean()), mean_data=float(dat.mean()))
        log(f"[T4] ph{ph} ({role}): " + "  ".join(f"[{r['lo']:g},{r['hi']:g}) {r['ratio']:.2f} (n {r['n']})" for r in rows)
            + f" | mean model 1+dg {mdl.mean():.3f}")
    test_rows = [r for ph in cal["test"] for r in out[ph]["rows"]]
    strict = all(abs(r["ratio"] - 1) <= 0.10 for r in test_rows)
    # COUNT-AWARE tolerance (CLAUDE.md: a flat tolerance on a low-count bin cries wolf): pool the held-out boxes per bin
    # and allow max(10%, 2 sigma_Poisson) with sigma from the expected number of DATA galaxies in the bin
    lam = 3.019e-4 * 1.953125 ** 3
    pooled = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        rs = [r for r in test_rows if r["lo"] == lo]
        if not rs:
            continue
        n = sum(r["n"] for r in rs)
        dmean = sum(r["data"] * r["n"] for r in rs) / n; mmean = sum(r["model"] * r["n"] for r in rs) / n
        ngal = dmean * lam * n
        sig = 1.0 / onp.sqrt(max(ngal, 1.0))
        tol = max(0.10, 2 * sig)
        pooled.append(dict(lo=lo, hi=hi, n=n, ratio=mmean / dmean, n_gal=ngal, sigma_poisson=sig, tol=tol,
                           ok=bool(abs(mmean / dmean - 1) <= tol)))
        log(f"[T4] pooled held-out [{lo:g},{hi:g}): ratio {mmean / dmean:.3f}, ~{ngal:.0f} data galaxies (Poisson "
            f"{sig:.3f}), tolerance {tol:.3f} -> {'ok' if pooled[-1]['ok'] else 'FAIL'}")
    passed = all(r["ok"] for r in pooled)
    log(f"[T4] strict flat-10% per box: {'pass' if strict else 'FAIL (recorded)'}")
    res = dict(gate="T4 tracer density table, held-out boxes", passed=bool(passed), strict_flat10_passed=bool(strict),
               pooled=pooled, boxes=out, tol="max(0.10, 2 sigma_Poisson), pooled over held-out boxes")
    json.dump(res, open(RES_DIR / f"gate_snapshot_T4_tracer{os.environ.get('SN_GATE_SUFFIX', '')}.json", "w"), indent=1)
    log(f"[T4] GATE {'PASS' if passed else 'FAIL'} (held-out boxes {cal['test']}, count-aware tolerance)")


def fwd():
    os.environ["LH_IC"] = "fftfree"                      # as lightcone_map_sharded.py forces it
    import jax
    jax.config.update("jax_enable_x64", True)
    from hyppm.lightcone import snapshot_overrides as SO
    info = SO.apply()
    from hyppm.lightcone import lightcone_hmc_mosaic as LH
    from discodj import DiscoDJ
    from hyppm import calibration
    from hyppm.ic import fftfree_ic_chunked as FIC
    from hyppm.lightcone import shard as SH
    C, B = 128, 32
    shape = (LH.NCH * C, LH.NCH * C, LH.NZA * C)
    frame = SH.SlabFrame(shape, 0, shape[0], FIC.E1 + FIC.HF)        # the driver's own frame (1 rank)
    Mdl = LH.build(C, B, 0, frame=frame)
    jax.config.update("jax_default_device", jax.local_devices(backend="cpu")[0])
    DX = LH.DX
    eps = onp.random.default_rng(2026).standard_normal(shape).astype(onp.float32)
    dL = onp.asarray(Mdl["ics"](eps)[0], onp.float64)
    out = Mdl["forward"](eps, channels=True)
    G, m = (onp.asarray(v, onp.float64) for v in out[:2])
    n_ch = G.shape[0]
    # ---- T2: sigma_8 of delta_L against ABACUS's band-limited prediction (absolute; a non-cubic periodic box)
    dj = DiscoDJ(dim=3, res=4, boxsize=1000., cosmo=SO.ABACUS_C000, precision="double").with_timetables() \
        .with_linear_ps(transfer_function="Eisenstein-Hu")
    kx = [2 * onp.pi * onp.fft.fftfreq(n, DX) for n in shape[:2]] + [2 * onp.pi * onp.fft.rfftfreq(shape[2], DX)]
    km = onp.sqrt(kx[0][:, None, None] ** 2 + kx[1][None, :, None] ** 2 + kx[2][None, None, :] ** 2)
    Pk = onp.where(km > 0, onp.asarray(dj.evaluate_linear_ps(1.0, jax.numpy.asarray(onp.where(km > 0, km, 1.0)))), 0.0)
    wH = onp.full(km.shape, 2.0); wH[..., 0] = 1; wH[..., -1] = 1
    x8 = km * 8.0; W8 = onp.where(x8 > 0, 3 * (onp.sin(x8) - x8 * onp.cos(x8)) / onp.maximum(x8, 1e-30) ** 3, 1.0)
    N = dL.size
    s8e = float(onp.sqrt((wH * Pk * W8 ** 2).sum() / (N * DX ** 3)))
    bk = onp.fft.rfftn(dL)
    s8 = float(onp.sqrt((wH * onp.abs(bk) ** 2 * W8 ** 2).sum()) / N)
    D = float(dj.cosmo.Dplus(SO.A_SNAP) / dj.cosmo.Dplus(1.0))
    t2 = dict(sigma8=s8, sigma8_expected_abacus=s8e, ratio=s8 / s8e, passed=bool(abs(s8 / s8e - 1) < 0.03))
    # IC power per band against the Abacus linear spectrum (diagnosis of T3a: is any small-scale deficit in the ICs?)
    ebL = onp.array([0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.2])
    ib = onp.digitize(km, ebL) - 1; okb = (ib >= 0) & (ib < len(ebL) - 1)
    num = onp.bincount(ib[okb], (wH * onp.abs(bk) ** 2)[okb], len(ebL) - 1)
    den = onp.bincount(ib[okb], (wH * Pk)[okb], len(ebL) - 1) * N / DX ** 3
    t2["P_dL_over_Plin_abacus"] = (num / den).tolist(); t2["P_dL_edges"] = ebL.tolist()
    log("[T2] IC power / Abacus linear at k " + " ".join(f"{a:.2f}-{b:.2f}:{v:.3f}" for a, b, v in zip(ebL[:-1], ebL[1:], num / den)))
    onp.savez(f"/pscratch/sd/c/cjacobus/hyppm_runs/snap_T3_fields{os.environ.get('SN_DIAG', '')}.npz", m=m.astype(onp.float32), dL=dL.astype(onp.float32),
              G_last=G[-1].astype(onp.float32))
    log(f"[T2] sigma_8(delta_L) {s8:.4f} vs Abacus band-limited {s8e:.4f}: ratio {s8 / s8e:.4f} -> {'PASS' if t2['passed'] else 'FAIL'}")
    # ---- T3a: evolved REAL-space matter: absolute stats, and P(k) vs the Abacus N-body cube (500^3 at 3.906, NGP)
    dm = m / m.mean() - 1
    sk = float(((dm - dm.mean()) ** 3).mean() / dm.std() ** 3)
    T = onp.load("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_lrg_cube_map/truth_cube.npz")
    tr = 0.5 * (T["h1"] + T["h2"])
    def pk_box(f, box_shape_mpc, edges):
        F = onp.fft.rfftn(f); n = f.shape
        kk = [2 * onp.pi * onp.fft.fftfreq(n[i], box_shape_mpc[i] / n[i]) for i in range(2)] + \
             [2 * onp.pi * onp.fft.rfftfreq(n[2], box_shape_mpc[2] / n[2])]
        kq = onp.sqrt(kk[0][:, None, None] ** 2 + kk[1][None, :, None] ** 2 + kk[2][None, None, :] ** 2)
        w = onp.full(kq.shape, 2.0); w[..., 0] = 1; w[..., -1] = 1
        V = onp.prod(box_shape_mpc); idx = onp.digitize(kq, edges) - 1; ok = (idx >= 0) & (idx < len(edges) - 1)
        P = onp.bincount(idx[ok], (w * onp.abs(F) ** 2)[ok], len(edges) - 1) / onp.maximum(
            onp.bincount(idx[ok], w[ok], len(edges) - 1), 1) * V / f.size ** 2
        return P
    edges = onp.array([0.03, 0.06, 0.1, 0.15, 0.2, 0.3, 0.4])
    # model on the data lattice: 2x2x2 block means of the 1.953 field (both then carry a ~3.9 Mpc/h assignment window)
    mc = m.reshape(shape[0] // 2, 2, shape[1] // 2, 2, shape[2] // 2, 2).mean((1, 3, 5)); mc = mc / mc.mean() - 1
    Pm = pk_box(mc, [shape[0] * DX, shape[1] * DX, shape[2] * DX], edges)
    Pt = pk_box(tr, [500.0, 500.0, 500.0], edges)
    _pf = onp.load("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_Pfull_z05_edges_T3.npy")
    Pt = _pf[2] if onp.allclose(_pf[0], edges[:-1]) else Pt          # the full 2 Gpc/h Abacus box (cube is within 3%)
    t3a = dict(sigma=float(dm.std()), skew=sk, max=float(dm.max()), P_model_over_P_abacus=(Pm / Pt).tolist(),
               edges=edges.tolist())
    okP = bool(onp.all(onp.abs(Pm / Pt - 1) < 0.15))
    t3a["passed"] = bool(okP and sk > 10)
    log(f"[T3a] evolved real-space matter (dx 1.953): sigma {dm.std():.2f} skew {sk:+.1f} max {dm.max():.0f}; "
        f"P_model/P_Abacus (3.9 Mpc/h lattice) at k {edges[:-1]}..: " + " ".join(f"{v:.3f}" for v in Pm / Pt)
        + f" -> {'PASS' if t3a['passed'] else 'FAIL'}")
    # ---- T3b: Kaiser -- redshift-space (O_1 channel) / real-space matter monopole at low k vs 1 + 2f/3 + f^2/5
    # the redshift-space matter channel: the ladder's matter channel is LAST (LH_TRACER_MATTER); HEFT's is O_1, FIRST
    # (channels / split mode; its last channel is O_lap, mean ~ 0, which made the ratio ~1e16 -- 2026-10-15)
    ms = G[0] if getattr(LH, "HEFT", False) else G[n_ch - 1]; ms = ms / ms.mean() - 1
    f_ = float(dj.cosmo.Dplusda(SO.A_SNAP) * SO.A_SNAP / dj.cosmo.Dplus(SO.A_SNAP))
    ek = onp.array([0.02, 0.04, 0.07, 0.1])
    box = [shape[0] * DX, shape[1] * DX, shape[2] * DX]
    rat = pk_box(ms, box, ek) / pk_box(dm, box, ek)
    kai = 1 + 2 * f_ / 3 + f_ ** 2 / 5
    # judged in the 0.04-0.07 shell: the slab's lowest shell (k < 0.04) samples mu anisotropically (thin z), so its
    # monopole is not the isotropic Kaiser average (recorded as a gate-design correction, SNAPSHOT_HALO_MAP.md)
    t3b = dict(f=f_, kaiser=kai, ratio=rat.tolist(), edges=ek.tolist(), passed=bool(abs(rat[1] / kai - 1) < 0.05))
    log(f"[T3b] RSD: P_s/P_r monopole at k {ek[:-1]}..: " + " ".join(f"{v:.3f}" for v in rat)
        + f" vs Kaiser {kai:.3f} (f = {f_:.3f}) -> {'PASS' if t3b['passed'] else 'FAIL'}")
    res = dict(overrides={k: v for k, v in info.items() if k != "quijote"}, T2=t2, T3a=t3a, T3b=t3b,
               passed=bool(t2["passed"] and t3a["passed"] and t3b["passed"]))
    json.dump(res, open(RES_DIR / f"gate_snapshot_T2T3_forward{os.environ.get('SN_DIAG', '')}.json", "w"), indent=1)
    log(f"[T2/T3] GATE {'PASS' if res['passed'] else 'FAIL'}")


def galaxies():
    """T6 (user: 'check the galaxy density agreement on matched ICs, we care more about this than matter'): the
    calibrated production halo model's galaxy field vs the Abacus LRG field at the TRUE ICs of the held-out small boxes
    (z = 0.5, 500 Mpc/h, dx = 1.953, redshift space). Per k: r(model, data), the model / data signal power (data shot
    noise removed with the CIC-aliased shot spectrum), the transfer P_x / P_data,signal, and P_err / P_shot."""
    Z = Path(os.environ.get("SN_ZDIR", "/pscratch/sd/c/cjacobus/hyppm_runs/abacus_tracer_val_z0p5"))
    cal = json.load(open(RES_DIR / os.environ.get("SN_CAL", "tracer_calib_abacus_lrg.json")))
    TGT = os.environ.get("SN_TARGET", "T_lrg")
    LEV = list(range(4, 14))
    names = [f"C{l}_cen" for l in LEV] + [f"C{l}_sat" for l in LEV] + ["O_1_rsd"]
    c, Ntot = onp.asarray(cal["c_cal"]), float(cal["Ntot"])
    n, BOX = 256, 500.0; dx = BOX / n
    k1 = 2 * onp.pi * onp.fft.fftfreq(n, dx); k3 = 2 * onp.pi * onp.fft.rfftfreq(n, dx)
    km = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2)
    w = onp.full(km.shape, 2.0); w[..., 0] = 1; w[..., -1] = 1
    s2 = lambda k: onp.sin(0.5 * k * dx) ** 2
    cic = (1 - 2 / 3 * s2(k1))[:, None, None] * (1 - 2 / 3 * s2(k1))[None, :, None] * (1 - 2 / 3 * s2(k3))[None, None, :]
    edges = onp.array([0.0126, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6])
    idx = onp.digitize(km, edges) - 1; ok = (idx >= 0) & (idx < len(edges) - 1)
    agg = lambda a: onp.bincount(idx[ok], (w * a)[ok], len(edges) - 1)
    acc = {k: onp.zeros(len(edges) - 1) for k in ("mm", "dd", "md", "shot", "ee")}
    for ph in cal["test"]:
        z = onp.load(Z / f"ph{ph}.npz")
        mdl = sum(ci * z[nm].astype(onp.float64) for ci, nm in zip(c, names)) / Ntot - 1.0
        T = z[TGT].astype(onp.float64); Ng = T.sum(); dat = T / T.mean() - 1.0
        M_, D_ = onp.fft.rfftn(mdl), onp.fft.rfftn(dat)
        acc["mm"] += agg(onp.abs(M_) ** 2); acc["dd"] += agg(onp.abs(D_) ** 2); acc["md"] += agg((M_ * onp.conj(D_)).real)
        acc["ee"] += agg(onp.abs(M_ - D_) ** 2)
        acc["shot"] += agg(cic * (n ** 6 / Ng))             # |FFT|^2 of the data's Poisson noise (CIC-aliased)
    # NO noise model: LRG haloes (centrals only) are SUB-Poisson (halo exclusion) -- a Poisson subtraction over-subtracts
    # (first version gave r > 1). C = P_md / P_mm is 1 in expectation if data = model + noise uncorrelated with the model;
    # r_raw includes the data's own noise; P_err / P_Poisson bounds model error + data noise together.
    Cx = acc["md"] / acc["mm"]
    r = acc["md"] / onp.sqrt(acc["mm"] * acc["dd"])
    pe = acc["ee"] / acc["shot"]
    kc = onp.sqrt(edges[1:] * edges[:-1])
    for i, k in enumerate(kc):
        log(f"[T6] k {k:.3f}: C = P_md / P_mm {Cx[i]:.3f}  r_raw(model, data incl. its noise) {r[i]:.3f}  "
            f"P_err / P_Poisson {pe[i]:.3f}")
    band = (kc > 0.1) & (kc <= 0.4)
    res = dict(gate="T6 galaxy field on matched (true) ICs, held-out boxes", boxes=cal["test"], k=kc.tolist(),
               C_cross_over_model=Cx.tolist(), r_raw=r.tolist(), Perr_over_Ppoisson=pe.tolist(),
               note="C = P_md/P_mm (1 = model amplitude matches the data's deterministic part; noise-model free)",
               passed=bool(onp.all(onp.abs(Cx[kc <= 0.3] - 1) < 0.10)))
    json.dump(res, open(RES_DIR / f"gate_snapshot_T6_galaxies{os.environ.get('SN_GATE_SUFFIX', '')}.json", "w"), indent=1)
    log(f"[T6] GATE {'PASS' if res['passed'] else 'FAIL'} (C within 10% of 1 to k = 0.3); "
        f"P_err/P_shot at 0.1-0.4: {acc['ee'][band].sum() / acc['shot'][band].sum():.3f}")


def ab():
    """A/B on IDENTICAL ICs (diagnosis of T3a): one 250 Mpc/h periodic chunk (LH_NCH=1, LH_NZ=1) through the PRODUCTION
    mosaic forward vs the same delta_L through the validated periodic run_no_split_at_s (s = 8, CIC; the forward the
    tracer calibration used), both in Abacus cosmology at a = 2/3. Matter P ratio and r per k."""
    os.environ["LH_IC"] = "fftfree"
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from hyppm.lightcone import snapshot_overrides as SO
    SO.apply()
    from hyppm.lightcone import lightcone_hmc_mosaic as LH
    from hyppm.ic import fftfree_ic_chunked as FIC
    from hyppm.lightcone import shard as SH
    from hyppm.inference import heft_common as hc
    from hyppm import hyperbolic
    from hyppm.ic.local_2lpt import fft_2lpt_psi1
    from hyppm.inference.heft_rsd_forward import build_q_grid
    from hyppm.paint import deposit_plain
    from hyppm.run_no_split_smooth import run_no_split_at_s
    C, B = 128, 32
    shape = (LH.NCH * C, LH.NCH * C, LH.NZA * C)
    assert shape == (C, C, C), shape
    Mdl = LH.build(C, B, 0, frame=SH.SlabFrame(shape, 0, shape[0], FIC.E1 + FIC.HF))
    if LH.NDEV > 1:                                      # the driver's CPU default; with ONE device it breaks shard_map
        jax.config.update("jax_default_device", jax.local_devices(backend="cpu")[0])
    DX = LH.DX; BOX = C * DX
    eps = onp.random.default_rng(77).standard_normal(shape).astype(onp.float32)
    dL = onp.asarray(Mdl["ics"](eps)[0], onp.float64)
    m_lh = onp.asarray(Mdl["forward"](eps)[1], onp.float64)
    jax.config.update("jax_default_device", jax.devices()[0])
    cosmo = hc.build_cosmo()
    q = build_q_grid(C, BOX).reshape(-1, 3)
    psi1 = fft_2lpt_psi1(jnp.asarray(dL), BOX).reshape(-1, 3)
    tau = float(hyperbolic.critical_damping(1.0, 2 * 2 * onp.pi / BOX))
    res = {}
    for s_ in (8, 16):
        out = run_no_split_at_s(cosmo, q, psi1, 0.0, BOX, C, hc.A_INI, SO.A_SNAP, s_, cs=1.0, tau=tau, dtype_num=64,
                                worder=2, n_max=s_)
        x = (onp.asarray(out["pos"]) % BOX)
        m_ref = onp.asarray(deposit_plain(jnp.asarray(x), jnp.ones((len(x), 1)), C, BOX, worder=2), onp.float64)
        res[s_] = m_ref
    edges = onp.array([0.03, 0.06, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8])
    def P(a, b):
        A, Bf = onp.fft.rfftn(a), onp.fft.rfftn(b)
        k1 = 2 * onp.pi * onp.fft.fftfreq(C, DX); k3 = 2 * onp.pi * onp.fft.rfftfreq(C, DX)
        km = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2)
        w = onp.full(km.shape, 2.0); w[..., 0] = 1; w[..., -1] = 1
        idx = onp.digitize(km, edges) - 1; ok = (idx >= 0) & (idx < len(edges) - 1)
        return onp.bincount(idx[ok], (w * (A * onp.conj(Bf)).real)[ok], len(edges) - 1)
    d = lambda f: f / f.mean() - 1
    a = d(m_lh)
    out = dict(edges=edges.tolist())
    for s_, mr in res.items():
        b = d(mr)
        ratio = P(a, a) / P(b, b); r = P(a, b) / onp.sqrt(P(a, a) * P(b, b))
        out[f"vs_run_no_split_s{s_}"] = dict(P_ratio=ratio.tolist(), r=r.tolist())
        log(f"[AB] production mosaic / run_no_split(s={s_}) matter P at k {edges[:-1]}..: " + " ".join(f"{v:.3f}" for v in ratio)
            + " | r " + " ".join(f"{v:.3f}" for v in r))
    b8, b16 = d(res[8]), d(res[16])
    log("[AB] run_no_split s=16 / s=8 P: " + " ".join(f"{v:.3f}" for v in P(b16, b16) / P(b8, b8)))
    json.dump(out, open(RES_DIR / "gate_snapshot_T3_AB_diagnosis.json", "w"), indent=1)


if __name__ == "__main__":
    {"tracer": tracer, "fwd": fwd, "ab": ab, "galaxies": galaxies}[sys.argv[1]]()
