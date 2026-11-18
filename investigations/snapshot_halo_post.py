"""Post-processing for the snapshot halo-model MAP (SNAPSHOT_HALO_MAP.md): fields, the 4-panel Wiener comparison
(ATLAS Visualizations.ipynb format), r(k)/T(k), and the 6-panel movie with ABACUS truth in the target panels.

    python snapshot_halo_post.py fields TAG     (GPU, env /pscratch/sd/c/cjacobus/snap_env.sh) -> final realisation fields
    python snapshot_halo_post.py figure TAG     (CPU) 4-panel (rho/rhobar black-red and delta versions) + r(k)/T(k)
    python snapshot_halo_post.py movie TAG      (CPU) six-panel frames with Abacus truth, rendered by the production renderer

Coordinates: driver (x, y, z) = Abacus (x, z, y); driver node i sits at (box origin) + i dx, the box origin being the
ATLAS cube origin - 125 Mpc/h in Abacus x and z and the cube centre - 125 Mpc/h in Abacus y (snapshot_halo_map.py).
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as onp

RUNS = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
ATL = "/pscratch/sd/c/cjacobus/atlas/cg_wiener"
RESDIR = Path(__file__).resolve().parents[1] / "results"
FIG = Path(__file__).resolve().parents[1] / "figures"; FIG.mkdir(exist_ok=True)   # figures here, data in results/ (user, 2026-10-23)
DX, DXC, M0 = 1000.0 / 512, 2000.0 / 512, 64           # model dx, ATLAS dx, cube offset in nodes (125 Mpc/h)
SN_OUTP = os.environ.get("SN_OUTP", "/pscratch/sd/c/cjacobus/snapshot_lrg_cluster_3x3x1")      # the sample's data files
ATL_ROOT = os.environ.get("SN_ATLAS_ROOT", f"{ATL}/nbody_box_rsd")                              # its ATLAS Wiener products
SAMPLE_NOTE = os.environ.get("SN_NOTE", r"LRG at $z = 0.5$, $\bar n = 3.02\times10^{-4}\,h^3\mathrm{Mpc}^{-3}$; Wiener $b = 2.12$, $\beta = 0.36$; MAP: production halo model")
META = json.load(open(SN_OUTP + "_meta.json"))
log = lambda *a: print(*a, flush=True)


def fields(tag):
    os.environ["LH_IC"] = "fftfree"
    import jax
    jax.config.update("jax_enable_x64", True)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from hyppm.lightcone import snapshot_overrides as SO
    SO.apply()
    from hyppm.lightcone import lightcone_hmc_mosaic as LH
    from hyppm.ic import fftfree_ic_chunked as FIC
    from hyppm.lightcone import shard as SH
    C, B = 128, 32
    shape = (LH.NCH * C, LH.NCH * C, LH.NZA * C)
    Mdl = LH.build(C, B, 0, frame=SH.SlabFrame(shape, 0, shape[0], FIC.e1_for(B, LH.M.GHOST) + FIC.HF))   # halo grows with the open tile (CH_GHOST)
    jax.config.update("jax_default_device", jax.local_devices(backend="cpu")[0])
    sd = RUNS / f"lightcone_map_sharded_{tag}" / "state"
    st = json.load(open(sd / "it_r0.json"))
    e = onp.load(sd / f"state_r0_p{st['p']}.npy").astype(onp.float32)
    if os.environ.get("LA_TRACER_C_HOLD"):
        # the run's HELD coefficients (7.47 fix): the plain forward paints with the module's reference c0, which for the
        # collapse ladder is NOT the held c -- apply the held c to the channels exactly as the driver does
        Gc, m = Mdl["forward"](e, channels=True)[:2]
        cv = onp.array([float(v) for v in os.environ["LA_TRACER_C_HOLD"].split(",")])
        g = onp.tensordot(cv, onp.asarray(Gc, onp.float64), axes=1).astype(onp.float32); m = onp.asarray(m, onp.float32)
        log(f"[fields] galaxies painted with the held c ({len(cv)} channels)")
    else:
        g, m = (onp.asarray(v, onp.float32) for v in Mdl["forward"](e)[:2])
    dL = onp.asarray(Mdl["ics"](e)[0], onp.float32)
    out = RUNS / f"snapshot_post_{tag}"; out.mkdir(exist_ok=True)
    onp.savez(out / "final_fields.npz", m=m, g=g, dL=dL, it=st["it"])
    log(f"[fields] iteration {st['it']}: matter mean {m.mean():.3f}, sigma(delta) {(m / m.mean() - 1).std():.2f} -> {out}")


def truefwd(tag):
    """Matched ICs in the PRODUCTION chain: invert the FFT-free IC map (linear eps -> delta_L, its k-response K(k)
    measured from a draw: K = <dL eps*> / <|eps|^2> per |k| shell) on the Abacus TRUE delta_L (576^3 ICs; prior draw
    above k = 0.905) cut to the slab, check the round trip, and forward it: the production halo model's galaxies at the
    true ICs vs the LRG data in the footprint (C = P_md / P_mm, r_raw), and the forward(true IC) matter for the
    standing ceiling figure. The slab is periodic across its 250 Mpc/h thickness; the true field is not (the cut's faces)."""
    os.environ["LH_IC"] = "fftfree"
    import jax
    jax.config.update("jax_enable_x64", True)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from hyppm.lightcone import snapshot_overrides as SO
    SO.apply()
    from hyppm.lightcone import lightcone_hmc_mosaic as LH
    from hyppm.ic import fftfree_ic_chunked as FIC
    from hyppm.lightcone import shard as SH
    C, B = 128, 32
    shape = (LH.NCH * C, LH.NCH * C, LH.NZA * C)
    Mdl = LH.build(C, B, 0, frame=SH.SlabFrame(shape, 0, shape[0], FIC.e1_for(B, LH.M.GHOST) + FIC.HF))   # halo grows with the open tile (CH_GHOST)
    jax.config.update("jax_default_device", jax.local_devices(backend="cpu")[0])
    k1 = 2 * onp.pi * onp.fft.fftfreq(shape[0], DX); k3 = 2 * onp.pi * onp.fft.rfftfreq(shape[2], DX)
    km = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2)
    eb = onp.geomspace(km[km > 0].min() * 0.999, km.max() * 1.001, 60); ib = onp.clip(onp.digitize(km, eb) - 1, 0, 58)
    num = onp.zeros(59); den = onp.zeros(59)
    for sd in (11, 12):
        e = onp.random.default_rng(sd).standard_normal(shape).astype(onp.float32)
        d = onp.asarray(Mdl["ics"](e)[0], onp.float64)
        Eh, Dh = onp.fft.rfftn(e), onp.fft.rfftn(d)
        num += onp.bincount(ib.ravel(), (Dh * Eh.conj()).real.ravel(), 59); den += onp.bincount(ib.ravel(), (onp.abs(Eh) ** 2).ravel(), 59)
    Kb = num / onp.maximum(den, 1e-30)
    cen = onp.sqrt(eb[1:] * eb[:-1]); Kk = onp.interp(km, cen, Kb)
    sup = onp.load(RUNS / "abacus_lrg_cube_map_f2/dL_super_true.npy", mmap_mode="r")
    dt = onp.asarray(sup[64:448, 192:320, 64:448], onp.float64).transpose(0, 2, 1)      # (Abacus x, z, y) = driver
    et = onp.fft.irfftn(onp.where(km > 0, onp.fft.rfftn(dt) / onp.where(Kk > 0, Kk, 1.0), 0.0), s=shape).astype(onp.float32)
    d_back = onp.asarray(Mdl["ics"](et)[0], onp.float64)
    rt = float(onp.corrcoef(d_back.ravel(), dt.ravel())[0, 1])
    log(f"[truefwd] IC round trip: corr(FFT-free(eps_true), Abacus delta_L) = {rt:.5f}, std ratio {d_back.std() / dt.std():.4f}; "
        f"eps_true std {et.std():.3f} (prior 1)")
    out = Mdl["forward"](et, channels=True)
    G, m = onp.asarray(out[0], onp.float64), onp.asarray(out[1], onp.float64)
    lg = [l for l in open(Path(__file__).resolve().parents[1] / f"results/snap-map-{tag}.out") if "holding calibrated theta" in l][0]
    cvecs = {"U-shaped theta (run)": onp.array([float(v) for v in lg.split("-> c")[1].split()])}
    alt = RESDIR / "tracer_calib_abacus_lrg_a2le0.json"
    if alt.exists():
        cvecs["monotone theta (a2<=0)"] = onp.asarray(json.load(open(alt))["c"])
    od = RUNS / f"snapshot_post_{tag}"; od.mkdir(exist_ok=True)
    onp.savez(od / "truefwd_fields.npz", m=m.astype(onp.float32), G=G.astype(onp.float32), dL=dt.astype(onp.float32))
    res = dict(ic_roundtrip_corr=rt)
    for lab, cvec in cvecs.items():
        res[lab] = _truefwd_score(onp.tensordot(cvec, G, axes=1), lab)
    json.dump(res, open(RESDIR / "gate_snapshot_T7_galaxies_trueIC_production.json", "w"), indent=1)


def dat_mean_lam():
    dat = onp.load(SN_OUTP + "_data.npy")[M0:M0 + 256, M0:M0 + 256, :]
    return float(dat.mean()) * 3.019e-4 * DX ** 3      # mean count per voxel in the footprint


def _truefwd_score(g, lab):
    from scipy.ndimage import gaussian_filter
    dat = onp.load(SN_OUTP + "_data.npy").astype(onp.float64)
    sl = (slice(M0, M0 + 256), slice(M0, M0 + 256), slice(None))
    gm = g[sl] / g[sl].mean() - 1; dd = dat[sl] / dat[sl].mean() - 1
    box = (500.0, 500.0, 250.0); n = gm.shape
    kk = [2 * onp.pi * onp.fft.fftfreq(n[i], box[i] / n[i]) for i in range(2)] + [2 * onp.pi * onp.fft.rfftfreq(n[2], box[2] / n[2])]
    kq = onp.sqrt(kk[0][:, None, None] ** 2 + kk[1][None, :, None] ** 2 + kk[2][None, None, :] ** 2)
    w = onp.full(kq.shape, 2.0); w[..., 0] = 1; w[..., -1] = 1
    edges = onp.array([0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5])
    idx = onp.digitize(kq, edges) - 1; ok = (idx >= 0) & (idx < len(edges) - 1)
    agg = lambda a: onp.bincount(idx[ok], (w * a)[ok], len(edges) - 1)
    Gh, Dd = onp.fft.rfftn(gm), onp.fft.rfftn(dd)
    Pmm, Pdd, Pmd = agg(onp.abs(Gh) ** 2), agg(onp.abs(Dd) ** 2), agg((Gh * Dd.conj()).real)
    Cx, rr = Pmd / Pmm, Pmd / onp.sqrt(Pmm * Pdd)
    kc = onp.sqrt(edges[1:] * edges[:-1])
    for i, k in enumerate(kc):
        log(f"[truefwd] {lab}: galaxies at the TRUE ICs vs LRG data (footprint): k {k:.3f}  C = P_md/P_mm {Cx[i]:.3f}  r_raw {rr[i]:.3f}")
    # the counts around the big cluster at the cube's right edge (driver ~ (600, 380), whole slab thickness), and the
    # density-binned table (model / data <1 + delta_g> vs the model's own true-IC matter at 7.8 Mpc/h)
    gs = gaussian_filter(gm, 4.0, mode="wrap"); ds_ = gaussian_filter(dd, 4.0, mode="wrap")
    mt = onp.load(RUNS / f"snapshot_post_snap_lrg_cluster/truefwd_fields.npz")["m"][sl].astype(onp.float64)
    ms = gaussian_filter(mt / mt.mean() - 1, 4.0, mode="wrap")
    rows = []
    for lo, hi in ((-1, 0), (0, 1), (1, 3), (3, 6), (6, 1e9)):
        kk_ = (ms >= lo) & (ms < hi)
        if kk_.sum() >= 50:
            rows.append(dict(lo=lo, hi=hi, n=int(kk_.sum()), ratio=float((1 + gs[kk_].mean()) / (1 + ds_[kk_].mean()))))
    lam = 3.019e-4 * DX ** 3
    cx, cy = int(round(600 / DX)) - M0, int(round(380 / DX)) - M0
    rad = int(round(40 / DX))
    reg = (slice(max(cx - rad, 0), cx + rad), slice(cy - rad, cy + rad), slice(None))
    n_dat = float(((dd[reg] + 1) * dat_mean_lam()).sum()); n_mod = float(((gm[reg] + 1) * dat_mean_lam()).sum())
    log(f"[truefwd] {lab}: density table " + "  ".join(f"[{r['lo']:g},{r['hi']:g}) {r['ratio']:.2f} (n {r['n']})" for r in rows)
        + f" | galaxies in the (80 Mpc/h)^2 x 250 box at the right-edge cluster: data {n_dat:.0f}, model {n_mod:.0f}")
    return dict(k=kc.tolist(), C=Cx.tolist(), r_raw=rr.tolist(), density_table=rows, cluster_box_counts=dict(data=n_dat, model=n_mod))


def cube_coarse(f):
    """model nodes -> the ATLAS 3.906 voxels of the cube region in the slab: per axis the (1/4, 1/2, 1/4) average of
    nodes 2j + 64 + (0, 1, 2) (voxel j spans [j, j + 1) x 3.906 from the cube corner; nodes sit at i dx from the box
    origin, 64 nodes before the corner). Driver z covers the slab only (Abacus y)."""
    w = onp.array([0.25, 0.5, 0.25])
    def ax(a, axis, start, n):
        idx = start + 2 * onp.arange(n)
        return sum(wi * onp.take(a, (idx + o) % a.shape[axis], axis=axis) for o, wi in zip((0, 1, 2), w))
    a = ax(f, 0, M0, 128)
    a = ax(a, 1, M0, 128)
    a = ax(a, 2, 0, f.shape[2] // 2 - 1)
    return a                                              # (Abacus x 128, Abacus z 128, Abacus y 63)


def figure(tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = RUNS / f"snapshot_post_{tag}"
    F = onp.load(out / "final_fields.npz")
    m = F["m"].astype(onp.float64); dm = m / m.mean() - 1
    # ---- the figure layer: ATLAS cube layer 64 in Abacus y = slab nodes 64, 65 (positions 250.0, 251.95 from y0 ...)
    iz = int(round((META["origin_abacus_shifted"][2] * 0 + (CUBE_Y_LAYER_POS() - META["slab_y0_abacus"])) / DX))
    lay = dm[M0:M0 + 256, M0:M0 + 256, iz:iz + 2].mean(-1)            # (Abacus x, Abacus z), native 1.953
    # ---- the notebook's own figure function (same as abacus_lrg_cube_map.figure)
    nb = json.load(open("/global/homes/c/cjacobus/ATLAS/Visualizations.ipynb"))
    src = "".join(nb["cells"][1]["source"])
    src = src[:src.index('print(f"cube origin')]
    note = SAMPLE_NOTE
    i0 = src.index("        note = ("); i1 = src.index("fig.text(0.5, (NOTE_H / 2)")
    src = src[:i0] + f"        note = {note!r}\n        " + src[i1:]
    FPm = dict(onp.load(f"{ATL_ROOT}/lrg_z0.500_maps_cluster.npz"))
    FPm["map"] = lay
    for cm in ("rho", "delta"):
        s2 = src
        if cm == "rho":
            s2 = s2.replace("ticks=[-1, 0, 1, 10, 100])", "ticks=[0.1, 1, 10, 100])")
            s2 = s2.replace("cb.set_ticklabels(['-1', '0', '1', '10', '100'])", "cb.set_ticklabels(['0.1', '1', '10', '100'])")
            for a_, b_ in (("color='k', lw=2.6", "color='w', lw=2.6"), ("color='k', zorder=5)", "color='w', zorder=5)"),
                           ("color='k', lw=1.6, zorder=6", "color='w', lw=1.6, zorder=6"),
                           ("color='k', lw=1.0, zorder=6", "color='w', lw=1.0, zorder=6"),
                           ("for sp in axz.spines.values():\n                sp.set_edgecolor('k')",
                            "for sp in axz.spines.values():\n                sp.set_edgecolor('w')")):
                assert a_ in s2, a_
                s2 = s2.replace(a_, b_)
        cwd = os.getcwd(); os.chdir("/global/homes/c/cjacobus/ATLAS")
        g = {}; exec(compile(s2, "Visualizations.ipynb[1]", "exec"), g); os.chdir(cwd)
        P = dict(FPm)
        if cm == "rho":
            from matplotlib.colors import LogNorm
            from hyppm.balance_cmaps import balance_red
            g["fp_delta_cmap_norm"] = lambda ncolors=512, vmax=100: (balance_red().reversed().to_mpl(), LogNorm(0.1, 100.0))
            for k_ in ("particles", "delta_g_s", "wf_sup", "map"):
                P[k_] = onp.clip(1.0 + P[k_], 0.1, None)
            titles = (r"N-body Target $\rho_m/\bar\rho$", r"Galaxy Density $n_g/\bar n$", r"Wiener Solution $1+\hat{\delta}_g$",
                      r"MAP Solution $\hat\rho_m/\bar\rho$")
            cbt = r"Density $\rho/\bar\rho$"
        else:
            titles = (r"N-body Target $\delta_m$", r"Galaxy Density $\delta_g$", r"Wiener Solution $\hat{\delta}_g$",
                      r"MAP Solution $\hat{\delta}_m$")
            cbt = r"Over-density $\delta$"
        sv = str(FIG / f"snapshot_halo_wiener_vs_map_{tag}_2x2{'_rho' if cm == 'rho' else ''}.png")
        g["plot_fullpage_2x2_zoom"](P, target="wf_sup", solve="map", titles=titles, save=sv, cb_title=cbt)
        # the STANDING ceiling figure (CLAUDE.md): the production forward of the TRUE ICs in place of the galaxies
        tf = RUNS / "snapshot_post_snap_lrg_cluster/truefwd_fields.npz"
        if tf.exists():
            mt = onp.load(tf)["m"].astype(onp.float64); mt = mt / mt.mean() - 1
            lt = mt[M0:M0 + 256, M0:M0 + 256, iz:iz + 2].mean(-1)
            Pc = dict(P); Pc["delta_g_s"] = onp.clip(1.0 + lt, 0.1, None) if cm == "rho" else lt
            t2 = (r"Forward of True ICs $\rho_m/\bar\rho$" if cm == "rho" else r"Forward of True ICs $\delta_m$")
            g["plot_fullpage_2x2_zoom"](Pc, target="wf_sup", solve="map", titles=(titles[0], t2, titles[2], titles[3]),
                                        save=sv.replace("_wiener_vs_map_", "_truthfwd_wiener_map_"), cb_title=cbt)
    # ---- r(k) / T(k) on the cube region inside the slab (Abacus y layers 32..94), against the same region of the truth
    mc = cube_coarse(dm)                                   # (x, z, y) on the ATLAS voxels
    ylo = int(round((META["slab_y0_abacus"] - (CUBE_O_Y())) / DXC))   # = 32
    T = onp.load(RUNS / "abacus_lrg_cube_map/truth_cube.npz")
    tr1, tr2 = (T[k][:, ylo:ylo + mc.shape[2], :].transpose(0, 2, 1) for k in ("h1", "h2"))
    W = onp.load(os.environ.get("SN_WF3D", str(RUNS / "abacus_lrg_cube_map/atlas_wf_cluster_3d.npz")))
    wf = W["wf"][:, ylo:ylo + mc.shape[2], :].transpose(0, 2, 1)
    box = (128 * DXC, 128 * DXC, mc.shape[2] * DXC)
    edges = onp.array([0.013, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.65, 0.8])
    def P_(a, b):
        A, Bf = onp.fft.rfftn(a), onp.fft.rfftn(b); n = a.shape
        kk = [2 * onp.pi * onp.fft.fftfreq(n[i], box[i] / n[i]) for i in range(2)] + [2 * onp.pi * onp.fft.rfftfreq(n[2], box[2] / n[2])]
        km = onp.sqrt(kk[0][:, None, None] ** 2 + kk[1][None, :, None] ** 2 + kk[2][None, None, :] ** 2)
        w = onp.full(km.shape, 2.0); w[..., 0] = 1; w[..., -1] = 1
        idx = onp.digitize(km, edges) - 1; ok = (idx >= 0) & (idx < len(edges) - 1)
        return onp.bincount(idx[ok], (w * (A * onp.conj(Bf)).real)[ok], len(edges) - 1)
    Ptt = P_(tr1, tr2)
    rec = dict(k=onp.sqrt(edges[1:] * edges[:-1]).tolist())
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    curves = [("Wiener (as solved)", wf, "#2166ac", "-"), ("MAP realisation (halo model)", mc, "#b2182b", "-")]
    tf = RUNS / "snapshot_post_snap_lrg_cluster/truefwd_fields.npz"
    if tf.exists():
        mt = onp.load(tf)["m"].astype(onp.float64)
        curves.append(("forward(true IC), production model", cube_coarse(mt / mt.mean() - 1), "0.4", ":"))
    for nm, f, col, ls in curves:
        Pff = P_(f, f); Pft = 0.5 * (P_(f, tr1) + P_(f, tr2))
        r, Tk = Pft / onp.sqrt(Pff * Ptt), Pft / Ptt
        rec[nm] = dict(r=r.tolist(), T=Tk.tolist())
        ax[0].plot(rec["k"], r, color=col, ls=ls, lw=2, label=nm); ax[1].plot(rec["k"], Tk, color=col, ls=ls, lw=2, label=nm)
        log(f"[rk] {nm:30s} r " + " ".join(f"{v:.3f}" for v in r))
    # the model's own resolution limit (gate T3a: a prior draw's evolved matter power / the Abacus N-body's): the transfer
    # a phase-perfect model field would show -- the expected suppression the user asked to account for
    gT = json.load(open(RESDIR / "gate_snapshot_T2T3_forward.json"))["T3a"]
    eT = onp.asarray(gT["edges"]); kT = onp.sqrt(eT[1:] * eT[:-1])
    lim = onp.sqrt(onp.asarray(gT["P_model_over_P_abacus"]))
    ax[1].plot(kT, lim, color="0.4", ls=":", lw=2, label=r"model resolution limit $\sqrt{P_{\rm model}/P_{\rm N\text{-}body}}$")
    ax[1].legend(fontsize=9)
    rec["model_resolution_limit"] = dict(k=kT.tolist(), T=lim.tolist())
    for a, yl in zip(ax, (r"$r(k)$ with the N-body $\delta_m$", r"$P_\times/P_{\rm truth}$")):
        a.set_xscale("log"); a.set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$"); a.set_ylabel(yl); a.axhline(1, color="k", lw=0.6); a.grid(alpha=0.3)
    ax[0].set_ylim(0, 1.02); ax[1].set_ylim(0, 1.3); ax[0].legend()
    fig.suptitle("Same LRG data (cube region inside the 250 Mpc/h slab), scored against the Abacus N-body truth")
    fig.tight_layout(); fig.savefig(FIG / f"snapshot_halo_wiener_vs_map_{tag}_rk.png", dpi=150)
    json.dump(rec, open(RESDIR / f"snapshot_halo_wiener_vs_map_{tag}_rk.json", "w"), indent=1)


def CUBE_O_Y():
    return 433 * DXC


def CUBE_Y_LAYER_POS():
    return (433 + 64) * DXC                               # the figure's layer (cube y layer 64), Abacus shifted coords


def movie(tag):
    from scipy.ndimage import gaussian_filter
    src = RUNS / f"ms_msl_movie_{tag}"
    dst = RUNS / f"ms_msl_movie_{tag}_abacustruth"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    z = dict(onp.load(dst / "frames.npz", allow_pickle=True))
    ds = 2
    # truth IC: Abacus delta_L (576^3 ICs, prior draw above k = 0.905) on the 512/Gpc super-box, cut to the slab
    sup = onp.load(RUNS / "abacus_lrg_cube_map_f2/dL_super_true.npy", mmap_mode="r")   # (Abacus x, y, z), cube at 128
    iz = 64
    ylo = 128 + 64                                        # slab y0 = cube corner + 125 Mpc/h = super-box node 192
    sl = onp.asarray(sup[64:448, ylo + iz - 2: ylo + iz + 3, 64:448], onp.float32).mean(1)   # (Abacus x, Abacus z)
    z["six_truth_ic"] = sl.reshape(192, ds, 192, ds).mean((1, 3)).astype(onp.float32)
    # truth DM: the Abacus A-subsample particle layer (1 Mpc/h pixels, one 3.906 Mpc/h layer), binned to the model dx
    Pl = onp.load(f"{ATL}/nbody_box_rsd/particles_layer497_z0.500.npz")
    img = Pl["img"].astype(onp.float64); img = img / img.mean()
    x0 = META["origin_abacus_shifted"][0]; zz0 = META["origin_abacus_shifted"][1]
    ex = x0 + DX * onp.arange(385) - 0.5 * DX; ez = zz0 + DX * onp.arange(385) - 0.5 * DX
    u = (onp.arange(img.shape[0]) + 0.5) * 1.0; w = (onp.arange(img.shape[1]) + 0.5) * 1.0
    iu = onp.digitize(u, ex) - 1; iw = onp.digitize(w, ez) - 1
    okx, okz = (iu >= 0) & (iu < 384), (iw >= 0) & (iw < 384)
    sub = img[onp.ix_(okx, okz)]; bu, bw = iu[okx], iw[okz]
    dmt = onp.zeros((384, 384)); cnt = onp.zeros((384, 384))
    onp.add.at(dmt, (bu[:, None].repeat(len(bw), 1), bw[None, :].repeat(len(bu), 0)), sub)
    onp.add.at(cnt, (bu[:, None].repeat(len(bw), 1), bw[None, :].repeat(len(bu), 0)), 1.0)
    dmt = dmt / onp.maximum(cnt, 1)
    z["six_truth_dm"] = dmt.reshape(192, ds, 192, ds).mean((1, 3)).astype(onp.float32)
    onp.savez_compressed(dst / "frames.npz", **z)
    mask = onp.zeros((384, 384), onp.float32); mask[M0:M0 + 256, M0:M0 + 256] = 1.0
    mp = RUNS / f"snapshot_post_{tag}"; mp.mkdir(exist_ok=True)
    onp.save(mp / "footprint_slice.npy", gaussian_filter(mask, 1.0))
    env = dict(os.environ, SIX_CONTOUR=str(mp / "footprint_slice.npy"),
               SIX_SET='ROW_LABELS = ["ABACUS / DATA", "MAP"];GAL_TARGET = "data"', JAX_PLATFORMS="cpu")
    subprocess.run([sys.executable, "anneal_six_panel_render.py", str(dst), "movie"], env=env, check=True,
                   cwd=str(Path(__file__).resolve().parent))


def stoch(tag):
    """Round 2 (SNAPSHOT_HALO_MAP.md): the MODEL-ERROR variance s(k) for LA_STOCH_MAP, measured at the TRUE ICs in the
    run's own geometry (LH_NZ) and conventions -- the production forward of the Abacus true ICs (truefwd's inversion of the
    FFT-free IC map) with the held coefficients (SN_CHOLD), residual against the data whitened by the driver's own noise
    (sig2 = gbar / (n_bar dx^3), gbar the footprint mean, LA_GBAR_FLAT), its power per driver shell in units of the noise
    per mode: s(k) = P_resid / noise - 1. Also saves the true-IC fields (the standing ceiling) and C / r_raw."""
    os.environ["LH_IC"] = "fftfree"
    import jax
    jax.config.update("jax_enable_x64", True)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from hyppm.lightcone import snapshot_overrides as SO
    SO.apply()
    from hyppm.lightcone import lightcone_hmc_mosaic as LH
    from hyppm.ic import fftfree_ic_chunked as FIC
    from hyppm.lightcone import shard as SH
    C, B = 128, 32
    shape = (LH.NCH * C, LH.NCH * C, LH.NZA * C)
    Mdl = LH.build(C, B, 0, frame=SH.SlabFrame(shape, 0, shape[0], FIC.e1_for(B, LH.M.GHOST) + FIC.HF))   # halo grows with the open tile (CH_GHOST)
    jax.config.update("jax_default_device", jax.local_devices(backend="cpu")[0])
    k1 = 2 * onp.pi * onp.fft.fftfreq(shape[0], DX); k3 = 2 * onp.pi * onp.fft.rfftfreq(shape[2], DX)
    km = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2)
    eb = onp.geomspace(km[km > 0].min() * 0.999, km.max() * 1.001, 60); ib = onp.clip(onp.digitize(km, eb) - 1, 0, 58)
    num = onp.zeros(59); den = onp.zeros(59)
    for sd in (11, 12):
        e = onp.random.default_rng(sd).standard_normal(shape).astype(onp.float32)
        d = onp.asarray(Mdl["ics"](e)[0], onp.float64)
        Eh, Dh = onp.fft.rfftn(e), onp.fft.rfftn(d)
        num += onp.bincount(ib.ravel(), (Dh * Eh.conj()).real.ravel(), 59); den += onp.bincount(ib.ravel(), (onp.abs(Eh) ** 2).ravel(), 59)
    Kb = num / onp.maximum(den, 1e-30)
    cen = onp.sqrt(eb[1:] * eb[:-1]); Kk = onp.interp(km, cen, Kb)
    sup = onp.load(RUNS / "abacus_lrg_cube_map_f2/dL_super_true.npy", mmap_mode="r")      # (Abacus x, y, z), cube at 128
    y0n = int(round((META["slab_y0_abacus"] - CUBE_O_Y()) / DX)) + 128                    # super-box node of driver z = 0
    x0n = 128 - META.get("cube_node_offset", 64)                                          # 7.47 crop: the cube's node offset
    dt = onp.asarray(sup[x0n:x0n + shape[0], y0n:y0n + shape[2], x0n:x0n + shape[1]], onp.float64).transpose(0, 2, 1)
    et = onp.fft.irfftn(onp.where(km > 0, onp.fft.rfftn(dt) / onp.where(Kk > 0, Kk, 1.0), 0.0), s=shape).astype(onp.float32)
    d_back = onp.asarray(Mdl["ics"](et)[0], onp.float64)
    rt = float(onp.corrcoef(d_back.ravel(), dt.ravel())[0, 1])
    log(f"[stoch] IC round trip corr {rt:.5f}, std ratio {d_back.std() / dt.std():.4f}; eps_true std {et.std():.3f}")
    out = Mdl["forward"](et, channels=True)
    G, m = onp.asarray(out[0], onp.float64), onp.asarray(out[1], onp.float64)
    dat = onp.load(SN_OUTP + "_data.npy").astype(onp.float64)
    nbar = onp.load(SN_OUTP + "_nbar.npy").astype(onp.float64)
    mask = nbar > 0
    if os.environ.get("SN_THETA_HOLD"):
        # REALISTIC_HALO_MODEL.md 7.48 (opt-in): the collapse tracer's held hod theta -> c through the DRIVER's own map
        # (lightcone_map_sharded hod_shares / c_hod), with the channel means measured in the footprint at the TRUE ICs;
        # the total mean (c . gch = Ntot) is then the gbar the run is held at (LA_GBAR_FIX / SN_GBAR).
        th = onp.array([float(v) for v in os.environ["SN_THETA_HOLD"].split(",")])
        c0 = onp.asarray(LH.TRACER_C0, onp.float64); nb = (len(c0) - 1) // 2
        gch = onp.array([float(G[i][mask].mean()) for i in range(G.shape[0])])
        Ntot = float(c0 @ gch); n0 = c0 * gch / Ntot
        R = onp.concatenate([n0[:nb] + n0[nb:2 * nb], n0[-1:]]); xl = onp.linspace(-1.0, 1.0, nb)
        u = onp.concatenate([R[:nb] * onp.exp(th[0] * xl + th[1] * xl ** 2), [R[-1] * onp.exp(th[4])]]); W = u / u.sum()
        f = 1.0 / (1.0 + onp.exp(-(th[2] + onp.exp(th[3]) * xl)))
        cvec = Ntot * onp.concatenate([W[:nb] * (1 - f), W[:nb] * f, W[-1:]]) / gch
        log(f"[stoch] theta {th.tolist()} -> c {','.join(f'{v:.6f}' for v in cvec)}; Ntot (gbar) {Ntot:.6f}")
        os.environ.setdefault("SN_GBAR", repr(Ntot))
    else:
        cvec = onp.array([float(v) for v in os.environ["SN_CHOLD"].split(",")])
    g = onp.tensordot(cvec, G, axes=1)
    # the DRIVER's gbar (its calibration draws' footprint mean, logged as "gbar(r)"; SN_GBAR) -- not the true-IC mean: the
    # cluster cube is overdense (true-IC mean 0.845 vs the draws' 0.786), and the driver whitens AND scales the data by it
    gbar = float(os.environ.get("SN_GBAR", 0)) or float(g[mask].mean())
    winv = onp.where(mask, 1.0 / onp.sqrt(gbar / onp.maximum(nbar * DX ** 3, 1e-30)), 0.0)
    h = onp.fft.rfftn(winv * (g - gbar * dat) * mask)
    wH = onp.full(km.shape, 2.0); wH[..., 0] = 1; wH[..., -1] = 1
    NE = onp.array([0.0251, 0.0578, 0.0933, 0.1327, 0.18, 0.25, 0.3049, 0.40, 0.50, 0.60, 0.7014])
    nb_ = onp.digitize(km, NE) - 1
    n_obs = float(mask.sum())
    # signal-to-noise context: the data's own whitened power, and C / r_raw of model vs data in the footprint
    hd = onp.fft.rfftn(winv * gbar * (dat - 1.0) * mask); hm = onp.fft.rfftn(winv * (g - gbar) * mask)
    rows = []
    for i in range(len(NE) - 1):
        mk = nb_ == i; nm = float(wH[mk].sum())
        Pr = float((wH * onp.abs(h) ** 2)[mk].sum()) / nm / n_obs
        Pd = float((wH * onp.abs(hd) ** 2)[mk].sum()) / nm / n_obs
        Pm = float((wH * onp.abs(hm) ** 2)[mk].sum()) / nm / n_obs
        X = float((wH * (hm * hd.conj()).real)[mk].sum()) / nm / n_obs
        rows.append(dict(k_lo=float(NE[i]), k_hi=float(NE[i + 1]), P_resid_over_noise=Pr, P_stoch_over_noise=Pr - 1.0,
                         P_data_over_noise=Pd, P_model_over_noise=Pm, C_md_over_mm=X / Pm, r_raw=X / onp.sqrt(Pm * Pd)))
        log(f"[stoch] k {NE[i]:.3f}-{NE[i + 1]:.3f}: P_resid/noise {Pr:6.3f} -> s {Pr - 1:+.3f} | P_data/noise {Pd:6.3f} "
            f"P_model/noise {Pm:6.3f} | C {X / Pm:.3f} r_raw {X / onp.sqrt(Pm * Pd):.3f}")
    # the MAP holds only the modes up to its band cap (LA_KFINAL 0.4); above it the iterate carries a prior draw, which
    # adds stochastic power to the band-limited galaxy field (REALISTIC_HALO_MODEL 7.15-7.16). The variance the MAP's
    # likelihood should carry is the residual with the TRUE modes <= k_s and PRIOR DRAWS above, averaged over draws.
    ks = float(os.environ.get("SN_STOCH_KS", 0.4)); nd = int(os.environ.get("SN_STOCH_N", 3))
    Et = onp.fft.rfftn(et)
    acc = onp.zeros(len(NE) - 1)
    for d_ in range(nd):
        En = onp.fft.rfftn(onp.random.default_rng(9100 + d_).standard_normal(shape))
        ed = onp.fft.irfftn(onp.where(km <= ks, Et, En), s=shape, axes=(0, 1, 2)).astype(onp.float32)
        gd = onp.tensordot(cvec, onp.asarray(Mdl["forward"](ed, channels=True)[0], onp.float64), axes=1)
        hdr = onp.fft.rfftn(winv * (gd - gbar * dat) * mask)
        for i in range(len(NE) - 1):
            mk = nb_ == i
            acc[i] += float((wH * onp.abs(hdr) ** 2)[mk].sum()) / float(wH[mk].sum()) / n_obs / nd
        log(f"[stoch] small-scale redraw {d_ + 1}/{nd} done")
    for i, rw in enumerate(rows):
        rw["P_resid_true_over_noise"] = rw["P_resid_over_noise"]
        rw["P_resid_redraw_over_noise"] = float(acc[i])
        rw["P_stoch_over_noise"] = float(acc[i]) - 1.0          # what LA_STOCH_MAP reads: var = noise (1 + s)
        log(f"[stoch] k {rw['k_lo']:.3f}-{rw['k_hi']:.3f}: residual / noise: true ICs {rw['P_resid_over_noise']:.3f}, "
            f"true <= {ks} + prior draws above {acc[i]:.3f} -> s {acc[i] - 1:+.3f}")
    json.dump(dict(source="production forward of the Abacus TRUE ICs vs the data (SNAPSHOT_HALO_MAP.md Round 2); s = residual "
                          f"with true modes <= {ks} and prior draws above ({nd} draws) / noise - 1", geometry=list(shape),
                   ic_roundtrip_corr=rt, gbar=gbar, c_hold=cvec.tolist(), k_s=ks, n_draws=nd, rows=rows),
              open(RESDIR / f"tracer_stoch_{tag}.json", "w"), indent=1)
    od = RUNS / f"snapshot_post_{tag}"; od.mkdir(exist_ok=True)
    onp.savez(od / "truefwd_fields.npz", m=m.astype(onp.float32), g=g.astype(onp.float32), dL=dt.astype(onp.float32))
    log(f"[stoch] -> {RESDIR / f'tracer_stoch_{tag}.json'}, true-IC fields -> {od}")


def figure2(tags):
    """Round 2 (SNAPSHOT_HALO_MAP.md): the MAP realisation AND the posterior mean (the average of the evolved matter of the
    main run and its LA_BRANCH realisations: TAGS = main,branch1,...; each needs `fields`) in the ATLAS 2x2 format -- (a)
    N-body / Wiener / MAP realisation / posterior mean, (b) the standing ceiling figure N-body / forward(true IC) / Wiener /
    posterior mean -- and r(k) / T(k) on the cube region of the box: Wiener, each realisation, the mean of N, the implied
    many-draw mean r_mean = r_real / sqrt(r(real_i, real_j)) and the production forward of the true ICs (SN_TRUEFWD)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tags = tags.split(",")
    lab = tags[0]
    ms = []
    for t in tags:
        m = onp.load(RUNS / f"snapshot_post_{t}" / "final_fields.npz")["m"].astype(onp.float64)
        ms.append(m / m.mean() - 1)
    mbar = sum(ms) / len(ms)
    nz = ms[0].shape[2]
    full = nz * DX > 500.0
    iz = int(round((CUBE_Y_LAYER_POS() - META["slab_y0_abacus"]) / DX))
    layer = lambda f: f[M0:M0 + 256, M0:M0 + 256, iz:iz + 2].mean(-1)
    tf = Path(os.environ.get("SN_TRUEFWD", str(RUNS / "snapshot_post_snap_lrg_3x3x3_trueIC/truefwd_fields.npz")))
    mt = onp.load(tf)["m"].astype(onp.float64); mt = mt / mt.mean() - 1
    nb = json.load(open("/global/homes/c/cjacobus/ATLAS/Visualizations.ipynb"))
    src = "".join(nb["cells"][1]["source"])
    src = src[:src.index('print(f"cube origin')]
    i0 = src.index("        note = ("); i1 = src.index("fig.text(0.5, (NOTE_H / 2)")
    note = SAMPLE_NOTE.replace("MAP: production halo model", f"MAP: halo model, mean of {len(ms)}")
    src = src[:i0] + f"        note = {note!r}\n        " + src[i1:]
    FPm = dict(onp.load(f"{ATL_ROOT}/lrg_z0.500_maps_cluster.npz"))
    for cm in ("rho", "delta"):
        s2 = src
        if cm == "rho":
            s2 = s2.replace("ticks=[-1, 0, 1, 10, 100])", "ticks=[0.1, 1, 10, 100])")
            s2 = s2.replace("cb.set_ticklabels(['-1', '0', '1', '10', '100'])", "cb.set_ticklabels(['0.1', '1', '10', '100'])")
            for a_, b_ in (("color='k', lw=2.6", "color='w', lw=2.6"), ("color='k', zorder=5)", "color='w', zorder=5)"),
                           ("color='k', lw=1.6, zorder=6", "color='w', lw=1.6, zorder=6"),
                           ("color='k', lw=1.0, zorder=6", "color='w', lw=1.0, zorder=6"),
                           ("for sp in axz.spines.values():\n                sp.set_edgecolor('k')",
                            "for sp in axz.spines.values():\n                sp.set_edgecolor('w')")):
                assert a_ in s2, a_
                s2 = s2.replace(a_, b_)
        cwd = os.getcwd(); os.chdir("/global/homes/c/cjacobus/ATLAS")
        g = {}; exec(compile(s2, "Visualizations.ipynb[1]", "exec"), g); os.chdir(cwd)
        tr = (lambda a: onp.clip(1.0 + a, 0.1, None)) if cm == "rho" else (lambda a: a)
        P = dict(FPm)
        P["particles"] = tr(P["particles"])
        P["wiener"] = tr(P["wf_sup"]); P["real"] = tr(layer(ms[0])); P["mean"] = tr(layer(mbar)); P["tfwd"] = tr(layer(mt))
        if cm == "rho":
            from matplotlib.colors import LogNorm
            from hyppm.balance_cmaps import balance_red
            g["fp_delta_cmap_norm"] = lambda ncolors=512, vmax=100: (balance_red().reversed().to_mpl(), LogNorm(0.1, 100.0))
            T_ = dict(nb=r"N-body Target $\rho_m/\bar\rho$", wf=r"Wiener Solution $1+\hat{\delta}_g$",
                      re=r"MAP Realisation $\hat\rho_m/\bar\rho$", me=r"Posterior Mean $\langle\rho_m\rangle/\bar\rho$",
                      tf=r"Forward of True ICs $\rho_m/\bar\rho$")
            cbt = r"Density $\rho/\bar\rho$"
        else:
            T_ = dict(nb=r"N-body Target $\delta_m$", wf=r"Wiener Solution $\hat{\delta}_g$", re=r"MAP Realisation $\hat{\delta}_m$",
                      me=r"Posterior Mean $\langle\delta_m\rangle$", tf=r"Forward of True ICs $\delta_m$")
            cbt = r"Over-density $\delta$"
        suf = "_rho" if cm == "rho" else ""
        Pa = dict(P); Pa["delta_g_s"] = P["wiener"]
        g["plot_fullpage_2x2_zoom"](Pa, target="real", solve="mean", titles=(T_["nb"], T_["wf"], T_["re"], T_["me"]),
                                    save=str(FIG / f"snapshot_halo_r2_wiener_map_mean_{lab}_2x2{suf}.png"), cb_title=cbt)
        Pb = dict(P); Pb["delta_g_s"] = P["tfwd"]
        g["plot_fullpage_2x2_zoom"](Pb, target="wiener", solve="mean", titles=(T_["nb"], T_["tf"], T_["wf"], T_["me"]),
                                    save=str(FIG / f"snapshot_halo_r2_truthfwd_wiener_mean_{lab}_2x2{suf}.png"), cb_title=cbt)
    # ---- r(k) / T(k) on the cube region (the whole cube when the box holds it; else the slab's part)
    def coarse(f):
        w = onp.array([0.25, 0.5, 0.25])
        def ax(a, axis, start, n):
            idx = start + 2 * onp.arange(n)
            return sum(wi * onp.take(a, (idx + o) % a.shape[axis], axis=axis) for o, wi in zip((0, 1, 2), w))
        a = ax(ax(f, 0, M0, 128), 1, M0, 128)
        return ax(a, 2, M0, 128) if full else ax(a, 2, 0, f.shape[2] // 2 - 1)
    cs = [coarse(f) for f in ms]
    cbar = sum(cs) / len(cs)
    ylo = 0 if full else int(round((META["slab_y0_abacus"] - CUBE_O_Y()) / DXC))
    T = onp.load(RUNS / "abacus_lrg_cube_map/truth_cube.npz")
    tr1, tr2 = (T[k][:, ylo:ylo + cs[0].shape[2], :].transpose(0, 2, 1) for k in ("h1", "h2"))
    W = onp.load(os.environ.get("SN_WF3D", str(RUNS / "abacus_lrg_cube_map/atlas_wf_cluster_3d.npz")))
    wf = W["wf"][:, ylo:ylo + cs[0].shape[2], :].transpose(0, 2, 1)
    box = (128 * DXC, 128 * DXC, cs[0].shape[2] * DXC)
    edges = onp.array([0.013, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.65, 0.8])
    def P_(a, b):
        A, Bf = onp.fft.rfftn(a), onp.fft.rfftn(b); n = a.shape
        kk = [2 * onp.pi * onp.fft.fftfreq(n[i], box[i] / n[i]) for i in range(2)] + [2 * onp.pi * onp.fft.rfftfreq(n[2], box[2] / n[2])]
        km = onp.sqrt(kk[0][:, None, None] ** 2 + kk[1][None, :, None] ** 2 + kk[2][None, None, :] ** 2)
        w = onp.full(km.shape, 2.0); w[..., 0] = 1; w[..., -1] = 1
        idx = onp.digitize(km, edges) - 1; ok = (idx >= 0) & (idx < len(edges) - 1)
        return onp.bincount(idx[ok], (w * (A * onp.conj(Bf)).real)[ok], len(edges) - 1)
    Ptt = P_(tr1, tr2)
    kc = onp.sqrt(edges[1:] * edges[:-1])
    rec = dict(k=kc.tolist(), tags=tags, region="whole cube" if full else "cube part inside the slab")
    def score(f):
        Pff = P_(f, f); Pft = 0.5 * (P_(f, tr1) + P_(f, tr2))
        return Pft / onp.sqrt(Pff * Ptt), Pft / Ptt
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.8))
    curves = [("Wiener (ATLAS, as solved)", wf, "#2166ac", "-", 2.2),
              (f"posterior mean of {len(cs)} MAP realisations", cbar, "#b2182b", "-", 2.6),
              ("forward(true IC), production model", coarse(mt), "0.35", ":", 2.2)]
    for i, c_ in enumerate(cs):
        curves.append((f"MAP realisation {i}" if i else "MAP realisation 0 (main run)", c_, "#f4a582", "--", 1.0))
    rs = []
    for nm, f, col, ls, lw in curves:
        r, Tk = score(f)
        rec[nm] = dict(r=r.tolist(), T=Tk.tolist())
        if nm.startswith("MAP realisation"):
            rs.append(r)
        ax[0].plot(kc, r, color=col, ls=ls, lw=lw, label=nm if (not nm.startswith("MAP realisation") or nm.endswith("(main run)")) else None)
        ax[1].plot(kc, Tk, color=col, ls=ls, lw=lw)
        log(f"[rk2] {nm:42s} r " + " ".join(f"{v:.3f}" for v in r))
    if len(cs) >= 2:
        rij = [score_pair for score_pair in
               (P_(cs[i], cs[j]) / onp.sqrt(P_(cs[i], cs[i]) * P_(cs[j], cs[j])) for i in range(len(cs)) for j in range(i + 1, len(cs)))]
        rr = onp.mean(rij, axis=0)
        imp = onp.mean(rs, axis=0) / onp.sqrt(onp.clip(rr, 1e-6, None))
        rec["r_between_realisations"] = rr.tolist(); rec["implied_many_draw_mean_r"] = imp.tolist()
        ax[0].plot(kc, onp.clip(imp, 0, 1.02), color="#b2182b", ls="-.", lw=1.8, label=r"implied $N\to\infty$ mean $\bar r_{\rm real}/\sqrt{r_{ij}}$")
        log("[rk2] r between realisations          " + " ".join(f"{v:.3f}" for v in rr))
        log("[rk2] implied many-draw mean r        " + " ".join(f"{v:.3f}" for v in imp))
    if full:
        # like-for-like with ROUND 1: the same region (the cube's central 250 Mpc/h in Abacus y = voxels 32..94)
        sl = (slice(None), slice(None), slice(32, 95))
        box_s = (128 * DXC, 128 * DXC, 63 * DXC)
        def P_s(a, b_):
            A, Bf = onp.fft.rfftn(a[sl]), onp.fft.rfftn(b_[sl]); n = a[sl].shape
            kk = [2 * onp.pi * onp.fft.fftfreq(n[i], box_s[i] / n[i]) for i in range(2)] + [2 * onp.pi * onp.fft.rfftfreq(n[2], box_s[2] / n[2])]
            km_ = onp.sqrt(kk[0][:, None, None] ** 2 + kk[1][None, :, None] ** 2 + kk[2][None, None, :] ** 2)
            w = onp.full(km_.shape, 2.0); w[..., 0] = 1; w[..., -1] = 1
            idx = onp.digitize(km_, edges) - 1; ok = (idx >= 0) & (idx < len(edges) - 1)
            return onp.bincount(idx[ok], (w * (A * onp.conj(Bf)).real)[ok], len(edges) - 1)
        Ptt_s = P_s(tr1, tr2)
        rec["slab_region"] = {}
        for nm, f in (("Wiener", wf), ("posterior mean", cbar), ("MAP realisation 0", cs[0]), ("forward(true IC)", coarse(mt))):
            r_ = 0.5 * (P_s(f, tr1) + P_s(f, tr2)) / onp.sqrt(P_s(f, f) * Ptt_s)
            rec["slab_region"][nm] = r_.tolist()
            log(f"[rk2] SLAB REGION (round-1 footing) {nm:22s} r " + " ".join(f"{v:.3f}" for v in r_))
    gT = json.load(open(RESDIR / "gate_snapshot_T2T3_forward.json"))["T3a"]
    eT = onp.asarray(gT["edges"])
    ax[1].plot(onp.sqrt(eT[1:] * eT[:-1]), onp.sqrt(onp.asarray(gT["P_model_over_P_abacus"])), color="0.6", ls=":", lw=1.5,
               label=r"model resolution limit $\sqrt{P_{\rm model}/P_{\rm N\text{-}body}}$")
    ax[1].legend(fontsize=9)
    for a, yl in zip(ax, (r"$r(k)$ with the N-body $\delta_m$", r"$P_\times/P_{\rm truth}$")):
        a.set_xscale("log"); a.set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$"); a.set_ylabel(yl); a.axhline(1, color="k", lw=0.6); a.grid(alpha=0.3)
    ax[0].set_ylim(0, 1.02); ax[1].set_ylim(0, 1.3); ax[0].legend(fontsize=9)
    fig.suptitle(f"Same LRG data ({rec['region']}), scored against the Abacus N-body truth")
    fig.tight_layout(); fig.savefig(FIG / f"snapshot_halo_r2_rk_{lab}.png", dpi=150)
    json.dump(rec, open(RESDIR / f"snapshot_halo_r2_rk_{lab}.json", "w"), indent=1)


def diag(tags):
    """Round 3 diagnosis (SNAPSHOT_HALO_MAP.md): is the MAP OPTIMISATION- or INFORMATION-limited? The MAP objective's
    likelihood term (driver whitening: SN_GBAR, held c SN_CHOLD, LA_STOCH_NOISE weights, band smoothstep(0.4, 6)^2) and its
    per-shell residual, at each MAP endpoint (TAGS) and at the TRUE ICs (alone, and with prior draws above k = 0.4), plus
    the zero-centred prior 0.5 |eps|^2 and the in-footprint eps power per shell. Saves results/snapshot_r3_diag.json."""
    os.environ["LH_IC"] = "fftfree"
    import jax
    jax.config.update("jax_enable_x64", True)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from hyppm.lightcone import snapshot_overrides as SO
    SO.apply()
    from hyppm.lightcone import lightcone_hmc_mosaic as LH
    from hyppm.ic import fftfree_ic_chunked as FIC
    from hyppm.lightcone import shard as SH
    from hyppm.inference.heft_p3_1_map_improve import smoothstep_taper
    C, B = 128, 32
    shape = (LH.NCH * C, LH.NCH * C, LH.NZA * C)
    Mdl = LH.build(C, B, 0, frame=SH.SlabFrame(shape, 0, shape[0], FIC.e1_for(B, LH.M.GHOST) + FIC.HF))   # halo grows with the open tile (CH_GHOST)
    jax.config.update("jax_default_device", jax.local_devices(backend="cpu")[0])
    k1 = 2 * onp.pi * onp.fft.fftfreq(shape[0], DX); k3 = 2 * onp.pi * onp.fft.rfftfreq(shape[2], DX)
    km = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2)
    wH = onp.full(km.shape, 2.0); wH[..., 0] = 1; wH[..., -1] = 1
    # true eps (as in stoch)
    eb = onp.geomspace(km[km > 0].min() * 0.999, km.max() * 1.001, 60); ib = onp.clip(onp.digitize(km, eb) - 1, 0, 58)
    num = onp.zeros(59); den = onp.zeros(59)
    for sd in (11, 12):
        e = onp.random.default_rng(sd).standard_normal(shape).astype(onp.float32)
        d = onp.asarray(Mdl["ics"](e)[0], onp.float64)
        Eh, Dh = onp.fft.rfftn(e), onp.fft.rfftn(d)
        num += onp.bincount(ib.ravel(), (Dh * Eh.conj()).real.ravel(), 59); den += onp.bincount(ib.ravel(), (onp.abs(Eh) ** 2).ravel(), 59)
    Kk = onp.interp(km, onp.sqrt(eb[1:] * eb[:-1]), num / onp.maximum(den, 1e-30))
    sup = onp.load(RUNS / "abacus_lrg_cube_map_f2/dL_super_true.npy", mmap_mode="r")
    y0n = int(round((META["slab_y0_abacus"] - CUBE_O_Y()) / DX)) + 128
    x0n = 128 - META.get("cube_node_offset", 64)                                          # 7.47 crop: the cube's node offset
    dt = onp.asarray(sup[x0n:x0n + shape[0], y0n:y0n + shape[2], x0n:x0n + shape[1]], onp.float64).transpose(0, 2, 1)
    Et = onp.where(km > 0, onp.fft.rfftn(dt) / onp.where(Kk > 0, Kk, 1.0), 0.0)
    et = onp.fft.irfftn(Et, s=shape, axes=(0, 1, 2)).astype(onp.float32)
    En = onp.fft.rfftn(onp.random.default_rng(9100).standard_normal(shape))
    et_rd = onp.fft.irfftn(onp.where(km <= 0.4, Et, En), s=shape, axes=(0, 1, 2)).astype(onp.float32)
    cvec = onp.array([float(v) for v in os.environ["SN_CHOLD"].split(",")])
    dat = onp.load(SN_OUTP + "_data.npy").astype(onp.float64)
    nbar = onp.load(SN_OUTP + "_nbar.npy").astype(onp.float64)
    mask = nbar > 0; n_obs = float(mask.sum())
    gbar = float(os.environ.get("SN_GBAR", 0.786))
    winv = onp.where(mask, 1.0 / onp.sqrt(gbar / onp.maximum(nbar * DX ** 3, 1e-30)), 0.0)
    Dh = onp.fft.rfftn(winv * gbar * dat)
    rows_ = json.load(open(os.environ["LA_STOCH_NOISE"]))["rows"]
    kcs = onp.array([onp.sqrt(r_["k_lo"] * r_["k_hi"]) for r_ in rows_]); svs = onp.array([max(r_["P_stoch_over_noise"], -0.9) for r_ in rows_])
    inv = onp.where(km > 0, 1.0 / (1.0 + onp.interp(onp.log(onp.clip(km, kcs[0], kcs[-1])), onp.log(kcs), svs)), 1.0)
    Wb = smoothstep_taper(km, 0.4, 6.0) ** 2
    N = float(onp.prod(shape))
    NE = onp.array([0.0084, 0.0251, 0.0578, 0.0933, 0.1327, 0.18, 0.25, 0.3049, 0.40, 0.50, 0.60, 0.7014])
    nb_ = onp.digitize(km, NE) - 1
    states = {}
    for t in tags.split(","):
        sd_ = RUNS / f"lightcone_map_sharded_{t}" / "state"; st_ = json.load(open(sd_ / "it_r0.json"))
        states[t] = onp.load(sd_ / f"state_r0_p{st_['p']}.npy").astype(onp.float32)
    states["TRUTH"] = et; states["TRUTH<=0.4 + draw above"] = et_rd
    if os.environ.get("SN_DIAG_SWAP", "0") == "1":
        # which IC modes does the MAP use to fit the noise? its own modes <= k_s with the ones above replaced
        t0_ = tags.split(",")[0]
        E0 = onp.fft.rfftn(states[t0_])
        for ks_ in (0.4, 0.25):
            states[f"MAP <= {ks_} + fresh draw above"] = onp.fft.irfftn(onp.where(km <= ks_, E0, En), s=shape, axes=(0, 1, 2)).astype(onp.float32)
        states["MAP <= 0.4 + TRUE above"] = onp.fft.irfftn(onp.where(km <= 0.4, E0, Et), s=shape, axes=(0, 1, 2)).astype(onp.float32)
        for t_ in list(states):
            if t_ in tags.split(",") or t_ == "TRUTH":
                del states[t_]
        states["TRUTH<=0.8 + draw above"] = onp.fft.irfftn(onp.where(km <= 0.8, Et, En), s=shape, axes=(0, 1, 2)).astype(onp.float32)
        onp.save(RUNS / "snapshot_r3_truth_eps_le0p8.npy", states["TRUTH<=0.8 + draw above"])
    E_t = onp.fft.rfftn(et)
    out = {}
    for nm, e in states.items():
        G = onp.asarray(Mdl["forward"](e, channels=True)[0], onp.float64)
        g = onp.tensordot(cvec, G, axes=1); del G
        Rr = onp.fft.rfftn(winv * g) - Dh
        lik = 0.5 / N * float((wH * Wb * inv * onp.abs(Rr) ** 2).sum())
        Ee = onp.fft.rfftn(e)
        rows = []
        for i in range(len(NE) - 1):
            mk = nb_ == i; nm_ = float(wH[mk].sum())
            Pr = float((wH * onp.abs(Rr) ** 2)[mk].sum()) / nm_ / n_obs
            Pe = float((wH * onp.abs(Ee) ** 2)[mk].sum()) / nm_ / N
            re_ = float((wH * (Ee * E_t.conj()).real)[mk].sum()) / onp.sqrt(float((wH * onp.abs(Ee) ** 2)[mk].sum()) * float((wH * onp.abs(E_t) ** 2)[mk].sum()))
            rows.append(dict(k_lo=float(NE[i]), k_hi=float(NE[i + 1]), resid_over_noise=Pr, eps_power=Pe, r_eps_truth=re_))
        out[nm] = dict(lik=lik, prior0=0.5 * float((e.astype(onp.float64) ** 2).sum()), rows=rows)
        log(f"[diag] {nm:26s} lik {lik:10.1f}  0.5|eps|^2 - N/2 {out[nm]['prior0'] - N / 2:+10.1f}")
        log("        resid/noise " + " ".join(f"{r_['resid_over_noise']:.3f}" for r_ in rows))
        log("        eps power   " + " ".join(f"{r_['eps_power']:.3f}" for r_ in rows))
        log("        r(eps,true) " + " ".join(f"{r_['r_eps_truth']:+.3f}" for r_ in rows))
    log("        shells " + " ".join(f"{v:.3f}" for v in NE))
    json.dump(dict(shells=NE.tolist(), gbar=gbar, results=out), open(RESDIR / f"snapshot_r3_diag{'_swap' if os.environ.get('SN_DIAG_SWAP') == '1' else ''}.json", "w"), indent=1)


def compare(tags):
    """REALISTIC_HALO_MODEL.md 7.22: two MAPs on the SAME data side by side -- TAGS = a,b (each needs `fields`), labels from
    SN_CMP_LABELS ("collapse tracer,local HEFT"). The ATLAS 2x2 (N-body / Wiener / MAP a / MAP b, rho and delta) and r(k) /
    T(k) of both against the Abacus N-body truth on the cube region, with the Wiener and the forward of the true ICs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ta, tb = tags.split(",")
    la, lb = os.environ.get("SN_CMP_LABELS", "collapse tracer,local HEFT").split(",")
    ms = []
    for t in (ta, tb):
        m = onp.load(RUNS / f"snapshot_post_{t}" / "final_fields.npz")["m"].astype(onp.float64)
        ms.append(m / m.mean() - 1)
    nz = ms[0].shape[2]
    full = nz * DX > 500.0
    iz = int(round((CUBE_Y_LAYER_POS() - META["slab_y0_abacus"]) / DX))
    layer = lambda f: f[M0:M0 + 256, M0:M0 + 256, iz:iz + 2].mean(-1)
    tf = Path(os.environ.get("SN_TRUEFWD", str(RUNS / "snapshot_post_snap_lrg_3x3x3_trueIC/truefwd_fields.npz")))
    mt = onp.load(tf)["m"].astype(onp.float64); mt = mt / mt.mean() - 1
    nb = json.load(open("/global/homes/c/cjacobus/ATLAS/Visualizations.ipynb"))
    src = "".join(nb["cells"][1]["source"])
    src = src[:src.index('print(f"cube origin')]
    i0 = src.index("        note = ("); i1 = src.index("fig.text(0.5, (NOTE_H / 2)")
    note = SAMPLE_NOTE.split("; MAP:")[0] + f"; MAP realisations: {la} vs {lb}, same data, same runbook method"
    src = src[:i0] + f"        note = {note!r}\n        " + src[i1:]
    FPm = dict(onp.load(f"{ATL_ROOT}/lrg_z0.500_maps_cluster.npz"))
    for cm in ("rho", "delta"):
        s2 = src
        if cm == "rho":
            s2 = s2.replace("ticks=[-1, 0, 1, 10, 100])", "ticks=[0.1, 1, 10, 100])")
            s2 = s2.replace("cb.set_ticklabels(['-1', '0', '1', '10', '100'])", "cb.set_ticklabels(['0.1', '1', '10', '100'])")
            for a_, b_ in (("color='k', lw=2.6", "color='w', lw=2.6"), ("color='k', zorder=5)", "color='w', zorder=5)"),
                           ("color='k', lw=1.6, zorder=6", "color='w', lw=1.6, zorder=6"),
                           ("color='k', lw=1.0, zorder=6", "color='w', lw=1.0, zorder=6"),
                           ("for sp in axz.spines.values():\n                sp.set_edgecolor('k')",
                            "for sp in axz.spines.values():\n                sp.set_edgecolor('w')")):
                assert a_ in s2, a_
                s2 = s2.replace(a_, b_)
        cwd = os.getcwd(); os.chdir("/global/homes/c/cjacobus/ATLAS")
        g = {}; exec(compile(s2, "Visualizations.ipynb[1]", "exec"), g); os.chdir(cwd)
        tr = (lambda a: onp.clip(1.0 + a, 0.1, None)) if cm == "rho" else (lambda a: a)
        P = dict(FPm)
        P["particles"] = tr(P["particles"])
        P["delta_g_s"] = tr(P["wf_sup"]); P["real"] = tr(layer(ms[0])); P["mean"] = tr(layer(ms[1]))
        if cm == "rho":
            from matplotlib.colors import LogNorm
            from hyppm.balance_cmaps import balance_red
            g["fp_delta_cmap_norm"] = lambda ncolors=512, vmax=100: (balance_red().reversed().to_mpl(), LogNorm(0.1, 100.0))
            ttl = (r"N-body Target $\rho_m/\bar\rho$", r"Wiener Solution $1+\hat{\delta}_g$",
                   f"MAP, {la} " + r"$\hat\rho_m/\bar\rho$", f"MAP, {lb} " + r"$\hat\rho_m/\bar\rho$")
            cbt = r"Density $\rho/\bar\rho$"
        else:
            ttl = (r"N-body Target $\delta_m$", r"Wiener Solution $\hat{\delta}_g$", f"MAP, {la} " + r"$\hat{\delta}_m$",
                   f"MAP, {lb} " + r"$\hat{\delta}_m$")
            cbt = r"Over-density $\delta$"
        suf = "_rho" if cm == "rho" else ""
        g["plot_fullpage_2x2_zoom"](P, target="real", solve="mean", titles=ttl,
                                    save=str(FIG / f"snapshot_halo_compare_{ta}_vs_{tb}_2x2{suf}.png"), cb_title=cbt)
    # ---- r(k) / T(k) on the cube region, both MAPs (figure2's estimator, unchanged)
    def coarse(f):
        w = onp.array([0.25, 0.5, 0.25])
        def ax(a, axis, start, n):
            idx = start + 2 * onp.arange(n)
            return sum(wi * onp.take(a, (idx + o) % a.shape[axis], axis=axis) for o, wi in zip((0, 1, 2), w))
        a = ax(ax(f, 0, M0, 128), 1, M0, 128)
        return ax(a, 2, M0, 128) if full else ax(a, 2, 0, f.shape[2] // 2 - 1)
    cs = [coarse(f) for f in ms]
    ylo = 0 if full else int(round((META["slab_y0_abacus"] - CUBE_O_Y()) / DXC))
    T = onp.load(RUNS / "abacus_lrg_cube_map/truth_cube.npz")
    tr1, tr2 = (T[k][:, ylo:ylo + cs[0].shape[2], :].transpose(0, 2, 1) for k in ("h1", "h2"))
    W = onp.load(os.environ.get("SN_WF3D", str(RUNS / "abacus_lrg_cube_map/atlas_wf_cluster_3d.npz")))
    wf = W["wf"][:, ylo:ylo + cs[0].shape[2], :].transpose(0, 2, 1)
    box = (128 * DXC, 128 * DXC, cs[0].shape[2] * DXC)
    edges = onp.array([0.013, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.65, 0.8])
    def P_(a, b):
        A, Bf = onp.fft.rfftn(a), onp.fft.rfftn(b); n = a.shape
        kk = [2 * onp.pi * onp.fft.fftfreq(n[i], box[i] / n[i]) for i in range(2)] + [2 * onp.pi * onp.fft.rfftfreq(n[2], box[2] / n[2])]
        km = onp.sqrt(kk[0][:, None, None] ** 2 + kk[1][None, :, None] ** 2 + kk[2][None, None, :] ** 2)
        w = onp.full(km.shape, 2.0); w[..., 0] = 1; w[..., -1] = 1
        idx = onp.digitize(km, edges) - 1; ok = (idx >= 0) & (idx < len(edges) - 1)
        return onp.bincount(idx[ok], (w * (A * onp.conj(Bf)).real)[ok], len(edges) - 1)
    Ptt = P_(tr1, tr2)
    kc = onp.sqrt(edges[1:] * edges[:-1])
    rec = dict(k=kc.tolist(), tags=[ta, tb], labels=[la, lb], region="whole cube" if full else "cube part inside the slab")
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.8))
    curves = [("Wiener (ATLAS, as solved)", wf, "#2166ac", "-", 2.2), (f"MAP realisation, {la}", cs[0], "#b2182b", "-", 2.4),
              (f"MAP realisation, {lb}", cs[1], "#e08214", "-", 2.4), ("forward(true IC), production model", coarse(mt), "0.35", ":", 2.2)]
    for nm, f, col, ls, lw in curves:
        Pff = P_(f, f); Pft = 0.5 * (P_(f, tr1) + P_(f, tr2))
        r, Tk = Pft / onp.sqrt(Pff * Ptt), Pft / Ptt
        rec[nm] = dict(r=r.tolist(), T=Tk.tolist())
        ax[0].plot(kc, r, color=col, ls=ls, lw=lw, label=nm); ax[1].plot(kc, Tk, color=col, ls=ls, lw=lw)
        log(f"[cmp] {nm:40s} r " + " ".join(f"{v:.3f}" for v in r) + " | T " + " ".join(f"{v:.2f}" for v in Tk))
    rab = P_(cs[0], cs[1]) / onp.sqrt(P_(cs[0], cs[0]) * P_(cs[1], cs[1]))
    rec["r_between_maps"] = rab.tolist()
    log("[cmp] r between the two MAP realisations " + " ".join(f"{v:.3f}" for v in rab))
    for a, yl in zip(ax, (r"$r(k)$ with the N-body $\delta_m$", r"$P_\times/P_{\rm truth}$")):
        a.set_xscale("log"); a.set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$"); a.set_ylabel(yl); a.axhline(1, color="k", lw=0.6); a.grid(alpha=0.3)
    ax[0].set_ylim(0, 1.02); ax[1].set_ylim(0, 1.3); ax[0].legend(fontsize=9)
    fig.suptitle(f"Same LRG data ({rec['region']}), scored against the Abacus N-body truth: {la} vs {lb}")
    fig.tight_layout(); fig.savefig(FIG / f"snapshot_halo_compare_rk_{ta}_vs_{tb}.png", dpi=150)
    json.dump(rec, open(RESDIR / f"snapshot_halo_compare_rk_{ta}_vs_{tb}.json", "w"), indent=1)


def eps_true(tag):
    """the Abacus TRUE ICs as the driver's white noise (stoch's inversion of the FFT-free IC map, all k), saved for
    LA_DIAG_X -> RUNS/snapshot_<tag>_eps_true.npy; logs the IC round trip (REALISTIC_HALO_MODEL.md 7.23)."""
    os.environ["LH_IC"] = "fftfree"
    import jax
    jax.config.update("jax_enable_x64", True)
    from hyppm.lightcone import snapshot_overrides as SO
    SO.apply()
    from hyppm.lightcone import lightcone_hmc_mosaic as LH
    from hyppm.ic import fftfree_ic_chunked as FIC
    from hyppm.lightcone import shard as SH
    C, B = 128, 32
    shape = (LH.NCH * C, LH.NCH * C, LH.NZA * C)
    Mdl = LH.build(C, B, 0, frame=SH.SlabFrame(shape, 0, shape[0], FIC.e1_for(B, LH.M.GHOST) + FIC.HF))   # halo grows with the open tile (CH_GHOST)
    jax.config.update("jax_default_device", jax.local_devices(backend="cpu")[0])
    k1 = 2 * onp.pi * onp.fft.fftfreq(shape[0], DX); k3 = 2 * onp.pi * onp.fft.rfftfreq(shape[2], DX)
    km = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2)
    eb = onp.geomspace(km[km > 0].min() * 0.999, km.max() * 1.001, 60); ib = onp.clip(onp.digitize(km, eb) - 1, 0, 58)
    num = onp.zeros(59); den = onp.zeros(59)
    for sd in (11, 12):
        e = onp.random.default_rng(sd).standard_normal(shape).astype(onp.float32)
        d = onp.asarray(Mdl["ics"](e)[0], onp.float64)
        Eh, Dh = onp.fft.rfftn(e), onp.fft.rfftn(d)
        num += onp.bincount(ib.ravel(), (Dh * Eh.conj()).real.ravel(), 59); den += onp.bincount(ib.ravel(), (onp.abs(Eh) ** 2).ravel(), 59)
    Kk = onp.interp(km, onp.sqrt(eb[1:] * eb[:-1]), num / onp.maximum(den, 1e-30))
    sup = onp.load(RUNS / "abacus_lrg_cube_map_f2/dL_super_true.npy", mmap_mode="r")
    y0n = int(round((META["slab_y0_abacus"] - CUBE_O_Y()) / DX)) + 128
    x0n = 128 - META.get("cube_node_offset", 64)                                          # 7.47 crop: the cube's node offset
    dt = onp.asarray(sup[x0n:x0n + shape[0], y0n:y0n + shape[2], x0n:x0n + shape[1]], onp.float64).transpose(0, 2, 1)
    et = onp.fft.irfftn(onp.where(km > 0, onp.fft.rfftn(dt) / onp.where(Kk > 0, Kk, 1.0), 0.0), s=shape).astype(onp.float32)
    d_back = onp.asarray(Mdl["ics"](et)[0], onp.float64)
    log(f"[eps_true] IC round trip corr {float(onp.corrcoef(d_back.ravel(), dt.ravel())[0, 1]):.5f}, std ratio "
        f"{d_back.std() / dt.std():.4f}; eps std {et.std():.3f}")
    out = RUNS / f"snapshot_{tag}_eps_true.npy"
    onp.save(out, et)
    log(f"[eps_true] -> {out}")


def bench(tag):
    """REALISTIC_HALO_MODEL.md 7.23: time the production forward and forward + adjoint of the HEFT tracer in this
    process's LH_HEFT_MODE at the run geometry (true ICs, SN_EPS), peak device memory, and save the galaxy field at the
    reference coefficients (for the mode-consistency check)."""
    os.environ["LH_IC"] = "fftfree"
    import time as _t
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    from hyppm.lightcone import snapshot_overrides as SO
    SO.apply()
    from hyppm.lightcone import lightcone_hmc_mosaic as LH
    from hyppm.ic import fftfree_ic_chunked as FIC
    from hyppm.lightcone import shard as SH
    C, B = 128, 32
    shape = (LH.NCH * C, LH.NCH * C, LH.NZA * C)
    Mdl = LH.build(C, B, 0, frame=SH.SlabFrame(shape, 0, shape[0], FIC.e1_for(B, LH.M.GHOST) + FIC.HF))   # halo grows with the open tile (CH_GHOST)
    e = jnp.asarray(onp.load(os.environ["SN_EPS"]).astype(onp.float32))
    rec = dict(mode=getattr(LH, "HEFT_MODE", "ladder"), nchan=int(LH.NCHAN), fog=[float(v) for v in getattr(LH, "HEFT_FOG", [0, 0])])
    for rep in range(2):
        t0 = _t.time(); g, m, cache = Mdl["forward"](e, keep=True, channels=True); jax.block_until_ready(g); t1 = _t.time()
        gc = onp.random.default_rng(1).standard_normal(shape).astype(onp.float32) * 1e-3
        ge = Mdl["grad_through"](e, jnp.asarray(gc), cache, cvec=onp.asarray(LH.TRACER_C0, onp.float32))
        jax.block_until_ready(ge); t2 = _t.time()
        log(f"[bench] mode {rec['mode']} rep {rep}: forward {t1 - t0:.1f}s, adjoint {t2 - t1:.1f}s")
        del cache, ge
    rec.update(forward_s=t1 - t0, adjoint_s=t2 - t1)
    try:
        rec["peak_bytes"] = [int(d.memory_stats().get("peak_bytes_in_use", 0)) for d in jax.local_devices()]
    except Exception:
        pass
    G = onp.asarray(g, onp.float64)
    g_ref = onp.tensordot(onp.asarray(LH.TRACER_C0, onp.float64), G, axes=1) if G.ndim == 4 else G
    od = RUNS / f"snapshot_post_{tag}"; od.mkdir(exist_ok=True)
    onp.save(od / f"bench_g_{rec['mode']}.npy", g_ref.astype(onp.float32))
    json.dump(rec, open(RESDIR / f"heft_bench_{tag}_{rec['mode']}.json", "w"), indent=1)
    log(f"[bench] {rec}")


def rkcmp(tags):
    """REALISTIC_HALO_MODEL.md 7.25: r(k) and T(k) = P_x / P_truth of several MAP realisations (TAGS, each needs `fields`)
    against the Abacus N-body truth on the cube region inside the box -- figure2's estimator, no ATLAS panels (works
    for any sample). Labels from SN_CMP_LABELS; writes results/snapshot_rkcmp_<SN_CMP_NAME>.{png,json}."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tags = tags.split(",")
    labs = os.environ.get("SN_CMP_LABELS", ",".join(tags)).split(",")
    name = os.environ.get("SN_CMP_NAME", "_vs_".join(tags))
    ms = []
    for t in tags:
        m = onp.load(RUNS / f"snapshot_post_{t}" / "final_fields.npz")["m"].astype(onp.float64)
        ms.append(m / m.mean() - 1)
    full = ms[0].shape[2] * DX > 500.0

    def coarse(f):
        w = onp.array([0.25, 0.5, 0.25])
        def ax(a, axis, start, n):
            idx = start + 2 * onp.arange(n)
            return sum(wi * onp.take(a, (idx + o) % a.shape[axis], axis=axis) for o, wi in zip((0, 1, 2), w))
        a = ax(ax(f, 0, M0, 128), 1, M0, 128)
        return ax(a, 2, M0, 128) if full else ax(a, 2, 0, f.shape[2] // 2 - 1)
    cs = [coarse(f) for f in ms]
    ylo = 0 if full else int(round((META["slab_y0_abacus"] - CUBE_O_Y()) / DXC))
    T = onp.load(RUNS / "abacus_lrg_cube_map/truth_cube.npz")
    tr1, tr2 = (T[k][:, ylo:ylo + cs[0].shape[2], :].transpose(0, 2, 1) for k in ("h1", "h2"))
    box = (128 * DXC, 128 * DXC, cs[0].shape[2] * DXC)
    edges = onp.array([0.013, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.65, 0.8])

    def P_(a, b):
        A, Bf = onp.fft.rfftn(a), onp.fft.rfftn(b); n = a.shape
        kk = [2 * onp.pi * onp.fft.fftfreq(n[i], box[i] / n[i]) for i in range(2)] + [2 * onp.pi * onp.fft.rfftfreq(n[2], box[2] / n[2])]
        km = onp.sqrt(kk[0][:, None, None] ** 2 + kk[1][None, :, None] ** 2 + kk[2][None, None, :] ** 2)
        w = onp.full(km.shape, 2.0); w[..., 0] = 1; w[..., -1] = 1
        idx = onp.digitize(km, edges) - 1; ok = (idx >= 0) & (idx < len(edges) - 1)
        return onp.bincount(idx[ok], (w * (A * onp.conj(Bf)).real)[ok], len(edges) - 1)
    Ptt = P_(tr1, tr2)
    kc = onp.sqrt(edges[1:] * edges[:-1])
    rec = dict(k=kc.tolist(), tags=tags, labels=labs, region="whole cube" if full else "cube part inside the slab")
    cols = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]; mks = ["o", "s", "^", "D", "v"]
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.8))
    curves = list(zip(labs, cs))
    if os.environ.get("SN_WF3D"):
        W = onp.load(os.environ["SN_WF3D"]); curves.append(("Wiener (ATLAS)", W["wf"][:, ylo:ylo + cs[0].shape[2], :].transpose(0, 2, 1)))
    for i, (nm, f) in enumerate(curves):
        Pff = P_(f, f); Pft = 0.5 * (P_(f, tr1) + P_(f, tr2))
        r, Tk = Pft / onp.sqrt(Pff * Ptt), Pft / Ptt
        rec[nm] = dict(r=r.tolist(), T=Tk.tolist())
        ax[0].plot(kc, r, color=cols[i % 5], marker=mks[i % 5], ms=5, mec="white", lw=2, label=nm)
        ax[1].plot(kc, Tk, color=cols[i % 5], marker=mks[i % 5], ms=5, mec="white", lw=2)
        log(f"[rkcmp] {nm:44s} r " + " ".join(f"{v:.3f}" for v in r) + " | T " + " ".join(f"{v:.2f}" for v in Tk))
    for a, yl in zip(ax, (r"$r(k)$ with the N-body $\delta_m$", r"$P_\times/P_{\rm truth}$")):
        a.set_xscale("log"); a.set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$"); a.set_ylabel(yl); a.axhline(1, color="k", lw=0.6); a.grid(alpha=0.3)
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylim(0, 1.02); ax[1].set_ylim(0, 1.4); ax[0].legend(fontsize=8.5, frameon=False)
    fig.suptitle(f"MAP realisations scored against the Abacus N-body truth ({rec['region']}): {name}")
    fig.tight_layout(); fig.savefig(FIG / f"snapshot_rkcmp_{name}.png", dpi=150)
    json.dump(rec, open(RESDIR / f"snapshot_rkcmp_{name}.json", "w"), indent=1)
    log(f"[rkcmp] -> {FIG / f'snapshot_rkcmp_{name}.png'}")


if __name__ == "__main__":
    {"fields": fields, "figure": figure, "movie": movie, "truefwd": truefwd, "stoch": stoch, "figure2": figure2, "diag": diag, "compare": compare, "eps_true": eps_true, "bench": bench, "rkcmp": rkcmp}[sys.argv[1]](sys.argv[2])
