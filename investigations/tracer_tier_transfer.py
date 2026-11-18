"""Tier-to-tier TRANSFER calibration of the tracers (2026-11-16, user: "go for 3, 4": HEFT and S3 at 256 per Gpc/h).

The tracers were calibrated on Abacus at dx = 1.953 Mpc/h (512 per Gpc/h) through the snapshot mode, whose source overrides no
longer match the production chunk (5 of 8 replacements fail since the crossing / convf changes) -- so a direct Abacus calibration at
another spacing is not available today. What IS available on the production lightcone forward: the SAME phases at two tiers.
The 512-tier model with its validated coefficients defines a galaxy field; the 256-tier model's channels (linear in their
coefficients) are fitted to it over k <= k_max. This answers "which coefficients make the coarse tier reproduce the validated tier",
and how well it can -- NOT "how well either matches Abacus".

    save    (GPU, once per tier):  CH_DX=... LH_TRACER=heft|ladder ... python tracer_tier_transfer.py save <name>
            one tile = the periodic 1 Gpc/h box (LH_NCH=1, GATE_C = cells per Gpc/h). The 512-tier noise is PRNGKey(TT_SEED); a coarser
            tier takes its exact Fourier truncation x sqrt(8) per halving (unit variance per cell, the same modes).
    fit     (host):                python tracer_tier_transfer.py fit <name>   -> results/tracer_tier_transfer_<name>.json
    fogscan (host):                python tracer_tier_transfer.py fogscan <save names of the coarse tier, one per D0>
Absolute checks printed by save: noise std, evolved matter sigma / max; by fit: the two tiers' MATTER fields must agree (r ~ 1 at low k:
registration and phases), before any tracer number is read.
"""
import json
import os
import sys
from pathlib import Path

import numpy as onp

REPO = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("TT_OUT", "/pscratch/sd/c/cjacobus/hyppm_runs/diffpm_ideas/tier_transfer"))
OUT.mkdir(parents=True, exist_ok=True)
N_REF = 512
# validated 512-tier HEFT coefficient sets (O_1, O_delta, O_delta2, O_s2, O_lap), k_max 0.2 on the production forward
# (REALISTIC_HALO_MODEL 7.40 / 7.41): the galaxy fields the coarse tier must reproduce
HEFT_SETS = dict(lrg=(0.976, 1.316, 0.262, -0.163, -3.975), satrich=(-0.025, 1.786, 0.934, -0.144, -2.881),
                 bgs_slab=(0.718, 1.017, 0.220, -0.050, -0.176), bgsany=(1.410, 0.228, -0.181, -0.050, -1.504))


# the production LRG coefficients of the one-hat-per-level S3 tracer at the 512 tier (snap_env_3x3x3.sh SN_CHOLD): centrals 4 .. 13,
# satellites 4 .. 13, matter
S3_LRG = (1.224, 0.757, 0.468, 0.290, 0.179, 0.111, 0.069, 0.042, 0.026, 0.016, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.174)


def truncate(f, n):
    """exact Fourier truncation of a real periodic cube to n^3 (values of the band-limited field at the coarse points)."""
    if f.shape[0] == n:
        return f
    A = onp.fft.rfftn(f)
    h = n // 2
    B = onp.concatenate([onp.concatenate([A[:h, :h, :h + 1], A[:h, -h:, :h + 1]], 1),
                         onp.concatenate([A[-h:, :h, :h + 1], A[-h:, -h:, :h + 1]], 1)], 0)
    return onp.fft.irfftn(B, s=(n,) * 3) * (n / f.shape[0]) ** 3


def save(name):
    from hyppm.lightcone import lightcone_hmc_mosaic as LH
    import jax
    C, B = int(os.environ["GATE_C"]), int(os.environ["GATE_B"])
    Mdl = LH.build(C, B)
    shape = Mdl["shape"]
    assert shape == (C, C, C) and abs(C * LH.DX - 1000.0) < 1e-6, (shape, LH.DX)
    e = onp.asarray(jax.random.normal(jax.random.PRNGKey(int(os.environ.get("TT_SEED", 11))), (N_REF,) * 3, LH.DT), onp.float64)
    if C != N_REF:
        e = truncate(e, C) * (N_REF / C) ** 1.5
    print(f"[tt] tier {C} per Gpc/h: noise std {e.std():.4f} (1 expected; the truncation drops the Nyquist planes)", flush=True)
    eps = jax.numpy.asarray(e.astype(onp.float32))
    tag = f"{name}_n{C}"
    fogs = [None]
    if LH.TRACER_KIND == "heft":
        fogs = [float(v) for v in os.environ.get("TT_FOG_ALPHAS", f"{LH.HEFT_FOG[1]:g},0").split(",")]
    meta = dict(C=C, B=B, dx=LH.DX, tracer=LH.TRACER_KIND, nchan=int(LH.NCHAN), c0=onp.asarray(LH.TRACER_C0, float).tolist(), fog=fogs,
                heft_fog_kind=("potential" if getattr(LH, "FOG_POT", False) else "mixture"), noise_std=float(e.std()))
    if os.environ.get("TT_ONEHOT"):
        # (S3 with many channels at the fine tier: 21 full-resolution channels at once was killed on host memory) the wanted channels one
        # at a time through the held-coefficient combined forward (cvec one-hot: exact by linearity), plus the production LRG combination
        idx = [int(v) for v in os.environ["TT_ONEHOT"].split(",")]
        for j in idx + ["lrg"]:
            cv = onp.zeros(LH.NCHAN, onp.float32)
            if j == "lrg":
                cv[:] = S3_LRG
            else:
                cv[j] = 1.0
            g, m = Mdl["forward"](eps, cvec=jax.numpy.asarray(cv))
            g = onp.asarray(g, onp.float32)
            assert g.shape == (C, C, C), g.shape
            onp.save(OUT / f"chan_{tag}_c{j}.npy", g)
            print(f"[tt] {tag} channel {j}: mean {g.mean(dtype=onp.float64):+.5f}", flush=True)
        meta["onehot"] = idx
        fogs = []
    for a in fogs:
        if a is not None:
            LH.HEFT_FOG[1] = a
        g, m = Mdl["forward"](eps, channels=True)
        g = onp.asarray(g, onp.float32)
        suf = "" if a is None else f"_fog{a:g}"
        onp.save(OUT / f"chan_{tag}{suf}.npy", g)
        print(f"[tt] {tag}{suf}: channels {g.shape}, channel means " + " ".join(f"{v:+.4f}" for v in g.reshape(g.shape[0], -1).mean(1, dtype=onp.float64)), flush=True)
    m = onp.asarray(m, onp.float64)
    onp.save(OUT / f"matter_{tag}.npy", m.astype(onp.float32))
    d = m / m.mean() - 1
    meta.update(matter_sigma=float(d.std()), matter_skew=float((d ** 3).mean() / d.std() ** 3), matter_max=float(d.max()))
    print(f"[tt] {tag}: evolved matter sigma {meta['matter_sigma']:.3f} skew {meta['matter_skew']:+.1f} max {meta['matter_max']:.0f}", flush=True)
    json.dump(meta, open(OUT / f"meta_{tag}.json", "w"))


BANDS = ((0.006, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.6))


def fit(name, n_lo=256):
    ml, mh = (json.load(open(OUT / f"meta_{name}_n{n}.json")) for n in (n_lo, N_REF))
    h = ml["dx"]
    k1 = 2 * onp.pi * onp.fft.fftfreq(n_lo, h); kz = 2 * onp.pi * onp.fft.rfftfreq(n_lo, h)
    K = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
    wH = onp.full(K.shape, 2.0); wH[..., 0] = 1.0; wH[..., -1] = 1.0
    F = lambda f: onp.fft.rfftn(f.astype(onp.float64))

    def bands(a, b):                                       # aggregated per band first: P_a / P_b - 1 and 1 - r
        out = []
        for lo, hi in BANDS:
            s = (K >= lo) & (K < hi)
            pa, pb, x = (wH[s] * abs(a[s]) ** 2).sum(), (wH[s] * abs(b[s]) ** 2).sum(), (wH[s] * (a[s] * b[s].conj()).real).sum()
            out.append(dict(k_lo=lo, k_hi=hi, dP=float(pa / pb - 1), one_minus_r=float(1 - x / onp.sqrt(pa * pb)),
                            resid_over_ref=float((wH[s] * abs(a[s] - b[s]) ** 2).sum() / pb)))
        return out

    rec = dict(name=name, meta_lo=ml, meta_hi=mh, bands=[list(b) for b in BANDS])
    # ---- absolute / registration check: the two tiers' matter fields
    Ml = F(onp.load(OUT / f"matter_{name}_n{n_lo}.npy")); Mh = F(truncate(onp.load(OUT / f"matter_{name}_n{N_REF}.npy").astype(onp.float64), n_lo))
    Ml, Mh = Ml / Ml[0, 0, 0].real * K.size, Mh / Mh[0, 0, 0].real * K.size
    rec["matter_lo_vs_hi"] = bands(Ml, Mh)
    print(f"[tt] {name}: MATTER, {n_lo} tier vs {N_REF} tier (truncated): " + "  ".join(f"k<{b['k_hi']:g}: dP {b['dP']:+.3f} 1-r {b['one_minus_r']:.1e}" for b in rec["matter_lo_vs_hi"]), flush=True)
    del Ml, Mh
    fogs = ml["fog"]
    rec["fits"] = []
    for a in fogs:
        suf = "" if a is None else f"_fog{a:g}"
        gl = onp.load(OUT / f"chan_{name}_n{n_lo}{suf}.npy"); gh = onp.load(OUT / f"chan_{name}_n{N_REF}{suf}.npy")
        nc = gl.shape[0]
        Gl = [F(gl[j]) for j in range(nc)]
        Gh = [F(truncate(gh[j].astype(onp.float64), n_lo)) for j in range(nc)]
        del gl, gh
        sets = HEFT_SETS if ml["tracer"] == "heft" else dict(reference_c0=tuple(mh["c0"]))
        for sname, c in sets.items():
            c = onp.asarray(c, float)
            ref = sum(c[j] * Gh[j] for j in range(nc))
            same = sum(c[j] * Gl[j] for j in range(nc))
            row = dict(set=sname, fog=a, c_ref=c.tolist(), same_coefficients=bands(same, ref), fits=[])
            for kmax in (0.2, 0.3):
                s = (K > 0) & (K <= kmax)
                w = onp.sqrt(wH[s])
                A = onp.stack([Gl[j][s] * w for j in range(nc)], 1)
                A2 = onp.concatenate([A.real, A.imag]); y = onp.concatenate([(ref[s] * w).real, (ref[s] * w).imag])
                for hold1 in ((False, True) if ml["tracer"] == "heft" else (False,)):
                    if hold1:                              # the constant operator's coefficient held at the reference value (project default: c_1 held)
                        cf = onp.r_[c[0], onp.linalg.lstsq(A2[:, 1:], y - c[0] * A2[:, 0], rcond=None)[0]]
                    else:
                        cf = onp.linalg.lstsq(A2, y, rcond=None)[0]
                    mod = sum(cf[j] * Gl[j] for j in range(nc))
                    row["fits"].append(dict(k_max=kmax, c1_held=hold1, c=cf.tolist(), bands=bands(mod, ref)))
            rec["fits"].append(row)
            print(f"[tt] {ml['tracer']} {sname}{suf}: c_ref " + " ".join(f"{v:+.3f}" for v in c), flush=True)
            pr = lambda lab, bb: print(f"[tt]     {lab:34s} " + "  ".join(f"{b['dP']:+.3f}/{b['one_minus_r']:.1e}" for b in bb), flush=True)
            print("[tt]     (P_256 / P_512 - 1 / 1 - r per band  " + " ".join(f"{lo:g}-{hi:g}" for lo, hi in BANDS) + ")", flush=True)
            pr("same coefficients at 256", row["same_coefficients"])
            for f_ in row["fits"]:
                pr(f"refit k<={f_['k_max']:g}{' c1 held' if f_['c1_held'] else ''}: " + " ".join(f"{v:+.3f}" for v in f_["c"]), f_["bands"])
        del Gl, Gh
    (REPO / "results" / f"tracer_tier_transfer_{name}.json").write_text(json.dumps(rec, indent=1))


def fogscan(names, n_lo=256, kmax=0.2):
    """the potential-FoG width at the coarse tier: for each saved (D0 = one `save` name, alpha = its TT_FOG_ALPHAS) refit the coefficients
    (all free; modes weighted so every k shell of width 2 k_F counts equally relative to the reference power in it -- a plain mode-count
    weight lets k ~ k_max buy its fit with a 5% error at k < 0.05) and score the residual against the 512 tier's field WITH its FoG."""
    ref_name = os.environ.get("TT_REF", "heft")
    mh = json.load(open(OUT / f"meta_{ref_name}_n{N_REF}.json"))
    h = 1000.0 / n_lo
    k1 = 2 * onp.pi * onp.fft.fftfreq(n_lo, h); kz = 2 * onp.pi * onp.fft.rfftfreq(n_lo, h)
    K = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
    wH = onp.full(K.shape, 2.0); wH[..., 0] = 1.0; wH[..., -1] = 1.0
    F = lambda f: onp.fft.rfftn(f.astype(onp.float64))
    s = (K > 0) & (K <= kmax)
    kF = 2 * onp.pi / 1000.0
    ish = onp.floor(K[s] / (2 * kF)).astype(int)
    lows = [(K >= lo) & (K < hi) for lo, hi in BANDS]
    gh = onp.load(OUT / f"chan_{ref_name}_n{N_REF}_fog{mh['fog'][0]:g}.npy")
    Gh = [F(truncate(gh[j].astype(onp.float64), n_lo)) for j in range(gh.shape[0])]
    del gh
    refs = {sn: sum(c[j] * Gh[j] for j in range(5)) for sn, c in HEFT_SETS.items()}
    del Gh
    wsh = {}
    for sn, ref in refs.items():
        psh = onp.bincount(ish, wH[s] * abs(ref[s]) ** 2)
        wsh[sn] = onp.sqrt(wH[s] / psh[ish])
    rec = dict(ref=f"{ref_name}_n{N_REF}_fog{mh['fog'][0]:g}", k_max=kmax, rows=[])
    for name in names:
        ml = json.load(open(OUT / f"meta_{name}_n{n_lo}.json"))
        for a in ml["fog"]:
            gl = onp.load(OUT / f"chan_{name}_n{n_lo}_fog{a:g}.npy")
            Gl = [F(gl[j]) for j in range(5)]
            del gl
            for sn, ref in refs.items():
                w = wsh[sn]
                A = onp.stack([Gl[j][s] * w for j in range(5)], 1)
                cf = onp.linalg.lstsq(onp.concatenate([A.real, A.imag]), onp.concatenate([(ref[s] * w).real, (ref[s] * w).imag]), rcond=None)[0]
                mod = sum(cf[j] * Gl[j] for j in range(5))
                bb = []
                for m_ in lows:
                    pa, pb = (wH[m_] * abs(mod[m_]) ** 2).sum(), (wH[m_] * abs(ref[m_]) ** 2).sum()
                    x = (wH[m_] * (mod[m_] * ref[m_].conj()).real).sum()
                    bb.append(dict(dP=float(pa / pb - 1), one_minus_r=float(1 - x / onp.sqrt(pa * pb)), resid=float((wH[m_] * abs(mod[m_] - ref[m_]) ** 2).sum() / pb)))
                rec["rows"].append(dict(save=name, alpha=a, set=sn, c=cf.tolist(), bands=bb, score=float(sum(b["resid"] for b in bb[:3]))))
            del Gl
            print(f"[tt] {name} alpha {a:g}: " + "  ".join(f"{r['set']} {r['score']:.2e}" for r in rec["rows"][-len(refs):]), flush=True)
    print("[tt] best per sample (score = residual power / reference power summed over the three bands below 0.2):", flush=True)
    rec["best"] = {}
    for sn in refs:
        r = min((r for r in rec["rows"] if r["set"] == sn), key=lambda r: r["score"])
        rec["best"][sn] = r
        print(f"[tt]   {sn:9s} {r['save']} alpha {r['alpha']:g}: score {r['score']:.2e}; c " + " ".join(f"{v:+.3f}" for v in r["c"]) + ";  dP / 1-r per band "
              + "  ".join(f"{b['dP']:+.3f}/{b['one_minus_r']:.1e}" for b in r["bands"]), flush=True)
    tot = {}
    for r in rec["rows"]:
        tot[(r["save"], r["alpha"])] = tot.get((r["save"], r["alpha"]), 0.0) + r["score"]
    kb = min(tot, key=tot.get)
    rec["best_common"] = dict(save=kb[0], alpha=kb[1], total=tot[kb], table={f"{k_[0]}:{k_[1]:g}": v for k_, v in tot.items()})
    print(f"[tt] best COMMON setting over the samples: {kb[0]} alpha {kb[1]:g} (summed score {tot[kb]:.2e})", flush=True)
    for r in rec["rows"]:
        if (r["save"], r["alpha"]) == kb:
            print(f"[tt]   {r['set']:9s} c " + " ".join(f"{v:+.3f}" for v in r["c"]) + ";  " + "  ".join(f"{b['dP']:+.3f}/{b['one_minus_r']:.1e}" for b in r["bands"]), flush=True)
    (REPO / "results" / "tracer_tier_transfer_heft_fogscan.json").write_text(json.dumps(rec, indent=1))


def s3levels(name, n_lo=256, kmax=0.2):
    """S3 with ONE HAT PER COLLAPSE LEVEL at both tiers (the 512 tier resolves levels 4 .. 13, the 256 tier 9 .. 13;
    hs_collapse_anneal.collapse_config): (a) the SAME level's painted field at the two tiers, no refit -- the direct test that the
    ladder is spacing-general; (b) the production LRG field (all ten levels at 512) refitted with what the 256 tier has, and with the
    512 tier's own levels 9 .. 13 + matter (what dropping the unresolved levels costs, apart from any tier effect)."""
    ml, mh = (json.load(open(OUT / f"meta_{name}_n{n}.json")) for n in (n_lo, N_REF))
    from hyppm.tracer import hs_collapse_anneal as A
    lv_lo, lv_hi = A.resolved_levels(ml["dx"]), A.resolved_levels(mh["dx"])
    nl, nh = len(lv_lo), len(lv_hi)
    assert ml["nchan"] == 2 * nl + 1 and mh["nchan"] == 2 * nh + 1, (ml["nchan"], mh["nchan"], lv_lo, lv_hi)
    h = ml["dx"]
    k1 = 2 * onp.pi * onp.fft.fftfreq(n_lo, h); kz = 2 * onp.pi * onp.fft.rfftfreq(n_lo, h)
    K = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
    wH = onp.full(K.shape, 2.0); wH[..., 0] = 1.0; wH[..., -1] = 1.0
    F = lambda f: onp.fft.rfftn(f.astype(onp.float64))
    masks = [(K >= lo) & (K < hi) for lo, hi in BANDS]

    def bands(a, b):
        out = []
        for m_ in masks:
            pa, pb, x = (wH[m_] * abs(a[m_]) ** 2).sum(), (wH[m_] * abs(b[m_]) ** 2).sum(), (wH[m_] * (a[m_] * b[m_].conj()).real).sum()
            out.append(dict(dP=float(pa / pb - 1), one_minus_r=float(1 - x / onp.sqrt(pa * pb)), resid=float((wH[m_] * abs(a[m_] - b[m_]) ** 2).sum() / pb)))
        return out
    gl = onp.load(OUT / f"chan_{name}_n{n_lo}.npy", mmap_mode="r")
    Gl = [F(onp.asarray(gl[j])) for j in range(2 * nl + 1)]
    oh = mh.get("onehot")
    Gh, mean_hi, ref_lrg = [None] * (2 * nh + 1), [float("nan")] * (2 * nh + 1), None
    if oh is None:
        gh = onp.load(OUT / f"chan_{name}_n{N_REF}.npy", mmap_mode="r")
        for j in range(2 * nh + 1):
            a_ = onp.asarray(gh[j], onp.float64); mean_hi[j] = float(a_.mean()); Gh[j] = F(truncate(a_, n_lo))
    else:
        for j in oh:
            a_ = onp.load(OUT / f"chan_{name}_n{N_REF}_c{j}.npy").astype(onp.float64); mean_hi[j] = float(a_.mean()); Gh[j] = F(truncate(a_, n_lo))
        ref_lrg = F(truncate(onp.load(OUT / f"chan_{name}_n{N_REF}_clrg.npy").astype(onp.float64), n_lo))
    means = dict(lo=[float(onp.asarray(gl[j], onp.float64).mean()) for j in range(2 * nl + 1)], hi=mean_hi)
    rec = dict(name=name, levels_lo=list(lv_lo), levels_hi=list(lv_hi), bands=[list(b) for b in BANDS], channel_means=means, same_level=[])
    bm = bands(Gl[2 * nl], Gh[2 * nh])
    rec["matter_channel"] = bm
    print(f"[tt] S3 one hat per level: {n_lo} tier levels {list(lv_lo)}, {N_REF} tier levels {list(lv_hi)}", flush=True)
    print("[tt] bands " + " ".join(f"{lo:g}-{hi:g}" for lo, hi in BANDS) + ":  P_256 / P_512 - 1 / 1 - r   (no refit; then the power ratio RELATIVE to the matter channel's)", flush=True)
    print("[tt]   matter channel (the deposit window + forward)   " + "  ".join(f"{b['dP']:+.3f}/{b['one_minus_r']:.1e}" for b in bm), flush=True)
    for kind, o_lo, o_hi in (("cen", 0, 0), ("sat", nl, nh)):
        for i, l in enumerate(lv_lo):
            j_hi = lv_hi.index(l)
            bb = bands(Gl[o_lo + i], Gh[o_hi + j_hi])
            rel = [(1 + b["dP"]) / (1 + m_["dP"]) - 1 for b, m_ in zip(bb, bm)]
            rec["same_level"].append(dict(kind=kind, level=l, mean_lo=means["lo"][o_lo + i], mean_hi=means["hi"][o_hi + j_hi], bands=bb, dP_rel_matter=rel))
            print(f"[tt]   level {l:2d} {kind} (mean {means['lo'][o_lo + i]:.4f} / {means['hi'][o_hi + j_hi]:.4f})   " + "  ".join(f"{b['dP']:+.3f}/{b['one_minus_r']:.1e}" for b in bb)
                  + "    rel " + " ".join(f"{v:+.3f}" for v in rel), flush=True)
    # (b) the production LRG field
    c = onp.asarray(S3_LRG, float)
    ref = ref_lrg if ref_lrg is not None else sum(c[j] * Gh[j] for j in range(2 * nh + 1) if c[j] != 0.0)
    s = (K > 0) & (K <= kmax)
    ish = onp.floor(K[s] / (2 * 2 * onp.pi / 1000.0)).astype(int)
    w = onp.sqrt(wH[s] / onp.bincount(ish, wH[s] * abs(ref[s]) ** 2)[ish])

    def refit(G, label):
        A_ = onp.stack([g_[s] * w for g_ in G], 1)
        cf = onp.linalg.lstsq(onp.concatenate([A_.real, A_.imag]), onp.concatenate([(ref[s] * w).real, (ref[s] * w).imag]), rcond=None)[0]
        bb = bands(sum(cf[j] * G[j] for j in range(len(G))), ref)
        print(f"[tt]   {label:58s} " + "  ".join(f"{b['dP']:+.3f}/{b['one_minus_r']:.1e}" for b in bb) + "   c " + " ".join(f"{v:+.3f}" for v in cf), flush=True)
        return dict(label=label, c=cf.tolist(), bands=bb)
    i9 = lv_hi.index(lv_lo[0])
    print(f"[tt] production LRG field (512 tier, levels 4 .. 13 centrals + matter 0.174), refit over k <= {kmax:g} (shells weighted equally):", flush=True)
    rec["lrg"] = [refit([Gh[j] for j in range(i9, nh)] + [Gh[2 * nh]], f"512 tier's own levels {lv_lo[0]} .. 13 centrals + matter"),
                  refit([Gl[j] for j in range(nl)] + [Gl[2 * nl]], f"256 tier: levels {lv_lo[0]} .. 13 centrals + matter"),
                  refit([Gl[2 * nl]], "256 tier: matter channel alone (a linear-bias tracer)")]
    same = sum(c[lv_hi.index(l)] * Gl[i] for i, l in enumerate(lv_lo)) + c[-1] * Gl[2 * nl]
    bb = bands(same, ref)
    rec["lrg_same_coefficients"] = bb
    print(f"[tt]   {'256 tier, the 512 coefficients of its levels, no refit':58s} " + "  ".join(f"{b['dP']:+.3f}/{b['one_minus_r']:.1e}" for b in bb), flush=True)
    (REPO / "results" / f"tracer_tier_transfer_{name}_levels.json").write_text(json.dumps(rec, indent=1))


def s3few(name="s3lev", heft="heft", n_lo=256, kmax=0.2):
    """(user, 2026-11-16: "Try S3 with few levels and constant linear bias term with no FoG") at the coarse tier: J hats over the resolved
    collapse levels (CENTRAL channels only: redshift-space position, no FoG kernel, no satellite split) + the matter channel with a free
    coefficient (a constant linear bias), J = 0, 1, 2, 3, all levels. Fitted over k <= kmax (shells weighted equally) to the 512 tier's
    galaxy fields: the production S3 LRG field, and the four HEFT-defined samples WITHOUT FoG. The coarse tier's own HEFT (5 operators, no
    FoG) refitted to the same references is the comparison row."""
    from hyppm.tracer import hs_collapse_anneal as A
    ml = json.load(open(OUT / f"meta_{name}_n{n_lo}.json"))
    lv = A.resolved_levels(ml["dx"]); nl = len(lv)
    h = ml["dx"]
    k1 = 2 * onp.pi * onp.fft.fftfreq(n_lo, h); kz = 2 * onp.pi * onp.fft.rfftfreq(n_lo, h)
    K = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
    wH = onp.full(K.shape, 2.0); wH[..., 0] = 1.0; wH[..., -1] = 1.0
    F = lambda f: onp.fft.rfftn(f.astype(onp.float64))
    masks = [(K >= lo) & (K < hi) for lo, hi in BANDS]
    s = (K > 0) & (K <= kmax)
    ish = onp.floor(K[s] / (2 * 2 * onp.pi / 1000.0)).astype(int)
    gl = onp.load(OUT / f"chan_{name}_n{n_lo}.npy", mmap_mode="r")
    Lv = [F(onp.asarray(gl[j])) for j in range(nl)]                       # central channels, one per level
    Mt = F(onp.asarray(gl[2 * nl]))                                       # matter (redshift space, no FoG)
    hl = onp.load(OUT / f"chan_{heft}_n{n_lo}_fog0.npy", mmap_mode="r")
    Hl = [F(onp.asarray(hl[j])) for j in range(5)]
    refs = {"S3 LRG (production c, 512)": F(truncate(onp.load(OUT / f"chan_{name}_n{N_REF}_clrg.npy").astype(onp.float64), n_lo))}
    hh = onp.load(OUT / f"chan_{heft}_n{N_REF}_fog0.npy", mmap_mode="r")
    Hh = [F(truncate(onp.asarray(hh[j], onp.float64), n_lo)) for j in range(5)]
    for sn, c in HEFT_SETS.items():
        refs[f"HEFT {sn} (512, no FoG)"] = sum(c[j] * Hh[j] for j in range(5))
    del Hh

    def hats(J):
        if J == 0:
            return []
        if J >= nl:
            return list(Lv)
        nodes = onp.linspace(0, nl - 1, J) if J > 1 else onp.zeros(1)
        if J == 1:
            return [sum(Lv)]
        hw = nodes[1] - nodes[0]
        B = onp.maximum(0.0, 1.0 - onp.abs(onp.arange(nl)[None, :] - nodes[:, None]) / hw)
        return [sum(B[j, i] * Lv[i] for i in range(nl)) for j in range(J)]
    bases = [("matter alone (constant linear bias)", [Mt])] + [(f"{J} hat{'s' if J > 1 else ''} over levels {lv[0]}-{lv[-1]} + matter" if J < nl else f"all {nl} levels + matter", hats(J) + [Mt])
                                                               for J in (1, 2, 3, nl)] + [("HEFT at this tier, 5 operators, no FoG", Hl)]
    # the linear bias as the LAGRANGIAN operator pair (1, delta_L) advected to redshift space (HEFT's O_1, O_delta), alone and with the hats,
    # and with the derivative operator O_lap (which absorbs the coarse tier's deposit window)
    lin = [Hl[0], Hl[1]]
    bases += [("O_1 + O_delta alone (Lagrangian linear bias)", lin)] + [(f"{J} hat{'s' if J > 1 else ''} + O_1 + O_delta", hats(J) + lin) for J in (1, 2, 3)] \
        + [("O_1 + O_delta + O_lap", lin + [Hl[4]])] + [(f"{J} hat{'s' if J > 1 else ''} + O_1 + O_delta + O_lap", hats(J) + lin + [Hl[4]]) for J in (1, 2, 3)]
    rec = dict(levels=list(lv), k_max=kmax, bands=[list(b) for b in BANDS], rows=[])
    print(f"[tt] 256 tier, S3 centrals (no FoG) on levels {list(lv)} + free matter coefficient; refit k <= {kmax:g}; P - 1 / 1 - r per band "
          + " ".join(f"{lo:g}-{hi:g}" for lo, hi in BANDS), flush=True)
    for rn, ref in refs.items():
        w = onp.sqrt(wH[s] / onp.bincount(ish, wH[s] * abs(ref[s]) ** 2)[ish])
        print(f"[tt] reference: {rn}", flush=True)
        for bn, G in bases:
            A_ = onp.stack([g_[s] * w for g_ in G], 1)
            cf = onp.linalg.lstsq(onp.concatenate([A_.real, A_.imag]), onp.concatenate([(ref[s] * w).real, (ref[s] * w).imag]), rcond=None)[0]
            mod = sum(cf[j] * G[j] for j in range(len(G)))
            bb = []
            for m_ in masks:
                pa, pb, x = (wH[m_] * abs(mod[m_]) ** 2).sum(), (wH[m_] * abs(ref[m_]) ** 2).sum(), (wH[m_] * (mod[m_] * ref[m_].conj()).real).sum()
                bb.append(dict(dP=float(pa / pb - 1), one_minus_r=float(1 - x / onp.sqrt(pa * pb)), resid=float((wH[m_] * abs(mod[m_] - ref[m_]) ** 2).sum() / pb)))
            rec["rows"].append(dict(reference=rn, basis=bn, c=cf.tolist(), bands=bb))
            print(f"[tt]   {bn:44s} " + "  ".join(f"{b['dP']:+.3f}/{b['one_minus_r']:.1e}" for b in bb[:4]) + "   c " + " ".join(f"{v:+.2f}" for v in cf), flush=True)
    (REPO / "results" / "tracer_tier_transfer_s3few.json").write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "s3few":
        s3few()
    elif sys.argv[1] == "fogscan":
        fogscan(sys.argv[2:])
    elif sys.argv[1] == "s3levels":
        s3levels(sys.argv[2])
    else:
        (save if sys.argv[1] == "save" else fit)(sys.argv[2])
