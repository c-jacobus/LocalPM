"""Power spectrum and bispectrum of the PRODUCTION FFT-free IC stage against CAMB directly (2026-11-16, user: "Check the powerspectrum
and bispectrum impact of the IC generation vs CAMB directly").

One tile = the whole periodic box. From the same white noise:
  model      the production IC stage's delta_L, psi_1, psi_2 (the tile's windows, core cut out)
  reference  the FFT realisation with the CAMB table as the exact target (twolevel.global_reference) and the dealiased FFT 2LPT of it
(A) linear field:  P_model / P_CAMB and P_reference / P_CAMB per k bin (THEORY averaged over the bin's modes: the absolute check, with
    the cosmic-variance scatter sqrt(2 / N_modes) printed next to it), and P_model / P_reference (same noise: no scatter).
(B) bispectrum of the linear field: a Gaussian field has none; reduced Q = B / (P1 P2 + P2 P3 + P3 P1) of the model and of the
    reference on equilateral and squeezed triangles, and their difference (anything the IC operator added).
(C) the 2LPT particle density at the start epoch (x = q + D psi_1 + D2 psi_2, CIC, window removed): P and B of the model against the
    reference's -- the bispectrum the N-body actually starts from -- and P against D^2 P_CAMB.
FFTs here are HOST numpy, in the analysis only. Bispectrum estimator: products of shell-filtered fields (Scoccimarro), triangle counts
from the same filters of a unit field.
    HYPPM_IC_LEVELS=3 CH_DX=3.90625 LH_NCH=1 LH_NDEV=1 LH_TRACER=none CH_GHOST=4 GATE_C=256 GATE_B=8 python ic_pk_bispectrum_vs_camb.py
    -> results/ic_pk_bispectrum_vs_camb_<tag>.json, figures/ic_pk_bispectrum_vs_camb_<tag>.png"""
import json
import os
from pathlib import Path

import numpy as onp
from hyppm.lightcone import lightcone_hmc_mosaic as LH
from hyppm import physics as PH
from hyppm.ic import gauss_fit as gf, twolevel as tl
import jax

REPO = Path(__file__).resolve().parents[1]
C, B = int(os.environ.get("GATE_C", 256)), int(os.environ.get("GATE_B", 16))
Mdl = LH.build(C, B)
shape = Mdl["shape"]
assert shape == (C, C, C), ("one tile = the periodic box", shape)
N, h = C, LH.DX
BOX = N * h
eps = jax.random.normal(jax.random.PRNGKey(7), shape, LH.DT)
Wg, icc = Mdl["ic_stage"](eps)
assert Wg is not None, "run with LH_DEVCACHE=full"
P1, P2, dLw = (onp.asarray(a[0], onp.float64) for a in Wg[0])
G = LH.M.GHOST
Lp = C + 2 * (B + G)
core = lambda a, b: a[b:b + C, b:b + C, b:b + C]
psi1 = core(P1.reshape(Lp, Lp, Lp, 3), B + G)
psi2 = core(P2.reshape(Lp, Lp, Lp, 3), B + G)
dL = core(dLw, B)
del Wg, P1, P2, dLw
pk = gf.load_pk()
eps_h = onp.asarray(eps, onp.float64)
d_ref, p_ref = tl.global_reference(eps_h, h, pk)
p1_ref = onp.moveaxis(p_ref, 0, -1)
from hyppm.ic.local_2lpt import fft_2lpt  # noqa: E402  (test reference only)
jax.config.update("jax_enable_x64", True)
with jax.default_device(jax.devices("cpu")[0]):
    _, p2r = fft_2lpt(jax.numpy.asarray(d_ref), BOX)
    p2_ref = onp.asarray(p2r, onp.float64)

k1 = 2 * onp.pi * onp.fft.fftfreq(N, h)
kz = 2 * onp.pi * onp.fft.rfftfreq(N, h)
K = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
wH = onp.full(K.shape, 2.0); wH[..., 0] = 1.0
if N % 2 == 0:
    wH[..., -1] = 1.0
kN, kF = onp.pi / h, 2 * onp.pi / BOX
rec = dict(C=C, B=B, dx=h, box=BOX, physics=PH.MODE, ic_levels=PH.ic_levels(LH.DX), spectrum=PH.spectrum_tag(LH.DX) if PH.diffpm_on() else "eh")
rel = lambda a, b: float(onp.sqrt(((a - b) ** 2).mean() / (b ** 2).mean()))
cc = lambda a, b: float((a * b).sum() / onp.sqrt((a * a).sum() * (b * b).sum()))
rec["fields"] = dict(delta_rms_rel=rel(dL, d_ref), psi1_rms_rel=rel(psi1, p1_ref), psi2_rms_rel=rel(psi2, p2_ref), psi2_corr=cc(psi2, p2_ref),
                     psi1_corr=cc(psi1, p1_ref), std_delta_model=float(dL.std()), std_delta_reference=float(d_ref.std()))
print(f"[ic] fields vs the FFT reference (same noise): delta_L rms rel {rec['fields']['delta_rms_rel']:.2e}, psi_1 {rec['fields']['psi1_rms_rel']:.2e}, "
      f"psi_2 {rec['fields']['psi2_rms_rel']:.2e} (correlation {rec['fields']['psi2_corr']:+.5f})", flush=True)


def pk_bins(a, b, edges):
    A, Bf = onp.fft.rfftn(a), onp.fft.rfftn(b)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (K >= lo) & (K < hi)
        nm = float(wH[m].sum())
        pa, pb = float((wH * abs(A) ** 2)[m].sum()), float((wH * abs(Bf) ** 2)[m].sum())
        x = float((wH * (A * Bf.conj()).real)[m].sum())
        pth = float((wH * pk(onp.where(K > 0, K, 1.0)))[m].sum())                 # theory summed over the bin's modes
        norm = h ** 3 / N ** 3                                                       # |rfftn|^2 h^3 / N^3 = P
        out.append(dict(k=float((wH * K)[m].sum() / nm), n_modes=nm, P_model_over_camb=pa * norm / pth, P_ref_over_camb=pb * norm / pth,
                        P_model_over_ref=pa / pb, one_minus_r=1 - x / onp.sqrt(pa * pb), scatter=float(onp.sqrt(2.0 / nm))))
    return out


edges = onp.r_[onp.geomspace(kF * 0.999, 0.05, 6)[:-1], onp.geomspace(0.05, 0.65 * kN, 16)]
rec["A_linear_power"] = pk_bins(dL, d_ref, edges)
print("[ic] (A) linear power:   k     P_model/P_CAMB  P_ref/P_CAMB  (scatter)   P_model/P_ref - 1    1 - r", flush=True)
for r in rec["A_linear_power"]:
    print(f"[ic]     {r['k']:8.4f}   {r['P_model_over_camb']:9.4f}     {r['P_ref_over_camb']:9.4f}   ({r['scatter']:.4f})   {r['P_model_over_ref'] - 1:+10.2e}   {r['one_minus_r']:9.2e}", flush=True)


def shell(fk, lo, hi):
    return onp.fft.irfftn(onp.where((K >= lo) & (K < hi), fk, 0.0), s=(N,) * 3)


def bispec(field, tris, dk):
    """B(k1, k2, k3) and P per shell for triangles of shell CENTRES (bins [k - dk/2, k + dk/2)): B in (Mpc/h)^6, Q reduced."""
    fk = onp.fft.rfftn(field)
    one = onp.ones_like(fk)
    ks = sorted({k_ for t in tris for k_ in t})
    I = {k_: shell(fk, k_ - dk / 2, k_ + dk / 2) for k_ in ks}
    J = {k_: shell(one, k_ - dk / 2, k_ + dk / 2) for k_ in ks}
    V = BOX ** 3
    Pk = {k_: float((I[k_] ** 2).sum() / (J[k_] ** 2).sum()) * V / N ** 6 * N ** 3 * 0 + float((I[k_] ** 2).sum() / (J[k_] ** 2).sum()) * h ** 3 / N ** 3 * N ** 3 * 0 for k_ in ks}
    # P per shell from Parseval on the shell fields: sum_x I^2 = (1/N^3) sum_k |f_k|^2 (shell) -> P = |f_k|^2 h^3 / N^3 averaged
    for k_ in ks:
        Pk[k_] = float((I[k_] ** 2).sum() / (J[k_] ** 2).sum()) * h ** 3 / N ** 3
    out = []
    for t in tris:
        num = float((I[t[0]] * I[t[1]] * I[t[2]]).sum())
        den = float((J[t[0]] * J[t[1]] * J[t[2]]).sum())
        Bv = num / den * h ** 6 / N ** 3 if den > 0 else float("nan")              # <f f f> -> B = f^3 h^6 / N^3 per closed triangle
        q = Bv / (Pk[t[0]] * Pk[t[1]] + Pk[t[1]] * Pk[t[2]] + Pk[t[2]] * Pk[t[0]])
        out.append(dict(k=list(map(float, t)), B=Bv, Q=q, n_tri=den))
    return out


dk = 3 * kF
kc = [kF * v for v in (6, 10, 16, 24, 36, 52)]
kc = [k_ for k_ in kc if k_ + dk / 2 < 0.65 * kN]
tris = [(k_, k_, k_) for k_ in kc] + [(kc[0], k_, k_) for k_ in kc[2:]]            # equilateral, then squeezed (long mode kc[0])
names = ["equilateral"] * len(kc) + ["squeezed"] * len(kc[2:])
bm, br = bispec(dL, tris, dk), bispec(d_ref, tris, dk)
rec["B_linear_bispectrum"] = [dict(kind=n_, k=a["k"], Q_model=a["Q"], Q_ref=b["Q"], Q_diff=a["Q"] - b["Q"], n_tri=a["n_tri"]) for n_, a, b in zip(names, bm, br)]
print("[ic] (B) linear-field bispectrum (a Gaussian field has none): triangle, Q_model, Q_reference, difference", flush=True)
for r in rec["B_linear_bispectrum"]:
    print(f"[ic]     {r['kind']:12s} k = ({r['k'][0]:.3f}, {r['k'][1]:.3f}, {r['k'][2]:.3f})   {r['Q_model']:+.4e}   {r['Q_ref']:+.4e}   {r['Q_diff']:+.2e}", flush=True)

# (C) the 2LPT start density
PH.import_diffpm()
import diffpm  # noqa: E402
cos = diffpm.Cosmology(diffpm.cosmology.QUIJOTE_FIDUCIAL)
a_ini = float(LH.M.A_INI)
D, D2 = float(cos.Dplus(a_ini)), float(cos.D2plus(a_ini))
q = onp.stack(onp.meshgrid(*[onp.arange(N) * h] * 3, indexing="ij"), -1)


def cic_delta(x):
    u = (x.reshape(-1, 3) % BOX) / h
    i0 = onp.floor(u).astype(onp.int64); f = u - i0
    m = onp.zeros(N ** 3)
    for a in (0, 1):
        for b in (0, 1):
            for c_ in (0, 1):
                w = (f[:, 0] if a else 1 - f[:, 0]) * (f[:, 1] if b else 1 - f[:, 1]) * (f[:, 2] if c_ else 1 - f[:, 2])
                m += onp.bincount(((i0[:, 0] + a) % N) * N * N + ((i0[:, 1] + b) % N) * N + (i0[:, 2] + c_) % N, w, N ** 3)
    d = m.reshape(N, N, N) - 1.0
    s = lambda k_: onp.sinc(k_ * h / 2 / onp.pi)
    W = (s(k1)[:, None, None] * s(k1)[None, :, None] * s(kz)[None, None, :]) ** 2
    return onp.fft.irfftn(onp.fft.rfftn(d) / W, s=(N,) * 3)


sgn = 1.0 if rec["fields"]["psi2_corr"] > 0 else -1.0
dm = cic_delta(q + D * psi1 + D2 * sgn * psi2)
dr = cic_delta(q + D * p1_ref + D2 * p2_ref)
dz = cic_delta(q + D * p1_ref)                                                     # Zel'dovich of the reference: the size of the 2LPT term
rec["C_start"] = dict(a_ini=a_ini, D=D, D2=D2, psi2_sign_applied=sgn, sigma_model=float(dm.std()), sigma_reference=float(dr.std()),
                      skew_model=float((dm ** 3).mean() / dm.std() ** 3), skew_reference=float((dr ** 3).mean() / dr.std() ** 3))
pc = pk_bins(dm, dr, edges)
for r in pc:
    r["P_model_over_D2camb"] = r.pop("P_model_over_camb") / D ** 2
    r["P_ref_over_D2camb"] = r.pop("P_ref_over_camb") / D ** 2
rec["C_start_power"] = pc
bm, br, bz = bispec(dm, tris, dk), bispec(dr, tris, dk), bispec(dz, tris, dk)
rec["C_start_bispectrum"] = [dict(kind=n_, k=a["k"], B_model=a["B"], B_ref=b["B"], B_model_over_ref=a["B"] / b["B"], Q_model=a["Q"], Q_ref=b["Q"],
                                  Q_zeldovich_ref=z["Q"]) for n_, a, b, z in zip(names, bm, br, bz)]
print(f"[ic] (C) 2LPT start density at a = {a_ini:g} (D {D:.4f}, D2 {D2:.5f}): sigma model {rec['C_start']['sigma_model']:.4f} reference "
      f"{rec['C_start']['sigma_reference']:.4f}; skewness {rec['C_start']['skew_model']:+.4f} / {rec['C_start']['skew_reference']:+.4f}", flush=True)
print("[ic]     power:   k     P_model/(D^2 P_CAMB)   P_model/P_ref - 1    1 - r", flush=True)
for r in pc:
    print(f"[ic]     {r['k']:8.4f}   {r['P_model_over_D2camb']:9.4f}           {r['P_model_over_ref'] - 1:+10.2e}   {r['one_minus_r']:9.2e}", flush=True)
print("[ic]     bispectrum: triangle, Q_model, Q_reference, B_model / B_ref - 1, (Q of the reference's Zel'dovich start)", flush=True)
for r in rec["C_start_bispectrum"]:
    print(f"[ic]     {r['kind']:12s} k = ({r['k'][0]:.3f}, {r['k'][1]:.3f}, {r['k'][2]:.3f})   {r['Q_model']:+.4f}   {r['Q_ref']:+.4f}   {r['B_model_over_ref'] - 1:+.2e}   ({r['Q_zeldovich_ref']:+.4f})", flush=True)
# control (2026-11-16): is the start-density difference the IC's BAND LIMIT (its operators are fitted to 0.65 k_Nyq and carry no power
# above)? The same comparison against the FFT reference low-passed at 0.65 k_Nyq (delta, psi_1 filtered; psi_2 from the filtered delta).
lp = lambda f: onp.fft.irfftn(onp.where(K <= 0.65 * kN, onp.fft.rfftn(f), 0.0), s=(N,) * 3)
d_bl = lp(d_ref)
p1_bl = onp.stack([lp(p1_ref[..., a]) for a in range(3)], -1)
with jax.default_device(jax.devices("cpu")[0]):
    p2_bl = onp.asarray(fft_2lpt(jax.numpy.asarray(d_bl), BOX)[1], onp.float64)
db = cic_delta(q + D * p1_bl + D2 * p2_bl)
pcb = pk_bins(dm, db, edges)
bb = bispec(db, tris, dk)
rec["C_control_band_limited_reference"] = dict(
    psi2_rms_rel=rel(psi2 * sgn, p2_bl), psi1_rms_rel=rel(psi1, p1_bl), sigma_reference_bl=float(db.std()), skew_reference_bl=float((db ** 3).mean() / db.std() ** 3),
    power=[dict(k=r["k"], P_model_over_ref=r["P_model_over_ref"], one_minus_r=r["one_minus_r"]) for r in pcb],
    bispectrum=[dict(kind=n_, k=a_["k"], B_model_over_ref=a_["B"] / b_["B"]) for n_, a_, b_ in zip(names, bm, bb)])
print(f"[ic] control, reference LOW-PASSED at 0.65 k_Nyq: psi_1 rms rel {rel(psi1, p1_bl):.2e}, psi_2 {rel(psi2 * sgn, p2_bl):.2e}; start sigma "
      f"{db.std():.4f}, skewness {(db ** 3).mean() / db.std() ** 3:+.4f}", flush=True)
print("[ic]     start power P_model / P_ref(band-limited) - 1: " + " ".join(f"{r['P_model_over_ref'] - 1:+.1e}" for r in pcb), flush=True)
print("[ic]     start bispectrum B_model / B_ref(band-limited) - 1: " + " ".join(f"{a_['B'] / b_['B'] - 1:+.1e}" for a_, b_ in zip(bm, bb)), flush=True)
tag = os.environ.get("GATE_TAG", f"n{int(round(1000 / h))}_c{C}_lev{PH.ic_levels(LH.DX)}")
(REPO / "results" / f"ic_pk_bispectrum_vs_camb_{tag}.json").write_text(json.dumps(rec, indent=1))
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    kk = onp.array([r["k"] for r in rec["A_linear_power"]])
    sc = onp.array([r["scatter"] for r in rec["A_linear_power"]])
    ax[0].fill_between(kk, 1 - sc, 1 + sc, color="0.85", label="cosmic variance")
    ax[0].plot(kk, [r["P_model_over_camb"] for r in rec["A_linear_power"]], "o-", ms=3, label="FFT-free IC / CAMB")
    ax[0].plot(kk, [r["P_ref_over_camb"] for r in rec["A_linear_power"]], "x--", ms=4, label="FFT realisation / CAMB")
    ax[0].set_xscale("log"); ax[0].set_xlabel("k [h/Mpc]"); ax[0].set_ylabel("P / P_CAMB"); ax[0].legend(frameon=False); ax[0].set_title("linear field, absolute")
    ax[1].plot(kk, [r["P_model_over_ref"] - 1 for r in rec["A_linear_power"]], "o-", ms=3, label="linear field")
    ax[1].plot(kk, [r["P_model_over_ref"] - 1 for r in rec["C_start_power"]], "s-", ms=3, label=f"2LPT start (a = {a_ini:g})")
    ax[1].axhline(0, color="k", lw=0.5); ax[1].set_xscale("log"); ax[1].set_xlabel("k [h/Mpc]"); ax[1].set_ylabel("P_model / P_FFT - 1 (same noise)")
    ax[1].legend(frameon=False); ax[1].set_title("FFT-free IC vs FFT realisation")
    eq = [r for r in rec["C_start_bispectrum"] if r["kind"] == "equilateral"]; sq = [r for r in rec["C_start_bispectrum"] if r["kind"] == "squeezed"]
    ax[2].plot([r["k"][0] for r in eq], [r["B_model_over_ref"] - 1 for r in eq], "o-", ms=4, label="equilateral")
    ax[2].plot([r["k"][1] for r in sq], [r["B_model_over_ref"] - 1 for r in sq], "s-", ms=4, label=f"squeezed (k_long = {kc[0]:.3f})")
    ax[2].axhline(0, color="k", lw=0.5); ax[2].set_xscale("log"); ax[2].set_xlabel("k [h/Mpc]"); ax[2].set_ylabel("B_model / B_FFT - 1"); ax[2].legend(frameon=False)
    ax[2].set_title("2LPT start bispectrum")
    fig.suptitle(f"FFT-free IC vs CAMB: {int(round(1000 / h))} per Gpc/h, {BOX:.0f} Mpc/h box, {PH.ic_levels(LH.DX)}-level IC")
    fig.tight_layout()
    (REPO / "figures").mkdir(exist_ok=True)
    fig.savefig(REPO / "figures" / f"ic_pk_bispectrum_vs_camb_{tag}.png", dpi=130)
except Exception as e:                                      # noqa: BLE001
    print("[ic] figure not written:", e, flush=True)
