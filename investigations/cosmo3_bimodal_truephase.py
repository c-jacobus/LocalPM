"""KNOWN phases: the BIMODAL FoG (satellite probability x one broad width) -- SAMPLING_RESULTS 9.148.

    source cosmo3_sbi_env.sh (RES=128); export OM_VIR_BIMODAL=1 OM_VIR_KERNEL=gauss|laplace OM_VIR_RCELLS=2 OM_VIR_CAP=16; SB_N=0 SB_RUN=x python cosmo3_bimodal_truephase.py [boxes] [tag]

p_i = sigmoid((depth_i - DP) / WP), sigma_i = alpha sqrt(depth_i / 3); grid over (alpha, DP, WP), traced through the table. Per point, at each box's TRUE
phases and theta, least squares in k <= 0.3: `base` (4 HEFT coefficients, everything through the bimodal deposit) and `split` (delta, delta^2 each as a
bimodal and an unsmeared channel; constant, s^2, lap unsmeared: 6 coefficients). Reported: chi2 = sum |d - m|^2 N_BAR / dof (k <= 0.3 and <= 0.2),
dP2 / P0 per k band, and the model's galaxy-weighted VELOCITY statistics from the per-particle weights (base fit): the weight in the satellite population
sum w p / sum w (Abacus f_sat 0.285), its rms width (Abacus 6.32 Mpc/h), the all-galaxy FoG rms (Abacus 3.38).  -> results/cosmo3_bimodal_truephase_<tag>.json
"""
import json, os, sys
from pathlib import Path
import numpy as onp
a_ = sys.argv[1:]; BOXES = [int(v) for v in (a_[0] if a_ else "3001,3000").split(",")]; KER = os.environ.get("OM_VIR_KERNEL", "gauss"); TAG = a_[1] if len(a_) > 1 else KER; sys.argv = [sys.argv[0], "none"]
import jax, jax.numpy as jnp                           # noqa: E402
import cosmo3_sbi_score as S                           # noqa: E402
M = S.M; n = M.RES; BOX = M.BOX; R = Path("/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_sbi_aba128"); p = onp.asarray(S.P0); NB = M.N_BAR; assert os.environ.get("OM_VIR_BIMODAL") == "1"
g = lambda k_, d_: [float(v) for v in os.environ.get(k_, d_).split(",")]; ALPHAS, DPS, WPS = g("BM_ALPHAS", "0.7,0.9,1.1,1.4"), g("BM_DPS", "40,70,100,140,190"), g("BM_WPS", "10,30")
ed = onp.array([0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]); nb = len(ed) - 1; k1 = 2 * onp.pi * onp.fft.fftfreq(n, BOX / n); k3 = 2 * onp.pi * onp.fft.rfftfreq(n, BOX / n)
KM = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2); MU = onp.abs(k3)[None, None, :] / onp.where(KM > 0, KM, 1); W = onp.full(KM.shape, 2.0); W[..., 0] = 1; W[..., -1] = 1
ok = (KM > 0) & (KM <= ed[-1]); ok2 = ok & (KM <= 0.2); IB = onp.digitize(KM, ed) - 1; nrm = BOX ** 3 / n ** 6; dof, dof2 = float(W[ok].sum()), float(W[ok2].sum()); L2 = 2.5 * (3 * MU ** 2 - 1); wm = W * ok
Sv, vf, tb = S.T3.pack(jnp.asarray(p[:3])); band = lambda x: onp.bincount(IB[ok], (W * x)[ok], nb) / onp.bincount(IB[ok], W[ok], nb)
chan = jax.jit(lambda s, a, dp, wp: S.SPF(S.GCH(s, Sv, vf, dict(tb, vir_alpha=a, vir_dp=dp, vir_wp=wp)), jnp.zeros(M.SHAPE)))


def fields(s, a, dp, wp):
    Gf, dd = chan(s, jnp.asarray(a), jnp.asarray(dp), jnp.asarray(wp)); Gf = onp.asarray(Gf); dd = onp.asarray(dd)
    return onp.fft.rfftn(-dd - (-dd).mean()), onp.fft.rfftn(Gf - Gf.mean(axis=(1, 2, 3), keepdims=True), axes=(1, 2, 3))


def fit(Fd, F0, X):
    X = onp.asarray(X); A_ = onp.array([[(wm * (X[i] * onp.conj(X[j])).real).sum() for j in range(len(X))] for i in range(len(X))]); B_ = onp.array([(wm * (X[i] * onp.conj(Fd - F0)).real).sum() for i in range(len(X))])
    c = onp.linalg.solve(A_, B_); Fm = F0 + onp.tensordot(c, X, 1); pr = onp.abs(Fd - Fm) ** 2 * nrm; pd, pm = onp.abs(Fd) ** 2 * nrm, onp.abs(Fm) ** 2 * nrm
    return dict(chi2=float((W * pr)[ok].sum() * NB / dof), chi2_k02=float((W * pr)[ok2].sum() * NB / dof2), dP2=((band(pd * L2) - band(pm * L2)) / band(pd)).tolist(),
                r=(band((Fd * onp.conj(Fm)).real * nrm) / onp.sqrt(band(pd) * band(pm))).tolist(), P0=(band(pd) / (band(pm) + 1 / NB)).tolist(), c=c.tolist())


out = dict(kernel=KER, rcells=os.environ.get("OM_VIR_RCELLS"), boxes=BOXES, res={}, vel={})
for b in BOXES:
    d = onp.load(R / f"sim_{b:05d}.npz")["d"].astype(float); s = jnp.asarray(onp.load(R / f"strue_{b:05d}.npy").astype(float)); Fd = onp.fft.rfftn(d - d.mean()); F00, FG0 = fields(s, 1.0, 1e9, 10.0)
    ops, _s1, _vl, dep = [onp.asarray(v, float) for v in M.PART_DIAG(s, Sv, vf, tb)]
    if b == BOXES[0]:
        print(f"[{TAG}] box {b}: well depth percentiles 50/75/90/95/99/99.9: {onp.round(onp.percentile(dep, [50, 75, 90, 95, 99, 99.9]), 1)}; unsmeared-only (no FoG) base chi2 {fit(Fd, F00, list(FG0))['chi2']:.4f}", flush=True)
    for a in ALPHAS:
        for dp in DPS:
            for wp in WPS:
                F0, FG = fields(s, a, dp, wp); key = f"{a}|{dp}|{wp}"; fb = fit(Fd, F0, list(FG)); out["res"].setdefault(key + "|base", []).append(fb)
                out["res"].setdefault(key + "|split", []).append(fit(Fd, F00, [FG0[0], FG[0], FG0[1], FG[1], FG0[2], FG0[3]]))
                w = 1 + onp.tensordot(onp.asarray(fb["c"]), ops[1:], 1); ps = 1 / (1 + onp.exp(-(dep - dp) / wp)); sg = a * onp.sqrt(onp.maximum(dep, 0) / 3); sg = sg / (1 + (sg / M.VIR_CAP) ** 4) ** 0.25
                out["vel"].setdefault(key, []).append([float((w * ps).sum() / w.sum()), float(onp.sqrt((w * ps * sg ** 2).sum() / (w * ps).sum())), float(onp.sqrt((w * ps * sg ** 2).sum() / w.sum()))])
    print(f"[{TAG}] box {b} done", flush=True)
av = lambda key, q: onp.mean([onp.asarray(m_[q]) for m_ in out["res"][key]], 0); rows = []
for a in ALPHAS:
    for dp in DPS:
        for wp in WPS:
            k_ = f"{a}|{dp}|{wp}"; v = onp.mean(out["vel"][k_], 0); rows.append((float(av(k_ + "|base", "chi2")), a, dp, wp, av(k_ + "|base", "chi2_k02"), av(k_ + "|base", "dP2"), float(av(k_ + "|split", "chi2")), av(k_ + "|split", "dP2"), v, av(k_ + "|base", "c")))
rows.sort(key=lambda r_: r_[0])
print(f"\n[{TAG}] BIMODAL FoG, kernel {KER}, R {os.environ.get('OM_VIR_RCELLS')} cells, {len(BOXES)} boxes at the TRUE phases, k <= 0.3. Abacus: satellite weight 0.285, satellite rms 6.32, all-galaxy FoG rms 3.38 Mpc/h\n"
      " alpha   DP   WP   chi2 base (k<=.2)  dP2/P0 .1-.15 .15-.2 .25-.3 | chi2 split  dP2 .15-.2 | sat weight  sat rms  FoG rms | c_delta c_d2 c_s2 c_lap")
for r_ in rows[:14] + rows[-3:]:
    print(f"  {r_[1]:3.1f}  {r_[2]:4.0f} {r_[3]:4.0f}   {r_[0]:.4f}  {r_[4]:.4f}    {r_[5][2]:+.3f} {r_[5][3]:+.3f} {r_[5][5]:+.3f}     | {r_[6]:.4f}    {r_[7][3]:+.3f}     |   {r_[8][0]:.3f}     {r_[8][1]:5.2f}    {r_[8][2]:5.2f}  | " + " ".join(f"{v:.3f}" for v in r_[9]))
(Path(__file__).resolve().parents[1] / "results" / f"cosmo3_bimodal_truephase_{TAG}.json").write_text(json.dumps(out, indent=1))
