"""KNOWN phases with the GAUSSIAN-PYRAMID likelihood instead of the hard k mask (SAMPLING_RESULTS 9.150): does the ranking of FoG forms survive a real-space cut?

    source cosmo3_sbi_env.sh (RES=128); export OM_LIK_GPYR=l OM_VIR_...; SB_N=0 SB_RUN=x python cosmo3_pyr_truephase.py TAG [boxes]

chi2_pyr = n dx^3 r^T A^T (A A^T)^-1 A r with A = (decimate-by-2 o [1,2,1]/4 blur)^l per axis (omega_hmc_open bias_normal, 7.35) -- the likelihood of the
coarse-grained residual with its own (correlated) noise, FFT-free; dof = (RES / 2^l)^3 coarse cells. At each box's TRUE phases and theta the 4 HEFT
coefficients are refit UNDER THIS METRIC for alpha on a grid; the hard-mask chi2 (k <= 0.3 and k <= 0.2) of the SAME fields with their own refit is
printed beside it. Level l at dx 3.9: cells 7.8 / 15.6 / 31 Mpc/h (Nyquist k 0.40 / 0.20 / 0.10) for l = 1 / 2 / 3.  -> results/cosmo3_pyr_truephase_<TAG>.json
"""
import json, os, sys
from pathlib import Path
import numpy as onp
TAG = sys.argv[1]; BOXES = [int(v) for v in (sys.argv[2] if len(sys.argv) > 2 else "3001,3000").split(",")]; sys.argv = [sys.argv[0], "none"]
import jax, jax.numpy as jnp                           # noqa: E402
import cosmo3_sbi_score as S                           # noqa: E402
M = S.M; n = M.RES; BOX = M.BOX; LEV = M.GPYR; R = Path("/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_sbi_aba128"); p = onp.asarray(S.P0); NB = M.N_BAR; assert LEV > 0
ALPHAS = [float(v) for v in os.environ.get("FK_ALPHAS", "0,0.6,0.9,1.2").split(",")]; BM = os.environ.get("OM_VIR_BIMODAL") == "1"; Sv, vf, tb = S.T3.pack(jnp.asarray(p[:3])); dofp = (n // 2 ** LEV) ** 3
k1 = 2 * onp.pi * onp.fft.fftfreq(n, BOX / n); k3 = 2 * onp.pi * onp.fft.rfftfreq(n, BOX / n); KM = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2); W = onp.full(KM.shape, 2.0); W[..., 0] = 1; W[..., -1] = 1
out = dict(tag=TAG, level=LEV, alphas=ALPHAS, res={})


def mask_chi2(Gf, dres, kc):                            # hard mask, own refit: r = dres - c . Gf in k <= kc
    ok = (KM > 0) & (KM <= kc); wm = W * ok; X = onp.fft.rfftn(Gf - Gf.mean(axis=(1, 2, 3), keepdims=True), axes=(1, 2, 3)); Fd = onp.fft.rfftn(dres - dres.mean())
    A_ = onp.array([[(wm * (X[i] * onp.conj(X[j])).real).sum() for j in range(4)] for i in range(4)]); B_ = onp.array([(wm * (X[i] * onp.conj(Fd)).real).sum() for i in range(4)]); c = onp.linalg.solve(A_, B_)
    return float((wm * onp.abs(Fd - onp.tensordot(c, X, 1)) ** 2).sum() * BOX ** 3 / n ** 6 * NB / wm.sum())


for b in BOXES:
    d = jnp.asarray(onp.load(R / f"sim_{b:05d}.npz")["d"].astype(float)); s = jnp.asarray(onp.load(R / f"strue_{b:05d}.npy").astype(float))
    for a in ALPHAS:
        G = S.GCH(s, Sv, vf, dict(tb, vir_alpha=a)); A_, B_, C_ = [onp.asarray(v) for v in M.BIAS_NORMAL(G, d)]; c = onp.linalg.solve(A_, B_); Gf, dres = [onp.asarray(v) for v in S.SPF(G, d)]
        out["res"].setdefault(str(a), []).append(dict(chi2_pyr=float((C_ - B_ @ c) / dofp), c=c.tolist(), chi2_k03=mask_chi2(Gf, dres, 0.3), chi2_k02=mask_chi2(Gf, dres, 0.2)))
    print(f"[{TAG}] box {b} done", flush=True)
av = lambda a, q: float(onp.mean([m_[q] for m_ in out["res"][str(a)]])); print(f"\n[{TAG}] pyramid level {LEV} (cells {BOX / n * 2 ** LEV:.1f} Mpc/h, {dofp} coarse cells), kernel {os.environ.get('OM_VIR_KERNEL', 'kick')}{' bimodal' if BM else ''}, R {os.environ.get('OM_VIR_RCELLS')} cells, {len(BOXES)} boxes")
print(" alpha   chi2_pyr/dof   mask k<=0.3   mask k<=0.2   coefficients refit under the pyramid metric")
for a in ALPHAS:
    print(f"  {a:3.1f}     {av(a, 'chi2_pyr'):.4f}        {av(a, 'chi2_k03'):.4f}       {av(a, 'chi2_k02'):.4f}      {onp.round(onp.mean([m_['c'] for m_ in out['res'][str(a)]], 0), 3)}")
(Path(__file__).resolve().parents[1] / "results" / f"cosmo3_pyr_truephase_{TAG}.json").write_text(json.dumps(out, indent=1))
