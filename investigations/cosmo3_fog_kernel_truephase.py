"""KNOWN phases: which FoG form and strength describes Abacus at the field level, and does it agree with the P(k)-level quadrupole? (SAMPLING_RESULTS 9.145)

    source cosmo3_sbi_env.sh (RES=128); export OM_VIR_KERNEL=kick|gauss|laplace; SB_N=0 SB_RUN=x python cosmo3_fog_kernel_truephase.py [boxes=3001,3000,3002,3003]

At each box's TRUE whitened phases and the true theta (cosmo3_sbi_aba128: 128^3 / 500 Mpc/h, 3.9 Mpc/h cells), for alpha on a grid (traced through
tab['vir_alpha'], one process per kernel): the model field with (a) the fiducial HEFT coefficients, (b) the 4 coefficients refit by least squares in the
band k <= 0.3 (the constant held at 1). Per alpha, averaged over the boxes:
  R(k)     residual power |d - m|^2 x N_BAR per k band (1 = the likelihood's white noise), and its mu-split (|mu| < 1/3, 1/3-2/3, > 2/3)
  chi2     sum over the band's modes of |d - m|^2 N_BAR / dof     (the field-level misfit the chain sees at the true phases)
  r(k)     cross-correlation of model and data
  dP2      (P2_data - P2_model) / P0_data per k band              (the P(k)-level quadrupole test of 9.142 d)
The question: is the alpha that minimises chi2 the alpha that zeroes dP2?  kick: NO expected (9.144 d); gauss / laplace: should be.
-> results/cosmo3_fog_kernel_truephase_<kernel>.json
"""
import json, os, sys
from pathlib import Path
import numpy as onp
BOXES = [int(v) for v in (sys.argv[1] if len(sys.argv) > 1 else "3001,3000,3002,3003").split(",")]; sys.argv = [sys.argv[0], "none"]
import jax, jax.numpy as jnp                           # noqa: E402
import cosmo3_sbi_score as S                           # noqa: E402
M = S.M; n = M.RES; BOX = M.BOX; KER = os.environ.get("OM_VIR_KERNEL", "kick"); R = Path("/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_sbi_aba128"); p = onp.asarray(S.P0); NB = M.N_BAR
ALPHAS = [float(v) for v in os.environ.get("FK_ALPHAS", "0,0.3,0.6,0.9,1.2,1.5,1.8").split(",")]; ed = onp.array([0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]); nb = len(ed) - 1
k1 = 2 * onp.pi * onp.fft.fftfreq(n, BOX / n); k3 = 2 * onp.pi * onp.fft.rfftfreq(n, BOX / n); KM = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2)
MU = onp.abs(k3)[None, None, :] / onp.where(KM > 0, KM, 1); W = onp.full(KM.shape, 2.0); W[..., 0] = 1; W[..., -1] = 1; ok = (KM > 0) & (KM <= ed[-1]); IB = onp.digitize(KM, ed) - 1; IM = onp.minimum((MU * 3).astype(int), 2)
nrm = BOX ** 3 / n ** 6; dof = float(W[ok].sum()); Sv, vf, tb = S.T3.pack(jnp.asarray(p[:3]))
chan = jax.jit(lambda s, a: S.SPF(S.GCH(s, Sv, vf, dict(tb, vir_alpha=a)), jnp.zeros(M.SHAPE)))


def band(x):
    return onp.bincount(IB[ok], (W * x)[ok], nb) / onp.bincount(IB[ok], W[ok], nb)


def bandmu(x):
    j = (IB * 3 + IM)[ok]; return (onp.bincount(j, (W * x)[ok], nb * 3) / onp.bincount(j, W[ok], nb * 3)).reshape(nb, 3)


def metrics(Fd, Fm):
    r = Fd - Fm; pr = onp.abs(r) ** 2 * nrm; pd, pm = onp.abs(Fd) ** 2 * nrm, onp.abs(Fm) ** 2 * nrm; L2 = 2.5 * (3 * MU ** 2 - 1)
    return dict(R=(band(pr) * NB).tolist(), Rmu=(bandmu(pr) * NB).tolist(), chi2=float((W * pr)[ok].sum() * NB / dof), chi2_k02=float((W * pr)[ok & (KM <= 0.2)].sum() * NB / W[ok & (KM <= 0.2)].sum()),
                r=(band((Fd * onp.conj(Fm)).real * nrm) / onp.sqrt(band(pd) * band(pm))).tolist(), dP2=((band(pd * L2) - band(pm * L2)) / band(pd)).tolist(), P0ratio=(band(pd) / (band(pm) + 1 / NB)).tolist())


out = dict(kernel=KER, alphas=ALPHAS, boxes=BOXES, edges=ed.tolist(), fid={}, fit={}, coef={})
for b in BOXES:
    d = onp.load(R / f"sim_{b:05d}.npz")["d"].astype(float); s = jnp.asarray(onp.load(R / f"strue_{b:05d}.npy").astype(float)); Fd = onp.fft.rfftn(d - d.mean())
    for a in ALPHAS:
        Gf, dd = chan(s, jnp.asarray(a)); Gf = onp.asarray(Gf); dd = onp.asarray(dd); FG = onp.fft.rfftn(Gf - Gf.mean(axis=(1, 2, 3), keepdims=True), axes=(1, 2, 3)); F0 = onp.fft.rfftn(-dd - (-dd).mean())
        Fm = F0 + onp.tensordot(p[3:], FG, 1); out["fid"].setdefault(str(a), []).append(metrics(Fd, Fm))
        wm = (W * ok); A_ = onp.array([[(wm * (FG[i] * onp.conj(FG[j])).real).sum() for j in range(4)] for i in range(4)]); B_ = onp.array([(wm * (FG[i] * onp.conj(Fd - F0)).real).sum() for i in range(4)])
        c = onp.linalg.solve(A_, B_); out["fit"].setdefault(str(a), []).append(metrics(Fd, F0 + onp.tensordot(c, FG, 1))); out["coef"].setdefault(str(a), []).append(c.tolist())
        if b == BOXES[0]:
            m_ = -dd + onp.tensordot(p[3:], Gf, 1); print(f"[{KER}] ph{b} alpha {a}: model mean {m_.mean():.5f} sigma {m_.std():.4f} max {m_.max():.1f}", flush=True)
av = lambda key, a, q: onp.mean([onp.asarray(m_[q]) for m_ in out[key][str(a)]], 0)
print(f"\n[{KER}] {len(BOXES)} boxes at the TRUE phases, k <= 0.3; k bands {ed}; fiducial coefficients {onp.round(p[3:], 3)}")
for key, lab in (("fid", "FIDUCIAL coefficients"), ("fit", "coefficients REFIT per alpha")):
    print(f"\n  {lab}\n  alpha   chi2/dof  (k<=0.2)   R(k) x N_BAR per band                          dP2/P0 per band                              r(k) per band")
    for a in ALPHAS:
        print(f"  {a:4.1f}   {av(key, a, 'chi2'):8.4f}  {av(key, a, 'chi2_k02'):8.4f}   " + " ".join(f"{v:6.3f}" for v in av(key, a, 'R')) + "   " + " ".join(f"{v:+6.3f}" for v in av(key, a, 'dP2')) + "   " + " ".join(f"{v:.4f}" for v in av(key, a, 'r')))
    c2 = [av(key, a, "chi2") for a in ALPHAS]; q2 = [float(onp.abs(av(key, a, "dP2")[2:4]).mean()) for a in ALPHAS]
    print(f"  -> field-level chi2 minimum at alpha {ALPHAS[int(onp.argmin(c2))]} ({min(c2):.4f}); quadrupole |dP2| (k 0.1-0.2) minimum at alpha {ALPHAS[int(onp.argmin(q2))]} ({min(q2):.3f})")
print("\n  refit coefficients (mean over boxes) per alpha: " + "; ".join(f"{a}: {onp.round(onp.mean(out['coef'][str(a)], 0), 3)}" for a in ALPHAS))
print("  R(k, mu) x N_BAR at the chi2-best alpha (refit), rows k bands, cols |mu| thirds:\n" + onp.array2string(av("fit", ALPHAS[int(onp.argmin([av('fit', a, 'chi2') for a in ALPHAS]))], "Rmu"), precision=3))
(Path(__file__).resolve().parents[1] / "results" / f"cosmo3_fog_kernel_truephase_{KER}.json").write_text(json.dumps(out, indent=1))
