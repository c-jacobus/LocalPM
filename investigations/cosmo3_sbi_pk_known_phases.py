"""P0 + P2 band powers WITH vs WITHOUT known phases on the same simulated box (SAMPLING_RESULTS 9.124). GPU for the 9 forwards.
    source cosmo3_sbi_env.sh; CUDA_VISIBLE_DEVICES=0 SB_RUN=g128_k03 SB_N=0 python cosmo3_sbi_pk_known_phases.py INDEX BANK
INDEX = a simulation of g128_k03 (seed, theta, phases and noise are reproducible from the index), BANK = the SBI run(s) holding its band powers.
  unknown phases : the SBI band-power posterior of that simulation (cosmo3_sbi_score_fit: regression + local-linear ABC over the bank).
  known phases   : the fixed-phase likelihood of the SAME band powers -- model = band powers of forward(theta, TRUE phases) (+ the noise bias),
                   covariance = the noise-only scatter at those phases (400 noise draws; no sample variance), Gaussian, one Gauss-Newton step
                   from the truth with central-difference derivatives (as 9.114's P(k) estimate), times the flat prior box.
-> figures/cosmo3_sbi_pk_known_vs_unknown_<INDEX>.png, results/cosmo3_sbi_pk_known_vs_unknown_<INDEX>.json
"""
import json, sys
from pathlib import Path
import numpy as onp
IDX, BANK = int(sys.argv[1]), sys.argv[2]; sys.argv = [sys.argv[0], "none"]
import cosmo3_sbi_score as S                          # noqa: E402  (SB_N=0: nothing runs; gives sim_at, pk_summary, prior_draw)
import cosmo3_sbi_score_fit as F                      # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm.plotting.corner import corner             # noqa: E402

M = S.M; seed = S.SEED0 + 7 * IDX; p = S.prior_draw(IDX); LO, HI = S.LO, S.HI; sig_n = 1 / onp.sqrt(M.N_BAR * M.DX ** 3)


def noise():
    rng = onp.random.default_rng(seed); rng.standard_normal(M.SHAPE); return rng.standard_normal(M.SHAPE) * sig_n     # the data's own noise field


def model(pp):                                         # noise-free galaxy field at the TRUE phases
    return onp.asarray(S.sim_at(seed, pp)[0]) - noise()


m0 = model(p); d = m0 + noise(); z = onp.load(S.SRC / f"sim_{IDX:05d}.npz"); x = S.pk_summary(d)
print(f"sim {IDX}: theta {onp.round(p[:4], 4)}; regenerated field vs stored: max |diff| {onp.abs(d - z['d']).max():.2e} (field sigma {d.std():.2f}); band powers vs stored max rel {onp.abs(x / z['pk'] - 1).max():.1e}")
print(f"ABSOLUTE CHECK: sigma_8 {float(z['s8']):.4f}; galaxy field mean {d.mean():.4f} sigma {d.std():.3f} max {d.max():.1f}; noise sigma per cell {sig_n:.3f}")
rng = onp.random.default_rng(1); XS = onp.stack([S.pk_summary(m0 + rng.standard_normal(M.SHAPE) * sig_n) for _ in range(400)]); mu0 = XS.mean(0); C = onp.cov(XS.T); nb = len(x)
h = onp.array([0.002, 0.02, 0.005, 0.01]); D = onp.zeros((nb, 4)); lin = []
for j in range(4):
    pp, pm = p.copy(), p.copy(); pp[j] += h[j]; pm[j] -= h[j]; xp, xm, x0 = S.pk_summary(model(pp)), S.pk_summary(model(pm)), S.pk_summary(m0)
    D[:, j] = (xp - xm) / (2 * h[j]); lin.append(float(onp.abs((xp + xm - 2 * x0)).max() / onp.abs(xp - xm).max()))
Ci = onp.linalg.inv(C) * (400 - nb - 2) / (400 - 1); Fm = D.T @ Ci @ D; cov = onp.linalg.inv(Fm); th = p[:4] + cov @ D.T @ Ci @ (x - mu0); chi2 = float((x - mu0) @ Ci @ (x - mu0))
print(f"known phases: {nb} band powers, noise-only relative sd of P0 bins {onp.round(onp.sqrt(onp.diag(C))[0::2] / mu0[0::2], 4)[:4]}...; chi^2 of the data at the truth {chi2:.1f} / {nb}; FD second-difference / first-difference {onp.round(lin, 3)}")

its, P, s8, T, U, pk, _ = F.load(BANK); Y = onp.c_[P, P[:, 0] / P[:, 2] ** 2, s8]; ids = sum([[int(f.stem.split('_')[1]) for f in sorted((F.R / f'cosmo3_sbi_{r}').glob('t_*.npz'))] for r in BANK.split('@')[0].split('+')], [])
pos = ids.index(IDX); assert onp.allclose(P[pos], p[:4]); Zb = (P - 0.5 * (LO + HI)) / (HI - LO)
qd = lambda Z: onp.stack([onp.ones(len(Z))] + [Z[:, i] for i in range(4)] + [Z[:, i] * Z[:, j] for i in range(4) for j in range(i, 4)], 1)
bs8 = onp.linalg.lstsq(qd(Zb), s8, rcond=None)[0]; cols = [4, 5, 2, 3]; rg = onp.random.default_rng(0); Sm = {}; out = dict(index=IDX, truth=Y[pos, cols].tolist(), chi2=chi2, nb=nb)
Xpk = onp.c_[onp.log(onp.abs(pk[:, 0::2])), pk[:, 1::2] / pk[:, 0::2]]; tp = F.crossfit(Xpk, P, quad=False)
for lab, Th in [(r"$P_0+P_2$, unknown phases (SBI)", tp), ("field summary + band powers, unknown phases (SBI)", F.crossfit(onp.c_[T[:, -1], tp], P, quad=True))]:
    adj, w = F.abc_one(Th, Y, pos); Sm[lab] = adj[rg.choice(len(w), 6000, p=w)][:, cols]; m = w @ adj; s = onp.sqrt(w @ (adj - m) ** 2); out[lab] = dict(mean=m[cols].tolist(), sd=s[cols].tolist())
    print(f"{lab:52s} " + " ".join(f"{a:.4f}+-{b:.4f} ({(a - t) / b:+.1f})" for a, b, t in zip(m[cols], s[cols], Y[pos, cols])))
G = rg.multivariate_normal(th, cov, 40000); YG = onp.c_[G, G[:, 0] / G[:, 2] ** 2, qd((G - 0.5 * (LO + HI)) / (HI - LO)) @ bs8]; inb = ((G > LO) & (G < HI)).all(1)
for lab, sel in [(r"$P_0+P_2$, KNOWN phases (fixed-phase likelihood, no prior)", onp.ones(len(G), bool)), (r"$P_0+P_2$, KNOWN phases x the prior box", inb)]:
    m, s = YG[sel].mean(0), YG[sel].std(0); out[lab] = dict(mean=m[cols].tolist(), sd=s[cols].tolist(), frac=float(sel.mean()))
    print(f"{lab:52s} " + " ".join(f"{a:.4f}+-{b:.4f} ({(a - t) / b:+.1f})" for a, b, t in zip(m[cols], s[cols], Y[pos, cols])) + f"   ({sel.mean():.2f} of the Gaussian)")
Sm[r"$P_0+P_2$, KNOWN phases x the prior box"] = YG[inb][:, cols]; out["known_theta"] = th.tolist(); out["known_cov"] = cov.tolist()
print("truth " + " ".join(f"{v:.4f}" for v in Y[pos, cols]) + "   known-phase sd (omega_m, lnA, h, b1): " + " ".join(f"{v:.4f}" for v in onp.sqrt(onp.diag(cov))))
fig, _ = corner(Sm, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$", r"$b_1$"], truth=list(Y[pos, cols]), title=f"$P_0+P_2$ with and without known phases, same box\n500 Mpc/$h$, 128$^3$, $k\\leq0.3$, self-mock {IDX}")
root = Path(__file__).resolve().parents[1]; o = root / "figures" / f"cosmo3_sbi_pk_known_vs_unknown_{IDX}.png"; fig.savefig(o, dpi=170); (root / "results" / f"cosmo3_sbi_pk_known_vs_unknown_{IDX}.json").write_text(json.dumps(out, indent=1)); print("->", o)
