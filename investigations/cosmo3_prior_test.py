"""SAMPLING_RESULTS 9.61: is the theta marginal of cosmo3.py's prior-only chain the exact prior? Rule fixed before the run: PASS needs ESS >= 500 in each of omega_m, ln A, h, Omega_m, and chi^2 (8 equal-probability bins) and KS p > 0.01 on samples thinned by 2 tau_max.
    python cosmo3_prior_test.py TAG WLO WHI HLO HHI"""
import json, sys
import numpy as np
from scipy import stats
import glob
tag = sys.argv[1]; WL, WH, HL, HH = [float(v) for v in sys.argv[2:6]]; XS = []; USS = []; ACC = []
for f in sorted(glob.glob(f"/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_{tag}/chain*/state.npz")):
    h = json.loads(str(np.load(f, allow_pickle=True)["hist"]))[200:]
    if len(h) < 300:
        continue
    A = np.array([x["th"] for x in h]); XS.append(np.c_[A, A[:, 0] / A[:, 2] ** 2]); USS.append(np.array([x["U"] for x in h])); ACC.append(np.array([x["acc"] for x in h]))
U = np.concatenate(USS); acc = np.concatenate(ACC); N = sum(map(len, XS)); nc = len(XS)
rg = np.random.default_rng(7); T = rg.random((4000000, 3)) * np.array([WH - WL, 3.0, HH - HL]) + np.array([WL, 1.5, HL]); O = T[:, 0] / T[:, 2] ** 2; ok = (O > 0.1) & (O < 0.7); E = np.c_[T[ok], O[ok]]; names = ("omega_m", "lnA", "h", "Omega_m"); tau = []
for i in range(4):
    cs = []
    for X in XS:
        Ni = len(X); x = X[:, i] - np.concatenate(XS)[:, i].mean(); f = np.fft.rfft(x, 2 * Ni); ac = np.fft.irfft(np.abs(f) ** 2)[:Ni]; ac /= ac[0]; c = 1.0; m = 1
        while m < Ni // 2 and m < 5 * c:
            c += 2 * ac[m]; m += 1
        cs.append(c)
    tau.append(float(np.mean(cs)))
th = max(2, int(np.ceil(2 * max(tau)))); ess = [N / t for t in tau]; ps = []; print(f"{tag}: {nc} chains, N {N}, acceptance {acc.mean():.2f}, thin {th} -> {N // th} samples; mean U {U.mean():.1f} (expected {0.5 * 128 ** 3:.1f})")
for i, n in enumerate(names):
    y = np.concatenate([X[::th, i] for X in XS]); ed = np.quantile(E[:, i], np.linspace(0, 1, 9)); ed[0] -= 1; ed[-1] += 1; o = np.histogram(y, ed)[0]; ex = len(y) / 8; p = stats.chisquare(o, np.full(8, ex)).pvalue; ks = stats.ks_2samp(y, E[rg.integers(0, len(E), 200000), i]).pvalue; ps += [p, ks]; print(f"  {n:8s} tau {tau[i]:7.1f} ESS {ess[i]:7.0f} chi2 p {p:.3f} KS p {ks:.3f} bins {o.tolist()} (expect {ex:.0f}); mean {np.concatenate(XS)[:, i].mean():.4f} vs {E[:, i].mean():.4f}")
print(f"  VERDICT: {'PASS' if min(ess) >= 500 and min(ps) > 0.01 else ('FAIL' if min(ess) >= 500 else 'not enough samples yet')} (min ESS {min(ess):.0f}, min p {min(ps):.3f})", flush=True)
