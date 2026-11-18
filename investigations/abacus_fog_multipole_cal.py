"""SAMPLING_RESULTS 9.50: the HEFT + FoG calibration with the kernel fit to the MULTIPOLES (P0, P2 at k <= 0.3) instead of the phases; x by the field regression at k <= 0.2 at each (f_s, sigma_1), as before. On the fit half of the true-IC boxes (train + every other stack box) only. -> results/abacus_heft_fixed_afog.json, in abacus_heft_fixed's format for cosmo3_pk (C3P_CAL=fog)."""
import json, sys
from pathlib import Path
import numpy as onp
PF = sys.argv[1]; R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); MD = R / "abacus_trueic_modes"; RES = Path("/global/u1/c/cjacobus/LocalPM/results")
phs = [l.strip() for l in open(PF) if l.strip()]; TRAIN = ["3000", "3002", "3004", "3007", "3011"]; STK = [p for p in phs if p not in TRAIN]; FIT = TRAIN + STK[::2]
meta = onp.load(MD / "meta.npz"); k, kz, w = meta["k"], meta["kz"], meta["w"]; mu = kz / k; L2 = 0.5 * (3 * mu ** 2 - 1); V = 500.0 ** 3; nb = 15; kf = 2 * onp.pi / 500; ed = kf * (0.5 + 2 * onp.arange(nb + 1)); ib = onp.digitize(k, ed) - 1; ok = (ib >= 0) & (ib < nb); cnt = onp.bincount(ib[ok], w[ok], nb); b1 = lambda f: onp.bincount(ib[ok], (w * f)[ok], nb) / cnt; kc = 0.5 * (ed[1:] + ed[:-1])
BX = {p: dict(onp.load(MD / f"ph{p}.npz")) for p in FIT}; Kf = lambda fs, sg: (1 - fs) + fs * onp.exp(-0.5 * (kz * sg) ** 2); use = kc <= 0.3
def ols(K):
    s_ = k <= 0.2; ws = w[s_]; A = onp.zeros((4, 4)); b = onp.zeros(4)
    for z in BX.values():
        G = z["O"][:, s_] * K[s_]; mm = z["m"]; H = G[1:] - (mm[1:] / mm[0])[:, None] * G[0]; r = z["T"][s_] - G[0]; A += ((H * ws) @ H.conj().T).real; b += ((H * ws) @ r.conj()).real
    return onp.linalg.solve(A, b)
def stats(x, K):
    S0, S2, E0, D0 = [], [], [], []
    for z in BX.values():
        G = z["O"] * K; mm = z["m"]; g = G[0] + x @ (G[1:] - (mm[1:] / mm[0])[:, None] * G[0]); d = z["T"]; e = d - g
        Pd = b1(abs(d) ** 2) * V; D0.append(Pd); S0.append(b1(abs(g) ** 2) * V); S2.append((5 * b1(abs(d) ** 2 * L2) * V - 5 * b1(abs(g) ** 2 * L2) * V) / Pd); E0.append(b1(abs(e) ** 2) * V)
    Pe = onp.mean(E0, 0); return Pe, onp.mean((onp.array(D0) - onp.array(S0) - Pe) / onp.array(D0), 0), onp.mean(S2, 0)
best = []
for fs in onp.arange(0.20, 0.421, 0.02):
    for sg in onp.arange(4.0, 10.01, 0.5):
        K = Kf(fs, sg); x = ols(K); Pe, d0, d2 = stats(x, K); best.append((float((d0[use] ** 2).sum() + (d2[use] ** 2).sum()), float(fs), float(sg)))
best.sort(); v, fs, sg = best[0]; K = Kf(fs, sg); x = ols(K); Pe, d0, d2 = stats(x, K)
print(f"best f_s {fs:.2f} sigma_1 {sg:.1f}; next: {[(round(b[1], 2), round(b[2], 1)) for b in best[1:4]]}; x {onp.round(x, 4)}"); print("P0 data/(model+P_e)-1 %", onp.round(100 * d0, 2)); print("P2 (data-model)/P0 %", onp.round(100 * d2, 2)); print("P_e / P_shot", onp.round(Pe / (V / onp.mean([z['n'] for z in BX.values()])), 3))
json.dump(dict(hods=dict(sat=dict(mean1=dict(x=x.tolist(), fs=fs, sigma=sg, Pe=Pe.tolist())))), open(RES / "abacus_heft_fixed_afog.json", "w"), indent=1)
