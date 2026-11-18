"""SAMPLING_RESULTS 9.50: HEFT P(k), phases marginalised, coefficients free, CAMB forward, 216 stacked real-HOD boxes: the FoG kernel fit to phases (9.48) vs fit to the multipoles, with the self-mocks. Chains trapped in the local optimum against the h edge (ln P ~ 110 below the main solution, modes check in results/cosmo3-pkfog-modes.out) are dropped.
    python plot_cosmo3_fog_corner.py  ->  figures/cosmo3_pk_fog_{phys,theta}_k{0.2,0.3}.{png,pdf}; results/cosmo3_pk_fog_final.json"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
from hyppm.plotting.corner import corner

R = "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat"; FIG = "/global/u1/c/cjacobus/LocalPM/figures"; RES = "/global/u1/c/cjacobus/LocalPM/results"
LO = np.array([0.15, np.log(0.68), 0.55]); HI = np.array([0.50, np.log(0.95), 0.85]); T = dict(Om=0.31522, s8=0.8079, h=0.6736, omega_m=0.14303, lnA=3.0364)


def load(d, tgt, kc):
    E = np.load(f"{d}/emu.npz"); DEG = int(E["deg"]); A = np.load(f"{d}/chains_{tgt}_free_k{kc}.npy"); n = A.shape[1]; Q = A[:, n // 3:]
    med = np.median(Q[:, :, 0].mean(1)); keep = np.abs(Q[:, :, 0].mean(1) - med) < 0.02       # the trapped chain differs by 0.08 in Omega_m
    Q = Q[keep]; w = Q[:, :, 0].mean(1); nn = Q.shape[1]; Bv = nn * w.var(ddof=1); Wv = Q[:, :, 0].var(1, ddof=1).mean(); rh = float(np.sqrt(((nn - 1) / nn * Wv + Bv / nn) / Wv)); f = Q.reshape(-1, Q.shape[-1]); p = f[:, :3]
    z = 2 * (p - LO) / (HI - LO) - 1; t = [np.ones(len(z))]
    for a in range(DEG + 1):
        for b in range(DEG + 1 - a):
            for c in range(DEG + 1 - a - b):
                if a + b + c > 0:
                    t.append(z[:, 0] ** a * z[:, 1] ** b * z[:, 2] ** c)
    lnA = np.stack(t, -1) @ E["bA"]
    return dict(Om=p[:, 0], s8=np.exp(p[:, 1]), h=p[:, 2], omega_m=p[:, 0] * p[:, 2] ** 2, lnA=lnA, x=f[:, 3:7], a=f[:, 7], rhat=rh, nchain=int(keep.sum()))


OUT = {}
for kc in ("0.2", "0.3"):
    S = {"Abacus, multipole kernel": load(R + "_fog", "stackA216", kc), "Abacus, phase kernel": load(R + "_camb", "stackA216", kc), "self-mocks": load(R + "_fog", "stackM216", kc)}
    for nm, v in S.items():
        OUT[f"{nm} k{kc}"] = {p: [float(v[p].mean()), float(v[p].std()), float((v[p].mean() - T[p]) / v[p].std())] for p in T}; OUT[f"{nm} k{kc}"].update(rhat=v["rhat"], nchain=v["nchain"], a=float(v["a"].mean()), x=v["x"].mean(0).tolist())
        print(f"k{kc} {nm:26s}: " + " ".join(f"{p} {v[p].mean():.4f}+-{v[p].std():.4f} ({(v[p].mean() - T[p]) / v[p].std():+.1f})" for p in T) + f" | R-hat {v['rhat']:.3f}, {v['nchain']} chains, a {v['a'].mean():.2f}, x {np.round(v['x'].mean(0), 2)}")
    for lab, keys, names, tr in (("phys", ("Om", "s8", "h"), [r"$\Omega_m$", r"$\sigma_8$", r"$h$"], [0.31522, 0.8079, 0.6736]), ("theta", ("omega_m", "lnA", "h"), [r"$100\,\omega_m$", r"$\ln(10^{10}A_s)$", r"$h$"], [14.303, 3.0364, 0.6736])):
        G = {nm: np.stack([(100 if q == "omega_m" else 1) * v[q] for q in keys], -1) for nm, v in S.items()}
        fig, ax = corner(G, names, truth=tr, cell=2.0, title=f"HEFT $P(k)$, phases marginalised\ncoefficients free, $k \\leq {kc}$, 27 Gpc$^3$, CAMB forward")
        o = f"{FIG}/cosmo3_pk_fog_{lab}_k{kc}"; fig.savefig(o + ".png", dpi=200); fig.savefig(o + ".pdf")
json.dump(OUT, open(f"{RES}/cosmo3_pk_fog_final.json", "w"), indent=1)
