"""SAMPLING_RESULTS 9.48 corners, house PRD style: HEFT P(k), phases marginalised, coefficients free, real-HOD Abacus 216 stacked boxes (27 Gpc^3) vs 216 self-mocks, CAMB forward; and the EH forward for comparison.
    python plot_cosmo3_stack_corner.py [KMAX]  ->  figures/cosmo3_pk_stack216_small_{theta,phys}_k<KMAX>.{png,pdf} (with the single-box posterior overlaid)"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
from hyppm.plotting.corner import corner

kc = sys.argv[1] if len(sys.argv) > 1 else "0.2"
R = "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat"; FIG = "/global/u1/c/cjacobus/LocalPM/figures"
LO = np.array([0.15, np.log(0.68), 0.55]); HI = np.array([0.50, np.log(0.95), 0.85])


def load(d, tgt):
    E = np.load(f"{d}/emu.npz"); DEG = int(E["deg"]); A = np.load(f"{d}/chains_{tgt}_free_k{kc}.npy"); n = A.shape[1]; p = A[:, n // 3:].reshape(-1, A.shape[-1])[:, :3]
    z = 2 * (p - LO) / (HI - LO) - 1; t = [np.ones(len(z))]
    for a in range(DEG + 1):
        for b in range(DEG + 1 - a):
            for c in range(DEG + 1 - a - b):
                if a + b + c > 0:
                    t.append(z[:, 0] ** a * z[:, 1] ** b * z[:, 2] ** c)
    return p, np.stack(t, -1) @ E["bA"]


pA, lA = load(R + "_camb", "stackA216"); pM, lM = load(R + "_camb", "stackM216"); pE, _ = load(R, "stackA216")
# the small-box posterior: the 7 held-out boxes one at a time on the CAMB forward, pooled (a mixture showing where single boxes sit, NOT a combined constraint)
_s = [load(R + "_camb", b) for b in ("3001", "3003", "3005", "3009", "3012", "3013", "3014")]; pS = np.concatenate([q[0] for q in _s]); lS = np.concatenate([q[1] for q in _s])
SMALL = "Abacus, one box (0.125 Gpc$^3$; 7 pooled)"
th = lambda p, l: np.stack([100 * p[:, 0] * p[:, 2] ** 2, l, p[:, 2]], -1); ph = lambda p: np.stack([p[:, 0], np.exp(p[:, 1]), p[:, 2]], -1)
for lab, S, names, tr, nm in (("theta", {SMALL: th(pS, lS), "Abacus, 216 boxes": th(pA, lA), "self-mocks, 216 boxes": th(pM, lM)}, [r"$100\,\omega_m$", r"$\ln(10^{10}A_s)$", r"$h$"], [14.303, 3.0364, 0.6736], "CAMB forward"),
                              ("phys", {SMALL: ph(pS), "Abacus, CAMB forward": ph(pA), "Abacus, EH forward": ph(pE), "self-mocks, CAMB forward": ph(pM)}, [r"$\Omega_m$", r"$\sigma_8$", r"$h$"], [0.31522, 0.8079, 0.6736], "")):
    fig, axes = corner(S, names, truth=tr, cell=2.0, title=f"HEFT $P(k)$, phases marginalised\ncoefficients free, $k \\leq {kc}$, 27 Gpc$^3$" + (f"\n{nm}" if nm else ""))
    out = f"{FIG}/cosmo3_pk_stack216_small_{lab}_k{kc}"; fig.savefig(out + ".png", dpi=200); fig.savefig(out + ".pdf"); print("written", out)
