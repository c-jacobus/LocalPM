# SAMPLING_RESULTS 9.52: calibrated bias + kernel prior, Omega_m, sigma_8, h on Abacus c000 and its 1 Gpc/h box against a control mock. Usage: plot_cosmo_prior_corner.py TAG KMAX
import sys, numpy as np, matplotlib; matplotlib.use("Agg"); sys.path.insert(0, ".."); from hyppm.plotting.corner import corner
F = "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat_fog6"; tag, kc = sys.argv[1], sys.argv[2]
def load(t):
    A = np.load(f"{F}/chains_{tag}_{t}_free_k{kc}.npy"); P = A[:, A.shape[1] // 3:].reshape(-1, A.shape[-1]); return np.c_[P[:, 0], np.exp(P[:, 1]), P[:, 2]]
S = {r"$1\,$Gpc$/h$ box": load("hb1g"), r"$4 \times 2\,$Gpc$/h$": load("c000all"), "control mock": load("mk9")}
fig, ax = corner(S, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$"], truth=[0.3152, 0.8079, 0.6736], ticks=[np.array([0.28, 0.30, 0.32, 0.34]), np.array([0.75, 0.80, 0.85, 0.90]), np.array([0.65, 0.70, 0.75])], title=rf"calibrated prior, $k \leq {kc}$")
for e in ("png", "pdf"):
    fig.savefig(f"../figures/cosmo_prior_corner_{tag}_k{kc}.{e}", dpi=200)
