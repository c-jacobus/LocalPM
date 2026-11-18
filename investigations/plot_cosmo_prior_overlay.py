# SAMPLING_RESULTS 9.53: widened (k^2 noise + model-error covariance, k2mf) against unwidened (9.52 prior, d3), same data, one figure per target. Usage: plot_cosmo_prior_overlay.py [KMAX]
import sys, numpy as np, matplotlib; matplotlib.use("Agg"); sys.path.insert(0, ".."); from hyppm.plotting.corner import corner
F = "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat_fog6"; kc = sys.argv[1] if len(sys.argv) > 1 else "0.3"
def load(tg, t):
    A = np.load(f"{F}/chains_{tg}_{t}_free_k{kc}.npy"); P = A[:, A.shape[1] // 3:].reshape(-1, A.shape[-1]); return np.c_[P[:, 0], np.exp(P[:, 1]), P[:, 2]]
for t, lab in (("hb1g", r"$1\,$Gpc$/h$ box"), ("c000p0", r"$2\,$Gpc$/h$ box, ph0")):
    S = {"unwidened": load("d3", t), "widened": load("k2mf", t)}
    fig, ax = corner(S, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$"], truth=[0.3152, 0.8079, 0.6736], ticks=[np.array([0.27, 0.29, 0.31, 0.33]), np.array([0.75, 0.80, 0.85, 0.90]), np.array([0.65, 0.70, 0.75])], title=rf"{lab}, $k \leq {kc}$")
    for e in ("png", "pdf"):
        fig.savefig(f"../figures/cosmo_prior_overlay_{t}_k{kc}.{e}", dpi=200)
