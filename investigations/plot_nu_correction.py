# SAMPLING_RESULTS 9.64: posteriors with and without the data converted from Abacus's cb power to the model's total-matter convention, P -> P / (P_cb / P_tot)(k).
import sys, numpy as np, matplotlib; matplotlib.use("Agg"); sys.path.insert(0, ".."); from hyppm.plotting.corner import corner
R = "/pscratch/sd/c/cjacobus/hyppm_runs"
def load(f):
    A = np.load(f); P = A[:, A.shape[1] // 3:].reshape(-1, A.shape[-1]); return np.c_[P[:, 0], np.exp(P[:, 1]), P[:, 2]]
sets = [("pgd_stack", r"PGD + virial forward, 216-box stack ($27\,$Gpc$^3$), $k \leq 0.3$", f"{R}/cosmo3_pk_sat_pgdL/chains_stackA216_free_k0.3.npy", f"{R}/cosmo3_pk_sat_pgdL/chains_nu_stackA216_free_k0.3.npy"),
        ("prior_4box", r"calibrated prior, $4 \times 2\,$Gpc$/h$ ($32\,$Gpc$^3$), $k \leq 0.3$", f"{R}/cosmo3_pk_sat_fog6/chains_cO_c000all_free_k0.3.npy", f"{R}/cosmo3_pk_sat_fog6/chains_nuall_c000all_free_k0.3.npy"),
        ("prior_1gpc", r"calibrated prior, continuous $1\,$Gpc$/h$ box, $k \leq 0.3$", f"{R}/cosmo3_pk_sat_fog6/chains_cO_hb1g_free_k0.3.npy", f"{R}/cosmo3_pk_sat_fog6/chains_nuhb_hb1g_free_k0.3.npy")]
for tag, title, a, b in sets:
    S = {r"as before (data = $P_{cb}$)": load(a), r"data $\times\, P_{tot} / P_{cb}$": load(b)}
    for k, v in S.items():
        print(tag, k, " ".join(f"{n} {v[:, i].mean():.4f} +- {v[:, i].std():.4f}" for i, n in enumerate(("Om", "s8", "h"))))
    fig, ax = corner(S, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$"], truth=[0.3152, 0.8079, 0.6736], title=title)
    for e in ("png", "pdf"):
        fig.savefig(f"../figures/nu_correction_corner_{tag}.{e}", dpi=200)
