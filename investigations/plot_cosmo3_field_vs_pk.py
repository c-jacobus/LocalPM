# SAMPLING_RESULTS 9.58: the free-phase field chains started at the true phases, second half of both chains, against the P(k) posterior of the same 500 Mpc/h field: Abacus ph3001 and the self-mock (seed 5).
import json, sys, numpy as np, matplotlib; matplotlib.use("Agg"); sys.path.insert(0, ".."); from hyppm.plotting.corner import corner
R = "/pscratch/sd/c/cjacobus/hyppm_runs"
def field(tag):
    out = []
    for c in (0, 1):
        h = json.loads(str(np.load(f"{R}/cosmo3_{tag}/chain{c}/state.npz", allow_pickle=True)["hist"])); A = np.array([(x["Om"], x["s8"], x["th"][2]) for x in h]); out.append(A[len(A) // 2:])
    return np.concatenate(out)
def pk(f):
    A = np.load(f); P = A[:, A.shape[1] // 3:].reshape(-1, A.shape[-1]); return np.c_[P[:, 0], np.exp(P[:, 1]), P[:, 2]]
S = {"Abacus ph3001, field": field("true3001"), "Abacus ph3001, $P(k)$": pk(f"{R}/cosmo3_pk_sat/chains_3001_free_k0.3.npy"), "self-mock, field": field("truemock5"), "self-mock, $P(k)$": pk(f"{R}/cosmo3_pk_sat/chains_fm5_fieldmock5_free_k0.3.npy")}
for k, v in S.items():
    print(f"{k:24s} n {len(v):6d} Om {v[:, 0].mean():.4f} +- {v[:, 0].std():.4f}  s8 {v[:, 1].mean():.4f} +- {v[:, 1].std():.4f}  h {v[:, 2].mean():.4f} +- {v[:, 2].std():.4f}")
fig, ax = corner(S, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$"], truth=[0.3152, 0.8079, 0.6736], smooth=1.5, title="500 Mpc$/h$ box, field chains from the true phases")
for e in ("png", "pdf"):
    fig.savefig(f"../figures/cosmo3_field_vs_pk_true_start.{e}", dpi=200)
