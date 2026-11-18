"""Abacus ph3001 (500 Mpc/h, k <= 0.3): P0 + P2 with vs without known phases, from EXISTING chains (SAMPLING_RESULTS 9.125). CPU.
  unknown phases : 9.58's emulator chain chains_3001_free_k0.3.npy (random-phase polynomial emulator `cosmo3_pk_sat`, EH spectrum, FoG mixture HEFT,
                   free coefficients, sample-variance covariance) -- the emulator was RETIRED in 9.68 (its stack chains carried an Omega_m-up /
                   h-down offset); shown as the only unknown-phase P(k) posterior of this box on record.
  known phases   : 9.90's fixed-phase chain pkcomp_chain_heftthr_ph3001.npz (linear HEFT components on the box's own true phases, potential-width
                   HEFT, CAMB cb), raw and with the leave-one-out calibration theta - delta + N(0, C_extra).
-> figures/cosmo3_abacus_pk_known_vs_unknown_ph3001.png, results/cosmo3_abacus_pk_known_vs_unknown_ph3001.json"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.interpolate import make_interp_spline
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm.plotting.corner import corner   # noqa: E402
ROOT = Path(__file__).resolve().parents[1]; R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); rng = np.random.default_rng(3)
CT = np.load(R / "cosmo3_pk_sat/camb_table_cb.npz"); sp = make_interp_spline(CT["W"], np.log(CT["s8"]), axis=0, k=3)
s8 = lambda t: float(np.exp(make_interp_spline(CT["H"], sp(t[0]), axis=0, k=3)(t[2]))) * np.exp(0.5 * (t[1] - np.log(2.083e-9 * 1e10)))
tru = np.array([0.14303, 3.03665, 0.6736]); TR = np.array([tru[0] / tru[2] ** 2, s8(tru), tru[2]]); PK = json.load(open(ROOT / "results/cosmo3_gal_pkcomp_wide.json"))


def X_of(th, nmax=6000):
    th = th[rng.choice(len(th), min(nmax, len(th)), replace=False)]; return np.c_[th[:, 0] / th[:, 2] ** 2, [s8(t) for t in th], th[:, 2]]


A = np.load(R / "cosmo3_pk_sat/chains_3001_free_k0.3.npy"); Pu = A[:, A.shape[1] // 3:].reshape(-1, A.shape[-1]); unk = np.c_[Pu[:, 0], np.exp(Pu[:, 1]), Pu[:, 2]]   # as plot_cosmo3_field_vs_pk.py
z = np.load(R / "cosmo3_dm/pkcomp_chain_heftthr_ph3001.npz"); th = (z["c0"] + z["z"][:, :, :3] * z["HW"]).reshape(-1, 3)
bs = [b for b in PK if not b.startswith("_") and b != "3001"]; Sh = np.array([PK[b]["shift_theta"] for b in bs]); C1 = np.cov(Sh.T); w, V = np.linalg.eigh(C1 - np.mean([np.array(PK[b]["cov_theta"]) for b in bs], 0))
dl, Ce = Sh.mean(0), (V * np.maximum(w, 0)) @ V.T + C1 / len(Sh); thc = np.repeat(th, 2, 0) - dl + rng.multivariate_normal(np.zeros(3), Ce + 1e-30 * np.eye(3), 2 * len(th))
S = {r"$P_0+P_2$, unknown phases (9.58 emulator chain, retired)": unk[rng.choice(len(unk), min(6000, len(unk)), replace=False)],
     r"$P_0+P_2$, KNOWN phases, raw (9.90)": X_of(th), rf"$P_0+P_2$, KNOWN phases, calibrated (n={len(bs)})": X_of(thc)}; out = dict(truth=TR.tolist())
for k, X in S.items():
    m, s_ = X.mean(0), X.std(0); out[k] = dict(mean=m.tolist(), sd=s_.tolist(), pull=((m - TR) / s_).tolist()); print(f"{k:58s} " + " ".join(f"{m[i]:.4f}+-{s_[i]:.4f} ({(m[i] - TR[i]) / s_[i]:+.1f})" for i in range(3)))
print("truth", np.round(TR, 4))
fig, _ = corner(S, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$"], truth=TR, title="Abacus ph3001, 500 Mpc/$h$, $k\\leq0.3$: $P_0+P_2$ with and without known phases\n(existing chains; different tracer models and spectra, see 9.125)")
fig.savefig(ROOT / "figures" / "cosmo3_abacus_pk_known_vs_unknown_ph3001.png", dpi=170); json.dump(out, open(ROOT / "results" / "cosmo3_abacus_pk_known_vs_unknown_ph3001.json", "w"), indent=1)
