"""Field-level Gauss-Newton Fisher forecasts of the MATTER field at the four likelihood smoothing scales, overlaid (SAMPLING_RESULTS 9.181 / 9.185): pyramid
levels 3 / 2 / 1 / 0 = 31.2 / 15.6 / 7.8 / 3.9 Mpc/h cells, self-mock 1000 at the truth, the level-2 K2 noise model at every level, PCG 150 its, FDE 3e-5.
The marginal Fisher's softest eigenvalue is unresolved (negative at levels 1 / 0): negative eigenvalues are set to zero and EVERY level is shown combined
with the same P(k)-posterior prior of this mock (like for like); the P(k) posterior itself is the grey reference. Gaussians centred on the truth. CPU only.
-> figures/cosmo3_fisher_levels_corner.{png,pdf}, results/cosmo3_fisher_levels.json"""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from hyppm.plotting.style import use_prd_style       # noqa: E402
from hyppm.plotting.corner import corner             # noqa: E402
import cmocean                                       # noqa: E402
from matplotlib.colors import to_hex                 # noqa: E402
use_prd_style(); R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); TR = np.array([0.3152, 0.8079, 0.6736]); SDT = np.array([0.0017, 0.02, 0.006]); rng = np.random.default_rng(0)
J = np.array(json.loads((ROOT / "results/cosmo3_dm_pk_fisher_mf2k2.json").read_text())["J"]); A = J @ np.diag(SDT); iA = np.linalg.inv(A)
pkq = np.load(R / "cosmo3_dm_pk_baseline_mf2k2/samples_1000.npz")["q"].astype(float); Ppk = np.linalg.inv(np.cov(pkq.T)); CELL = {3: "31.2", 2: "15.6", 1: "7.8", 0: "3.9"}
series = {r"$P(k)$ posterior (the prior)": rng.multivariate_normal(TR, np.cov(pkq.T), 60000)}; cols = ["#8c8c8c"]; out = {}
for lev, v in ((3, 0.60), (2, 0.72), (1, 0.84), (0, 0.97)):
    f = R / f"cosmo3_muse_jdm2w_fishJ{lev}_s1000/jhmc/fisher_gn.json"
    if not f.exists():
        print("level", lev, "missing"); continue
    F = np.array(json.loads(f.read_text())["F_marg"]); w, V = np.linalg.eigh(F); Fq = iA.T @ (V @ np.diag(np.maximum(w, 0.0)) @ V.T) @ iA; C = np.linalg.inv(Fq + Ppk)
    alone = np.sqrt(np.diag(A @ np.linalg.inv(F) @ A.T)).tolist() if w.min() > 0 else None
    out[str(lev)] = dict(cell=CELL[lev], eig_F_marg=w.tolist(), sd_with_pk_prior=np.sqrt(np.diag(C)).tolist(), sd_alone=alone)
    print(f"level {lev} ({CELL[lev]} Mpc/h): eig {np.round(w, 3)}  sd with the P(k) prior {np.round(np.sqrt(np.diag(C)), 4)}  alone {None if alone is None else np.round(alone, 4)}")
    series[f"field Fisher, {CELL[lev]} Mpc/h" + (" (none)" if lev == 0 else "")] = rng.multivariate_normal(TR, C, 60000); cols.append(to_hex(cmocean.cm.balance(v)))
fig, _ = corner(series, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$"], truth=TR.tolist(), colors=cols, title="matter field: Gauss-Newton Fisher by smoothing scale\n" + r"each combined with the $P(k)$-posterior prior")
for e in ("png", "pdf"):
    fig.savefig(ROOT / "figures" / f"cosmo3_fisher_levels_corner.{e}", dpi=170)
out["pk_posterior_sd"] = pkq.std(0).tolist(); (ROOT / "results/cosmo3_fisher_levels.json").write_text(json.dumps(out, indent=1))
