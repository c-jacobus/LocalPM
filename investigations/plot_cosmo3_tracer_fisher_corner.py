"""Field-level Gauss-Newton Fisher forecasts (SAMPLING_RESULTS 9.181 / 9.184): the matter field directly (K2 model-error noise) against the dense
linear-Lagrangian-bias tracer (b 0.5, n 0.05, white shot noise) with the bias held and with it free (marginalised). Self-mock 1000 at the truth, 128^3 /
500 Mpc/h, 15.6 Mpc/h cells, no cosmology prior. Gaussians centred on the truth. CPU only.  -> figures/cosmo3_tracer_fisher_corner.{png,pdf}"""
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
J = np.array(json.loads((ROOT / "results/cosmo3_dm_pk_fisher_mf2k2.json").read_text())["J"]); A3 = J @ np.diag(SDT)
Fd = np.array(json.loads((R / "cosmo3_muse_jdm2w_fishJ2_s1000/jhmc/fisher_gn.json").read_text())["F_marg"]); z = json.loads((R / "cosmo3_muse_trc_fish_s1000/jhmc/fisher_gn.json").read_text())
F = np.array(z["F_marg"]); A4 = np.eye(4); A4[:3, :3] = J; A4 = A4 @ np.diag(z["sd_y"])
C = {r"matter directly": A3 @ np.linalg.inv(Fd) @ A3.T, r"tracer, bias held": A3 @ np.linalg.inv(F[:3, :3]) @ A3.T, r"tracer, bias free": (A4 @ np.linalg.inv(F) @ A4.T)[:3, :3]}
for k, c in C.items():
    print(k, "sd (Om, s8, h)", np.round(np.sqrt(np.diag(c)), 4))
series = {k: rng.multivariate_normal(TR, c, 60000) for k, c in C.items()}
fig, _ = corner(series, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$"], truth=TR.tolist(), colors=["#1f1f1e", to_hex(cmocean.cm.balance(0.80)), to_hex(cmocean.cm.balance(0.62))],
                title="field-level Fisher forecasts (Gauss-Newton), 15.6 Mpc/h cells\n" + r"tracer: $1 + b\,\delta_L$, $b = 0.5$, $\bar n = 0.05\,(h/{\rm Mpc})^3$; no cosmology prior")
for e in ("png", "pdf"):
    fig.savefig(ROOT / "figures" / f"cosmo3_tracer_fisher_corner.{e}", dpi=170)
