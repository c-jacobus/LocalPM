"""Field-level Fisher forecasts against the truth-started chains, for the matter field directly (K2 noise) and for the Poisson tracer with the bias free
(SAMPLING_RESULTS 9.184). Chains: every mock's samples as offsets from the truth, pooled and re-centred on the truth (burn 15): matter jdm2w_invK2_s1000-1007,
tracer trc_pD_s1000-1003 (b 0.3). Fisher: Gauss-Newton at the truth of self-mock 1000 (the tracer's at b 0.5), no cosmology prior. CPU only.
-> figures/cosmo3_tracer_vs_matter_fisher_chains_corner.{png,pdf}"""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from hyppm.plotting.style import use_prd_style       # noqa: E402
from hyppm.plotting.corner import corner             # noqa: E402
import cmocean                                       # noqa: E402
from matplotlib.colors import to_hex                 # noqa: E402
use_prd_style(); R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); TR = np.array([0.3152, 0.8079, 0.6736]); SDT = np.array([0.0017, 0.02, 0.006]); rng = np.random.default_rng(0); BURN = 15
J = np.array(json.loads((ROOT / "results/cosmo3_dm_pk_fisher_mf2k2.json").read_text())["J"]); A3 = J @ np.diag(SDT)
Fd = np.array(json.loads((R / "cosmo3_muse_jdm2w_fishJ2_s1000/jhmc/fisher_gn.json").read_text())["F_marg"]); z = json.loads((R / "cosmo3_muse_trc_fish_s1000/jhmc/fisher_gn.json").read_text())
F = np.array(z["F_marg"]); A4 = np.eye(4); A4[:3, :3] = J; A4 = A4 @ np.diag(z["sd_y"]); Cm = A3 @ np.linalg.inv(Fd) @ A3.T; Ct = (A4 @ np.linalg.inv(F) @ A4.T)[:3, :3]


def pool(pat, seeds):
    out = []; ns = 0
    for s in seeds:
        f = R / f"cosmo3_muse_{pat.format(s)}/jhmc/chain_c0.json"
        if f.exists():
            q = np.array([[r["Om"], r["s8"], r["h"]] for r in json.loads(f.read_text())["rec"]])[BURN:]
            if len(q) > 20:
                out.append(q); ns += 1
    return np.concatenate(out), ns


qm, nm = pool("jdm2w_invK2_s{}", range(1000, 1008)); qt, nt = pool("trc_pD_s{}", range(1000, 1004))
BL, DBL, RD, DRD = [to_hex(cmocean.cm.balance(v)) for v in (0.30, 0.08, 0.72, 0.92)]
series = {r"matter: Fisher": rng.multivariate_normal(TR, Cm, 60000), f"matter: chains ({nm} mocks, {len(qm)} traj.)": qm, r"tracer, bias free: Fisher": rng.multivariate_normal(TR, Ct, 60000), f"tracer, bias free: chains ({nt} mocks, {len(qt)} traj.)": qt}
fig, _ = corner(series, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$"], truth=TR.tolist(), colors=[DBL, BL, DRD, RD], title="field level, 15.6 Mpc/h cells: Fisher forecast vs truth-started chains\n(chains unconverged; no cosmology prior)")
for e in ("png", "pdf"):
    fig.savefig(ROOT / "figures" / f"cosmo3_tracer_vs_matter_fisher_chains_corner.{e}", dpi=170)
for nm_, c, q in (("matter", Cm, qm), ("tracer free", Ct, qt)):
    print(nm_, "Fisher sd", np.round(np.sqrt(np.diag(c)), 4), "| pooled chains: mean - truth", np.round(q.mean(0) - TR, 4), "sd", np.round(q.std(0), 4), "n", len(q))
