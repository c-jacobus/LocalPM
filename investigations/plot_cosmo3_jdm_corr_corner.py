"""Corner plot: Abacus ph3001, the field-level chains with the Laplacian-kernel correction against the P(k)-only and uncorrected field-level fits (9.168).

    python plot_cosmo3_jdm_corr_corner.py [--skip 20]   -> figures/cosmo3_jdm_corr_corner_abacus3001.png, results/cosmo3_jdm_corr_corner.json

Series: P(k) only (grey; cosmo3_dm_pk_baseline samples_aba_3001); field level, no correction, truth-free start (red; jdm2w_aba_L2, 4 chains, samples with
the cosmology moves, first 40 dropped); field level with the double Laplacian kernel marginalised (dark red) and held (near-black red, when it has > skip + 30
trajectories), both started at the truth (jdm2w_ainv_L2_Clap-lap2-{marg,fixed}_b3001, one chain each, first --skip trajectories dropped). DM-only, 128^3 /
500 Mpc/h, 2x mesh, 15.6 Mpc/h cells. The corrected chains are single, short chains started at the truth: their widths are lower bounds."""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from hyppm.plotting.corner import corner             # noqa: E402
import cmocean                                       # noqa: E402
from matplotlib.colors import to_hex                 # noqa: E402
a = sys.argv[1:]; SKIP = int(a[a.index("--skip") + 1]) if "--skip" in a else 20; R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); TR = np.array([0.3152, 0.808, 0.6736]); bal = cmocean.cm.balance; out = {}
load = lambda f, tm: np.array([[q["Om"], q["s8"], q["h"]] for q in json.loads(f.read_text())["rec"] if (q.get("tm") or not tm)])
pk = np.load(R / "cosmo3_dm_pk_baseline_mf2/samples_aba_3001.npz")["q"].astype(float); fld = np.concatenate([x[40:] for x in (load(f, True) for f in sorted((R / "cosmo3_muse_jdm2w_aba_L2/jhmc").glob("chain_c*.json"))) if len(x) > 60])
series = {"$P(k)$ only": pk, "field, no correction (truth-free start)": fld}; cols = ["#8c8c8c", to_hex(bal(0.72))]
for key, lab, col in (("marg", "field + double kernel, marginalised (truth start)", to_hex(bal(0.88))), ("fixed", "field + double kernel, held (truth start)", "#3d0c10")):
    f = R / f"cosmo3_muse_jdm2w_ainv_L2_Clap-lap2-{key}_b3001/jhmc/chain_c0.json"
    if f.exists() and len(load(f, False)) > SKIP + 30:
        series[lab] = load(f, False)[SKIP:]; cols.append(col)
for k, v in series.items():
    m, s = v.mean(0), v.std(0); out[k] = dict(n=len(v), mean=m.tolist(), sd=s.tolist(), pull=((m - TR) / s).tolist(), offset_in_pk_sd=((m - pk.mean(0)) / pk.std(0)).tolist())
    print(f"{k:52s} n {len(v):6d}  mean {np.round(m, 4)}  sd {np.round(s, 4)}  (mean - truth) / sd {np.round((m - TR) / s, 2)}  (mean - P(k) mean) / P(k) sd {np.round((m - pk.mean(0)) / pk.std(0), 2)}")
fig, _ = corner(series, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$"], truth=TR.tolist(), colors=cols, title="Abacus ph3001, dark matter, 15.6 $h^{-1}$ Mpc cells\n$P(k)$ only and field level, with and without the Laplacian kernel")
fig.savefig(ROOT / "figures" / "cosmo3_jdm_corr_corner_abacus3001.png", dpi=170); (ROOT / "results" / "cosmo3_jdm_corr_corner.json").write_text(json.dumps(out, indent=1))
