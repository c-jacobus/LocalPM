"""Corner plots: the field-level joint-HMC chains against the P(k)-only baseline of the SAME data (SAMPLING_RESULTS 9.162).

    python plot_cosmo3_jdm_vs_pk.py [--skip 40] [--self-chains 0,1]
        -> figures/cosmo3_jdm_vs_pk_selfmock1000.png, figures/cosmo3_jdm_vs_pk_abacus.png, results/cosmo3_jdm_vs_pk.json

DM-only, 128^3 / 500 Mpc/h, 2x force mesh, data = the density coarse-grained to 15.6 Mpc/h cells. Field level: `jdm2w_self_L2` (self-mock seed 1000) and
`jdm2w_aba_L2` (Abacus ph3001), the samples taken WITH the cosmology-only moves (9.161), the first --skip of them per chain dropped. P(k) only:
cosmo3_dm_pk_baseline.py (same coarse field, same prior box). --self-chains i,j keeps only those self-mock chains (file suffix _c<i><j>; the json key too).
Colours (user, 2026-11-19; the diagrams/ style): P(k) only = grey #8c8c8c, field level = the ATLAS red, cmocean balance(0.80). The title carries the chains' R-hat: these are the chains as they stand, not converged ones.
"""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from hyppm.plotting.corner import corner             # noqa: E402
import cmocean                                       # noqa: E402
from matplotlib.colors import to_hex                 # noqa: E402
GREY = "#8c8c8c"; RED = to_hex(cmocean.cm.balance(0.80)); SEL = [int(v) for v in sys.argv[sys.argv.index("--self-chains") + 1].split(",")] if "--self-chains" in sys.argv else None
a = sys.argv[1:]; SKIP = int(a[a.index("--skip") + 1]) if "--skip" in a else 40; R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); PK = R / "cosmo3_dm_pk_baseline_mf2"; out = {}
for run, pkf, name, lab, TR in (("jdm2w_self_L2", "samples_1000.npz", "selfmock1000", "self-mock (seed 1000)", [0.3152, 0.8079, 0.6736]),
                                ("jdm2w_aba_L2", "samples_aba_3001.npz", "abacus", "Abacus (ph3001)", [0.3152, 0.808, 0.6736])):
    ch = []; sel = SEL if name.startswith("selfmock") else None; name += "_c" + "".join(map(str, sel)) if sel else ""
    for ic, f in enumerate(sorted((R / f"cosmo3_muse_{run}/jhmc").glob("chain_c*.json"))):
        if sel is not None and ic not in sel:
            continue
        rec = json.loads(f.read_text())["rec"]; x = np.array([[q["Om"], q["s8"], q["h"]] for q in rec if q.get("tm")])
        if len(x) > SKIP + 20:
            ch.append(x[SKIP:])
    n = min(len(x) for x in ch); X = np.array([x[-n:] for x in ch]); W = X.var(1, ddof=1).mean(0); B = X.mean(1).var(0, ddof=1); rh = np.sqrt((n - 1) / n + B / W) if len(ch) > 1 else np.full(3, np.nan)
    hm = np.concatenate(ch); pk = np.load(PK / pkf)["q"].astype(float); m, s = hm.mean(0), hm.std(0); pm, ps = pk.mean(0), pk.std(0)
    out[name] = dict(chains=len(ch), per_chain=[len(x) for x in ch], field_mean=m.tolist(), field_sd=s.tolist(), rhat=rh.tolist(), pk_mean=pm.tolist(), pk_sd=ps.tolist(), truth=TR, sd_ratio_pk_over_field=(ps / s).tolist())
    title = (f"{lab}: field level vs $P(k)$ only, same data\nfield level: {len(ch)} chains x {min(len(x) for x in ch)}-{max(len(x) for x in ch)} trajectories, "
             f"$\\hat R$ = {rh[0]:.2f}, {rh[1]:.2f}, {rh[2]:.2f} (not converged)")
    fig, _ = corner({"$P(k)$ only": pk, "field level (joint HMC)": hm}, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$"], truth=TR, title=title, colors=[GREY, RED])
    fig.savefig(ROOT / "figures" / f"cosmo3_jdm_vs_pk_{name}.png", dpi=170)
    print(f"{lab}: field {len(ch)} chains {[len(x) for x in ch]} samples; mean {np.round(m, 4)} sd {np.round(s, 4)} R-hat {np.round(rh, 2)}; P(k) mean {np.round(pm, 4)} sd {np.round(ps, 4)}; "
          f"sd ratio P(k) / field {np.round(ps / s, 1)}; (field - truth) / field sd {np.round((m - np.array(TR)) / s, 2)}; (P(k) - truth) / P(k) sd {np.round((pm - np.array(TR)) / ps, 2)}; "
          f"(field - P(k) mean) / P(k) sd {np.round((m - pm) / ps, 2)}  -> figures/cosmo3_jdm_vs_pk_{name}.png")
(ROOT / "results" / "cosmo3_jdm_vs_pk.json").write_text(json.dumps(out, indent=1))
