"""Tracer field-level Fisher forecasts at several number densities, and the n = 1e-3 chains of both matched pairs (SAMPLING_RESULTS 9.186; user 2026-12-04).
Linear-Lagrangian-bias tracer 1 + b delta_L, b = 0.3 SAMPLED, 128^3 / 500 Mpc/h, 15.6 Mpc/h cells, self-mock 1000 at the truth, flat cosmology prior.
Fisher = Gauss-Newton with the phases marginalised (PCG 150 its, FD step 3e-5), Gaussian white noise 1 / n (an approximation to the Poisson information at
a few tracers per cell). Gaussians centred on the truth. Chains: truth-started, self-mocks 1000-1003 pooled, from trajectory BURN (argv 1, default 30):
GG = Gaussian noise + Gaussian likelihood (trc_GGn3), PP = Poisson counts + Poisson block-count likelihood (trc_PPn3). CPU only.
-> figures/cosmo3_tracer_nbar_fisher_corner.{png,pdf}, figures/cosmo3_tracer_n1e3_pairs_corner.{png,pdf}, results/cosmo3_tracer_nbar_fisher.json"""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from hyppm.plotting.style import use_prd_style       # noqa: E402
from hyppm.plotting.corner import corner             # noqa: E402
import cmocean                                       # noqa: E402
from matplotlib.colors import to_hex                 # noqa: E402
use_prd_style(); R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); TR = np.array([0.3152, 0.8079, 0.6736, 0.3]); rng = np.random.default_rng(0); BURN = int(sys.argv[1]) if len(sys.argv) > 1 else 30
J = np.array(json.loads((ROOT / "results/cosmo3_dm_pk_fisher_mf2k2.json").read_text())["J"]); NM = [r"$\Omega_m$", r"$\sigma_8$", r"$h$", r"$b$"]; bal = cmocean.cm.balance
RUNS = (("0.05", "b03", to_hex(bal(0.99))), ("0.005", "n5e3", to_hex(bal(0.86))), ("0.001", "n1e3", to_hex(bal(0.72))), ("0.0003", "n3e4", to_hex(bal(0.60))))
LAB = {"0.05": r"5\times10^{-2}", "0.005": r"5\times10^{-3}", "0.001": r"10^{-3}", "0.0003": r"3\times10^{-4}"}; out = {}; C = {}
for nb, tag, col in RUNS:
    f = R / f"cosmo3_muse_trc_fish_{tag}_s1000/jhmc/fisher_gn.json"
    if not f.exists():
        print(f"n {nb}: no Fisher yet"); continue
    z = json.loads(f.read_text()); F = np.array(z["F_marg"]); A = np.eye(4); A[:3, :3] = J; A = A @ np.diag(z["sd_y"]); w = np.linalg.eigvalsh(F)
    out[nb] = dict(eig_F_marg_y=w.tolist(), eig_H_tt_y=np.linalg.eigvalsh(np.array(z["H_tt"])).tolist(), cg_rel=z["cg_rel"], shot=1 / float(nb), tracers_per_cell=float(nb) * 15.625 ** 3)
    if w.min() <= 0:
        print(f"n {nb}: F_marg eig {np.round(w, 4)} INDEFINITE (softest eigenvalue below the method's resolution): not plotted"); continue
    c = A @ np.linalg.inv(F) @ A.T; C[nb] = (c, col); sd = np.sqrt(np.diag(c)); out[nb].update(sd=sd.tolist(), sd_bias_held=np.sqrt(np.diag(A[:3, :3] @ np.linalg.inv(F[:3, :3]) @ A[:3, :3].T)).tolist())
    print(f"n {nb} (shot {1 / float(nb):.0f}, {out[nb]['tracers_per_cell']:.1f} per cell): F_marg eig (y) {np.round(w, 4)}; sd (Om, s8, h, b) bias free {np.round(sd, 4)}; bias held {np.round(out[nb]['sd_bias_held'], 4)}; CG rel {np.round(z['cg_rel'], 4)}")
if C:
    series = {rf"$\bar n = {LAB[k]}$": rng.multivariate_normal(TR, c, 60000) for k, (c, _) in C.items()}
    fig, _ = corner(series, names=NM, truth=TR.tolist(), colors=[col for _, col in C.values()], title="tracer field-level Fisher forecasts by number density " + r"[$(h/{\rm Mpc})^3$]" + "\n" + r"$1 + b\,\delta_L$, $b = 0.3$ sampled, 15.6 Mpc/h cells, flat cosmology prior")
    for e in ("png", "pdf"):
        fig.savefig(ROOT / "figures" / f"cosmo3_tracer_nbar_fisher_corner.{e}", dpi=170)


def chains(pat):
    q = []; n = []
    for s in range(1000, 1004):
        f = R / f"cosmo3_muse_{pat.format(s)}/jhmc/chain_c0.json"
        if f.exists():
            x = np.array([[r["Om"], r["s8"], r["h"], r["p"][3]] for r in json.loads(f.read_text())["rec"]])[BURN:]; n.append(len(x))
            if len(x) > 8:
                q.append(x)
    return q, n


GREY = "#8c8c8c"; ser = {}; cols = []
if "0.001" in C:
    ser[r"Fisher forecast, $\bar n = 10^{-3}$"] = rng.multivariate_normal(TR, C["0.001"][0], 60000); cols.append("#1f1f1e")
for nm, pat, col in (("Gaussian noise + Gaussian likelihood", "trc_GGn3_s{}", GREY), ("Poisson counts + Poisson likelihood", "trc_PPn3_s{}", to_hex(bal(0.80)))):
    q, n = chains(pat)
    if q:
        o = np.array([x.mean(0) - TR for x in q]); a = np.concatenate(q); ser[f"{nm} ({len(a)} traj., {len(q)} mocks)"] = a; cols.append(col)
        e = o.std(0, ddof=1) / np.sqrt(len(o)) if len(o) > 1 else np.full(4, np.nan)
        out[nm] = dict(n=n, mean_offset=o.mean(0).tolist(), err_offset=e.tolist(), pooled_sd=a.std(0).tolist(), per_seed_offset=o.tolist(), per_seed_sd=[x.std(0).tolist() for x in q])
        print(f"{nm}: n {n}; mean - truth {np.round(o.mean(0), 4)} +- {np.round(e, 4)}; pooled sd {np.round(a.std(0), 4)}; mean chain sd {np.round(np.mean([x.std(0) for x in q], 0), 4)}")
if len(ser) > 1:
    fig, _ = corner(ser, names=NM, truth=TR.tolist(), colors=cols, title=r"tracer at $\bar n = 10^{-3}\,(h/{\rm Mpc})^3$, $b = 0.3$ sampled, 15.6 Mpc/h cells" + "\ntruth-started chains (unconverged), self-mocks 1000-1003 pooled")
    for e in ("png", "pdf"):
        fig.savefig(ROOT / "figures" / f"cosmo3_tracer_n1e3_pairs_corner.{e}", dpi=170)
(ROOT / "results/cosmo3_tracer_nbar_fisher.json").write_text(json.dumps(out, indent=1))
