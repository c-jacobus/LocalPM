"""Movement and posterior bias of the tracer chains (SAMPLING_RESULTS 9.184). CPU only.

    python cosmo3_tracer_chain_summary.py [burn]      (burn = trajectories dropped, default 40)

Runs: $R/cosmo3_muse_trc_{ph,pf}_s<seed>/jhmc/chain_c0.json (Poisson self-mocks, bias held / free), the DM-only level-2 K2 reference jdm2w_invK2_s<seed>.
Per chain: n, mean - truth and sd in (Om, s8, h[, b]); the integrated autocorrelation time tau (Sokal window) and effective sample size per parameter and
along the ridge axis; pull = (mean - truth) / (sd sqrt(tau / n)) = the offset in units of the chain's own Monte-Carlo error; rms step per trajectory.
Per arm over seeds: the mean offset and its scatter / sqrt(N) (the posterior-bias test: at the truth of each mock the mean offset must be consistent with 0
within the posterior width / sqrt(N seeds)). With the Fisher file (trc_fish_s1000/jhmc/fisher_gn.json) the Gauss-Newton forecast widths are printed.
-> results/cosmo3_tracer_chain_summary.json
"""
import json, sys
from pathlib import Path
import numpy as np
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); ROOT = Path(__file__).resolve().parents[1]; BURN = int(sys.argv[1]) if len(sys.argv) > 1 else 40
TR = np.array([0.3152, 0.8079, 0.6736, 0.5]); SDT = np.array([0.0017, 0.02, 0.006]); out = {}
J = np.array(json.loads((ROOT / "results/cosmo3_dm_pk_fisher_mf2k2.json").read_text())["J"]); V = J @ np.diag(SDT) @ np.array([-0.53, 0.58, -0.62]); V = V / np.linalg.norm(V / np.array([0.01, 0.004, 0.02]))   # ridge axis in (Om, s8, h)


def tau(x):
    x = x - x.mean(); n = len(x)
    if n < 8 or x.std() == 0:
        return np.nan
    f = np.fft.rfft(x, 2 * n); ac = np.fft.irfft(f * np.conj(f))[:n]; ac = ac / ac[0]; t = 1.0
    for m in range(1, n):
        t = 1.0 + 2.0 * ac[1:m + 1].sum()
        if m >= 5.0 * t:
            break
    return max(t, 1.0)


def load(run):
    f = R / f"cosmo3_muse_{run}/jhmc/chain_c0.json"
    if not f.exists():
        return None
    rec = json.loads(f.read_text())["rec"]; return np.array([[r["Om"], r["s8"], r["h"], r["p"][3]] for r in rec])


ARMS = (("CONTROL Gaussian noise + Gaussian likelihood, b 0.3 free (L 8)", "trc_GG_s{}", 4, 0.3), ("CONTROL Poisson counts + Poisson likelihood, b 0.3 free (L 8)", "trc_PP_s{}", 4, 0.3), ("tracer Poisson b 0.3, bias held", "trc_pC_s{}", 3, 0.3), ("tracer Poisson b 0.3, bias free", "trc_pD_s{}", 4, 0.3), ("Abacus 3000 tracer b 0.3, bias held", "trc_aC3000_s{}", 3, 0.3),
        ("Abacus 3000 tracer b 0.3, bias free", "trc_aD3000_s{}", 4, 0.3), ("tracer Poisson b 0.5 (CLIPPED weights: biased mock), bias held", "trc_ph_s{}", 3, 0.5),
        ("tracer Poisson b 0.5 (CLIPPED), bias free", "trc_pf_s{}", 4, 0.5), ("matter only, K2 noise (reference)", "jdm2w_invK2_s{}", 3, 0.5))
for arm, pat, nb, btrue in ARMS:
    TR[3] = btrue
    print(f"== {arm}"); offs = []; sds = []; rows = {}
    for seed in range(1000, 1008):
        q = load(pat.format(seed))
        if q is None or len(q) <= BURN + 8:
            continue
        h = q[BURN:, :nb]; n = len(h); m = h.mean(0) - TR[:nb]; sd = h.std(0); ta = np.array([tau(h[:, i]) for i in range(nb)]); pull = m / (sd * np.sqrt(ta / n)); st = np.sqrt((np.diff(q[:, :nb], axis=0) ** 2).mean(0))
        rdg = h[:, :3] @ (V / (V @ V)); tr_ = tau(rdg); offs.append(m); sds.append(sd)
        rows[seed] = dict(n=n, mean_minus_truth=m.tolist(), sd=sd.tolist(), tau=ta.tolist(), ess=(n / ta).tolist(), pull_mc=pull.tolist(), rms_step=st.tolist(), tau_ridge=float(tr_))
        print(f"  seed {seed}: n {n}  mean - truth {np.round(m, 4)}  sd {np.round(sd, 4)}  tau {np.round(ta, 1)} (ridge {tr_:.1f})  ESS {np.round(n / ta, 1)}  offset / MC error {np.round(pull, 1)}  rms step {np.round(st, 4)}")
    if offs:
        o = np.array(offs); s = np.array(sds); ns = len(o); mo = o.mean(0); eo = o.std(0, ddof=1) / np.sqrt(ns) if ns > 1 else np.full(nb, np.nan)
        print(f"  {ns} seeds: mean offset {np.round(mo, 4)} +- {np.round(eo, 4)} (scatter of the seeds / sqrt N); mean chain sd {np.round(s.mean(0), 4)}; offset / mean sd {np.round(mo / s.mean(0), 2)}")
        out[arm] = dict(seeds=rows, mean_offset=mo.tolist(), err_offset=eo.tolist(), mean_sd=s.mean(0).tolist())
ff = R / "cosmo3_muse_trc_fish_s1000/jhmc/fisher_gn.json"
if ff.exists():
    z = json.loads(ff.read_text()); F = np.array(z["F_marg"]); H = np.array(z["H_tt"]); S4 = np.array(z["sd_y"]); J4 = np.eye(4); J4[:3, :3] = J; A = J4 @ np.diag(S4)   # (Om, s8, h, b) = A y
    print(f"== Gauss-Newton field Fisher of the tracer (self-mock 1000, truth; y units): eig F_marg {np.round(np.linalg.eigvalsh(F), 3)}; held-bias block {np.round(np.linalg.eigvalsh(F[:3, :3]), 3)}; CG rel {np.round(z['cg_rel'], 4)}")
    fo = {}
    for nm, Fm, Am in (("bias held", F[:3, :3], A[:3, :3]), ("bias free", F, A)):
        w = np.linalg.eigvalsh(Fm); fo[nm] = np.sqrt(np.diag(Am @ np.linalg.inv(Fm) @ Am.T)).tolist() if w.min() > 0 else None
        print(f"  {nm}: sd (Om, s8, h[, b]) {None if fo[nm] is None else np.round(fo[nm], 4)}" + ("" if w.min() > 0 else f"  (indefinite: softest eigenvalue {w.min():.3f} is below the method's resolution)"))
    out["fisher"] = dict(eig_F_marg=np.linalg.eigvalsh(F).tolist(), forecast_sd=fo, sd_fixed_phases=np.sqrt(np.diag(A @ np.linalg.inv(H) @ A.T)).tolist())
    zd = json.loads((R / "cosmo3_muse_jdm2w_fishJ2_s1000/jhmc/fisher_gn.json").read_text()); Fd = np.array(zd["F_marg"]); print(f"  matter only, K2 noise (9.181): eig {np.round(np.linalg.eigvalsh(Fd), 3)}; sd {np.round(np.sqrt(np.diag(J @ np.diag(SDT) @ np.linalg.inv(Fd) @ np.diag(SDT) @ J.T)), 4)}")
(ROOT / "results/cosmo3_tracer_chain_summary.json").write_text(json.dumps(out, indent=1))
