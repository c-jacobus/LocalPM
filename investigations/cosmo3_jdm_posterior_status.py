"""Convergence status of the posterior campaign (SAMPLING_RESULTS 9.172): the truth-free 2x-mesh level-2 chains continued one per GPU.

    python cosmo3_jdm_posterior_status.py [--burn 500] [--plot]   -> results/cosmo3_jdm_posterior_status.json (+ figures/cosmo3_jdm_posterior_<set>.png)

Per set (self-mock 1000, self-mock 1002, Abacus ph3001, Abacus + marginalised kernel): trajectories per chain; after dropping the first --burn trajectories
of every chain: split R-hat over the 4 chains (each cut in halves), the integrated autocorrelation time (max over chains; * = not resolved, a lower bound),
the effective sample size N / tau summed over chains, the posterior mean, sd and pull (mean - truth) / sd, and the same data's P(k)-only posterior where one
exists. CONVERGED = split R-hat < 1.1 for all three parameters AND every tau resolved AND ESS > 100. --plot: corner plot of the post-burn samples against
P(k) only (grey / red, the diagrams' colours)."""
import json, sys
from pathlib import Path
import numpy as np
a = sys.argv[1:]; BURN = int(a[a.index("--burn") + 1]) if "--burn" in a else 500; R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); ROOT = Path(__file__).resolve().parents[1]; NM = ["Omega_m", "sigma_8", "h"]
OLD = [("self1000", "jdm2w_self_L2", [0.3152, 0.8079, 0.6736], "samples_1000.npz"), ("aba", "jdm2w_aba_L2", [0.3152, 0.808, 0.6736], "samples_aba_3001.npz"),
       ("abak", "jdm2w_aba_L2_Cmarg", [0.3152, 0.808, 0.6736], "samples_aba_3001.npz")]     # 9.172: the old (over-estimated white) noise model; --old
SETS = [("k2_self1000", "k2_self1000", [0.3152, 0.8079, 0.6736], "samples_1000.npz"), ("k2_self1001", "k2_self1001", [0.3152, 0.8079, 0.6736], "samples_1001.npz"),
        ("k2_self1002", "k2_self1002", [0.3152, 0.8079, 0.6736], "samples_1002.npz"), ("k2_aba3001_kh", "k2_aba3001_kh", [0.3152, 0.808, 0.6736], "samples_aba_3001.npz"),
        ("k2_aba3001_ks", "k2_aba3001_ks", [0.3152, 0.808, 0.6736], "samples_aba_3001.npz"), ("k2_aba3000_kh", "k2_aba3000_kh", [0.3152, 0.808, 0.6736], None)]   # 9.174: recalibrated noise
K2S = SETS; PKDIR = "cosmo3_dm_pk_baseline_mf2"
if "--old" in a:
    SETS = OLD
elif "--k2" not in a:                                  # default since 9.175: the upgraded runs (P(k) prior + P(k)-draw starts); --k2 = the 9.174 runs
    T_ = [0.3152, 0.8079, 0.6736]; PKDIR = "cosmo3_dm_pk_baseline_mf2k2"
    SETS = [("k2x_here1000", "k2x_here1000", T_, "samples_1000.npz"), ("k2x_self1000", "k2x_self1000", T_, "samples_1000.npz"), ("k2x_self1001", "k2x_self1001", T_, "samples_1001.npz"), ("k2x_self1002", "k2x_self1002", T_, "samples_1002.npz"),
            ("k2x_aba3001", "k2x_aba3001", [0.3152, 0.808, 0.6736], "samples_aba_3001.npz"), ("k2x_aba3000", "k2x_aba3000", [0.3152, 0.808, 0.6736], "samples_aba_3000.npz")]


def tau(x):
    x = x - x.mean(); n = len(x); f = np.fft.rfft(x, 2 * n); ac = np.fft.irfft(f * np.conj(f))[:n]; ac /= ac[0]; t = 1.0
    for m in range(1, n // 3):
        t = 1 + 2 * ac[1:m + 1].sum()
        if m >= 5 * t:
            return max(t, 1.0), True
    return max(t, 1.0), False


out = {}
for name, run, TR, pkf in SETS:
    X = [np.array([[q["Om"], q["s8"], q["h"]] for q in json.loads(f.read_text())["rec"]]) for f in sorted((R / f"cosmo3_muse_{run}/jhmc").glob("chain_c?.json"))]; nmap = len(list((R / f"cosmo3_muse_{run}/jhmc").glob("map_*.npz"))) if (R / f"cosmo3_muse_{run}/jhmc").exists() else 0; ln = [len(x) for x in X]; C = [x[BURN:] for x in X if len(x) > BURN + 100]
    if len(C) < 2:
        print(f"{name}: response MAPs {nmap} of 7; trajectories {ln}: fewer than two chains past burn {BURN} + 100"); out[name] = dict(trajectories=ln, maps=nmap); continue
    n = min(map(len, C)); h = n // 2; Y = np.array([p_ for x in C for p_ in (x[-n:-h], x[-h:])]); W = Y.var(1, ddof=1).mean(0); B = Y.mean(1).var(0, ddof=1); rh = np.sqrt((h - 1) / h + B / W)
    T = np.array([[tau(x[:, j]) for j in range(3)] for x in C]); tmax = T[..., 0].max(0); res = T[..., 1].all(0); ess = np.array([sum(len(x) / T[i, j, 0] for i, x in enumerate(C)) for j in range(3)]); S = np.concatenate(C); m, s = S.mean(0), S.std(0)
    pk = np.load(R / PKDIR / pkf)["q"].astype(float) if pkf else np.full((2, 3), np.nan); conv = bool((rh < 1.1).all() and res.all() and (ess > 100).all())
    out[name] = dict(trajectories=ln, burn=BURN, chains=len(C), n=int(n), split_rhat=rh.tolist(), tau=tmax.tolist(), tau_resolved=res.tolist(), ess=ess.tolist(), mean=m.tolist(), sd=s.tolist(), pull=((m - np.array(TR)) / s).tolist(),
                     pk_mean=pk.mean(0).tolist(), pk_sd=pk.std(0).tolist(), converged=conv)
    print(f"{name:9s} trajectories {ln}; {len(C)} chains x {n} after burn {BURN} | split R-hat {np.round(rh, 2)} | tau " + " ".join(f"{t:.0f}{'' if r_ else '*'}" for t, r_ in zip(tmax, res)) + f" | ESS {np.round(ess).astype(int)} | "
          + "  ".join(f"{NM[j]} {m[j]:.4f} +- {s[j]:.4f} ({(m[j] - TR[j]) / s[j]:+.1f})" for j in range(3)) + f" | P(k) sd / field sd {np.round(pk.std(0) / s, 1)} | {'CONVERGED' if conv else 'not converged'}")
    if "--plot" in a and pkf:
        import matplotlib; matplotlib.use("Agg"); sys.path.insert(0, str(ROOT))
        from hyppm.plotting.corner import corner; import cmocean; from matplotlib.colors import to_hex
        fig, _ = corner({"$P(k)$ only": pk, "field level": S}, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$"], truth=TR, colors=["#8c8c8c", to_hex(cmocean.cm.balance(0.80))],
                        title=f"{name}: field level, {len(C)} chains x {n} trajectories after {BURN}\\nsplit $\\hat R$ = {rh[0]:.2f}, {rh[1]:.2f}, {rh[2]:.2f}; " + ("converged" if conv else "NOT converged"))
        fig.savefig(ROOT / "figures" / f"cosmo3_jdm_posterior_{name}.png", dpi=170)
(ROOT / "results" / "cosmo3_jdm_posterior_status.json").write_text(json.dumps(out, indent=1))
