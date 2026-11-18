# SAMPLING_RESULTS 9.52: closure of the calibrated prior. "build" turns the sbc sims (theta + bias/kernel drawn from the frozen prior) into mock boxes;
# "score" reads the chains and reports z-scores and ranks of the true (Omega_m, sigma_8, h) and kernel/coefficient values.
import sys, json, glob, os, numpy as np
F = "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat_fog6"; R = "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo_prior"; SD = os.environ.get("C3P_SBC_DIR", "sbc"); KC = os.environ.get("OM_SBI_KCUT", "0.3"); BX = R + "/" + SD + "boxes"; os.makedirs(BX, exist_ok=True)
if sys.argv[1] == "build":
    for f0 in sorted(glob.glob(F + "/" + SD + "/mk*_w0.npz")):
        i = int(os.path.basename(f0)[2:].split("_")[0]); NW_ = int(os.environ.get("C3P_SBC_NW", 2)); fw = [f0.replace("_w0", f"_w{w_}") for w_ in range(NW_)]
        if not all(os.path.exists(f_) for f_ in fw):
            continue
        Zw = [np.load(f_) for f_ in fw]; A = Zw[0]; assert all(np.array_equal(A["eta"], z_["eta"]) for z_ in Zw); X = np.concatenate([z_["X"] for z_ in Zw]); m = np.concatenate([z_["m"] for z_ in Zw]); x, a = A["eta"][3:7], A["eta"][7]
        c = np.concatenate([(1 - (m[:, 1:5] / m[:, :1]) @ x)[:, None], np.broadcast_to(x, (len(m), 4)), np.full((len(m), 1), a)], -1)
        np.savez(f"{BX}/sb{i}.npz", y=(lambda Pk_: (Pk_.__setitem__((slice(None), 0), Pk_[:, 0] + (a ** 2 * A["eta"][8] * (np.load(F + "/data.npz")["kc"] / 0.2) ** 2 * X[:, 0, :, 5, 5] if len(A["eta"]) == 9 else 0.0)), Pk_.mean(0))[1])(np.einsum("rlbij,ri,rj->rlb", X, c, c)), phi=A["phi"], eta=A["eta"], th=A["th"]); print("mock", i, np.round(A["phi"], 3), np.round(A["eta"], 2), len(X), "sims")
if sys.argv[1] == "score":
    tag = sys.argv[2]; names = ["Om", "s8", "h", "lnsp", "beta", "fs", "cd", "cd2", "cs2", "clap", "a", "e"]; Z, Rk, Sd, Rh = [], [], [], []
    for b in sorted(glob.glob(BX + "/sb*.npz"), key=lambda p: int(os.path.basename(p)[2:-4])):
        t = os.path.basename(b)[:-4]; fc = f"{F}/chains_{tag}_{t}_free_k{KC}.npy"
        if not os.path.exists(fc):
            continue
        q = np.load(b); A = np.load(fc); P = A[:, A.shape[1] // 3:]; S = P.reshape(-1, P.shape[-1]).copy(); S[:, 1] = np.exp(S[:, 1]); tr = np.r_[q["phi"][0], np.exp(q["phi"][1]), q["phi"][2], q["eta"]]
        Z.append((tr - S.mean(0)) / S.std(0)); Rk.append((S < tr).mean(0)); Sd.append(S.std(0)); w = P[:, :, 0].mean(1); n = P.shape[1]; Wv = P[:, :, 0].var(1, ddof=1).mean(); Rh.append(np.sqrt(((n - 1) / n * Wv + w.var(ddof=1)) / Wv))
    Z, Rk, Sd = map(np.array, (Z, Rk, Sd)); print(f"{len(Z)} closure mocks, R-hat(Om) median {np.median(Rh):.3f} max {np.max(Rh):.3f}"); out = {}
    for i, n in enumerate(names[:Z.shape[1]]):
        out[n] = dict(mean_z=float(Z[:, i].mean()), err=float(1 / np.sqrt(len(Z))), rms_z=float(np.sqrt((Z[:, i] ** 2).mean())), frac_1sig=float((abs(Z[:, i]) < 1).mean()), frac_68_rank=float(((Rk[:, i] > 0.16) & (Rk[:, i] < 0.84)).mean()), rank_hist=np.histogram(Rk[:, i], 4, (0, 1))[0].tolist(), post_sd=float(Sd[:, i].mean()))
        print(f"{n:5s} mean z {out[n]['mean_z']:+.2f} +- {out[n]['err']:.2f}  rms z {out[n]['rms_z']:.2f}  in 68% {out[n]['frac_68_rank']:.2f}  rank quartiles {out[n]['rank_hist']}  post sd {out[n]['post_sd']:.4f}")
    json.dump(dict(n=len(Z), rhat=[float(r) for r in Rh], params=out), open(f"../results/cosmo_prior_sbc_{tag}_k{KC}.json", "w"), indent=1)
