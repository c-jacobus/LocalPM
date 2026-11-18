# SAMPLING_RESULTS 9.56: the targeted design's box: the 4-box stack's posterior (no M and M, control-variate emulator), mean +- 3.5 sd in (Omega_m, ln sigma_8, h), +- 3 sd in the kernel, inside the emulator's range
import json, numpy as np
F = "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat_fog6"; LO = np.r_[0.15, np.log(0.68), 0.55, np.log(1.5), 0.0, 0.2]; HI = np.r_[0.50, np.log(0.95), 0.85, np.log(9.0), 2.2, 1.0]
S = np.concatenate([(lambda A: A[:, A.shape[1] // 3:].reshape(-1, A.shape[-1]))(np.load(f"{F}/chains_{t}_c000all_free_k0.3.npy")) for t in ("cN", "cO")])[:, :6]; n = np.r_[3.5, 3.5, 3.5, 3.0, 3.0, 3.0]
lo = np.maximum(S.mean(0) - n * S.std(0), LO + 0.01 * (HI - LO)); hi = np.minimum(S.mean(0) + n * S.std(0), HI - 0.01 * (HI - LO)); json.dump(dict(lo=lo.tolist(), hi=hi.tolist(), mean=S.mean(0).tolist(), sd=S.std(0).tolist()), open("../results/cosmo_prior_target_box.json", "w"), indent=1)
print("box lo", np.round(lo, 3), "\n    hi", np.round(hi, 3), "\n volume / first local box", round(float(np.prod((hi - lo) / np.array([0.12, np.log(0.92 / 0.70), 0.13, 0.85, 1.2, 0.65]))), 4))
