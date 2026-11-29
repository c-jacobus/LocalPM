"""What marginalising the double Laplacian kernel does to the field-level posterior on SELF-MOCKS (SAMPLING_RESULTS 9.168).

    python cosmo3_jdm_corr_selfmock.py [--skip 10]    -> results/cosmo3_jdm_corr_selfmock.json

Truth-started chains (9.163 settings) of the same seeds with the same random streams: `jdm2w_inv_s<seed>` (no correction) against `jdm2w_invCx<f>_s<seed>`
(the coarse-grid kernel 1 + a L + b L^2 marginalised analytically under N(0, f^2 x the box-calibrated covariance)). Per arm over the common seeds and the
common trajectories after --skip: the within-chain sd of (Omega_m, sigma_8, h) (mean over seeds), its ratio to the uncorrected chains' (paired per seed), the
rms offset from the truth and the HMC / move acceptance. sigma_8 mixes within ~15 trajectories; Omega_m and h do not at this length (9.165)."""
import json, sys
from pathlib import Path
import numpy as np
a = sys.argv[1:]; SKIP = int(a[a.index("--skip") + 1]) if "--skip" in a else 10; R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); TR = np.array([0.3152, 0.8079, 0.6736]); C = {}
for pre in ["jdm2w_inv"] + sorted({d.name[12:].rsplit("_s", 1)[0] for d in R.glob("cosmo3_muse_jdm2w_invCx*_s*")}):
    for d in sorted(R.glob(f"cosmo3_muse_{pre}_s*")):
        f = d / "jhmc/chain_c0.json"
        if f.exists():
            rec = json.loads(f.read_text())["rec"]; C[(pre, int(d.name.rsplit("_s", 1)[1]))] = (np.array([[q["Om"], q["s8"], q["h"]] for q in rec]) - TR, float(np.mean([q["acc"] for q in rec])))
arms = sorted({k[0] for k in C if k[0] != "jdm2w_inv"}); out = {}
for arm in arms:
    seeds = sorted(s for (p, s) in C if p == arm and ("jdm2w_inv", s) in C); n = min(min(len(C[(arm, s)][0]), len(C[("jdm2w_inv", s)][0])) for s in seeds)
    if n < SKIP + 10:
        print(f"{arm}: only {n} trajectories"); continue
    X = np.array([C[(arm, s)][0][SKIP:n] for s in seeds]); X0 = np.array([C[("jdm2w_inv", s)][0][SKIP:n] for s in seeds]); sd, sd0 = X.std(1), X0.std(1); rat = sd / sd0
    out[arm] = dict(seeds=seeds, n=int(n), sd=sd.mean(0).tolist(), sd_none=sd0.mean(0).tolist(), ratio_mean=rat.mean(0).tolist(), ratio_se=(rat.std(0, ddof=1) / np.sqrt(len(seeds))).tolist(),
                    rms_offset=np.sqrt((X ** 2).mean((0, 1))).tolist(), rms_offset_none=np.sqrt((X0 ** 2).mean((0, 1))).tolist(), mean_offset=X.mean((0, 1)).tolist(), acc=float(np.mean([C[(arm, s)][1] for s in seeds])))
    print(f"{arm}: seeds {seeds}, trajectories {SKIP}-{n}; HMC acceptance {out[arm]['acc']:.2f}\n   within-chain sd (Omega_m, sigma_8, h): corrected {np.round(sd.mean(0), 4)}  none {np.round(sd0.mean(0), 4)}  ratio per seed, mean +- se {np.round(rat.mean(0), 2)} +- {np.round(rat.std(0, ddof=1) / np.sqrt(len(seeds)), 2)}"
          f"\n   rms offset from truth: corrected {np.round(out[arm]['rms_offset'], 4)}  none {np.round(out[arm]['rms_offset_none'], 4)}; mean offset corrected {np.round(out[arm]['mean_offset'], 4)}")
(Path(__file__).resolve().parents[1] / "results" / "cosmo3_jdm_corr_selfmock.json").write_text(json.dumps(out, indent=1))
