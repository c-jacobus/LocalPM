"""SAMPLING_RESULTS 9.88: extra HEFT channels (cubic terms, bin-free collapse indicators) in the CALIBRATED potential-HEFT field likelihood,
1x in-loop-PGD forward (g 0.6). Compares against 9.87's base row (same forward, five channels): the noise each model leaves (train boxes'
post-fit residual / data per shell, from galprep), the uncalibrated leave-one-out pulls, and 9.85's cross-validated matrix calibration
(mean shift + C_extra from the OTHER boxes; Laplace-validity cut cond(H) > 1e-4): CV pulls, Laplace width, calibrated width, sqrt C_extra.
    python cosmo3_gal_heftx_calib.py [variant ...]   -> results/cosmo3_gal_heftx_calib.json"""
import glob, json, re, sys
import numpy as np
R = "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm/"; OUT = "/global/u1/c/cjacobus/LocalPM/results/"; COND = 1e-4
import os
PLAIN = os.environ.get("HX_PLAIN", "1") == "1"         # 9.89: the current pipeline (9.88: plain likelihood + parameter calibration); 0 = with band terms
VARS = sys.argv[1:] or ["coll", "cub"]
if os.environ.get("HX_MESH") == "2":                   # 9.89: the 2x-mesh batch (slurm/cosmo3_gal_heftx_mf2.sbatch: OM_MF 2, 24 steps from a = 0.05)
    SETS = {"2x mesh: base (5 channels)": ("laplace_ph*_heftthr_abacus_k0.3_m2base30_plainloo.npz", "galprep_heftthr_m2base_ph*.npz"),
            "2x mesh, NO PGD: base": ("laplace_ph*_heftthr_abacus_k0.3_m2base030_plainloo.npz", "galprep_heftthr_m2base0_ph*.npz"),
            "2x mesh, NO PGD: + coll": ("laplace_ph*_heftthr_abacus_k0.3_m2coll030_plainloo.npz", "galprep_heftthr_m2coll0_ph*.npz")}
    for v in VARS:
        SETS[f"2x mesh: + {v}"] = (f"laplace_ph*_heftthr_abacus_k0.3_m2{v}30_plainloo.npz", f"galprep_heftthr_m2{v}_ph*.npz")
elif PLAIN:
    SETS = {"1x NO PGD: base (9.88)": ("laplace_ph*_heftthr_abacus_k0.3_heftthr30_plainloo.npz", "galprep_heftthr_heftthr_ph*.npz"),
            "1x NO PGD: + coll": ("laplace_ph*_heftthr_abacus_k0.3_hxcoll030_plainloo.npz", "galprep_heftthr_hxcoll0_ph*.npz"),
            "base (5 channels)": ("laplace_ph*_heftthr_abacus_k0.3_heftthrpg30_plainloo.npz", "galprep_heftthr_heftthrpg_ph*.npz")}
    for v in VARS:
        SETS[f"+ {v}"] = (f"laplace_ph*_heftthr_abacus_k0.3_hx{v}30_plainloo.npz", f"galprep_heftthr_hx{v}_ph*.npz")
else:
    SETS = {"base (5 channels, 9.87)": ("laplace_ph*_heftthr_abacus_k0.3_heftthrpg30_loo30_g0.6.npz", "galprep_heftthr_heftthrpg_ph*.npz")}
    for v in VARS:
        SETS[f"+ {v}"] = (f"laplace_ph*_heftthr_abacus_k0.3_hx{v}30_loo30.npz", f"galprep_heftthr_hx{v}_ph*.npz")


def calib_cov(D, bs):
    S = np.array([D[b][0] for b in bs]); dl = S.mean(0); C1 = np.cov(S.T); Hi = np.mean([np.linalg.inv(D[b][1]) for b in bs], 0)
    w, V = np.linalg.eigh(C1 - Hi); return dl, (V * np.maximum(w, 0)) @ V.T + C1 / len(bs)


out = {}; g3 = lambda v, f=".4f": " ".join(format(x, f) for x in v)
print("calibrated potential-HEFT field likelihood, 1x + in-loop PGD (g 0.6); (omega_m, ln A_s, h); CV = each box calibrated by the others")
for name, (lp, gp) in SETS.items():
    D = {}
    for f in glob.glob(R + lp):
        z = np.load(f); H = z["H"]; w = np.linalg.eigvalsh(H)
        if np.all(w > 0) and w.min() / w.max() > COND and np.any(z["shift"] != 0):
            D[re.search(r"laplace_ph(\d+)_", f).group(1)] = (z["shift"], H)
    G = [np.load(f) for f in glob.glob(R + gp) if "ph3001" not in f]
    rs = None
    if G:
        k = G[0]["k"]; ratio = np.mean([g["N"] / g["P_data"] for g in G], 0)
        rs = {f"{a}-{b}": float(ratio[(k >= a) & (k < b)].mean()) for a, b in ((0.02, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4))}
    train = sorted(b for b in D if b != "3001")
    if len(train) < 6:
        print(f"{name:26s}: {len(train)} usable boxes so far; residual / data {rs}"); continue
    raw = np.array([D[b][0] / np.sqrt(np.diag(np.linalg.inv(D[b][1]))) for b in train])
    cv = []
    for b in train:
        dl, Ce = calib_cov(D, [x for x in train if x != b]); cv.append((D[b][0] - dl) / np.sqrt(np.diag(np.linalg.inv(D[b][1]) + Ce)))
    cv = np.array(cv); dl, Ce = calib_cov(D, train)
    wl = np.mean([np.sqrt(np.diag(np.linalg.inv(D[b][1]))) for b in train], 0); wc = np.mean([np.sqrt(np.diag(np.linalg.inv(D[b][1]) + Ce)) for b in train], 0)
    out[name] = dict(n=len(train), resid_over_data=rs, raw_mean=raw.mean(0).tolist(), raw_sd=raw.std(0).tolist(), cv_mean=cv.mean(0).tolist(),
                     cv_sd=cv.std(0).tolist(), n_beyond2=int((np.abs(cv) > 2).sum()), laplace_width=wl.tolist(), calibrated_width=wc.tolist(), sqrt_Cextra=np.sqrt(np.diag(Ce)).tolist())
    print(f"{name:26s} n {len(train):2d} | resid/data k .02-.1 .1-.2 .2-.3 .3-.4: {' '.join(f'{v:.3f}' for v in rs.values())} | raw mean {g3(raw.mean(0), '+.2f')} sd {g3(raw.std(0), '.2f')} | "
          f"CV mean {g3(cv.mean(0), '+.2f')} sd {g3(cv.std(0), '.2f')} (|z|>2 {int((np.abs(cv) > 2).sum())}/{cv.size}) | Laplace {g3(wl)} -> calibrated {g3(wc)} | sqrt C_extra {g3(np.sqrt(np.diag(Ce)))}")
json.dump(out, open(OUT + f"cosmo3_gal_heftx_calib{'_mf2' if os.environ.get('HX_MESH') == '2' else ('_plain' if PLAIN else '_band')}.json", "w"), indent=1)
