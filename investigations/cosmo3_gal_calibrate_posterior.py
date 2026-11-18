"""SAMPLING_RESULTS 9.85: calibrate the debiased galaxy field likelihood on held-out boxes, and test the calibration CROSS-VALIDATED.
Inputs: laplace_ph<b>_<T>_abacus_k0.3_<T>30_loo30.npz (Newton shift from the truth and the FD Hessian H of the leave-one-out likelihood).
Per box b: whitened shift z_b = L^T (shift_b - delta) with H = L L^T. Calibration from a set of boxes: delta = mean shift (theta units),
s^2 = mean |z|^2 / 3 (a scalar over-confidence; the posterior is widened by s by tempering the likelihood by 1/s^2).
Cross-validation: for each box b, (delta, s) from the OTHER train boxes, then the corrected pull (shift_b - delta) / (s sigma_b) per parameter.
    python cosmo3_gal_calibrate_posterior.py T [T ...]   -> results/cosmo3_gal_posterior_calib_<T>.json"""
import glob, json, re, sys
import numpy as np
import os
CONDMIN = float(os.environ.get("DM_CONDMIN", 1e-4))
R = "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm/"; OUT = "/global/u1/c/cjacobus/LocalPM/results/"
for T in sys.argv[1:]:
    tag = {"heftthr": "heftthr_abacus_k0.3_heftthr30_loo30", "s3": "s3_abacus_k0.3_s330_loo30", "heft": "heft_abacus_k0.3_heft30_loo30"}[T]
    fs = sorted(glob.glob(R + f"laplace_ph*_{tag}.npz")); D = {}
    for f in fs:
        z = np.load(f); H = z["H"]; w = np.linalg.eigvalsh(H)
        if np.all(w > 0) and np.any(z["shift"] != 0) and w.min() / w.max() > CONDMIN:   # 9.85: Laplace validity (not the pull): an ill-conditioned FD Hessian makes the Newton step an extrapolation
            D[re.search(r"laplace_ph(\d+)_", f).group(1)] = (z["shift"], H)
    boxes = sorted(D); train = [b for b in boxes if b != "3001"]
    def calib(bs):
        dl = np.mean([D[b][0] for b in bs], 0); chi = [ (D[b][0] - dl) @ D[b][1] @ (D[b][0] - dl) for b in bs ]
        return dl, np.sqrt(np.mean(chi) / 3.0)

    def calib_cov(bs):
        """the matrix form: C_extra = [cov(shift) - mean(H^-1)]_+ + cov / n (the mean's error): the posterior is convolved with N(0, C_extra)."""
        S = np.array([D[b][0] for b in bs]); dl = S.mean(0); C1 = np.cov(S.T); Hi = np.mean([np.linalg.inv(D[b][1]) for b in bs], 0)
        w, V = np.linalg.eigh(C1 - Hi); return dl, (V * np.maximum(w, 0)) @ V.T + C1 / len(bs)
    dl_all, s_all = calib(train)
    raw = np.array([D[b][0] / np.sqrt(np.diag(np.linalg.inv(D[b][1]))) for b in train])
    cv = {}
    for b in boxes:
        dl, s_ = calib([x for x in train if x != b]); sig = np.sqrt(np.diag(np.linalg.inv(D[b][1])))
        cv[b] = ((D[b][0] - dl) / (s_ * sig)).tolist()
    C = np.array([cv[b] for b in train]); cvm = {}
    for b in boxes:
        dl, Ce = calib_cov([x for x in train if x != b]); Ct = np.linalg.inv(D[b][1]) + Ce; cvm[b] = ((D[b][0] - dl) / np.sqrt(np.diag(Ct))).tolist()
    CM = np.array([cvm[b] for b in train]); dlM, CeM = calib_cov(train)
    print(f"{T}: {len(train)} usable held-out train boxes (of {len([f for f in fs if 'ph3001' not in f])}; non-PD Hessians dropped)")
    print(f"  uncorrected pulls (omega_m / lnA / h): mean {' '.join(f'{v:+.2f}' for v in raw.mean(0))}  sd {' '.join(f'{v:.2f}' for v in raw.std(0))}")
    print(f"  calibration from all train boxes: delta {np.round(dl_all, 5)}  s = {s_all:.3f}")
    print(f"  CROSS-VALIDATED corrected pulls: mean {' '.join(f'{v:+.2f}' for v in C.mean(0))}  sd {' '.join(f'{v:.2f}' for v in C.std(0))};"
          f" |pull| > 2: {int((np.abs(C) > 2).sum())} of {C.size} (expected {0.0455 * C.size:.1f}); > 3: {int((np.abs(C) > 3).sum())}")
    print(f"  CROSS-VALIDATED, matrix form (convolution with C_extra): mean {' '.join(f'{v:+.2f}' for v in CM.mean(0))}  sd {' '.join(f'{v:.2f}' for v in CM.std(0))};"
          f" |pull| > 2: {int((np.abs(CM) > 2).sum())} of {CM.size}; > 3: {int((np.abs(CM) > 3).sum())}; sqrt diag C_extra {np.sqrt(np.diag(CeM))}")
    for b in ("3013", "3001"):
        if b in cvm:
            print(f"  ph{b} matrix form: {' '.join(f'{v:+.2f}' for v in cvm[b])}")
    for b in ("3013", "3001"):
        if b in cv:
            print(f"  ph{b}: uncorrected {' '.join(f'{v:+.2f}' for v in D[b][0] / np.sqrt(np.diag(np.linalg.inv(D[b][1]))))} -> corrected {' '.join(f'{v:+.2f}' for v in cv[b])}")
    json.dump(dict(tracer=T, n_train=len(train), delta=dl_all.tolist(), s=float(s_all), raw_mean=raw.mean(0).tolist(), raw_sd=raw.std(0).tolist(),
                   cv_mean=C.mean(0).tolist(), cv_sd=C.std(0).tolist(), cv=cv, delta_matrix=dlM.tolist(), C_extra=CeM.tolist(), cvm_mean=CM.mean(0).tolist(), cvm_sd=CM.std(0).tolist(), cvm=cvm), open(OUT + f"cosmo3_gal_posterior_calib_{T}.json", "w"), indent=1)
