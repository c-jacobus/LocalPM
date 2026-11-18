"""SAMPLING_RESULTS 9.94: compare the P(k)-only inference variants (coordinates, bias decomposition, covariance) over the 30 leave-one-out boxes.
Baseline = 9.93 (results/cosmo3_gal_pkinfer_coverage_hmc_wide.json: tanh coordinates, x sampled, shrink 0.2, Gaussian likelihood, wide prior).
    python cosmo3_gal_pkinfer_variants.py   -> results/cosmo3_gal_pkinfer_variants.json"""
import json
import numpy as np
OUT = "/global/u1/c/cjacobus/LocalPM/results/"
V = [("baseline (9.93)", "hmc_wide"), ("coords: plain u, soft wall", "94_u"), ("coords: ln Gamma, ln sigma_8, h", "94_ridge"),
     ("bias: all weights linear, analytic", "94_w"), ("bias: + stochastic c, k2, q2", "94_stoch"),
     ("cov: shrink 0", "94_sh0"), ("cov: shrink 0.5", "94_sh5"), ("cov: diagonal", "94_diag"), ("cov: Gaussian analytic", "94_gauss"), ("lik: Sellentin-Heavens", "94_sh"),
     ("SIMPLE: ridge + diag cov (4 channels)", "94_rd"), ("  ... b1 only", "94_rd_b1"), ("  ... b1, b2", "94_rd_b12"), ("  ... b1, b2, bs (no lap)", "94_rd_b123"),
     ("  ... P0 only", "94_rd_p0"), ("  ... no debiasing", "94_rd_nodeb"),
     ("  b1 only, no debiasing", "94_rd_b1_nodeb"), ("  b1 only, shrink-0.2 cov", "94_rd_b1_sh2"), ("  b1 + lap (diag cov)", "94_rd_b14")]


def cc(D, bs):
    S = np.array([D[x][0] for x in bs]); C1 = np.cov(S.T); w, Vv = np.linalg.eigh(C1 - np.mean([D[x][1] for x in bs], 0)); return S.mean(0), (Vv * np.maximum(w, 0)) @ Vv.T + C1 / len(bs)


rows = {}
print(f"{'variant':38s} {'n':>3s} {'Rhat>1.01':>9s} {'ESSmed':>6s} | raw pull mean (om lnA h) / sd       | CV pull mean / sd                  | calib width om lnA h     | s8 off%  s8 sd  q50(om,s8)")
for name, tag in V:
    try:
        d = json.load(open(OUT + f"cosmo3_gal_pkinfer_coverage_{tag}.json"))
    except FileNotFoundError:
        print(f"{name:38s} (missing)"); continue
    tb = [b for b in d if not b.startswith("_") and b != "3001" and "hmc" in d[b]]
    if len(tb) < 10:
        print(f"{name:38s} {len(tb)} boxes so far"); continue
    r = {b: d[b]["hmc"] for b in tb}; D = {b: (np.array(r[b]["shift_theta"]), np.array(r[b]["cov_theta"])) for b in tb}
    raw = np.array([D[b][0] / np.sqrt(np.diag(D[b][1])) for b in tb]); cv = []
    for b in tb:
        dl, Ce = cc(D, [x for x in tb if x != b]); cv.append((D[b][0] - dl) / np.sqrt(np.diag(D[b][1] + Ce)))
    cv = np.array(cv); dl, Ce = cc(D, tb); wc = np.mean([np.sqrt(np.diag(D[b][1] + Ce)) for b in tb], 0)
    nbad = sum(max(r[b]["rhat"]) > 1.01 for b in tb); ess = np.median([min(r[b]["ess"]) for b in tb])
    s8off = 100 * np.mean([r[b]["mean"][4] - r[b]["truth"][4] for b in tb]) / r[tb[0]]["truth"][4]; s8sd = np.mean([r[b]["sd"][4] for b in tb])
    q = np.median([r[b]["quantile"] for b in tb], 0)
    rows[name] = dict(n=len(tb), n_unconverged=int(nbad), ess_median=float(ess), raw_mean=raw.mean(0).tolist(), raw_sd=raw.std(0).tolist(), cv_mean=cv.mean(0).tolist(),
                      cv_sd=cv.std(0).tolist(), n_beyond2=int((np.abs(cv) > 2).sum()), calibrated_width=wc.tolist(), s8_offset_pct=float(s8off), s8_sd=float(s8sd), quantile_median=q.tolist())
    g = lambda v, f: " ".join(format(x, f) for x in v)
    print(f"{name:38s} {len(tb):3d} {nbad:9d} {ess:6.0f} | {g(raw.mean(0), '+.2f')} / {g(raw.std(0), '.2f')} | {g(cv.mean(0), '+.2f')} / {g(cv.std(0), '.2f')} | {g(wc, '.4f')} | {s8off:+6.2f} {s8sd:.4f}  {q[0]:.2f} {q[4]:.2f}")
json.dump(rows, open(OUT + "cosmo3_gal_pkinfer_variants.json", "w"), indent=1)
