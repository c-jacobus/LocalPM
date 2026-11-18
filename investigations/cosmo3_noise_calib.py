"""Calibration of the stochastic-power table on Abacus (SAMPLING_RESULTS 9.137). CPU.
    python cosmo3_noise_calib.py IT [FRAC_FLOOR]     # reads $R/cosmo3_muse_ncal128/jhmc/ncal_it<IT>_{aba,mock}.json + noise_tab/tab_it<IT>.npz -> tab_it<IT+1>.npz

One iteration of the matching: the band power R_b = q_b / n_b left at the phase MAP (coefficients fixed) is measured the SAME way on Abacus boxes and on
self-mocks whose noise was drawn from the current table rho_b; the MAP absorbs part of the noise (R_mock / rho < 1), identically for both, so
    rho_b <- rho_b x <R_b>_Abacus / <R_b>_mock            (fixed point: mocks with this noise leave what Abacus leaves).
Prior width frac_b = box-to-box scatter of the Abacus estimate (in quadrature with the mock scatter and the error of the means), floored at FRAC_FLOOR (0.1).
Also: the EFT form rho(k, mu) = a0 + a2 (k / 0.3)^2 + a3 (k mu / 0.3)^2 fitted to the table (the stochastic counterparts of the HEFT expansion's order:
constant, k^2 ~ the Laplacian term, k^2 mu^2 ~ the line-of-sight term), and the HEFT coefficients refitted on each Abacus box at its true phases."""
import json, sys
from pathlib import Path
import numpy as np
IT = int(sys.argv[1]); FLOOR = float(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith('--') else 0.1; R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); J = R / "cosmo3_muse_ncal128/jhmc"; ROOT = Path(__file__).resolve().parents[1]
tab = np.load(R / f"noise_tab/tab_it{IT}.npz"); ke, me, rho = tab["k_edges"], tab["mu_edges"], tab["rho"]; 
def merged(kind):                                      # several processes may each have written ncal_it<IT>_<kind><w>.json
    fs = sorted(J.glob(f"ncal_it{IT}_{kind}*.json")); out = json.loads(fs[0].read_text())
    for f_ in fs[1:]:
        out["res"].update(json.loads(f_.read_text())["res"])
    return out


A = merged("aba"); Mk = merged("mock")
Ra = np.array([v["R"] for v in A["res"].values()]); Rm = np.array([v["R"] for v in Mk["res"].values()]); ca = np.array([v["c"] for v in A["res"].values()]); n = np.array(A["n"])
ratio = Ra.mean(0) / Rm.mean(0); new = rho * ratio; fr = np.sqrt((Ra.std(0, ddof=1) / Ra.mean(0)) ** 2 * (1 + 1 / len(Ra)) + (Rm.std(0, ddof=1) / Rm.mean(0)) ** 2 / len(Rm)); frac = np.maximum(fr, FLOOR)
f_now = np.log(ratio); prev = ROOT / "results" / f"cosmo3_noise_calib_it{IT - 1}.json"; mode = "multiplicative"
if prev.exists() and "--mult" not in sys.argv:         # SECANT in ln rho per band on f = ln(<R>_Abacus / <R>_mock) -> 0, from this and the previous iteration; step clipped to [-1.5, +1] in ln rho
    pj = json.loads(prev.read_text()); f_old = np.log(np.array(pj["ratio"])); lr_old = np.log(np.array(pj["rho_in"])); lr = np.log(rho); den = f_now - f_old
    ok = (np.abs(den) > 0.05) & (np.abs(lr - lr_old) > 1e-6); step = np.where(ok, -f_now * (lr - lr_old) / np.where(ok, den, 1.0), f_now); step = np.clip(step, -1.5, 1.0); new = np.exp(lr + step); mode = "secant"
kc = 0.5 * (ke[1:] + ke[:-1]); mc = 0.5 * (me[1:] + np.minimum(me[:-1], 1)); KK, MM = np.meshgrid(kc, np.clip(mc, 0, 1), indexing="ij")
X = np.stack([np.ones(KK.size), (KK.ravel() / 0.3) ** 2, (KK.ravel() * MM.ravel() / 0.3) ** 2], 1); w = 1 / (frac.ravel() * new.ravel()); co = np.linalg.lstsq(X * w[:, None], new.ravel() * w, rcond=None)[0]; fit = (X @ co).reshape(new.shape)
np.set_printoptions(precision=3, suppress=True, linewidth=200)
print(f"iteration {IT}: {len(Ra)} Abacus boxes, {len(Rm)} mocks; bands k {ke.round(2).tolist()} x mu {np.round(me, 2).tolist()}; dof per band\n{n.astype(int)}")
print(f"MAP-level band power R (mu-averaged): Abacus {Ra.mean(0).mean(1)}  mocks {Rm.mean(0).mean(1)}  (mock noise rho {rho.mean(1)})")
print(f"update ({mode}); ratio <R>_Abacus / <R>_mock per band:\n{ratio}\n-> stochastic power rho(k, mu) in units of 1 / N_BAR:\n{new}\nfractional prior width:\n{frac}")
print(f"EFT form a0 + a2 (k/0.3)^2 + a3 (k mu/0.3)^2: a0 {co[0]:.3f}, a2 {co[1]:.3f}, a3 {co[2]:.3f}; max |table / fit - 1| {np.abs(new / fit - 1).max():.2f}, rms {np.sqrt(((new / fit - 1) ** 2).mean()):.2f}")
print(f"HEFT coefficients refitted at the TRUE phases (c_delta, c_delta2, c_s2, c_lap): mean {ca.mean(0)}  box-to-box sd {ca.std(0, ddof=1)}")
import shutil
np.savez(R / f"noise_tab/tab_it{IT + 1}.npz", k_edges=ke, mu_edges=me, rho=new, frac=frac, eft=co, heft_mean=ca.mean(0), heft_sd=ca.std(0, ddof=1))
(ROOT / "results" / f"cosmo3_noise_calib_it{IT}.json").write_text(json.dumps(dict(it=IT, k_edges=ke.tolist(), mu_edges=me.tolist(), rho_in=rho.tolist(), R_abacus=Ra.mean(0).tolist(), R_mock=Rm.mean(0).tolist(), ratio=ratio.tolist(), rho=new.tolist(), frac=frac.tolist(),
                                                                         eft=co.tolist(), heft_mean=ca.mean(0).tolist(), heft_sd=ca.std(0, ddof=1).tolist(), boxes=list(A["res"]), mocks=list(Mk["res"])), indent=1))
shutil.copy(R / f"noise_tab/tab_it{IT + 1}.npz", R / "noise_tab/tab_latest.npz")
