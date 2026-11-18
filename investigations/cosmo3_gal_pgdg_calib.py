"""SAMPLING_RESULTS 9.87: the calibrated potential-HEFT field likelihood (9.84-9.85) on the 1x in-loop-PGD forward, with the PGD strength g HELD (0.6)
versus MARGINALISED. Per box b the leave-one-out Laplace at g = 0.3 / 0.6 / 0.9 (cosmo3_gal_pgdg.sh; calibration constants fixed at g = 0.6) gives
the theta shift s(g), Hessian H(g) and U_min(g) = U0 - 1/2 grad' H^-1 grad. With a 4-D Gaussian in (theta, g): s'(g*) = d s / d g, the profile
curvature c = d^2 U_min / d g^2, g* = argmin U_min; the g-MARGINAL theta Hessian is H - H s' s'^T H / (c + s'^T H s') and its shift s(g*).
Then 9.85's cross-validated matrix calibration (delta = mean shift, C_extra = [cov(s) - <H^-1>]_+ + cov / n from the OTHER boxes, Laplace-
validity cut cond(H) > 1e-4) for: no PGD (9.85's heftthr30 files), PGD g held at 0.6, PGD g marginalised.
    python cosmo3_gal_pgdg_calib.py   -> results/cosmo3_gal_pgdg_calib.json"""
import glob, json, re
import numpy as np
R = "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm/"; OUT = "/global/u1/c/cjacobus/LocalPM/results/"; GS = [0.3, 0.6, 0.9]; COND = 1e-4
NAMES = ("omega_m", "lnA", "h")


def ok(H):
    w = np.linalg.eigvalsh(H); return bool(np.all(w > 0) and w.min() / w.max() > COND)


def load(f):
    z = np.load(f); return dict(s=z["shift"], H=z["H"], gU=z["g"], U0=float(z["U0"]))


sets = {"no PGD (9.85)": {}, "PGD, g held 0.6": {}, "PGD, g marginalised": {}}
for f in glob.glob(R + "laplace_ph*_heftthr_abacus_k0.3_heftthr30_loo30.npz"):
    d = load(f)
    if ok(d["H"]):
        sets["no PGD (9.85)"][re.search(r"laplace_ph(\d+)_", f).group(1)] = (d["s"], d["H"])
gstar = {}
for f in glob.glob(R + "laplace_ph*_heftthr_abacus_k0.3_heftthrpg30_loo30_g0.6.npz"):
    b = re.search(r"laplace_ph(\d+)_", f).group(1); D = {}
    for g in GS:
        ff = R + f"laplace_ph{b}_heftthr_abacus_k0.3_heftthrpg30_loo30_g{g}.npz"
        try:
            D[g] = load(ff)
        except FileNotFoundError:
            pass
    if 0.6 in D and ok(D[0.6]["H"]):
        sets["PGD, g held 0.6"][b] = (D[0.6]["s"], D[0.6]["H"])
    if len(D) == 3 and ok(D[0.6]["H"]):
        H6 = D[0.6]["H"]                                # every g on the box's g = 0.6 Hessian (the g = 0.3 / 0.9 runs are U + gradient only, DM_H_FROM)
        for g in GS:
            D[g]["s"] = -np.linalg.solve(H6, D[g]["gU"])
        Umin = np.array([D[g]["U0"] - 0.5 * D[g]["gU"] @ np.linalg.solve(H6, D[g]["gU"]) for g in GS])
        cU = np.polyfit(GS, Umin, 2)
        if cU[0] <= 0:
            continue
        gs_ = float(np.clip(-cU[1] / (2 * cU[0]), 0.1, 1.4)); c = 2 * cU[0]
        S = np.array([D[g]["s"] for g in GS]); cs = np.polyfit(GS, S, 2)            # per component, quadratic in g
        s_star = np.array([np.polyval(cs[:, i], gs_) for i in range(3)]); sp = np.array([np.polyval(np.polyder(cs[:, i]), gs_) for i in range(3)])
        K = D[0.6]["H"]; Hm = K - np.outer(K @ sp, K @ sp) / (c + sp @ K @ sp)
        if ok(Hm):
            sets["PGD, g marginalised"][b] = (s_star, Hm); gstar[b] = dict(g_star=gs_, sd_g_profile=float(1 / np.sqrt(c)), ds_dg=sp.tolist())


def calib_cov(D, bs):
    S = np.array([D[b][0] for b in bs]); dl = S.mean(0); C1 = np.cov(S.T); Hi = np.mean([np.linalg.inv(D[b][1]) for b in bs], 0)
    w, V = np.linalg.eigh(C1 - Hi); return dl, (V * np.maximum(w, 0)) @ V.T + C1 / len(bs)


out = {}
print("cross-validated (each box calibrated with the OTHER train boxes); pulls in omega_m / lnA / h; widths = sqrt diag")
for name, D in sets.items():
    train = sorted(b for b in D if b != "3001")
    if len(train) < 6:
        print(f"{name}: only {len(train)} boxes so far"); continue
    raw = np.array([D[b][0] / np.sqrt(np.diag(np.linalg.inv(D[b][1]))) for b in train])
    cv = np.array([(D[b][0] - calib_cov(D, [x for x in train if x != b])[0]) / np.sqrt(np.diag(np.linalg.inv(D[b][1]) + calib_cov(D, [x for x in train if x != b])[1])) for b in train])
    dl, Ce = calib_cov(D, train); wl = np.mean([np.sqrt(np.diag(np.linalg.inv(D[b][1]))) for b in train], 0); wc = np.mean([np.sqrt(np.diag(np.linalg.inv(D[b][1]) + Ce)) for b in train], 0)
    out[name] = dict(n=len(train), raw_mean=raw.mean(0).tolist(), raw_sd=raw.std(0).tolist(), cv_mean=cv.mean(0).tolist(), cv_sd=cv.std(0).tolist(),
                     n_beyond2=int((np.abs(cv) > 2).sum()), delta=dl.tolist(), sqrt_Cextra=np.sqrt(np.diag(Ce)).tolist(), laplace_width=wl.tolist(), calibrated_width=wc.tolist())
    f3 = lambda v, p=2: " ".join(f"{x:+.{p}f}" for x in v); g3 = lambda v: " ".join(f"{x:.4f}" for x in v)
    print(f"{name:22s} n {len(train):2d} | raw pulls mean {f3(raw.mean(0))} sd {g3(raw.std(0))[:20]} | CV-calibrated mean {f3(cv.mean(0))} sd {f3(cv.std(0))} "
          f"(|z|>2: {int((np.abs(cv) > 2).sum())}/{cv.size}) | Laplace width {g3(wl)} -> calibrated {g3(wc)} | sqrt C_extra {g3(np.sqrt(np.diag(Ce)))}")
if gstar:
    gv = np.array([v["g_star"] for v in gstar.values()]); sg = np.array([v["sd_g_profile"] for v in gstar.values()])
    print(f"g* per box (profile minimum, Laplace sd): mean {gv.mean():.3f}, box-to-box sd {gv.std():.3f}, median Laplace sd {np.median(sg):.3f}; range {gv.min():.2f}-{gv.max():.2f}")
    out["g_star"] = gstar
json.dump(out, open(OUT + "cosmo3_gal_pgdg_calib.json", "w"), indent=1)
