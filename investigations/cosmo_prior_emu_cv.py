"""SAMPLING_RESULTS 9.55: (1) split-half test of the emulator; (2) the emulator refit with control variates: each sim's channels regressed on the realised mode power of its seed.
For each (l, bin): X = F4(phi) b + G g, with G = the sim's rho features (rho0, rho2, rho4 of this bin, rho0 of the neighbours, rho0 of the two lowest bins), each times (1, phi - phi0). E[G] = 0 by construction, so b alone is the mean.
Then the same on the local sets for the degree-3 correction. The galaxy x noise channels have zero expectation, so CV = 2 sets them to exactly zero.
    python cosmo_prior_emu_cv.py  ->  $F/emu_cv_d3.npz, results/cosmo_prior_emu_cv.json"""
import glob, json, os, time
from itertools import combinations_with_replacement as cwr
import numpy as np
F = "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat_fog6"; RES = "/global/u1/c/cjacobus/LocalPM/results"; R = "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo_prior"; DIM = 6; t0 = time.time()
LO = np.r_[0.15, np.log(0.68), 0.55, np.log(1.5), 0.0, 0.2]; HI = np.r_[0.50, np.log(0.95), 0.85, np.log(9.0), 2.2, 1.0]; PH0 = np.r_[0.3152, np.log(0.8079), 0.6736, 1.3, 1.3, 0.56]; SC = HI - LO


def feats(phi, deg):
    z = 2 * (np.atleast_2d(phi) - LO) / (HI - LO) - 1; T = [np.ones(len(z))]
    for d in range(1, deg + 1):
        for idx in cwr(range(DIM), d):
            T.append(np.prod(z[:, list(idx)], axis=1))
    return np.stack(T, -1)


def load(pat, cvname):
    Z = [np.load(f) for f in glob.glob(pat)]; ids = np.concatenate([z["ids"] for z in Z]); o = np.argsort(ids); C = np.load(f"{F}/cv/{cvname}.npz"); assert np.array_equal(ids[o], C["ids"]); return dict(phi=np.concatenate([z["phi"] for z in Z])[o], X=np.concatenate([z["X"] for z in Z])[o], m=np.concatenate([z["m"] for z in Z])[o], rho=C["rho"])


D_m = load(F + "/w*_b*.npz", "main"); D_1 = load(F + "/local/w*_b*.npz", "local"); D_2 = load(F + "/local2/w*_b*.npz", "local2"); D_l = {k: np.concatenate([D_1[k], D_2[k]]) for k in D_1}; sh = D_m["X"].shape[1:]; nb = sh[1]; print(f"main {len(D_m['phi'])}, local {len(D_l['phi'])} sims ({time.time() - t0:.0f}s)", flush=True)


def G_of(D, b):
    r = D["rho"]; f = [r[:, 0, b], r[:, 1, b], r[:, 2, b], r[:, 0, max(b - 1, 0)], r[:, 0, min(b + 1, nb - 1)], r[:, 0, 0], r[:, 0, 1]]; f = np.stack(f, -1); d = (D["phi"] - PH0) / SC
    return np.concatenate([f] + [f * d[:, i:i + 1] for i in range(DIM)], -1)


def solve(A, y):
    return np.linalg.solve(A.T @ A + 1e-10 * np.trace(A.T @ A) / A.shape[1] * np.eye(A.shape[1]), A.T @ y)


def fit(Dm, Dl, cv):
    """returns bX, bm of the degree-4 + degree-3-correction emulator on these sims, and the residual sd ratio with CV."""
    F4 = feats(Dm["phi"], 4); F4l = feats(Dl["phi"], 4); F3l = F4l[:, :84]; n4, n3 = F4.shape[1], F3l.shape[1]; bX = np.zeros((n4,) + sh); gain = np.zeros(sh)
    for l in range(sh[0]):
        for b in range(nb):
            y = Dm["X"][:, l, b].reshape(len(F4), -1); yl = Dl["X"][:, l, b].reshape(len(F4l), -1)
            if cv:
                G = G_of(Dm, b); c = solve(np.c_[F4, G], y); b4 = c[:n4]; Gl = G_of(Dl, b); rl = yl - F4l @ b4; cl = solve(np.c_[F3l, Gl], rl); b4 = b4.copy(); b4[:n3] += cl[:n3]; e0 = rl - F3l @ solve(F3l, rl); e1 = rl - np.c_[F3l, Gl] @ cl; gain[l, b] = (e1.std(0) / np.maximum(e0.std(0), 1e-30)).reshape(sh[2:])
            else:
                b4 = solve(F4, y); rl = yl - F4l @ b4; b4 = b4.copy(); b4[:n3] += solve(F3l, rl)
            bX[:, l, b] = b4.reshape((n4,) + sh[2:])
    bm = solve(F4, Dm["m"]); bm[:n3] += solve(F3l, Dl["m"] - F4l @ bm)
    if cv:
        bX[:, :, :, :5, 5] = 0.0; bX[:, :, :, 5, :5] = 0.0
    return bX, bm, gain


# the test points: the closure truths at 32 Gpc^3, in the data's units
J = json.load(open(glob.glob(f"{RES}/cosmo_prior_fit2_*c130*_k0.3.json")[0])); C0 = np.array(J["C0"]); kc = np.load(F + "/data.npz")["kc"]; use = (kc >= 0.06) & (kc <= 0.3); KK = np.r_[use, use]; Ci = np.linalg.inv(C0 / 256); Q = [np.load(f"{R}/sbc4boxes/sb{i}.npz") for i in range(24)]


def mu_of(bX, bm, q):
    ph = np.r_[q["phi"], q["eta"][:3]]; f = feats(ph, 4)[0]; mm = f @ bm; x, a, e = q["eta"][3:7], q["eta"][7], q["eta"][8]; c = np.r_[1 - (mm[1:5] / mm[0]) @ x, x, a]; X = np.tensordot(f, bX, 1); P = np.einsum("lbij,i,j->lb", X, c, c); P[0] += a ** 2 * e * (kc / 0.2) ** 2 * X[0, :, 5, 5]
    return np.r_[np.log(P[0]), P[1]][KK]


def halves(cv):
    rg = np.random.default_rng(11); im = rg.permutation(len(D_m["phi"])); il = rg.permutation(len(D_l["phi"])); out = []
    for s in (0, 1):
        A = {k: D_m[k][im[s::2]] for k in D_m}; B = {k: D_l[k][il[s::2]] for k in D_l}; out.append(fit(A, B, cv)[:2])
    d = np.array([mu_of(*out[0], q) - mu_of(*out[1], q) for q in Q]); c2 = np.einsum("ri,ij,rj->r", d, Ci, d)
    return c2, d


res = {}
for cv in (False, True):
    c2, d = halves(cv); print(f"SPLIT-HALF, control variates {cv}: chi^2(half A - half B) at the 24 closure truths, in C / 256: mean {c2.mean():.1f}, median {np.median(c2):.1f}; so the full fit's noise is {c2.mean() / 4:.1f} chi^2 units over 20 bins at N_eff 256 ({c2.mean() / 16:.1f} at N_eff 64) ({time.time() - t0:.0f}s)", flush=True); res[f"split_cv{int(cv)}"] = dict(mean=float(c2.mean()), median=float(np.median(c2)), noise_chi2_256=float(c2.mean() / 4))
bX0, bm0, _ = fit(D_m, D_l, False); bX, bm, gain = fit(D_m, D_l, True); E = np.load(F + "/emu.npz")
np.savez(F + "/emu_nocv_d3.npz", bX=bX0.reshape(bX0.shape[0], -1), bm=bm0, bA=E["bA"], sh=np.array(sh), deg=4); np.savez(F + "/emu_cv_d3.npz", bX=bX.reshape(bX.shape[0], -1), bm=bm, bA=E["bA"], sh=np.array(sh), deg=4)
print("CV residual sd / no-CV residual sd, delta delta channel (1, 1), l = 0 per bin:", np.round(gain[0, :, 1, 1], 2), "; l = 2:", np.round(gain[1, :, 1, 1], 2), flush=True); res["gain_l0"] = gain[0, :, 1, 1].tolist(); res["gain_l2"] = gain[1, :, 1, 1].tolist()
json.dump(res, open(f"{RES}/cosmo_prior_emu_cv.json", "w"), indent=1); print(f"done ({time.time() - t0:.0f}s)", flush=True)
