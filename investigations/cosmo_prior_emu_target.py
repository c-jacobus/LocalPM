"""SAMPLING_RESULTS 9.56: a low-degree correction of the control-variate emulator from the targeted sims, with their control variates. Degrees 1, 2 (first terms of the features, so nothing downstream changes). Split-half at the box centre and inner points in C / 256.
    python cosmo_prior_emu_target.py  ->  $F/emu_target_d{1,2}.npz"""
import glob, json
from itertools import combinations_with_replacement as cwr
import numpy as np
F = "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat_fog6"; RES = "/global/u1/c/cjacobus/LocalPM/results"; DIM = 6
LO = np.r_[0.15, np.log(0.68), 0.55, np.log(1.5), 0.0, 0.2]; HI = np.r_[0.50, np.log(0.95), 0.85, np.log(9.0), 2.2, 1.0]; B = json.load(open(f"{RES}/cosmo_prior_target_box.json")); bl, bh = np.array(B["lo"]), np.array(B["hi"]); cc = 0.5 * (bl + bh)


def feats(phi, deg):
    z = 2 * (np.atleast_2d(phi) - LO) / (HI - LO) - 1; T = [np.ones(len(z))]
    for d in range(1, deg + 1):
        for idx in cwr(range(DIM), d):
            T.append(np.prod(z[:, list(idx)], axis=1))
    return np.stack(T, -1)


E = np.load(F + "/emu_cv_d3.npz"); bX0, bm0, sh = E["bX"], E["bm"], tuple(E["sh"]); nb = sh[1]; Z = [np.load(f) for f in glob.glob(F + "/local3/w*_b*.npz")]; ids = np.concatenate([z["ids"] for z in Z]); o = np.argsort(ids); C = np.load(F + "/cv/local3.npz"); assert np.array_equal(ids[o], C["ids"]); phi = np.concatenate([z["phi"] for z in Z])[o]; X = np.concatenate([z["X"] for z in Z])[o]; m = np.concatenate([z["m"] for z in Z])[o]; rho = C["rho"]; n = len(phi); print(n, "targeted sims", flush=True)
F4 = feats(phi, 4); rX = (X.reshape(n, -1) - F4 @ bX0).reshape((n,) + sh); rm = m - F4 @ bm0; dZ = (phi - cc) / (bh - bl)


def G_of(I, b):
    f = np.stack([rho[I, 0, b], rho[I, 1, b], rho[I, 2, b], rho[I, 0, max(b - 1, 0)], rho[I, 0, min(b + 1, nb - 1)], rho[I, 0, 0], rho[I, 0, 1]], -1)
    return np.concatenate([f] + [f * dZ[I, i:i + 1] for i in range(DIM)], -1)


def fit(deg, I):
    n_ = feats(cc, deg).shape[1]; FD = F4[I, :n_]; dX = np.zeros((n_,) + sh)
    for l in range(sh[0]):
        for b in range(nb):
            dX[:, l, b] = np.linalg.lstsq(np.c_[FD, G_of(I, b)], rX[I, l, b].reshape(len(I), -1), rcond=None)[0][:n_].reshape((n_,) + sh[2:])
    dm = np.linalg.lstsq(FD, rm[I], rcond=None)[0]; dX[:, :, :, :5, 5] = 0.0; dX[:, :, :, 5, :5] = 0.0; bX = bX0.copy(); bX[:n_] += dX.reshape(n_, -1); bm = bm0.copy(); bm[:n_] += dm
    return bX, bm


J = json.load(open(glob.glob(f"{RES}/cosmo_prior_fit2_*c130*_k0.3.json")[0])); kc = np.load(F + "/data.npz")["kc"]; use = (kc >= 0.06) & (kc <= 0.3); KK = np.r_[use, use]; Ci = np.linalg.inv(np.array(J["C0"]) / 256); Pr = json.load(open("/pscratch/sd/c/cjacobus/hyppm_runs/cosmo_prior/prior2_frozen_k0.3.json")); rg = np.random.default_rng(3); pts = cc + 0.3 * (bh - bl) * (2 * rg.random((24, 6)) - 1)


def mu_of(bX, bm, ph):
    f = feats(ph, 4)[0]; mm = f @ bm; eta = np.array(Pr["mean"]) + np.array(Pr["B"]) @ (ph[:3] - np.array(Pr["phi0"])); x, a, e = eta[3:7], eta[7], eta[8]; c = np.r_[1 - (mm[1:5] / mm[0]) @ x, x, a]; Xq = (f @ bX).reshape(sh); P = np.einsum("lbij,i,j->lb", Xq, c, c); P[0] += a ** 2 * e * (kc / 0.2) ** 2 * Xq[0, :, 5, 5]
    return np.r_[np.log(P[0]), P[1]][KK]


pm = np.random.default_rng(4).permutation(n)
for deg in (1, 2):
    A, Bb = fit(deg, pm[0::2]), fit(deg, pm[1::2]); d = np.array([mu_of(*A, p) - mu_of(*Bb, p) for p in pts]); c2 = np.einsum("ri,ij,rj->r", d, Ci, d); print(f"degree {deg}: split-half chi^2 in C / 256 mean {c2.mean():.1f}, median {np.median(c2):.1f}: full fit's noise {c2.mean() / 4:.1f} chi^2 units over 20 bins at N_eff 256", flush=True)
    bX, bm = fit(deg, pm); np.savez(f"{F}/emu_target_d{deg}.npz", bX=bX, bm=bm, bA=E["bA"], sh=np.array(sh), deg=4); d0 = np.array([mu_of(bX, bm, p) - mu_of(bX0, bm0, p) for p in pts]); print(f"   shift from the CV emulator at inner points, chi^2 in C / 256: mean {np.einsum('ri,ij,rj->r', d0, Ci, d0).mean():.1f}", flush=True)
