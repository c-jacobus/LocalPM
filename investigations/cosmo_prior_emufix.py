# SAMPLING_RESULTS 9.52: low-degree correction of the 6-D emulator from sims concentrated where the calibrated prior lives (cosmo3_pk.py local).
# The first terms of the degree-4 features ARE the degree-d polynomial in the same scaled coordinates, so the correction adds to those coefficients of
# bX and bm and every downstream formula is untouched. Fit on the channels themselves, so P stays an exact quadratic form.
# Usage: cosmo_prior_emufix.py DEG  ->  $F/emu_local_d{DEG}.npz (C3P_EMU selects it in infer). Independent test: the closure sims, not used in the fit.
import glob, os, sys
from itertools import combinations_with_replacement as cwr
import numpy as np
F = "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat_fog6"; DEG = int(sys.argv[1]); DIM = 6; TAG = sys.argv[2] if len(sys.argv) > 2 else ""
LO = np.r_[0.15, np.log(0.68), 0.55, np.log(1.5), 0.0, 0.2]; HI = np.r_[0.50, np.log(0.95), 0.85, np.log(9.0), 2.2, 1.0]


def feats(phi, deg):
    z = 2 * (np.atleast_2d(phi) - LO) / (HI - LO) - 1; T = [np.ones(len(z))]
    for d in range(1, deg + 1):
        for idx in cwr(range(DIM), d):
            T.append(np.prod(z[:, list(idx)], axis=1))
    return np.stack(T, -1)


E = np.load(F + "/emu.npz"); bX, bm, bA, sh = E["bX"], E["bm"], E["bA"], tuple(E["sh"])
Z = [np.load(f) for f in sorted(glob.glob(F + "/local/w*_b*.npz")) + sorted(glob.glob(F + "/local2/w*_b*.npz")) * (TAG != "")]; phi = np.concatenate([z["phi"] for z in Z]); X = np.concatenate([z["X"] for z in Z]); m = np.concatenate([z["m"] for z in Z]); n = len(phi)
F4 = feats(phi, 4); assert F4.shape[1] == bX.shape[0]; FD = feats(phi, DEG); print(f"{n} local sims, correction degree {DEG}: {FD.shape[1]} terms", flush=True)
rX = X.reshape(n, -1) - F4 @ bX; rm = m - F4 @ bm; dX = np.linalg.lstsq(FD, rX, rcond=None)[0]; dm = np.linalg.lstsq(FD, rm, rcond=None)[0]
bX2, bm2 = bX.copy(), bm.copy(); bX2[:FD.shape[1]] += dX; bm2[:FD.shape[1]] += dm
np.savez(f"{F}/emu_local{TAG}_d{DEG}.npz", bX=bX2, bm=bm2, bA=bA, sh=np.array(sh), deg=4); print("wrote", f"{F}/emu_local{TAG}_d{DEG}.npz")
print("mean channel residual in the local box before the fix, |mean| / (sd / sqrt n), largest:", np.round(np.max(np.abs(rX.mean(0)) / (rX.std(0) / np.sqrt(n))), 1))
