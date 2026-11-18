"""SAMPLING_RESULTS 9.55: per sim, the realised white-noise power of its seed in the sims' own k bins, regenerated from the seed: rho0, rho2, rho4 (bin average of |s_k|^2 / N times 1, 5 L2, 9 L4, minus expectation). No forward run, independent of theta: a control variate for the emulator.
    python cosmo_prior_cv_modes.py NPROC  ->  $F/cv/{main,local,local2}.npz (ids, rho: (n, 3, nb))"""
import glob, multiprocessing as mp, os, sys, time
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np, scipy.fft as sf
F = "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat_fog6"; RES, BOX, KMAX, DKF = 256, 500.0, 0.4, 2; kf = 2 * np.pi / BOX
k1 = np.fft.fftfreq(RES, 1.0 / RES) * kf; k3 = np.fft.rfftfreq(RES, 1.0 / RES) * kf; kx, ky, kz = np.meshgrid(k1, k1, k3, indexing="ij"); km = np.sqrt(kx ** 2 + ky ** 2 + kz ** 2); mu = np.where(km > 0, kz / np.where(km > 0, km, 1.0), 0.0)
w = np.full(km.shape, 2.0); w[..., 0] = 1.0; w[..., -1] = 1.0; ed = kf * (0.5 + DKF * np.arange(int((KMAX / kf - 0.5) / DKF) + 1)); ib = np.digitize(km, ed) - 1; nb = len(ed) - 1; sel = (ib >= 0) & (ib < nb); I = ib[sel]; W = w[sel]; M2 = mu[sel] ** 2
L2 = 0.5 * (3 * M2 - 1); L4 = (35 * M2 ** 2 - 30 * M2 + 3) / 8; cnt = np.bincount(I, W, nb); E = np.stack([np.ones(nb), 5 * np.bincount(I, W * L2, nb) / cnt, 9 * np.bincount(I, W * L4, nb) / cnt])


def one(seed):
    s = np.random.default_rng(seed).standard_normal((RES, RES, RES)); P = (np.abs(sf.rfftn(s)) ** 2 / RES ** 3)[sel] * W
    return np.stack([np.bincount(I, P, nb) / cnt, 5 * np.bincount(I, P * L2, nb) / cnt, 9 * np.bincount(I, P * L4, nb) / cnt]) - E


if __name__ == "__main__":
    os.makedirs(F + "/cv", exist_ok=True); t0 = time.time(); NP = int(sys.argv[1])
    with mp.Pool(NP) as pool:
        for name, pat, base in [x for x in (("main", F + "/w*_b*.npz", 3_000_000), ("local", F + "/local/w*_b*.npz", 7_000_000), ("local2", F + "/local2/w*_b*.npz", 7_200_000), ("local3", F + "/local3/w*_b*.npz", 7_400_000)) if x[0] in (sys.argv[2].split(",") if len(sys.argv) > 2 else ("main", "local", "local2"))]:
            ids = np.sort(np.concatenate([np.load(f)["ids"] for f in glob.glob(pat)])); rho = np.array(pool.map(one, [int(base + i) for i in ids], chunksize=20)); np.savez(f"{F}/cv/{name}.tmp.npz", ids=ids, rho=rho, cnt=cnt); os.replace(f"{F}/cv/{name}.tmp.npz", f"{F}/cv/{name}.npz"); print(name, len(ids), f"rho0 sd per bin {np.round(rho[:, 0].std(0), 3)} ({time.time() - t0:.0f}s)", flush=True)
