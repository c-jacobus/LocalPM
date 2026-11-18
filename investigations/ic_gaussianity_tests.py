"""Gaussianity and consistency tests of a lightcone MAP's whitened initial conditions x (DESI_BGSANY_2x2x1_MAP.md sec 11).

The prior is x ~ N(0, 1) iid per cell. A MAP realisation under the draw-centred prior should stay Gaussian everywhere
(the health check the runbook applies is one number, the excess kurtosis in the footprint); here the field is tested
cell by cell, by region, by scale and in Fourier space, against an iid Gaussian NULL field pushed through the same
estimators (which calibrates every window and finite-sample effect) and, for a mock, against its known truth.

  1. one-point moments by region: mean, variance, skewness, excess kurtosis, and the tail fractions beyond 3 / 4 / 5
     sigma (Gaussian: 2.70e-3, 6.33e-5, 5.73e-7) -- all cells, the footprint (the driver's inward-apodised window Wd),
     well outside it, and radial zones of the footprint (0-150, 150-300, 300-600, 600-1000 Mpc/h from the observer);
  2. the same excess kurtosis after Gaussian smoothing at 4 and 16 Mpc/h (a Gaussian field stays Gaussian at every
     scale; peak planting lives at a scale);
  3. the IC amplitude A(k) = sqrt(P_x / P_null) in the runbook's narrow shells, inside the footprint and outside
     (the null through the same window gives the expectation; outside must read 1, inside the MAP's shrinkage);
  4. isotropy: the Yamamoto quadrupole P_2 / P_0 of the windowed IC field about the local line of sight (the
     prior is isotropic; a wrong FoG or RSD model pushes a quadrupole into the ICs -- REALISTIC_HALO_MODEL 7.20's
     A_par / A_perp check); the null calibrates the window's own quadrupole;
  5. with --truth SEED (a mock): r(k) and A(k) of x against the block-keyed truth draw of that seed, inside / outside.

    python ic_gaussianity_tests.py TAG NBAR.npy [--truth SEED] [--null-seed 777]
        -> results/ic_gauss_<TAG>.json, the tables on stdout
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy import fft as sfft
from scipy.ndimage import gaussian_filter

RUNS = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
RES = Path(__file__).resolve().parent.parent / "results"
DX = 1000.0 / 512
NE = np.array([0.0251, 0.0578, 0.0933, 0.1327, 0.18, 0.25, 0.3049, 0.40, 0.50, 0.60, 0.7014])   # the driver's shells
WORKERS = int(os.environ.get("IG_WORKERS", 32))
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


def block_noise(seed, shape, C=256):
    """the driver's block-keyed prior draw (lightcone_map_sharded.noise): one key per chunk core."""
    import jax
    base = jax.random.PRNGKey(seed)
    out = np.empty(shape, np.float32)
    for cx in range(shape[0] // C):
        for cy in range(shape[1] // C):
            for cz in range(shape[2] // C):
                k = jax.random.fold_in(base, (cx * 4096 + cy) * 64 + cz)
                out[cx * C:(cx + 1) * C, cy * C:(cy + 1) * C, cz * C:(cz + 1) * C] = np.asarray(jax.random.normal(k, (C, C, C), jax.numpy.float32))
    return out


def moments(v):
    v = v.astype(np.float64, copy=False)
    n = v.size; mu = v.mean(); d = v - mu; m2 = (d * d).mean(); m3 = (d ** 3).mean(); m4 = (d ** 4).mean()
    s = np.sqrt(m2); a = np.abs(d) / s
    return dict(n=int(n), mean=float(mu), var=float(m2), skew=float(m3 / m2 ** 1.5), exkurt=float(m4 / m2 ** 2 - 3),
                tail3=float((a > 3).mean()), tail4=float((a > 4).mean()), tail5=float((a > 5).mean()))


def shell_index(shape):
    kx = 2 * np.pi * np.fft.fftfreq(shape[0], DX); ky = 2 * np.pi * np.fft.fftfreq(shape[1], DX); kz = 2 * np.pi * np.fft.rfftfreq(shape[2], DX)
    K = np.sqrt(kx[:, None, None] ** 2 + ky[None, :, None] ** 2 + kz[None, None, :] ** 2).astype(np.float32)
    idx = (np.digitize(K, NE) - 1).astype(np.int8)          # -1 below the first edge, len(NE)-1 above the last
    idx[(idx < 0) | (idx >= len(NE) - 1)] = -1
    # Hermitian weights: the kz = 0 and Nyquist planes count once, the rest twice
    wH = np.full(shape[2] // 2 + 1, 2.0, np.float32); wH[0] = 1.0; wH[-1] = 1.0
    return K, idx, wH, (kx, ky, kz)


def shell_sums(a, idx, wH, nsh):
    p = (np.abs(a) ** 2).astype(np.float64) * wH[None, None, :]
    return np.bincount(idx.ravel() + 1, p.ravel(), nsh + 1)[1:]


def cross_sums(a, b, idx, wH, nsh):
    p = (a * np.conj(b)).real.astype(np.float64) * wH[None, None, :]
    return np.bincount(idx.ravel() + 1, p.ravel(), nsh + 1)[1:]


def main(tag, nbar_path, truth_seed=None, null_seed=777):
    rd = RUNS / f"lightcone_map_sharded_{tag}"
    st = json.load(open(rd / "state" / "it_r0.json"))
    x = np.load(rd / "state" / f"state_r0_p{st['p']}.npy", mmap_mode="r")
    shape = x.shape; log(f"{tag}: state iteration {st['it']}, shape {shape}")
    x = np.ascontiguousarray(x, dtype=np.float32)
    nb = np.load(nbar_path, mmap_mode="r"); mask = np.asarray(nb) > 0
    sm = np.clip(gaussian_filter(mask.astype(np.float32), 25.0 / DX, mode="wrap"), 0, 1)
    Wd = (sm * mask).astype(np.float32)                  # the driver's observed window (inward-apodised footprint)
    Wo = (sm < 0.02).astype(np.float32)                   # well outside
    del nb
    obs = np.array([0.5 * shape[0], 0.5 * shape[1], 0.5 * shape[2]]) * DX
    xs = (np.arange(shape[0]) + 0.5) * DX - obs[0]; ys = (np.arange(shape[1]) + 0.5) * DX - obs[1]; zs = (np.arange(shape[2]) + 0.5) * DX - obs[2]
    R = np.sqrt(xs[:, None, None] ** 2 + ys[None, :, None] ** 2 + zs[None, None, :] ** 2).astype(np.float32)
    inside = Wd > 0.5; outside = Wo > 0.5
    zones = {"all": np.ones(shape, bool), "footprint": inside, "outside": outside}
    for lo, hi in ((0, 150), (150, 300), (300, 600), (600, 1000)):
        zones[f"fp_R{lo}-{hi}"] = inside & (R >= lo) & (R < hi)
    log("windows built; footprint fraction", f"{inside.mean():.4f}", "outside", f"{outside.mean():.4f}")

    rng_null = block_noise(null_seed, shape); log("null field drawn")
    fields = {"x": x, "null": rng_null}
    truth = None
    if truth_seed is not None:
        truth = block_noise(int(truth_seed), shape); fields["truth"] = truth; log("truth draw regenerated")
    out = dict(tag=tag, iteration=int(st["it"]), shape=list(shape), null_seed=null_seed, truth_seed=truth_seed, moments={}, smoothed={}, spectra={})

    # 1. one-point moments by zone
    for name, f in fields.items():
        out["moments"][name] = {z: moments(f[sel]) for z, sel in zones.items()}
        log(f"moments({name}) done")
    # 2. scale-resolved excess kurtosis (smoothing in cells; wrap = the periodic plane)
    for name, f in (("x", x), ("null", rng_null)):
        out["smoothed"][name] = {}
        for Rs in (4.0, 16.0):
            fs = gaussian_filter(f, Rs / DX, mode="wrap")
            out["smoothed"][name][f"{Rs:g}"] = {z: moments(fs[sel]) for z, sel in zones.items()}
            del fs
        log(f"smoothed moments({name}) done")

    # 3-5. Fourier: windowed spectra, the quadrupole, and (mock) r(k) vs the truth
    K, idx, wH, (kx, ky, kz) = shell_index(shape); nsh = len(NE) - 1
    def F(a):
        return sfft.rfftn(a, workers=WORKERS)
    spec = {}
    for name, f in fields.items():
        for wname, W in (("inside", Wd), ("outside", Wo)):
            spec[(name, wname)] = shell_sums(F(W * f), idx, wH, nsh)
        log(f"spectra({name}) done")
    for wname in ("inside", "outside"):
        out["spectra"][f"A_{wname}"] = np.sqrt(spec[("x", wname)] / spec[("null", wname)]).tolist()
        if truth is not None:
            out["spectra"][f"A_truth_{wname}"] = np.sqrt(spec[("truth", wname)] / spec[("null", wname)]).tolist()
    if truth is not None:
        for wname, W in (("inside", Wd), ("outside", Wo)):
            a, b = F(W * x), F(W * truth)
            xs_ = cross_sums(a, b, idx, wH, nsh)
            out["spectra"][f"r_truth_{wname}"] = (xs_ / np.sqrt(spec[("x", wname)] * spec[("truth", wname)])).tolist()
            del a, b
        log("r(k) vs truth done")
    # 4. Yamamoto quadrupole of the windowed field inside the footprint, local LOS from the observer
    rh = [xs[:, None, None] / np.maximum(R, 1e-3), ys[None, :, None] / np.maximum(R, 1e-3), zs[None, None, :] / np.maximum(R, 1e-3)]
    kk = [kx[:, None, None], ky[None, :, None], kz[None, None, :]]
    Kn = np.maximum(K, 1e-8)
    for name, f in (("x", x), ("null", rng_null)):
        Wf = (Wd * f).astype(np.float32)
        A0 = F(Wf)
        P0 = shell_sums(A0, idx, wH, nsh)
        acc = np.zeros(nsh)
        for i in range(3):
            for j in range(i, 3):
                Fij = F((rh[i] * rh[j] * Wf).astype(np.float32))
                khat = (kk[i] * kk[j] / Kn ** 2).astype(np.float32)
                mult = 1.0 if i == j else 2.0
                acc += mult * cross_sums(Fij * khat, A0, idx, wH, nsh)
                del Fij, khat
        P2 = 2.5 * (3.0 * acc - P0)
        out["spectra"][f"P2_over_P0_{name}"] = (P2 / P0).tolist()
        del A0, Wf; log(f"quadrupole({name}) done")

    out["shell_centres"] = np.sqrt(NE[:-1] * NE[1:]).tolist()
    (RES / f"ic_gauss_{tag}.json").write_text(json.dumps(out, indent=1))
    # tables
    print(f"\n=== {tag} (iteration {st['it']}): one-point statistics of the whitened ICs x (prior: N(0,1) iid) ===")
    print(f"{'zone':14s} {'field':6s} {'N':>11s} {'mean':>8s} {'var':>7s} {'skew':>7s} {'exkurt':>8s} {'>3s':>9s} {'>4s':>9s} {'>5s':>9s}")
    for z in zones:
        for name in fields:
            m = out["moments"][name][z]
            print(f"{z:14s} {name:6s} {m['n']:11d} {m['mean']:8.4f} {m['var']:7.4f} {m['skew']:7.3f} {m['exkurt']:8.3f} {m['tail3']:9.2e} {m['tail4']:9.2e} {m['tail5']:9.2e}")
    print("Gaussian tails: 2.70e-03 6.33e-05 5.73e-07")
    print("\n=== excess kurtosis after smoothing (x | null) ===")
    print(f"{'zone':14s} " + " ".join(f"{'R='+r+' x':>10s} {'null':>7s}" for r in ("4", "16")))
    for z in zones:
        print(f"{z:14s} " + " ".join(f"{out['smoothed']['x'][r][z]['exkurt']:10.3f} {out['smoothed']['null'][r][z]['exkurt']:7.3f}" for r in ("4", "16")))
    print("\n=== Fourier, shells " + " ".join(f"{v:.3f}" for v in out["shell_centres"]) + " ===")
    for k_, v in out["spectra"].items():
        print(f"{k_:18s} " + " ".join(f"{u:6.3f}" for u in v))
    log("done ->", RES / f"ic_gauss_{tag}.json")


if __name__ == "__main__":
    a = sys.argv[1:]; tag, nbar = a[0], a[1]
    ts = int(a[a.index("--truth") + 1]) if "--truth" in a else None
    ns = int(a[a.index("--null-seed") + 1]) if "--null-seed" in a else 777
    main(tag, nbar, ts, ns)
