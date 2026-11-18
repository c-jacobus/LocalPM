"""BORG at OUR matched ICs (2026-11-14, user: "build BORG" for the BORG-COLA vs ours comparison). Run with the separate BORG env:
    /pscratch/sd/c/cjacobus/bench_codes/borg_env/bin/python borg_make_ic.py A_INI OUTDIR

BORG's forward input is WHITE NOISE s_hat (unit-variance Fourier modes, s_hat = rfftn(g) / sqrt(N^3) for real Gaussian g; borg_forward.cpp
generateRandomField), coloured by its default chain HermiticEnforcer + Primordial(a_initial) + EisensteinHu (hades setup_models.hpp) before the
gravity model. That chain is linear and diagonal in k, so its response R(k) is measured exactly by pushing one white field through the SAME
chain (buildDefaultChain with a_i -> a_i linear "dynamics"), and the white noise that makes BORG start from the shared matched linear field
(Quijote fiducial #0, dL_quijote_512.npy, z = 0 unit growth) at a_initial is s_hat = rfftn(dL * D(a_i) / D(1)) / R(k), D = BORG's own growth.
Round-trip check: the chain applied to that s_hat must return the target to float64 precision. Writes OUTDIR/mcmc_0.h5 with /scalars/s_hat_field
(compound {r, i}, CosmoTool's layout) for borg_forward --mcmc."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import h5py
import aquila_borg as borg

A_I, OUTD = float(sys.argv[1]), Path(sys.argv[2])
OUTD.mkdir(parents=True, exist_ok=True)
N, L = 512, 1000.0
META = json.load(open("/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/0/meta.json"))
cp = borg.cosmo.CosmologicalParameters()
cp.omega_m, cp.omega_b, cp.h, cp.n_s, cp.sigma8 = META["Omega_m"], META["Omega_b"], META["h"], META["n_s"], META["sigma_8"]
cp.omega_q, cp.omega_k, cp.omega_r, cp.w, cp.wprime = 1.0 - META["Omega_m"], 0.0, 0.0, -1.0, 0.0
box = borg.forward.BoxModel(); box.L = (L, L, L); box.N = (N, N, N); box.xmin = (0.0, 0.0, 0.0)


def chain_out(s_hat):
    ch = borg.buildDefaultChain(box, cp, A_I, borg.forward.models.HadesLinear(box, ai=A_I, af=A_I))
    out = np.zeros((N, N, N))
    ch.forwardModel_v2(np.ascontiguousarray(s_hat, np.complex128))
    ch.getDensityFinal(out)
    return out


t0 = time.time()
rng = np.random.default_rng(12345)
w = np.fft.rfftn(rng.standard_normal((N, N, N)) / np.sqrt(N ** 3))
R = np.fft.rfftn(chain_out(w)) / np.where(w != 0, w, 1.0)
R = R.real                                              # imaginary part ~1e-14 of the real part (measured): diagonal, real
print(f"[borgic] response measured in {time.time() - t0:.0f} s; R range {R[R > 0].min():.3e} .. {R.max():.3e}; zero modes {int((R == 0).sum())}",
      flush=True)
cosmo = borg.cosmo.Cosmology(cp)
grow = cosmo.d_plus(A_I) / cosmo.d_plus(1.0)
dL = np.load("/pscratch/sd/c/cjacobus/hyppm_runs/bench_codes/dL_quijote_512.npy").astype(np.float64)
target = dL * grow
T = np.fft.rfftn(target)
keep = R > 1e-8 * R.max()                               # the chain kills k = 0 (R ~ 4e-15): leave those modes at zero, not target / ~0
s_hat = np.where(keep, T / np.where(keep, R, 1.0), 0.0)
print(f"[borgic] modes zeroed (R < 1e-8 max): {int((~keep).sum())}", flush=True)
back = chain_out(s_hat)
err = float(np.sqrt(((back - target) ** 2).mean() / (target ** 2).mean()))
print(f"[borgic] a_i {A_I}: D(a_i)/D(1) {grow:.5f}; target std {target.std():.4e}; round trip rel rms {err:.2e}; s_hat rms {np.sqrt((abs(s_hat) ** 2).mean()):.3f} "
      f"(white noise ~ 1: |s_hat|^2 mean measures how far Quijote's CAMB spectrum is from BORG's EH one)", flush=True)
assert err < 1e-6, err
cdt = np.dtype([("r", "<f8"), ("i", "<f8")])
arr = np.empty(s_hat.shape, cdt); arr["r"] = s_hat.real; arr["i"] = s_hat.imag
with h5py.File(OUTD / "mcmc_0.h5", "w") as f:
    f.create_dataset("scalars/s_hat_field", data=arr)
json.dump(dict(a_initial=A_I, growth_ratio=grow, round_trip_rel_rms=err), open(OUTD / "ic_meta.json", "w"), indent=1)
print(f"[borgic] wrote {OUTD / 'mcmc_0.h5'}", flush=True)
