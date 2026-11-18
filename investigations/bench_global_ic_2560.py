"""The GLOBAL IC stage a periodic-tile mosaic of the 5 Gpc/h cube needs (2026-11-14; DISCO-DJ / pmwd / JaxPM tiles are crops of ONE global linear
field, and their large-scale correction needs its global psi_1): white noise 2560^3 -> rfftn -> P(k) colouring -> psi_1 = -grad phi (3 irfftn),
float32, scipy.fft on one CPU node (DISCO-DJ has no distributed FFT; a single A100 cannot hold 2560^3 complex). Ours needs none of it (FFT-free
chunk-local ICs, included in its per-tile time).   python bench_global_ic_2560.py -> results/bench_global_ic_2560.json"""
import json
import os
import time
from pathlib import Path

import numpy as np
import scipy.fft as sf

N, L = 2560, 5000.0
W = os.cpu_count()
t = {}
t0 = time.time()
rng = np.random.default_rng(0)
x = rng.standard_normal((N, N, N), dtype=np.float32)
t["noise"] = time.time() - t0
t0 = time.time(); dk = sf.rfftn(x, workers=W); t["rfftn"] = time.time() - t0
del x
kf = 2 * np.pi / L
k1 = (np.fft.fftfreq(N, 1.0 / N) * kf).astype(np.float32); kz = (np.fft.rfftfreq(N, 1.0 / N) * kf).astype(np.float32)
t0 = time.time()
for i in range(N):                                     # colour in place, plane by plane (P(k) ~ k^-2 stand-in; cost only)
    k2 = k1[i] ** 2 + k1[:, None] ** 2 + kz[None, :] ** 2
    dk[i] *= np.where(k2 > 0, 1.0 / np.maximum(k2, 1e-12), 0.0).astype(np.float32)   # phi_k = -delta_k / k^2 (up to sign)
t["colour"] = time.time() - t0
t["irfftn_psi"] = []
for a in range(3):
    t0 = time.time()
    if a == 0:
        tmp = dk * (1j * k1[:, None, None]).astype(np.complex64)
    elif a == 1:
        tmp = dk * (1j * k1[None, :, None]).astype(np.complex64)
    else:
        tmp = dk * (1j * kz[None, None, :]).astype(np.complex64)
    psi = sf.irfftn(tmp, s=(N,) * 3, workers=W)
    del tmp, psi
    t["irfftn_psi"].append(time.time() - t0)
t["total"] = t["noise"] + t["rfftn"] + t["colour"] + sum(t["irfftn_psi"])
t.update(N=N, workers=W, dtype="float32/complex64", node="1 Perlmutter CPU node (2 x 64-core Milan, 512 GB)")
print(json.dumps(t, indent=1), flush=True)
Path("/global/u1/c/cjacobus/LocalPM/results/bench_global_ic_2560.json").write_text(json.dumps(t, indent=1))
