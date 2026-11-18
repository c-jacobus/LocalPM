"""The HR sim 0 on a 512^3 lattice, same phases: the harness's 1024-lattice inputs (psi1, delta_true) Fourier-truncated to the 512 band
and sampled on the 512 lattice (exact band-limited restriction, the sanctioned way), 2LPT recomputed from the truncated psi1 exactly as
the harness's prep does (dL = i k . psi1 with Nyquist planes zeroed, aliased fft_2lpt on the CPU). Writes psi1_512, psi2_512,
delta_true_512, dL_512 into the harness's sim-0 output dir so `QH_RES=512 ... run 0 / compare 0` work (tag suffix _r512).
Run with JAX_PLATFORMS=cpu. Prints the absolute checks (std of delta_L at both lattices).
"""
import os
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as onp

OUT = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_hr_matched/0")
BOX, N1, N2 = 1000.0, 1024, 512
DX2 = BOX / N2


def truncate(f):
    """(N1, N1, N1) float32 -> (N2, N2, N2) float32, exact Fourier truncation (single-precision FFT: 4 + 4.3 GB)."""
    dk = onp.fft.rfftn(onp.asarray(f, onp.float32))
    h = N2 // 2
    out = onp.zeros((N2, N2, h + 1), onp.complex64)
    out[:h, :h, :] = dk[:h, :h, :h + 1]
    out[:h, -h:, :] = dk[:h, -h:, :h + 1]
    out[-h:, :h, :] = dk[-h:, :h, :h + 1]
    out[-h:, -h:, :] = dk[-h:, -h:, :h + 1]
    del dk
    return (onp.fft.irfftn(out, s=(N2,) * 3) * (N2 / N1) ** 3).astype(onp.float32)


t = time.time()
p1 = onp.load(OUT / "psi1_1024.npy", mmap_mode="r")
psi1 = onp.stack([truncate(p1[..., a]) for a in range(3)], -1)
del p1
onp.save(OUT / "psi1_512.npy", psi1)
print(f"psi1_512: rms {psi1.std(axis=(0, 1, 2))} Mpc/h ({time.time() - t:.0f} s)", flush=True)

k1 = onp.fft.fftfreq(N2, d=DX2) * 2 * onp.pi
kx, ky, kz = onp.meshgrid(k1, k1, k1[:N2 // 2 + 1], indexing="ij")
nyq = onp.pi / DX2
dk = onp.zeros((N2, N2, N2 // 2 + 1), onp.complex64)
for a, ka in enumerate((kx, ky, kz)):
    dk -= (1j * onp.where(onp.abs(ka) >= nyq * (1 - 1e-9), 0.0, ka)).astype(onp.complex64) * onp.fft.rfftn(psi1[..., a]).astype(onp.complex64)
dL = onp.fft.irfftn(dk, s=(N2,) * 3).astype(onp.float32)
del dk, kx, ky, kz
onp.save(OUT / "dL_512.npy", dL)
dL1 = onp.load(OUT / "dL_1024.npy", mmap_mode="r")
print(f"ABSOLUTE: std(delta_L) 512 lattice {dL.std():.4f} vs 1024 lattice {float(onp.asarray(dL1[::2, ::2, ::2]).std()):.4f} "
      f"(the coarse lattice drops the modes above its Nyquist; the harness prep.json sigma_8 check holds for the 1024 field)", flush=True)
del dL1

import jax
import jax.numpy as jnp
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm.ic.local_2lpt import fft_2lpt
t = time.time()
_, p2 = fft_2lpt(jnp.asarray(dL), BOX, aliased=True)
p2 = onp.asarray(p2, onp.float32)
del _
onp.save(OUT / "psi2_512.npy", p2)
print(f"psi2_512: rms {p2.std(axis=(0, 1, 2))} ({time.time() - t:.0f} s)", flush=True)
del p2, psi1

t = time.time()
dt = truncate(onp.load(OUT / "delta_true_1024.npy", mmap_mode="r"))
onp.save(OUT / "delta_true_512.npy", dt)
s = dt.std()
print(f"delta_true_512: sigma {s:.3f} skew {((dt - dt.mean()) ** 3).mean() / s ** 3:+.1f} max {dt.max():.0f} frac(>10) {(dt > 10).mean():.4f} ({time.time() - t:.0f} s)", flush=True)
print("DONE")
