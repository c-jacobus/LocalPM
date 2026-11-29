"""Quijote fiducial 512^3 matched-phase inputs at COARSER production tiers (2026-11-18; DIFFPM_DESIGN.md section 10.2): the linear field
psi_1, psi_2 and the
z = 0 truth by exact Fourier truncation (CLAUDE.md: resolutions are brought together only by truncation; the fid512 directory has no
linear field, and the truncated psi_2 is the band-limited part of the full one). Writes fid{N}/{psi1,psi2,delta_true}_{N}.npy for
quijote_hr_matched_forward.py (QH_RES=N, sim fid{N}).   JAX_PLATFORMS=cpu python quijote_fid_downsample.py 256
"""
import json
import sys
from pathlib import Path

import numpy as onp

N = int(sys.argv[1])
D = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_hr_matched")
S, O = D / "fid512", D / f"fid{N}"


def trunc(a, n):
    m = a.shape[0]
    A = onp.fft.rfftn(a.astype(onp.float64))
    i = onp.r_[0:n // 2, m - n // 2:m]
    A = A[i][:, i][:, :, :n // 2 + 1].copy()
    A[n // 2], A[:, n // 2], A[:, :, n // 2] = 0.0, 0.0, 0.0      # Nyquist planes: ambiguous for a real field
    return (onp.fft.irfftn(A, s=(n,) * 3) * (n / m) ** 3).astype(onp.float32)


rec = json.load(open(S / "prep.json")) if (S / "prep.json").exists() else {}
for nm in ("psi1", "psi2"):
    src = onp.load(S / f"{nm}_512.npy", mmap_mode="r")
    assert src.shape == (512, 512, 512, 3), src.shape
    out = onp.stack([trunc(onp.asarray(src[..., a]), N) for a in range(3)], -1)
    onp.save(O / f"{nm}_{N}.npy", out)
    rec[f"{nm}_rms_512"], rec[f"{nm}_rms_{N}"] = float(onp.asarray(src).std()), float(out.std())
    print(f"{nm}: rms {rec[f'{nm}_rms_512']:.4f} at 512 -> {out.std():.4f} at {N} (Mpc/h, unit growth)", flush=True)
for z in ("", "_z0.5", "_z1"):
    if (S / f"delta_true_512{z}.npy").exists():
        d = trunc(onp.load(S / f"delta_true_512{z}.npy"), N)
        onp.save(O / f"delta_true_{N}{z}.npy", d)
        print(f"truth{z}: sigma {d.std():.3f} skew {((d - d.mean()) ** 3).mean() / d.std() ** 3:+.2f} max {d.max():.1f}", flush=True)
rec.update(truncated_to=N)
json.dump(rec, open(O / "prep.json", "w"), indent=1)
