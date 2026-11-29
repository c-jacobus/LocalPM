"""Step convergence of the very-high-resolution P3M forward (2026-11-21; DIFFPM_DESIGN.md section 16.5): the bench_hires_box evolved matter
fields (HB_SAVE=1, tags _conv_np{N}) against the most-stepped one, k-resolved (power and cross power aggregated per band first, then
ratioed), plus their absolute state. Same tile, same noise, same ICs (HYPPM_IC_IR=2), LH_PP=1, snapshot to z = 0.
    python hires_step_convergence.py 32 64 128 256   -> results/hires_step_convergence.json
"""
import json
import sys
from pathlib import Path

import numpy as onp

D = Path("/pscratch/sd/c/cjacobus/hyppm_runs/hires_box")
steps = [int(v) for v in sys.argv[1:]] or [32, 64, 128, 256]
dx = 0.1953125
fields = {n: onp.load(D / f"m_conv_np{n}.npy").astype(onp.float64) for n in steps if (D / f"m_conv_np{n}.npy").exists()}
ref_n = max(fields)
n_ = fields[ref_n].shape[0]
k1 = 2 * onp.pi * onp.fft.fftfreq(n_, dx); kz = 2 * onp.pi * onp.fft.rfftfreq(n_, dx)
K = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
w = onp.full(K.shape, 2.0); w[..., 0] = 1.0; w[..., -1] = 1.0
edges = onp.geomspace(0.07, onp.pi / dx, 13)
idx = onp.digitize(K, edges) - 1
ok = (idx >= 0) & (idx < len(edges) - 1)
FR = onp.fft.rfftn(fields[ref_n])
pbb = onp.bincount(idx[ok], weights=(w * abs(FR) ** 2)[ok], minlength=len(edges) - 1)
kc = onp.sqrt(edges[1:] * edges[:-1])
out = dict(ref_steps=ref_n, k=kc.tolist(), runs={})
print("[conv] k         " + " ".join(f"{v:7.3f}" for v in kc))
for n, f in sorted(fields.items()):
    sk = float(((f - f.mean()) ** 3).mean() / f.std() ** 3)
    FA = onp.fft.rfftn(f)
    paa = onp.bincount(idx[ok], weights=(w * abs(FA) ** 2)[ok], minlength=len(edges) - 1)
    pab = onp.bincount(idx[ok], weights=(w * (FA * onp.conj(FR)).real)[ok], minlength=len(edges) - 1)
    T = onp.sqrt(paa / pbb); r = pab / onp.sqrt(paa * pbb)
    out["runs"][n] = dict(sigma=float(f.std()), skew=sk, max=float(f.max()), T=T.tolist(), one_minus_r=(1 - r).tolist())
    print(f"[conv] {n:3d} steps: sigma {f.std():6.2f} skew {sk:+7.1f} max {f.max():7.0f}")
    print(f"[conv]   T      " + " ".join(f"{v:7.4f}" for v in T))
    print(f"[conv]   1-r    " + " ".join(f"{v:7.1e}" for v in 1 - r))
(Path(__file__).resolve().parents[1] / "results" / "hires_step_convergence.json").write_text(json.dumps(out, indent=1))
