"""Level-weighted adjoint: where its gradient differs from the exact one, per k-band of the IC noise (2026-11-22; DIFFPM_DESIGN.md sec 17).
Reads the gradients gate_pp_cache.py saved (GPC_TAG=<tag>, C = 128) and prints, per |k| band, the cross-correlation r and the amplitude ratio
of pairs of runs -- a configuration against ITSELF rerun (chaotic amplification of the atomic-add roundoff) and against the exact adjoint.
    python gw_grad_bands.py tagA tagB [tagC tagD ...]   (pairs)   -> results/gw_grad_bands.json
"""
import json
import sys
from pathlib import Path

import numpy as onp

D = Path("/pscratch/sd/c/cjacobus/hyppm_runs/p3m_gate")
dx = 1000.0 / 512
edges = [0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.61]
rec = json.loads((Path(__file__).resolve().parents[1] / "results" / "gw_grad_bands.json").read_text()) if (Path(__file__).resolve().parents[1] / "results" / "gw_grad_bands.json").exists() else {}
tags = sys.argv[1:]
for a_, b_ in zip(tags[::2], tags[1::2]):
    a, b = (onp.load(D / f"gpc_g_{t}_c128.npy").astype(onp.float64) for t in (a_, b_))
    n = int(round(a.size ** (1 / 3))); a, b = a.reshape((n,) * 3), b.reshape((n,) * 3)
    A, B = onp.fft.rfftn(a), onp.fft.rfftn(b)
    k1 = 2 * onp.pi * onp.fft.fftfreq(n, dx); kz = 2 * onp.pi * onp.fft.rfftfreq(n, dx)
    K = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (K >= lo) & (K < hi) & (K > 0)
        ab = (A[s] * onp.conj(B[s])).real.sum(); aa = (abs(A[s]) ** 2).sum(); bb = (abs(B[s]) ** 2).sum()
        rows.append(dict(k_lo=lo, k_hi=hi, r=float(ab / onp.sqrt(aa * bb)), amp=float(onp.sqrt(aa / bb))))
    rec[f"{a_}__vs__{b_}"] = rows
    print(f"[gwb] {a_} vs {b_}: " + "  ".join(f"[{r['k_lo']}-{r['k_hi']}] r {r['r']:.4f} amp {r['amp']:.3f}" for r in rows), flush=True)
(Path(__file__).resolve().parents[1] / "results" / "gw_grad_bands.json").write_text(json.dumps(rec, indent=1))
