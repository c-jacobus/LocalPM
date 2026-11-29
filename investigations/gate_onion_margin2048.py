"""Margin test of the 2048 tier (graded layout, user 2026-11-26: "Test expanding margin of 2048"): 1408^3 / 1536^3 vs the 1792^3 reference, same
details and hand-over. Derived from the right-sized onion gate:\nGate of the right-sized onion (onion_forward.py ON_LAYOUT=slim, fine tiers 1280^3) against the full-size tiers (1536^3), forward-cost item 1
(2026-11-26). Both fields are concentric on the observer at their box centres; the slim field is compared with the central 1280^3 of the
reference. Reported per tier: absolute moments, real-space 1 - r and rel rms per radial shell (raw and smoothed over 4 cells), and k-resolved
P ratio / 1 - r on the cube inscribed in the tier's science sphere (both fields under the same smooth window).
    python onion_slim_gate.py  -> results/gate_onion_slim.json"""
import json
from pathlib import Path

import numpy as onp
from scipy import ndimage as ndi
import scipy.fft as sf

REPO = Path(__file__).resolve().parents[1]
O = Path("/pscratch/sd/c/cjacobus/hyppm_runs/onion")
import os
_RD = os.environ.get("SLIM_REF", "")             # SLIM_REF=fullref: the full-size chain re-run with the same code (one tier per process)
REF = ({t: O / _RD / f"tier{t}_matter.npy" for t in (1, 2, 3)} if _RD else
       {1: O / "c384" / "tier1_c384.npy", 2: O / "c384" / "tier2_c384.npy", 3: O / "full" / "tier3_matter.npy"})
TIER = {1: (512, 1000.0), 2: (1024, 500.0), 3: (2048, 250.0)}
out = {}
G = O / "graded"
# the 1792^3 reference OOMs the IC stage (140.8 GiB allocation in coarse_dist); 1536^3 is the widest margin that runs
ref = onp.load(G / "t3_1536" / "tier3_matter.npy", mmap_mode="r")
for nc in (1280, 1408):
    fs = G / f"t3_{nc}" / "tier3_matter.npy"
    if not fs.exists():
        continue
    npg, rsci = 2048, 250.0
    a = onp.load(fs).astype(onp.float32)
    n = a.shape[0]
    o = (ref.shape[0] - n) // 2
    b = onp.array(ref[o:o + n, o:o + n, o:o + n], onp.float32)
    dx = 1000.0 / npg
    c = (onp.arange(n) + 0.5 - n / 2) * dx
    r = onp.sqrt(c[:, None, None] ** 2 + c[None, :, None] ** 2 + c[None, None, :] ** 2).astype(onp.float32)
    rec = dict(n=n, dx=dx, r_science=rsci, absolute=dict(slim=dict(mean=float(a.mean(dtype=onp.float64)), sigma=float(a.std(dtype=onp.float64)), max=float(a.max())),
                                                         full=dict(mean=float(b.mean(dtype=onp.float64)), sigma=float(b.std(dtype=onp.float64)), max=float(b.max()))))
    edges = [0, 0.25 * rsci, 0.5 * rsci, 0.75 * rsci, rsci, rsci + 0.5 * (n * dx / 2 - rsci), n * dx / 2]
    for sm in (0, 4):
        aa, bb = (a, b) if sm == 0 else (ndi.gaussian_filter(a, sm), ndi.gaussian_filter(b, sm))
        row = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (r >= lo) & (r < hi)
            x, y = aa[m].astype(onp.float64), bb[m].astype(onp.float64)
            row.append(dict(r_lo=lo, r_hi=hi, one_minus_r=float(1 - onp.corrcoef(x, y)[0, 1]), rel_rms=float(onp.sqrt(((x - y) ** 2).mean() / y.var()))))
        rec[f"radial_smooth{sm}"] = row
    # k-resolved on the cube inscribed in the science sphere, smooth 16-cell window
    h = int(rsci / onp.sqrt(3) / dx)
    s0 = n // 2 - h
    A, B = a[s0:s0 + 2 * h, s0:s0 + 2 * h, s0:s0 + 2 * h] - 1, b[s0:s0 + 2 * h, s0:s0 + 2 * h, s0:s0 + 2 * h] - 1
    m_ = 2 * h
    x1 = onp.minimum(onp.arange(m_), m_ - 1 - onp.arange(m_)) + 0.5
    w1 = onp.clip(x1 / 16.0, 0, 1); w1 = w1 * w1 * (3 - 2 * w1)
    W = (w1[:, None, None] * w1[None, :, None] * w1[None, None, :]).astype(onp.float32)
    FA, FB = sf.rfftn(A * W, workers=32), sf.rfftn(B * W, workers=32)
    L = m_ * dx
    k1 = 2 * onp.pi * onp.fft.fftfreq(m_, dx); kz = 2 * onp.pi * onp.fft.rfftfreq(m_, dx)
    K = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
    ed = onp.geomspace(4 * onp.pi / L, onp.pi / dx, 11)
    sh = []
    for lo, hi in zip(ed[:-1], ed[1:]):
        q = (K >= lo) & (K < hi)
        pa, pb, xc = (abs(FA[q]) ** 2).sum(), (abs(FB[q]) ** 2).sum(), (FA[q] * FB[q].conj()).real.sum()
        sh.append(dict(k_lo=float(lo), k_hi=float(hi), P_ratio_minus_1=float(pa / pb - 1), one_minus_r=float(1 - xc / onp.sqrt(pa * pb))))
    rec["k_inscribed_cube"] = dict(side_mpc=float(L), shells=sh)
    out[f"tier3_{nc}_vs_1536"] = rec
    print(f"2048 tier {nc}^3 (margin {(n * dx / 2 - rsci):.1f} Mpc/h) vs 1536^3: radial 1-r (raw): " + " ".join(f"{q['r_lo']:.0f}-{q['r_hi']:.0f}:{q['one_minus_r']:.1e}" for q in rec["radial_smooth0"]), flush=True)
    print("   k (inscribed cube) P-1 | 1-r: " + "  ".join(f"{q['k_lo']:.3f}-{q['k_hi']:.3f}: {q['P_ratio_minus_1']:+.1e}|{q['one_minus_r']:.1e}" for q in rec["k_inscribed_cube"]["shells"]), flush=True)
    del a, b
(REPO / "results" / "gate_onion_margin2048.json").write_text(json.dumps(out, indent=1))
