"""Gate of LH_LP_COARSE=1 (2^3-block particles on a 2x coarser grid for the 2LPT long-range source; forward-cost item 2, 2026-11-26).
Fields: zoom_suite.py ours ZS_ARM=uni512 (Quijote fiducial #0, its own phases, 512^3 on the whole 1 Gpc/h periodic box, z = 0 snapshot) with
LH_LP_COARSE 0 (_base) and 1 (_lpc). Whole periodic volume, k-resolved (power and cross power aggregated per shell first): each against the
Gadget-III truth (one TSC sinc per axis divided out of ours, as the suite's compare) and the two against each other.
    python gate_lp_coarse.py -> results/gate_lp_coarse.json"""
import json
from pathlib import Path

import numpy as onp
import scipy.fft as sf

REPO = Path(__file__).resolve().parents[1]
ZS = Path("/pscratch/sd/c/cjacobus/hyppm_runs/zoom_suite")
N, DX = 512, 1000.0 / 512
k1 = 2 * onp.pi * onp.fft.fftfreq(N, DX); kz = 2 * onp.pi * onp.fft.rfftfreq(N, DX)
KX, KY, KZ = k1[:, None, None], k1[None, :, None], kz[None, None, :]
K = onp.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)
S = onp.sinc(KX * DX / (2 * onp.pi)) * onp.sinc(KY * DX / (2 * onp.pi)) * onp.sinc(KZ * DX / (2 * onp.pi))
wt = onp.full(K.shape, 2.0); wt[..., 0] = 1.0; wt[..., -1] = 1.0
ED = [0.006, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.6]


def ft(f, tsc):
    F = sf.rfftn(f.astype(onp.float64) - f.mean(dtype=onp.float64), workers=32)
    return F / S if tsc else F


def shells(A, B):
    out = []
    for lo, hi in zip(ED[:-1], ED[1:]):
        q = (K >= lo) & (K < hi)
        pa, pb = (wt[q] * abs(A[q]) ** 2).sum(), (wt[q] * abs(B[q]) ** 2).sum()
        xc = (wt[q] * (A[q] * B[q].conj()).real).sum()
        out.append(dict(k_lo=lo, k_hi=hi, P_ratio_minus_1=float(pa / pb - 1), one_minus_r=float(1 - xc / onp.sqrt(pa * pb))))
    return out


tr = onp.load(ZS / "truth_cic_512.npy")
T = ft(tr, False)
rec = {}
F = {}
for tag in [t for t in ("base", "lpc", "lpc2", "lpc3") if (ZS / f"ours_uni512_{t}_tier0.npy").exists()]:
    a = onp.load(ZS / f"ours_uni512_{tag}_tier0.npy")
    rec[tag] = dict(absolute=dict(mean=float(a.mean(dtype=onp.float64)), sigma=float(a.std(dtype=onp.float64)), max=float(a.max()),
                                  skew=float((((a - a.mean()) / a.std()) ** 3).mean())), vs_truth=None)
    F[tag] = ft(a, True)
    rec[tag]["vs_truth"] = shells(F[tag], T)
for t in F:
    if t != "base":
        rec[f"{t}_vs_base"] = shells(F[t], F["base"])
for k_, v in rec.items():
    rows = v if isinstance(v, list) else v["vs_truth"]
    print(f"{k_:12s} " + "  ".join(f"{q['k_lo']}-{q['k_hi']}: {q['P_ratio_minus_1']:+.2e}|{q['one_minus_r']:.1e}" for q in rows), flush=True)
(REPO / "results" / "gate_lp_coarse.json").write_text(json.dumps(rec, indent=1))
