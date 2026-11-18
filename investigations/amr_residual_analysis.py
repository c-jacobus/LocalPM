"""Where does the AMR emulation lose r? (2026-11-10, user: "Use time remaining to investigate loss in r from AMR")

Model-vs-model, no truth: each arm's final density field (quijote_hr_matched_forward.py run, fid512, C = 256 tiles, 12 steps) against the full 2x mesh
at the same steps. Per k band: 1 - r(X, 2x) and the residual power P[X - 2x] / P[2x]. In space: the residual X - 2x (and 1x - 2x) split by the
2x field's local density (CIC delta smoothed with a 4 Mpc/h Gaussian): the densest 10% of volume (~ the refined blocks) vs the rest, and a band
ring around the dense region (dilated by 1 / 2 blocks: the mask faces). If the gather-only correction's action != reaction at block faces is the
culprit, AMR's residual OUTSIDE / AT THE FACE of the dense region exceeds 1x's there.
    python amr_residual_analysis.py -> results/amr_residual_analysis.json"""
import json
from pathlib import Path

import numpy as onp
from scipy.ndimage import gaussian_filter, binary_dilation

REPO = Path(__file__).resolve().parents[1]
OUT = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_hr_matched/fid512")
RES, BOX = 512, 1000.0
DXc = BOX / RES
ARMS = {"1x": "b24_g8_a0.1_convf_lp2", "2x": "b24_g8_mf2_a0.1_convf_lp2", "amr10": "b24_g8_a0.1_convf_lp2_amr0.10",
        "amr20": "b24_g8_a0.1_convf_lp2_amr0.20", "amr10sym": "b24_g8_a0.1_convf_lp2_amr0.10sym", "amr10-05": "b24_g8_a0.1_convf_lp2_amr0.10-0.05"}
BANDS = [0.0063, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5]
ld = lambda t: onp.load(OUT / f"delta_model_{t}_{RES}.npy").astype(onp.float64)
k1 = 2 * onp.pi * onp.fft.fftfreq(RES, DXc)
kz = 2 * onp.pi * onp.fft.rfftfreq(RES, DXc)
K = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2).astype(onp.float32)
wH = onp.full(K.shape, 2.0, onp.float32); wH[..., 0] = 1.0; wH[..., -1] = 1.0
shells = [(K >= lo) & (K < hi) for lo, hi in zip(BANDS[:-1], BANDS[1:])]

d2 = ld(ARMS["2x"])
F2 = onp.fft.rfftn(d2)
P2 = [float((wH[s] * abs(F2[s]) ** 2).sum()) for s in shells]
# regions from the 2x field
sm = gaussian_filter(d2, 4.0 / DXc, mode="wrap")
dense = sm > onp.percentile(sm, 90)
ring1 = binary_dilation(dense, iterations=8) & ~dense            # within 1 block (8 cells, 15.6 Mpc/h) outside the dense region
far = ~binary_dilation(dense, iterations=16)
del sm
rec = dict(bands=list(zip(BANDS[:-1], BANDS[1:])), volume=dict(dense=float(dense.mean()), ring1=float(ring1.mean()), far=float(far.mean())), arms={})
for name, tg in ARMS.items():
    if name == "2x":
        continue
    try:
        d = ld(tg)
    except FileNotFoundError:
        print("missing", name); continue
    R = d - d2
    F = onp.fft.rfftn(d)
    FR = onp.fft.rfftn(R)
    one_minus_r, resid = [], []
    for s, p2 in zip(shells, P2):
        px = float((wH[s] * abs(F[s]) ** 2).sum()); x = float((wH[s] * (F[s] * F2[s].conj()).real).sum())
        one_minus_r.append(1 - x / onp.sqrt(px * p2)); resid.append(float((wH[s] * abs(FR[s]) ** 2).sum()) / p2)
    # residual in space: rms of R in each region, and the share of the total residual variance; low-pass version (k < 0.3) too
    FRl = FR * (K < 0.3)
    Rl = onp.fft.irfftn(FRl, s=(RES,) * 3)
    reg = {}
    for rn, m in (("dense", dense), ("ring1", ring1), ("far", far)):
        reg[rn] = dict(rms=float(onp.sqrt((R[m] ** 2).mean())), share=float((R[m] ** 2).sum() / (R ** 2).sum()),
                       rms_lowk=float(onp.sqrt((Rl[m] ** 2).mean())), share_lowk=float((Rl[m] ** 2).sum() / (Rl ** 2).sum()))
    rec["arms"][name] = dict(one_minus_r_vs_2x=one_minus_r, resid_power_vs_2x=resid, regions=reg)
    print(f"[{name}] vs 2x: 1-r per band " + " ".join(f"{v:.1e}" for v in one_minus_r))
    print(f"[{name}]          P[X-2x]/P2x  " + " ".join(f"{v:.1e}" for v in resid))
    print(f"[{name}]   residual rms dense / ring / far: {reg['dense']['rms']:.3f} / {reg['ring1']['rms']:.3f} / {reg['far']['rms']:.3f}; "
          f"k<0.3 part: {reg['dense']['rms_lowk']:.4f} / {reg['ring1']['rms_lowk']:.4f} / {reg['far']['rms_lowk']:.4f}", flush=True)
    del d, R, F, FR, FRl, Rl
print("bands", BANDS, "volume", rec["volume"])
(REPO / "results" / "amr_residual_analysis.json").write_text(json.dumps(rec, indent=1))
