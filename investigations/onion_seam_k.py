"""k-resolved seam check of the onion (onion_forward.py): a child tier block-averaged to its parent's cells against the parent's own field
on the child's box, both under the same smooth window that removes the child's apron -- per k shell, power ratio and 1 - r (power and
cross power aggregated per shell first). The two tiers are DIFFERENT resolutions of the same universe: at low k they must agree; the
k where they part is the parent's resolution, not a seam.    python onion_seam_k.py LAYOUT [apron_mpc]"""
import json, sys
from pathlib import Path
import numpy as np
LAYOUT = sys.argv[1]
D = Path(f"/pscratch/sd/c/cjacobus/hyppm_runs/onion/{LAYOUT}")
rec = json.load(open(D / "onion_record.json"))
out = {}
for t in rec["tiers"]:
    i = t["tier"]
    if not (D / f"tier{i}_coarse_on_parent.npy").exists():
        continue
    c = np.load(D / f"tier{i}_coarse_on_parent.npy").astype(np.float64); p = np.load(D / f"tier{i}_parent_on_box.npy").astype(np.float64)
    h = c.shape[0]; dxp = 2 * t["dx"]
    apron = float(sys.argv[2]) if len(sys.argv) > 2 else t["box_mpc"] / 2 - t["r_science"]
    x = (np.minimum(np.arange(h), h - 1 - np.arange(h)) + 0.5) * dxp
    w1 = np.clip((x - apron) / (0.25 * (h * dxp / 2 - apron)), 0, 1); w1 = w1 * w1 * (3 - 2 * w1)
    W = w1[:, None, None] * w1[None, :, None] * w1[None, None, :]
    fa, fb = np.fft.rfftn((c - 1) * W), np.fft.rfftn((p - 1) * W)
    kf = 2 * np.pi * np.fft.fftfreq(h, dxp)
    K = np.sqrt(kf[:, None, None] ** 2 + kf[None, :, None] ** 2 + (2 * np.pi * np.fft.rfftfreq(h, dxp))[None, None, :] ** 2)
    kn = np.pi / dxp
    ke = [e for e in (0.01, 0.02, 0.04, 0.08, 0.15, 0.3, 0.6, 1.2) if e < kn] + [kn]
    row = []
    for lo, hi in zip(ke[:-1], ke[1:]):
        q = (K >= lo) & (K < hi)
        pa, pb, xc = (abs(fa[q]) ** 2).sum(), (abs(fb[q]) ** 2).sum(), (fa[q] * fb[q].conj()).real.sum()
        row.append(dict(k_lo=lo, k_hi=hi, P_ratio_minus_1=float(pa / pb - 1), one_minus_r=float(1 - xc / np.sqrt(pa * pb)), modes=int(q.sum())))
    out[f"tier{i}"] = dict(apron_mpc=apron, window_fraction=float(W.mean()), parent_nyquist=kn, shells=row)
    print(f"[seamk] tier {i} ({t['n_per_gpc']} per Gpc/h) vs its parent, window inside {apron:.0f} Mpc/h of the faces (fraction {W.mean():.3f}; parent Nyquist {kn:.2f}): "
          + "  ".join(f"{q['k_lo']:g}-{q['k_hi']:.3g}: P {q['P_ratio_minus_1']:+.1e} | 1-r {q['one_minus_r']:.1e}" for q in row), flush=True)
(Path(__file__).resolve().parents[1] / "results" / f"onion_seam_k_{LAYOUT}.json").write_text(json.dumps(out, indent=1))
