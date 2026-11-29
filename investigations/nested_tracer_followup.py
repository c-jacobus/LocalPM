"""Follow-up of the nested redshift-space tracer gate (DIFFPM_DESIGN.md 14.3): where the two unexplained differences live.
Host-side, on the fields saved by gate_nested_model.py (NM_SAVE) and the all-fine reference.
  (1) amplitude: least-squares A, c of (nested - 1) = A (ref - 1) + c on the science region, for matter and tracer;
  (2) by distance to the OBSERVER (box centre): rel rms and 1 - r, matter and tracer."""
import os, sys, json
from pathlib import Path
import numpy as np
D = Path("/pscratch/sd/c/cjacobus/hyppm_runs/nested_ic")
z = np.load(D / os.environ.get("NT_NEST", "nested_lev1_heft_fog_t1.npz"))
o = np.load(D / os.environ.get("NT_REF", "outer_fwd_n1024_xtl1fog.npz"))
s = (slice(256, 768),) * 3
F = dict(matter=(z["m1"].astype(np.float64), o["m"][s].astype(np.float64)), tracer=(z["g1"].astype(np.float64), o["g"][s].astype(np.float64)))
N, dx = 512, 1.953125
c = (np.arange(N) + 0.5 - N / 2) * dx
face = N / 2 * dx - np.maximum.reduce(np.meshgrid(abs(c), abs(c), abs(c), indexing="ij"))
r = np.sqrt(c[:, None, None] ** 2 + c[None, :, None] ** 2 + c[None, None, :] ** 2)
rec = {}
for ap in (200.0, 300.0):
    sel = face >= ap
    for k, (a, b) in F.items():
        x, y = b[sel] - 1, a[sel] - 1
        A = ((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum()
        rec[f"{k}_ap{int(ap)}"] = dict(A=float(A), mean_nested=float(a[sel].mean()), mean_ref=float(b[sel].mean()), var_ratio=float(y.var() / x.var()))
        print(f"[nt] apron {ap:.0f} {k}: slope A - 1 = {A - 1:+.2e}, variance ratio - 1 = {y.var() / x.var() - 1:+.2e}, mean nested {a[sel].mean():.7f} ref {b[sel].mean():.7f}", flush=True)
ed = [0, 10, 20, 30, 45, 60, 80, 100, 150, 200, 250]
sel0 = face >= 200.0
for k, (a, b) in F.items():
    row = []
    for lo, hi in zip(ed[:-1], ed[1:]):
        q = (r >= lo) & (r < hi) & sel0
        row.append((lo, hi, float(np.sqrt(((a[q] - b[q]) ** 2).mean() / b[q].var())), float(1 - np.corrcoef(a[q], b[q])[0, 1]), int(q.sum())))
    rec[f"{k}_by_r"] = row
    print(f"[nt] {k} by distance to the observer (Mpc/h: rel rms | 1 - r): " + "  ".join(f"{lo}-{hi}: {e:.1e} | {q:.1e}" for lo, hi, e, q, _ in row), flush=True)
# where is the tracer difference largest? the 5 worst cells inside the 200 Mpc/h apron
a, b = F["tracer"]
d = np.where(sel0, abs(a - b), 0)
ix = np.argsort(d.ravel())[-5:][::-1]
for i in ix:
    j = np.unravel_index(i, d.shape)
    print(f"[nt] worst tracer cell {j}: r_obs {r[j]:.1f} Mpc/h, face {face[j]:.0f}, nested {a[j]:.2f} ref {b[j]:.2f}; matter nested {F['matter'][0][j]:.2f} ref {F['matter'][1][j]:.2f}", flush=True)
(Path(__file__).resolve().parents[1] / "results" / "gate_nested_tracer_followup.json").write_text(json.dumps(rec, indent=1))
