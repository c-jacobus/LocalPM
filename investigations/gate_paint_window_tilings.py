"""The tracer deposit's window rule across TILINGS (DIFFPM_DESIGN.md 14.4): the same periodic box (same noise, HEFT + potential FoG)
tiled several ways must give the same tracer field. Host-side, on fields saved by gate_nested_fwd.py NEST=outer.

    python gate_paint_window_tilings.py N TAG_A TAG_B [TAG_C ...]      (files outer_fwd_n{N}_{TAG}.npz; every pair is compared)
Per pair: cell-level rel rms and 1 - r, the largest cell difference, the number of 3^3 clumps differing by > 15 particles and of
cells differing by > 3 (matter and tracer); k-resolved P ratio - 1 and 1 - r of the tracer (whole periodic box). Per field: the
unpainted tracer mass (1 - mean) x N^3 (the fields are in units of the mean density, the deposit conserves particles)."""
import itertools, json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
D = Path("/pscratch/sd/c/cjacobus/hyppm_runs/nested_ic")
N = int(sys.argv[1]); tags = sys.argv[2:]
F = {t: np.load(D / f"outer_fwd_n{N}_{t}.npz") for t in tags}
G = {t: F[t]["g"].astype(np.float64) for t in tags}
Mt = {t: F[t]["m"].astype(np.float64) for t in tags}
assert all(np.array_equal(F[tags[0]]["eps"], F[t]["eps"]) for t in tags), "not the same noise"
dx = 1000.0 / 512
kf = 2 * np.pi * np.fft.fftfreq(N, dx)
K = np.sqrt(kf[:, None, None] ** 2 + kf[None, :, None] ** 2 + (2 * np.pi * np.fft.rfftfreq(N, dx))[None, None, :] ** 2)
ke = [0.006, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 1.61]
rec = dict(N=N, lost={})
for t in tags:
    rec["lost"][t] = float((1 - G[t].mean()) * N ** 3)
    print(f"[ptw] {t}: tracer mean {G[t].mean():.9f} -> unpainted {rec['lost'][t]:+.1f} particles of {N ** 3}; matter mean {Mt[t].mean():.9f}; "
          f"ABSOLUTE tracer sigma {G[t].std():.4f}, max {G[t].max():.1f}", flush=True)
for a, b in itertools.combinations(tags, 2):
    r = {}
    for name, X in (("tracer", G), ("matter", Mt)):
        d = X[a] - X[b]
        ds = ndi.uniform_filter(d, 3, mode="wrap") * 27
        r[name] = dict(rel_rms=float(d.std() / X[b].std()), one_minus_r=float(1 - np.corrcoef(X[a].ravel(), X[b].ravel())[0, 1]),
                       max_abs=float(abs(d).max()), clumps=int(ndi.label(abs(ds) > 15)[1]), cells_gt3=int((abs(d) > 3).sum()))
        print(f"[ptw] {a} vs {b}, {name}: rel rms {r[name]['rel_rms']:.2e}, 1 - r {r[name]['one_minus_r']:.2e}, max |d| {r[name]['max_abs']:.2f}, "
              f"clumps (3^3 sum > 15) {r[name]['clumps']}, cells |d| > 3: {r[name]['cells_gt3']}", flush=True)
    fa, fb = np.fft.rfftn(G[a] - 1), np.fft.rfftn(G[b] - 1)
    sh = []
    for lo, hi in zip(ke[:-1], ke[1:]):
        q = (K >= lo) & (K < hi)
        pa, pb, xc = (abs(fa[q]) ** 2).sum(), (abs(fb[q]) ** 2).sum(), (fa[q] * fb[q].conj()).real.sum()
        sh.append((lo, hi, float(pa / pb - 1), float(1 - xc / np.sqrt(pa * pb))))
    r["tracer_k"] = sh
    print(f"[ptw] {a} vs {b}, tracer per k shell (P - 1 | 1 - r): " + "  ".join(f"{lo:g}-{hi:g}: {p:+.1e} | {q:.1e}" for lo, hi, p, q in sh), flush=True)
    rec[f"{a}_vs_{b}"] = r
out = Path(__file__).resolve().parents[1] / "results" / f"gate_paint_window_tilings_n{N}_{'_'.join(tags)}.json"
out.write_text(json.dumps(rec, indent=1)); print("[ptw] wrote", out.name)
