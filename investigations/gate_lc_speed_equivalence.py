"""Equivalence gate for the 2026-10-07 speed changes to the lightcone chunk model (GRAVITY_SPLIT_RESULTS, "Speed
changes applied"): the full mosaic forward (galaxy field g, lightcone matter m) and the noise gradient, on a 2 x 2 x 1
plane of C = 128 (+32) chunks (one group of 4 GPUs, FFT-free ICs, device mode as production), saved by the code before
the change and compared after it.

    python gate_lc_speed_equivalence.py save    TAG     (before)  -> $SCRATCH/hyppm_runs/speed_gate/TAG_ref.npz
    python gate_lc_speed_equivalence.py compare TAG     (after)   -> results/gate_lc_speed_equivalence_TAG.json

The comparison is k-resolved (CLAUDE.md): per narrow shell, P_new/P_ref - 1 and 1 - r of g, m and the gradient, over
the whole periodic plane, plus max / rms relative differences and warm forward / gradient wall times.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp

os.environ.setdefault("LH_NCH", "2")
os.environ.setdefault("LH_IC", "fftfree")
from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

if os.environ.get("SNAPSHOT", "0") == "1":             # 2026-11-20: the flat-sky single-epoch variant (parallel line of sight: a periodic box
    from hyppm.lightcone import snapshot_overrides as _SO     # is then self-consistent -- an observer INSIDE a periodic box is not, at its wrap seams)
    _SO.apply()
C, B = int(os.environ.get("GATE_C", 128)), int(os.environ.get("GATE_B", 32))   # GATE_C, GATE_B: chunk core and buffer (2026-10-15 lptbc + buffer sweep)
OUT = Path("/pscratch/sd/c/cjacobus/hyppm_runs/speed_gate")
REPO = Path(__file__).resolve().parents[1]


def run():
    Mdl = LH.build(C, B)
    shape = Mdl["shape"]
    eps = jax.random.normal(jax.random.PRNGKey(int(os.environ.get("GATE_SEED", 0))), shape, LH.DT)   # GATE_SEED (2026-11-13): other realisations
    ct = jax.random.normal(jax.random.PRNGKey(1), shape, LH.DT) * 1e-3
    tf, tg = [], []
    for rep in range(3):                                  # rep 0 compiles
        t0 = time.time()
        g, m, cache = Mdl["forward"](eps, keep=True)
        jax.block_until_ready((g, m))
        t1 = time.time()
        ge = Mdl["grad_through"](eps, ct, cache)
        jax.block_until_ready(ge)
        t2 = time.time()
        tf.append(t1 - t0)
        tg.append(t2 - t1)
        del cache
        print(f"rep {rep}: forward {t1 - t0:.2f}s gradient {t2 - t1:.2f}s", flush=True)
    return dict(g=onp.asarray(g), m=onp.asarray(m), ge=onp.asarray(ge), t_fwd=min(tf[1:]), t_grad=min(tg[1:]))


def shells(a, b, edges):
    A, Bh = onp.fft.rfftn(a.astype(onp.float64)), onp.fft.rfftn(b.astype(onp.float64))
    k = [2 * onp.pi * onp.fft.fftfreq(n, LH.DX) for n in a.shape[:-1]] + [2 * onp.pi * onp.fft.rfftfreq(a.shape[-1], LH.DX)]
    K = onp.sqrt(k[0][:, None, None] ** 2 + k[1][None, :, None] ** 2 + k[2][None, None, :] ** 2)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (K >= lo) & (K < hi)
        Pa, Pb = (abs(A[s]) ** 2).sum(), (abs(Bh[s]) ** 2).sum()
        X = (A[s] * Bh[s].conj()).real.sum()
        out.append(dict(k_lo=lo, k_hi=hi, P_ratio_minus_1=float(Pa / Pb - 1), one_minus_r=float(1 - X / onp.sqrt(Pa * Pb))))
    return out


if __name__ == "__main__":
    mode, tag = sys.argv[1], sys.argv[2]
    otag = sys.argv[3] if len(sys.argv) > 3 else tag      # compare: optional OUTPUT name (several compares against one reference)
    OUT.mkdir(parents=True, exist_ok=True)
    res = run()
    if mode == "save":
        onp.savez(OUT / f"{tag}_ref.npz", **res)
        print("saved", OUT / f"{tag}_ref.npz", flush=True)
    else:
        ref = onp.load(OUT / f"{tag}_ref.npz")
        edges = [0.0063, 0.025, 0.058, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.2, 1.61]
        rec = dict(tag=tag, out=otag, lr=LH.LR_MODE, ghost=LH.M.GHOST, C=C, B=B, NCH=LH.NCH, NZ=LH.NZA, tracer=LH.TRACER_KIND, split=LH.TRACER_SPLIT, nbasis=LH.TRACER_NB,
                   t_fwd_ref=float(ref["t_fwd"]), t_fwd_new=res["t_fwd"], t_grad_ref=float(ref["t_grad"]),
                   t_grad_new=res["t_grad"])
        for f in ("g", "m", "ge"):
            a, b = res[f], ref[f]
            rec[f] = dict(max_rel=float(abs(a - b).max() / abs(b).max()),
                          rms_rel=float(onp.sqrt(((a - b) ** 2).mean() / (b ** 2).mean())),
                          sum_ref=float(b.sum(dtype=onp.float64)), sum_new=float(a.sum(dtype=onp.float64)),
                          shells=shells(a, b, edges))
            print(f"{f}: max rel {rec[f]['max_rel']:.2e}  rms rel {rec[f]['rms_rel']:.2e}  "
                  f"max |P-1| {max(abs(s['P_ratio_minus_1']) for s in rec[f]['shells']):.2e}  "
                  f"max 1-r {max(s['one_minus_r'] for s in rec[f]['shells']):.2e}", flush=True)
        print(f"forward {rec['t_fwd_ref']:.2f} -> {rec['t_fwd_new']:.2f}s; gradient {rec['t_grad_ref']:.2f} -> "
              f"{rec['t_grad_new']:.2f}s", flush=True)
        json.dump(rec, open(REPO / "results" / f"gate_lc_speed_equivalence_{otag}.json", "w"), indent=1)
