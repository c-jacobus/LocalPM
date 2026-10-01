"""Gate L4 (fixed-point continuity) plus the amplitude test that Gate L3's failure predicts.

L4 (DESIGN_ladder_and_painting.md sec 4) is the design's own go/no-go for the ladder strategy:

    d_i(band) = || s*_{i+1} - prolong(s*_i) ||_band / || s*_i ||_band

computed on modes present at BOTH rungs, for bands fully inside `k_max^act(rung i)`. The bar is
`d_{i+1}/d_i < 0.5` and no band increasing across two consecutive rungs. A plateau or a jump
means the ladder is moving BETWEEN basins rather than through one.

THE AMPLITUDE TEST is not in the design; it is here because Gate L3's physical arm fails in a
specific, diagnostic way. The coarse rungs reproduce the fine model's PHASES (1-r <= 2.2e-3) but
under-produce its AMPLITUDE by 16-27% at the band edge. A likelihood that compares an
amplitude-deficient model against fixed data can buy likelihood by inflating the field -- this
project's own standing rule on T(k) prior arbitrage, in a new place. So: measure the per-shell
amplitude ratio `A = sqrt(P_fit/P_true)` of the recovered INITIAL field at each rung's exit. If
the arbitrage is real, `A > 1` inside the rung's own fitted band, and it should relax back toward
1 when the finer rung removes the deficit.
"""
import json
import sys
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_map import rAcosdphi_by_kshell
from ladder_prolong import prolong_whitened
from discodj.core.grids import get_fourier_grid

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else
           "/pscratch/sd/c/cjacobus/hyppm_runs/ladder_rsd_movie")
BANDS = onp.asarray([0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64])


def main():
    meta = json.loads((SRC / "meta.json").read_text())
    z = onp.load(SRC / "frames.npz")
    res_f, box = meta["res"], meta["boxsize"]
    rungs = meta["rungs"]
    s2x_f, x2s_f, _, draw_f = build_whitening_heft(res_f, box, hc.QUIJOTE_COSMO_KWARGS)
    x_true = s2x_f(draw_f(onp.random.default_rng(0)))
    x_true = x_true.at[0, 0, 0].set(0.0)
    s_true = x2s_f(x_true)
    kv = get_fourier_grid((res_f,) * 3, boxsize=box, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*kv)))
    k_edges = onp.asarray(meta["k_edges"])

    xs = [jnp.asarray(z[f"x_exit_{i}"]) for i in range(len(rungs))]
    xs_f = [prolong_whitened(x, res_f) for x in xs]

    print("=== Gate L4: fixed-point continuity ===")
    print("    d_i(band) = ||x*_{i+1} - prolong(x*_i)||_band / ||x*_i||_band, shared modes only")
    hdr = "  ".join(f"{'d_%d (rung %d->%d)' % (i, i, i+1):>20}" for i in range(len(xs) - 1))
    print(f"    {'band [h/Mpc]':>14} {hdr}")
    ds = []
    for bi in range(len(BANDS) - 1):
        lo, hi = BANDS[bi], BANDS[bi + 1]
        m = (kmag >= lo) & (kmag < hi)
        if m.sum() < 4:
            continue
        row = []
        for i in range(len(xs) - 1):
            a = onp.asarray(xs_f[i])[m]
            b = onp.asarray(xs_f[i + 1])[m]
            den = onp.linalg.norm(a)
            row.append(onp.linalg.norm(b - a) / den if den > 0 else onp.nan)
        ds.append((lo, hi, row))
        print(f"    {lo:5.3f}-{hi:5.3f}  " + "  ".join(f"{v:20.4f}" for v in row))
    for i in range(len(xs) - 2):
        inside = [r for lo, hi, r in ds if hi <= rungs[i]["k_max"]]
        if inside:
            rat = [r[i + 1] / r[i] for r in inside if r[i] > 0]
            print(f"\n    bands fully inside k_max(rung {i})={rungs[i]['k_max']:.3f}: "
                  f"d_{i+1}/d_{i} = " + ", ".join(f"{v:.3f}" for v in rat)
                  + f"   (bar < 0.5)  {'PASS' if all(v < 0.5 for v in rat) else 'FAIL'}")

    print("\n=== amplitude test (the Gate L3 prior-arbitrage prediction) ===")
    print("    A = sqrt(P_fit/P_true) of the recovered INITIAL field, per shell, at rung exit")
    print(f"    {'shell [h/Mpc]':>16} " + "  ".join(
        f"{'N_g=%d (k_max %.3f)' % (r['n_g'], r['k_max']):>22}" for r in rungs))
    tabs = [rAcosdphi_by_kshell(x2s_f(xf), s_true, kmag, k_edges) for xf in xs_f]
    for si in range(len(tabs[0])):
        lo, hi = tabs[0][si][0], tabs[0][si][1]
        cells = []
        for t in tabs:
            cells.append(f"A={t[si][4]:6.3f} cos={t[si][5]:+.3f}")
        print(f"    {lo:6.3f}-{hi:6.3f}  " + "  ".join(f"{c:>22}" for c in cells))

    print("\n=== cost (Gate L5 metric) and per-rung log ===")
    for r in rungs:
        print(f"    rung N_g={r['n_g']:3d}: {r['n_f_eval']:4d} f + {r['n_grad_eval']:4d} grad "
              f"@ rel_cost {r['rel_cost_per_eval']:.5f} | f {r['f_entry']:.4e} -> "
              f"{r['f_exit']:.4e} | |g|/|g0| {r['gnorm_ratio']:.4f} | "
              f"refit_used={r['refit_used']} | wall {r['wall_s']:.0f}s")
    print(f"    measured cost-weighted evals = {meta['meas_cost_equiv']:.1f} vs direct "
          f"{meta['direct_cost_equiv']:.1f} -> {meta['meas_rel_cost']:.4f}x  (bar < 0.5x)")
    print(f"    total wall = {meta['wall_s']:.0f}s")


if __name__ == "__main__":
    main()
