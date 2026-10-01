"""Can the substep budget be cut to make low-`s` anneal rungs cheap? Two routes, measured.

THE GOAL. The `N_s` homotopy is not a cost lever because the field-substep budget is INVARIANT
along it (`m_n = round(Delta_eta_n / deta_max)` sums to `eta_total / deta_max` however the elapsed
conformal time is sliced -- measured, 4307 at every `s` from 2 to 8). To make an `s`-rung cost
`s/N_max` of the full model, the field solve itself has to get cheaper at low `s`.

ROUTE A -- `m_substep_multiplier < 1`: hold the elapsed time per step fixed and take FEWER, LONGER
substeps (`m *= mult`, `deta /= mult`). This is the literal "fixed substeps per BullFrog step"
idea. It is a CFL violation by construction: `deta_max ~ safety * dx / (cs * sqrt(3))` is a
STABILITY bound, and explicit leapfrog on a wave equation past it diverges unconditionally, which
is a property of the recursion's eigenvalues and not of the step count. Prediction: divergence,
NOT a graceful accuracy tradeoff, and NOT rescued by `N_p` being small -- `deta_max` depends only
on `dx` and `cs`, so it knows nothing about how many BullFrog steps there are. Tested anyway
because the prediction is cheap to falsify and the record's own measurement (`mult<=0.88` -> NaN)
was taken at production `N_P`, not here.

ROUTE B -- reduce `cs`: `deta_max` scales as `1/cs`, so `cs -> cs/f` makes every substep `f` times
longer and the budget `f` times smaller, STABLY -- no CFL violation at all. The cost is
retardation error, `~(H^2 + tau H)/(cs k)^2`, which is worst at LOW k, i.e. exactly the band a
low-`s` rung fits. Whether that matters at the ~2% level a conditioning rung can tolerate is an
empirical question, and it is the one this script is really for.

Both routes are compared at MATCHED `N_p` against that `N_p`'s own full-CFL result, k-resolved
(never a real-space scalar), so the measurement isolates the substep change from everything else.

Runs one periodic chunk (`run_chunk`'s own periodic limit) at modest resolution -- the CFL physics
is identical and the memory footprint is small enough to sit beside a production run.
"""
import os
import sys
import time

import numpy as onp
import jax
import jax.numpy as jnp

from hyppm import bullfrog, chunked, driver, hyperbolic
from hyppm.paint_gather import scatter_multi_scan
from hyppm.inference import heft_common as hc
from discodj import DiscoDJ

RES = int(os.environ.get("SB_RES", 128))
BOX = float(os.environ.get("SB_BOX", 1000.0))
DX = BOX / RES
CS = 1.0
A_INI = hc.A_INI
NPS = [int(v) for v in os.environ.get("SB_NPS", "2,4,8").split(",")]
MULTS = [float(v) for v in os.environ.get("SB_MULTS", "1.0,0.5,0.25").split(",")]
CSFACS = [float(v) for v in os.environ.get("SB_CSFACS", "1.0,0.5,0.25").split(",")]


def kbins(res, boxsize, nb=12, kmax=None):
    kf = 2 * onp.pi / boxsize
    kx = onp.fft.fftfreq(res, d=1.0 / res) * kf
    kz = onp.fft.rfftfreq(res, d=1.0 / res) * kf
    k = onp.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + kz[None, None, :] ** 2)
    kmax = kmax or (kf * res / 4)
    edges = onp.geomspace(kf, kmax, nb + 1)
    return k, edges, 0.5 * (edges[1:] + edges[:-1])


def compare(a, b, k, edges):
    """Shell-average power and cross-power FIRST, then ratio -- the project's aggregation rule."""
    A = onp.fft.rfftn(a - a.mean()); B = onp.fft.rfftn(b - b.mean())
    r, pr = [], []
    for i in range(len(edges) - 1):
        m = (k >= edges[i]) & (k < edges[i + 1])
        pa = float(onp.sum(onp.abs(A[m]) ** 2)); pb = float(onp.sum(onp.abs(B[m]) ** 2))
        cx = float(onp.sum((A[m] * onp.conj(B[m])).real))
        r.append(cx / onp.sqrt(max(pa * pb, 1e-300)))
        pr.append(pa / max(pb, 1e-300))
    return onp.array(r), onp.array(pr)


def run(cosmo, q, gp, n_p, cs_fac=1.0, mult=1.0):
    """One periodic-limit chunk. `cs_fac` scales cs (Route B); `mult` scales the substeps (A)."""
    cs = CS * cs_fac
    sched = bullfrog.resolve(cosmo, A_INI, 1.0, n_p, DX, cs, min_m=1)
    z = jnp.zeros_like(q)
    x, _n, _b, _r = chunked.run_chunk(
        cosmo, q, gp, z, q, gp, z, RES, BOX, DX, RES, BOX, DX,
        0, RES, 0, RES, 0, RES, A_INI, 1.0, n_p, cs=cs, shell_width=0,
        apply_correction=False, warmstart_step0=0, warmstart_per_step=0,
        use_checkpoint=False, schedule=sched, m_substep_multiplier=mult)
    mesh = scatter_multi_scan(x, jnp.ones((RES ** 3, 1)), RES, BOX, RES ** 2)[0]
    return onp.asarray(mesh / (RES ** 3 / RES ** 3)) - 1.0, sched.total_substeps


def main():
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOX, cosmo=hc.QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables()).cosmo
    c = jnp.arange(RES, dtype=jnp.float64) * DX
    q = jnp.stack(jnp.meshgrid(c, c, c, indexing="ij"), axis=-1).reshape(-1, 3)
    # a real IC, Fourier-truncated to this resolution
    import chunk_infer_openbc as CO   # noqa: F401  (only for the cache path convention)
    from pathlib import Path
    src = Path(hc.CACHE_DIR) / "chunk_infer" / f"dL_true_{RES}.npy"
    if not src.exists():
        raise SystemExit(f"need {src}")
    dL = jnp.asarray(onp.load(src).astype(onp.float64))
    from hyppm.ic.local_2lpt import fft_2lpt_psi1
    gp = fft_2lpt_psi1(dL, BOX).reshape(-1, 3)

    k, edges, kc = kbins(RES, BOX)
    print(f"=== substep budget vs k-space error: RES={RES}, BOX={BOX:.0f}, dx={DX:.3f} ===",
          flush=True)
    print(f"    deta_max(cs=1) = {float(hyperbolic.max_stable_deta(DX, CS)):.5f}", flush=True)

    for n_p in NPS:
        ref, sub_ref = run(cosmo, q, gp, n_p, 1.0, 1.0)
        print(f"\n  --- N_p={n_p}: reference is full CFL, {sub_ref} substeps ---", flush=True)

        print("    ROUTE A  m_substep_multiplier (elapsed time fixed, deta GROWS -> CFL):",
              flush=True)
        for mult in MULTS:
            if mult == 1.0:
                continue
            t0 = time.time()
            try:
                out, _ = run(cosmo, q, gp, n_p, 1.0, mult)
                if not onp.all(onp.isfinite(out)):
                    print(f"      mult={mult:<5}  substeps~{int(sub_ref*mult):<6} "
                          f"NON-FINITE (CFL violated, as predicted)", flush=True)
                    continue
                r, pr = compare(out, ref, k, edges)
                print(f"      mult={mult:<5}  substeps~{int(sub_ref*mult):<6} "
                      f"max(1-r)={1-r.min():.3e}  max|P_ratio-1|={onp.abs(pr-1).max():.3e}  "
                      f"({time.time()-t0:.0f}s)", flush=True)
            except Exception as e:
                print(f"      mult={mult:<5}  FAILED: {type(e).__name__}: {str(e)[:70]}",
                      flush=True)

        print("    ROUTE B  reduced cs (deta_max GROWS -> budget shrinks, CFL respected):",
              flush=True)
        for fac in CSFACS:
            if fac == 1.0:
                continue
            t0 = time.time()
            out, subs = run(cosmo, q, gp, n_p, fac, 1.0)
            if not onp.all(onp.isfinite(out)):
                print(f"      cs={fac:<5}  substeps={subs:<6} NON-FINITE", flush=True)
                continue
            r, pr = compare(out, ref, k, edges)
            lo = kc <= 0.1
            print(f"      cs={fac:<5}  substeps={subs:<6} ({subs/sub_ref:.2f}x)  "
                  f"max(1-r)={1-r.min():.3e}  max|P_ratio-1|={onp.abs(pr-1).max():.3e}  "
                  f"| k<0.1: max(1-r)={1-r[lo].min():.3e}  ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
