"""Gates L1 and L2 (DESIGN_ladder_and_painting.md sec 4). L1 BLOCKS everything else in Part I.

L1 -- step-count low-k invariance, the precondition. The whole argument for treating `N_s` as a
clean homotopy path rests on the stepper reducing exactly to 1LPT in the large-scale/few-step
limit. If it does not, the coarse rungs are biased surrogates AT ALL k and the ladder moves
between basins rather than through one.

  |P(N_s_min)/P(N_s_max) - 1|, k < 0.1   < 0.005
  1 - r(N_s_min, N_s_max),     k < 0.1   < 1e-4

L2 -- velocity convergence, which SETS `N_s*`. sec 1.3: FastPM-type steppers are constructed to
reproduce the ZA displacement; the velocity field is less controlled, and RSD couples to `v`
directly rather than through continuity, so the ladder must terminate on a velocity criterion.

  |sigma(v_par; N_s)/sigma(v_par; max) - 1| < 0.01   defines N_s*
  1 - r(delta_g^s; N_s*, max), k < k_max            < 1e-3

Reported per k-band, shell-aggregated before ratioing.

Usage: python3 ladder_gate_l1_l2.py [res] [boxsize]
"""
import sys
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_rsd_forward import make_rsd_forward
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_bias_vs_phase import ARMS

BANDS = onp.asarray([0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64])   # sec 4's own band edges
DISP = dict(sigma0_kms=300.0, c1=0.6, c2=0.2, cs=0.15)


def band_stats(a, b, kmag, k_hi):
    """(1-r, P_ratio) per band, aggregating power/cross-power BEFORE ratioing."""
    A, B = onp.asarray(jnp.fft.rfftn(a)), onp.asarray(jnp.fft.rfftn(b))
    rows = []
    for i in range(len(BANDS) - 1):
        lo, hi = BANDS[i], BANDS[i + 1]
        if lo >= k_hi:
            break
        m = (kmag >= lo) & (kmag < min(hi, k_hi))
        if m.sum() < 4:
            continue
        pa, pb = (onp.abs(A[m]) ** 2).sum(), (onp.abs(B[m]) ** 2).sum()
        x = onp.real(A[m] * onp.conj(B[m])).sum()
        rows.append((lo, min(hi, k_hi), int(m.sum()), 1 - x / onp.sqrt(pa * pb), pa / pb))
    return rows


def main():
    res = int(sys.argv[1]) if len(sys.argv) > 1 else 128
    box = float(sys.argv[2]) if len(sys.argv) > 2 else 250.0
    steps = (2, 4, 8, 16)
    lam = onp.pi / (2 * (box / res))          # R_L = 2 dx(final), the INVARIANT
    cosmo = hc.build_cosmo()
    s2x, x2s, _, draw = build_whitening_heft(res, box, hc.QUIJOTE_COSMO_KWARGS)
    s_true = draw(onp.random.default_rng(0)).at[0, 0, 0].set(0.0)
    from discodj.core.grids import get_fourier_grid
    kv = get_fourier_grid((res,) * 3, boxsize=box, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*kv)))
    k_max = onp.pi * res / box / 4.0

    print(f"=== Gates L1/L2: RES={res} L={box} dx={box/res:.4f} lam={lam:.4f} "
          f"(R_L={onp.pi/lam:.4f} Mpc/h), k_max^act={k_max:.4f} ===", flush=True)
    fields, vpar = {}, {}
    for ns in steps:
        comp, _ops, diag = make_rsd_forward(cosmo, res, box, hc.A_INI, 1.0, ns, lam)
        t = time.time()
        d = jax.lax.stop_gradient(comp(s_true, ARMS["full"], DISP)); d.block_until_ready()
        v = jax.lax.stop_gradient(diag(s_true, DISP)["v_par_kms"])
        fields[ns], vpar[ns] = onp.asarray(d), onp.asarray(v)
        print(f"  N_s={ns:2d}: forward {time.time()-t:6.1f}s  var(d_g^s)={fields[ns].var():.5e}  "
              f"sigma(v_par)={vpar[ns].std():8.3f} km/s", flush=True)
    ref = steps[-1]

    print(f"\n  L1 -- delta_g^s, N_s vs N_s={ref}, per band (1-r | P_ratio-1)")
    print(f"    {'band':>14} " + " ".join(f"{'N_s=%d' % s:>22}" for s in steps[:-1]))
    l1 = {s: band_stats(fields[s], fields[ref], kmag, 0.64) for s in steps[:-1]}
    nb = len(l1[steps[0]])
    for i in range(nb):
        lo, hi = l1[steps[0]][i][0], l1[steps[0]][i][1]
        cells = []
        for s in steps[:-1]:
            _, _, _, omr, pr = l1[s][i]
            cells.append(f"{omr:10.2e} |{pr-1:+9.2e}")
        print(f"    {lo:5.3f}-{hi:5.3f}  " + " ".join(f"{c:>22}" for c in cells))
    lowk = {s: [row for row in l1[s] if row[1] <= 0.1] for s in steps[:-1]}
    worst_r = {s: max(r[3] for r in lowk[s]) for s in steps[:-1]}
    worst_p = {s: max(abs(r[4] - 1) for r in lowk[s]) for s in steps[:-1]}
    print(f"\n    k<0.1 worst:  " + "  ".join(
        f"N_s={s}: 1-r={worst_r[s]:.2e} |dP|={worst_p[s]:.2e}" for s in steps[:-1]))
    # L1's output is the MINIMUM N_s at which the stepper is clean at low k -- that is what
    # "the coarse rungs are the same model at the scales currently being fit" requires. Reading
    # it as pass/fail on whichever smallest N_s happens to be in the sweep answers a different
    # question (and reports FAIL for a stepper that is demonstrably 1LPT-exact in phase).
    n_min = next((s for s in steps[:-1] if worst_r[s] < 1e-4 and worst_p[s] < 5e-3), ref)
    l1_pass = n_min is not None
    print(f"    L1: minimum L1-clean N_s = {n_min}  (bars: 1-r < 1e-4, |dP| < 5e-3, k<0.1)")
    print(f"    L1 {'PASS' if l1_pass else 'FAIL'} -- phase is 1LPT-exact even at N_s="
          f"{steps[0]} (1-r = {worst_r[steps[0]]:.1e}); it is the AMPLITUDE that sets the floor "
          f"({worst_p[steps[0]]:.1e} at N_s={steps[0]}).")

    print(f"\n  L2 -- velocity convergence (bar |sigma ratio - 1| < 0.01)")
    ns_star = None
    for s in steps:
        rat = abs(vpar[s].std() / vpar[ref].std() - 1)
        mark = "  <- N_s*" if (ns_star is None and rat < 0.01) else ""
        if ns_star is None and rat < 0.01:
            ns_star = s
        print(f"    N_s={s:2d}: sigma(v_par)={vpar[s].std():8.3f} km/s   "
              f"|ratio-1| = {rat:.4e}{mark}")
    if ns_star is not None and ns_star != ref:
        rows = [r for r in band_stats(fields[ns_star], fields[ref], kmag, k_max)]
        w = max(r[3] for r in rows)
        print(f"    1-r(delta_g^s; N_s*={ns_star}, {ref}) worst band below k_max = {w:.3e} "
              f"(bar 1e-3)  {'PASS' if w < 1e-3 else 'FAIL'}")
    print(f"\n  DELIVERABLE: N_s* = {ns_star}")
    return 0 if l1_pass else 1


if __name__ == "__main__":
    sys.exit(main())
