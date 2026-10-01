"""Scan `-lnP` along the straight line between the two converged MAP endpoints.

This is the measurement that discriminates the readings the HVP test left open, and it is cheap
(objective evaluations only, no gradients). The HVP test found, along the connecting direction `d`:

    curvature at TRUTH endpoint    +14.76      (prior floor = 1)
    curvature at the MIDPOINT      -20.98      NEGATIVE
    curvature at RECON endpoint     +6.43
    curvature IMPLIED by the gap     0.027     (= 2*dU/|dx|^2)
    G.d at TRUTH                    -0.217     (U DECREASES toward RECON)
    G.d at RECON                    +3.674     (U DECREASES back toward TRUTH)

Those cannot all describe two minima of a common quadratic bowl. The endpoint curvatures exceed the
gap-implied curvature by 240-540x, and both gradients point INWARD, which reads as a lower point
somewhere between them. Three hypotheses remain and the line profile separates them cleanly:

  (B) BOTH UNDER-CONVERGED. `U(t)` falls monotonically to a minimum strictly inside `(0,1)` and
      sits BELOW both endpoints. Then the `27`-point phase gap is a BUDGET artefact, the
      "flat direction / MAP is the wrong estimator" reading is WRONG, and the fix is more
      iterations -- not a pivot to sampling.
  (D) TWO BASINS, RIDGE BETWEEN. `U(t)` rises above both endpoints before falling. Then it is
      residual multimodality at realistic noise, and the barrier HEIGHT decides whether a sampler
      can cross it (that number is what this scan measures, and it is what the two-chain HMC test
      is designed to detect independently).
  (E) NON-QUADRATIC VALLEY. `U(t)` stays within ~the gap of both endpoints across the whole
      segment -- a genuinely soft, curved valley whose straight-line chord cuts through walls.
      Then the flat-direction reading survives in substance (the posterior really does not
      distinguish the endpoints) even though no single straight direction is flat.

Reported with the endpoint values so the verdict is read off the profile, not asserted. The straight
line is the only path the HVP numbers refer to, so it is the right path to scan; a curved
minimum-energy path could be lower still, which would only strengthen (B) or (E) over (D).
"""
import os
import sys

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_diff_forward import RES, BOXSIZE, build_q_grid, make_forward, make_loglik
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_map import TRUE_BIAS, _ip

LOGD = os.environ.get("FLATDIR_OUT", "/pscratch/sd/c/cjacobus/hyppm_runs/heft_p3_1_logs")


def main():
    nbar = float(os.environ.get("LS_NBAR", "3e-4"))
    noise_seed = int(os.environ.get("LS_NOISE_SEED", "0"))
    dx = BOXSIZE / RES
    print(f"=== line scan between the two MAP endpoints: RES={RES}, n_bar={nbar:.1e} ===",
          flush=True)
    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)
    forward = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, TRUE_BIAS)
    s2x, x2s, lpw, draw = build_whitening_heft(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    s_true = draw(onp.random.default_rng(int(os.environ.get("HEFT_TRUTH_SEED", "0"))))
    d_clean = jax.lax.stop_gradient(forward(s_true))
    nv = 1.0 / (nbar * dx ** 3)
    d_target = d_clean + jnp.asarray(
        onp.random.default_rng(1000 + noise_seed).normal(scale=onp.sqrt(nv), size=(RES,) * 3))
    ll = make_loglik(forward, d_target, nv)

    def U(x):
        return -(lpw(x) + ll(x2s(x)))

    xa = jnp.asarray(onp.load(os.path.join(LOGD, f"flatdir_x_TRUTH_s{noise_seed}.npy")))
    xb = jnp.asarray(onp.load(os.path.join(LOGD, f"flatdir_x_RECON_s{noise_seed}.npy")))
    Ua, Ub = float(U(xa)), float(U(xb))
    dvec = xb - xa
    dn = onp.sqrt(_ip(dvec, dvec))
    print(f"  -lnP(TRUTH)={Ua:.8e}   -lnP(RECON)={Ub:.8e}   gap={Ub-Ua:+.4f}", flush=True)
    print(f"  |dx|={dn:.4f}\n", flush=True)

    ts = onp.concatenate([onp.linspace(-0.25, 1.25, 31), onp.array([0.5])])
    ts = onp.unique(onp.round(ts, 6))
    print(f"  {'t':>8} {'-lnP':>18} {'- U(TRUTH)':>14}", flush=True)
    vals = []
    for t in ts:
        u = float(U(xa + t * dvec))
        vals.append(u)
        mark = ""
        if abs(t) < 1e-9:
            mark = "  <- TRUTH endpoint"
        elif abs(t - 1.0) < 1e-9:
            mark = "  <- RECON endpoint"
        print(f"  {t:8.3f} {u:18.8e} {u-Ua:+14.4f}{mark}", flush=True)
    vals = onp.array(vals)

    inside = (ts > 1e-9) & (ts < 1.0 - 1e-9)
    umin_in = vals[inside].min()
    tmin_in = ts[inside][vals[inside].argmin()]
    umax_in = vals[inside].max()
    tmax_in = ts[inside][vals[inside].argmax()]
    print(f"\n  inside the segment: min -lnP = {umin_in:.8e} at t={tmin_in:.3f}  "
          f"({umin_in-min(Ua,Ub):+.4f} vs the better endpoint)", flush=True)
    print(f"                      max -lnP = {umax_in:.8e} at t={tmax_in:.3f}  "
          f"({umax_in-max(Ua,Ub):+.4f} vs the worse endpoint)", flush=True)
    gmin = vals.min()
    print(f"  over the FULL scanned range [{ts.min()},{ts.max()}]: min = {gmin:.8e} at "
          f"t={ts[vals.argmin()]:.3f}", flush=True)

    print(f"\n=== VERDICT ===", flush=True)
    barrier = umax_in - max(Ua, Ub)
    dip = umin_in - min(Ua, Ub)
    if dip < -1.0:
        print(f"  (B) BOTH UNDER-CONVERGED. A point strictly inside the segment is {abs(dip):.2f} "
              f"LOWER in -lnP than either endpoint,", flush=True)
        print(f"      so neither run reached a local minimum along this direction. The 27-point "
              f"phase gap is a BUDGET artefact,", flush=True)
        print(f"      and the flat-direction/'MAP is the wrong estimator' reading does NOT follow "
              f"from this measurement.", flush=True)
    elif barrier > 1.0:
        print(f"  (D) TWO BASINS with a RIDGE between them. Barrier height above the worse "
              f"endpoint = {barrier:.2f} in -lnP.", flush=True)
        print(f"      Residual multimodality at realistic noise. A sampler crosses this only if "
              f"the barrier is within reach of", flush=True)
        print(f"      thermal fluctuations -- exp(-{barrier:.2f}) is the naive rate, so barrier "
              f"<~ a few is crossable and >~ 50 is not.", flush=True)
    else:
        print(f"  (E) SOFT, NON-QUADRATIC VALLEY. `-lnP` stays within [{dip:+.2f}, {barrier:+.2f}] "
              f"of the endpoints across the whole", flush=True)
        print(f"      segment, so the posterior genuinely does not distinguish them and the "
              f"flat-direction reading survives in", flush=True)
        print(f"      substance even though no single straight direction is flat.", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
