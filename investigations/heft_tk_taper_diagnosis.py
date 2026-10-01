"""Is the phase track's UNTAPERED T(k) nuisance exposing the field-dominated operators to an
uninformative, amplified band? A static, decisive check -- no chain, no dynamics.

MOTIVATION (from the k=0.3 frontier session, SUMMARY.md sec 16.2). The joint sampler uses
`T_k = 1.0 - c1*kmag**2 - c2*kmag**4` (`heft_p3_1_joint_sampler.py:67`) applied over the FULL mesh
with no taper and no bound. `kmag` reaches `sqrt(3) k_Nyq` at the cube corners (the sampler's own
comment says so). At the two basin MAPs C9 reports, that gives:

    (c1,c2)=(-1,0)   -> T = 1.21 at k=0.456 (the F(k)=1 ceiling), 2.01 at k_Nyq, 4.03 at the corner
    (c1,c2)=(-3,0.3) -> T = 1.61,                                 3.73,           7.34

i.e. the nuisance amplifies the band ABOVE the information ceiling by 2-7x. That is this project's
own standing rule ("a fitted operator must be constrained over the ENTIRE domain it is evaluated
on") violated by a SAMPLED nuisance, which is worse: the sampler actively explores the region.

THE PREDICTION THIS MAKES, and why it is testable without a chain. `heft_operators_jax` sharp-k
filters the LINEAR field at `Lambda` (`mask = kmag <= lam`), so `O_1` and `O_delta` are band-limited
at `Lambda`. But `O_delta2` and `O_s2` are real-space PRODUCTS of that field, so squaring convolves
the spectrum and they carry genuine power out to `2*Lambda` -- and `O_lap` is `k^2`-weighted, so its
power is pushed high too. **So the three operators exposed to the amplified band are exactly
`O_delta2`, `O_s2`, `O_lap` -- which are exactly the three that under-cover and are biased POSITIVE
in J5/J6/J7, while `O_1` (band-limited, noise-dominated) is exactly calibrated.**

If the power fractions come out that way, the untapered nuisance is a real, separate defect that
plausibly deepens the wrong basin. If `O_delta2`/`O_s2` carry no more above-ceiling power than
`O_1`, the hypothesis is dead and should be dropped.
"""
import json
import sys
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_operators_jax import build_operators_jax
from hyppm.inference.heft_prior import build_p_lin_grid

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
K_CEILING = 0.456


def main():
    res = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    box = float(sys.argv[2]) if len(sys.argv) > 2 else 200.0
    k_nyq = onp.pi * res / box
    lam = onp.pi * res / box   # heft_diff_forward.LAM: sharp-k filter AT this mesh's own Nyquist
    print(f"RES={res} BOX={box}  k_Nyq={k_nyq:.4f}  Lambda={lam:.4f}  "
          f"corner={onp.sqrt(3)*k_nyq:.4f}  ceiling={K_CEILING}")

    # A Gaussian linear field with the correct linear P(k) -- all this test needs is a field with
    # the right spectrum, since it measures where each OPERATOR's power sits, not any inference.
    p_lin, weight, kmg0 = build_p_lin_grid(res, box, hc.QUIJOTE_COSMO_KWARGS)
    rng = onp.random.default_rng(0)
    g = rng.standard_normal((res,) * 3)
    dk = onp.fft.rfftn(g) * onp.sqrt(onp.where(onp.isfinite(onp.asarray(p_lin)),
                                               onp.asarray(p_lin), 0.0) / box ** 3)
    delta_L = jnp.asarray(onp.fft.irfftn(dk, s=(res,) * 3) * res ** 3 / res ** 1.5)
    delta_L = delta_L / jnp.std(delta_L) * 0.8          # sigma_8-ish normalization, arbitrary
    ops = build_operators_jax(delta_L, box, lam)
    print(f"mask_frac = {float(ops['mask_frac']):.4f}\n")

    kv = onp.meshgrid(*([onp.fft.fftfreq(res, d=1.0/res) * 2*onp.pi/box]*2
                        + [onp.fft.rfftfreq(res, d=1.0/res) * 2*onp.pi/box]), indexing="ij")
    kmag = onp.sqrt(sum(k**2 for k in onp.broadcast_arrays(*kv)))
    wH = onp.full(kmag.shape, 2.0); wH[..., 0] = 1.0; wH[..., -1] = 1.0

    names = [n for n in ops if isinstance(ops[n], jnp.ndarray) and ops[n].ndim == 3]
    print(f"{'operator':12s} {'frac P above ceiling':>21s} {'frac P above Lambda':>20s}"
          f" {'<T> weighted, (-1,0)':>21s} {'(-3,0.3)':>10s}")
    print("-" * 92)
    out = {"res": res, "box": box, "k_nyq": k_nyq, "lam": float(lam),
           "ceiling": K_CEILING, "operators": []}
    for nm in names:
        f = onp.asarray(ops[nm], dtype=onp.float64)
        if f.std() == 0:
            continue
        P = onp.abs(onp.fft.rfftn(f - f.mean()))**2 * wH
        tot = P.sum()
        if tot <= 0:
            continue
        fa_ceil = float(P[kmag > K_CEILING].sum() / tot)
        fa_lam = float(P[kmag > lam].sum() / tot)
        # power-weighted mean amplification the nuisance applies to THIS operator
        amps = {}
        for (c1, c2) in ((-1.0, 0.0), (-3.0, 0.3)):
            T = 1.0 - c1 * kmag**2 - c2 * kmag**4
            amps[(c1, c2)] = float((P * T).sum() / tot)
        print(f"{nm:12s} {fa_ceil*100:20.2f}% {fa_lam*100:19.2f}%"
              f" {amps[(-1.0,0.0)]:21.3f} {amps[(-3.0,0.3)]:10.3f}")
        out["operators"].append({"name": nm, "frac_P_above_ceiling": fa_ceil,
                                 "frac_P_above_lambda": fa_lam,
                                 "mean_T_c1m1": amps[(-1.0, 0.0)],
                                 "mean_T_c1m3": amps[(-3.0, 0.3)]})
    p = RESULTS_DIR / "heft_tk_taper_diagnosis.json"
    p.write_text(json.dumps(out, indent=1))
    print(f"\nsaved {p}")


if __name__ == "__main__":
    main()
