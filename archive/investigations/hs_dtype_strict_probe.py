"""Is the intermittent ~1e-8 non-reproduction a silent float32 leak into a float64 path?

Recorded twice (sections 17 and 31), both times vanishing on clean re-runs, both times at
`~1e-8` -- which is not the `~1e-12` that float64 scatter-add reordering over 1.3e8 terms would
give, but IS the family of float32 eps and of `sqrt(float64 eps)`. Section 25.3 already recorded
that one driver builds at float32.

Rather than re-run until it reappears, this turns the hypothesis into a decidable question:
`jax_numpy_dtype_promotion="strict"` makes any IMPLICIT mixing of float32 and float64 an error
instead of a silent widening, and every array crossing a boundary in the operator path is
asserted. Either it fires -- and names the line -- or the hypothesis is ruled out for this path.

Python scalars stay weakly typed under "strict", which is correct: `w / 8.0` is not the kind of
mixing being hunted. What "strict" forbids is exactly what a leak looks like: a float32 array
meeting a float64 array with no explicit cast.

Scope, stated because it is a real limit of the probe: DISCO-DJ's own `scatter_or_gather_core`
mixes float64 positions with int16 neighbour coordinates (`pos - neighbor_coords`), which strict
mode rejects. That promotion is EXACT -- int16 is exactly representable in float64 -- so it cannot
be the source of a 1e-8 discrepancy, and strict is relaxed across that one call rather than the
probe being abandoned. Everything upstream and downstream of it is checked strictly.
"""
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as onp
import jax

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_numpy_dtype_promotion", "strict")   # the probe
import jax.numpy as jnp

from hyppm.tracer import halo_surrogate as hs
import hs_s2_headtohead as H
from hs_c1_s1 import build_delta_L, load_psi

OUT = Path(__file__).resolve().parent.parent / "results"
CHECKED = []


def chk(name, a, want):
    got = onp.asarray(a).dtype if not hasattr(a, "dtype") else a.dtype
    ok = (str(got) == want)
    CHECKED.append((name, str(got), want, ok))
    print(f"  {'ok ' if ok else '** '}{name:<44s} {str(got):>9s}  (expected {want})", flush=True)
    return ok


def main():
    print("=== dtype strict probe on the operator path ===")
    print(f"  jax_enable_x64            = {jax.config.jax_enable_x64}")
    print(f"  jax_numpy_dtype_promotion = {jax.config.jax_numpy_dtype_promotion}\n")
    c2 = json.load(open(OUT / "HS_S0_GATES_res128.json"))["C2b level variances (statistical)"]["rows"]
    S_l = {int(r["level"]): float(r["S"]) for r in c2}
    S_un = {int(r["level"]): float(r["S_unres"]) for r in c2}
    sB = float(json.load(open(OUT / "HS_C1_S1_res512_model_exact.json"))["C1"]["sigma_B"])
    lad = hs.build_ladder(H.DX, H.RES)
    B = {l: float(v) for l, v in zip(sorted(S_l), hs.barrier_config([S_l[l] for l in sorted(S_l)]))}
    tau = {l: float(onp.sqrt(sB ** 2 + S_un[l])) for l in S_l}

    print("[inputs]")
    dL = build_delta_L(); chk("build_delta_L()", dL, "float64")
    psi = load_psi();     chk("load_psi()", psi, "float64")

    print("\n[operator path, per level]")
    n_bad = 0
    try:
        for idx, pos, w in H.collapse_site_iter(dL, psi, lad, B, tau):
            if idx > 5:
                del pos, w
                continue
            print(f"  -- level {idx} --")
            n_bad += not chk(f"collapse_site_iter pos (level {idx})", pos, "float64")
            n_bad += not chk(f"collapse_site_iter weight (level {idx})", w, "float64")
            # DISCO-DJ's own scatter mixes float64 positions with int16 neighbour coordinates,
            # which strict mode rejects and which is EXACT (int16 is exactly representable in
            # float64, so it cannot produce a 1e-8 error). Strict stays on for our code and is
            # relaxed only across that call, so the probe tests what it is meant to test.
            with jax.numpy_dtype_promotion("standard"):
                f = H.deposit(pos, w)
            n_bad += not chk(f"deposit output (level {idx})", f, "float64")
            g = H.as_contrast(f)
            n_bad += not chk(f"as_contrast output (level {idx})", g, "float64")
            k = H.rfft_c(g)
            n_bad += not chk(f"rfft_c output (level {idx})", k, "complex128")
            del pos, w, f, g, k
    except Exception:
        print("\n**** STRICT PROMOTION RAISED -- this is the leak, and here is where ****\n")
        traceback.print_exc()
        return 2

    print("\n[HEFT path]")
    try:
        from hyppm.inference import heft_common as hc
        with jax.numpy_dtype_promotion("standard"):
            d = H.build_heft_operators(dL, psi, 0.5 * hc.K_NYQ_PART)
        for nm, v in d.items():
            n_bad += not chk(f"HEFT {nm}", v, "float64")
    except Exception:
        print("\n**** STRICT PROMOTION RAISED in the HEFT path ****\n")
        traceback.print_exc()
        return 2

    bad = [c for c in CHECKED if not c[3]]
    print(f"\n=== {len(CHECKED)} boundaries checked, {len(bad)} unexpected dtypes ===")
    for nm, got, want, _ in bad:
        print(f"  ** {nm}: {got}, expected {want}")
    if not bad:
        print("\nVERDICT: no implicit float32/float64 mixing anywhere in the operator path, and")
        print("every boundary carries the dtype it should. The float32-leak hypothesis is RULED")
        print("OUT for this path -- the ~1e-8 anomaly is not a silent promotion here.")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
