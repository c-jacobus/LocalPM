"""Speed benchmark for the cascaded half-band restriction/prolongation (`halfband_cascade.py`),
same "single force-call wall-clock, GPU-timed with block_until_ready" methodology as
`bench_higher_order_mass_assignment.py` (idea #8's own speed table) -- so these numbers are
directly comparable to the existing sinc/TSC/PCS rows, recomputed fresh in the same process/run
for a fair same-session comparison (GPU timing can vary run to run) rather than reusing old numbers.
"""
import json
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm import kernelsplit
import higher_order_mass_assignment as hma
import halfband_cascade as hbc

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BOXSIZE = 1000.0
FACTOR_A = 4
FACTOR_B = 4
HALF_WIDTH_SINC = 24
HALF_WIDTHS_HB = [4, 6, 8]
N_REPEAT = 20
N_PART = 200_000


def _time_call(fn, *args, n_repeat=N_REPEAT):
    out = fn(*args)
    jax.block_until_ready(out)
    t0 = time.time()
    for _ in range(n_repeat):
        out = fn(*args)
    jax.block_until_ready(out)
    return (time.time() - t0) / n_repeat


def bench_restrict_prolong(res_pm, key):
    field = jax.random.normal(key, (res_pm,) * 3, dtype=jnp.float64)
    shape_fine = field.shape
    factor = FACTOR_A
    out = {}

    for family in ["sinc", "tsc", "pcs"]:
        kernel, offsets = hma.get_kernel_offsets(family, factor, HALF_WIDTH_SINC)
        f_restrict = jax.jit(lambda f: hma.local_restrict_general(f, kernel, offsets, factor))
        t_r = _time_call(f_restrict, field)
        coarse = f_restrict(field)
        f_prolong = jax.jit(lambda c: hma.prolongate_general(c, kernel, offsets, factor, shape_fine))
        t_p = _time_call(f_prolong, coarse)
        n_taps = int(kernel.shape[0])
        out[family] = {"restrict_ms": t_r * 1e3, "prolong_ms": t_p * 1e3, "n_taps": n_taps}
        print(f"res_pm={res_pm:4d}  {family:14s} taps={n_taps:2d}  restrict={t_r*1e3:8.4f}ms  prolong={t_p*1e3:8.4f}ms")

    for hw in HALF_WIDTHS_HB:
        kernel, offsets = hbc.half_band_kernel_1d(hw)
        f_restrict = jax.jit(lambda f: hbc.local_restrict_cascade2(f, kernel, offsets))
        t_r = _time_call(f_restrict, field)
        coarse = f_restrict(field)
        f_prolong = jax.jit(lambda c: hbc.prolongate_cascade2(c, kernel, offsets, shape_fine))
        t_p = _time_call(f_prolong, coarse)
        n_taps = int(kernel.shape[0])
        label = f"cascade_hw{hw}"
        out[label] = {"restrict_ms": t_r * 1e3, "prolong_ms": t_p * 1e3, "n_taps": n_taps,
                     "n_taps_per_stage": n_taps, "n_stages": 2}
        print(f"res_pm={res_pm:4d}  {label:14s} taps={n_taps:2d}/stage x2  restrict={t_r*1e3:8.4f}ms  prolong={t_p*1e3:8.4f}ms")
    return out


def bench_full_force(res_pm, key):
    dx = BOXSIZE / res_pm
    mu_1 = 1.0 / (4.0 * dx)
    mu_0 = mu_1 / 4.0
    key1, key2 = jax.random.split(key)
    delta = jax.random.normal(key1, (res_pm,) * 3, dtype=jnp.float64) * 0.1
    n_part = N_PART
    pos = jax.random.uniform(key2, (n_part, 3), dtype=jnp.float64) * BOXSIZE

    out = {}
    f_matched = jax.jit(lambda d, p: kernelsplit.long_range_force_matched(
        d, BOXSIZE, dx, mu_1, p, res_pm, n_part, dtype_num=64, worder=2))
    t_matched = _time_call(f_matched, delta, pos, n_repeat=10)
    out["matched_fft_ms"] = t_matched * 1e3
    print(f"res_pm={res_pm:4d}  long_range_force_matched (fine-mesh FFT): {t_matched*1e3:8.3f}ms")

    for family in ["sinc", "tsc", "pcs"]:
        f_tel = jax.jit(lambda d, p: hma.long_range_force_telescoped_general(
            d, BOXSIZE, mu_1, mu_0, FACTOR_A, FACTOR_B, p, res_pm, n_part,
            kernel_family=family, half_width=HALF_WIDTH_SINC, use_matmul=False,
            dtype_num=64, worder=2))
        t_tel = _time_call(f_tel, delta, pos, n_repeat=10)
        out[f"{family}_roll_ms"] = t_tel * 1e3
        speedup = t_matched / t_tel
        print(f"res_pm={res_pm:4d}  telescoped[{family},roll]: {t_tel*1e3:8.3f}ms  (speedup vs matched: {speedup:.3f}x)")

    for hw in HALF_WIDTHS_HB:
        f_casc = jax.jit(lambda d, p: hbc.long_range_force_telescoped_cascade(
            d, BOXSIZE, mu_1, mu_0, FACTOR_A, FACTOR_B, p, res_pm, n_part,
            half_width_hb=hw, dtype_num=64, worder=2))
        t_casc = _time_call(f_casc, delta, pos, n_repeat=10)
        label = f"cascade_hw{hw}"
        out[f"{label}_ms"] = t_casc * 1e3
        speedup = t_matched / t_casc
        print(f"res_pm={res_pm:4d}  telescoped[{label},roll]: {t_casc*1e3:8.3f}ms  (speedup vs matched: {speedup:.3f}x)")
    return out


def main():
    key = jax.random.PRNGKey(0)
    results = {"restrict_prolong": {}, "full_force": {}}
    for res_pm in [96, 192, 384]:
        key, k1 = jax.random.split(key)
        print(f"\n=== restrict/prolong microbenchmark, res_pm={res_pm} ===")
        results["restrict_prolong"][res_pm] = bench_restrict_prolong(res_pm, k1)

    for res_pm in [96, 192, 384]:
        key, k1 = jax.random.split(key)
        print(f"\n=== full long-range force benchmark, res_pm={res_pm} ===")
        results["full_force"][res_pm] = bench_full_force(res_pm, k1)

    with open(RESULTS_DIR / "bench_halfband_cascade.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {RESULTS_DIR / 'bench_halfband_cascade.json'}")


if __name__ == "__main__":
    main()
