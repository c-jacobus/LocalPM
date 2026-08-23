"""Speed benchmark for idea #8 (narrow TSC/PCS restriction/prolongation kernels vs the wide
windowed-sinc baseline, both vs `kernelsplit.long_range_force_matched`'s fine-mesh FFT) --
same "single force-call wall-clock, GPU-timed with block_until_ready" methodology as the
thirteenth session's own cost measurement of the sinc-kernel telescoped channel.

Two questions: (1) for a 3-4 tap kernel, does the roll-based shift-and-add implementation beat
the dense-circulant-matmul one (the thirteenth session found the OPPOSITE for a 33-49 tap sinc
kernel: matmul won by ~13.6x) -- moot for accuracy (already decisively ruled out separately,
`validate_higher_order_mass_assignment.py`) but reported honestly per the task's own request to
still quantify the speed side; (2) does the resulting long_range_force_telescoped_general (TSC/PCS,
whichever implementation wins) actually beat `long_range_force_matched`'s FFT wall time at this
node's own hardware.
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

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BOXSIZE = 1000.0
FACTOR_A = 4
FACTOR_B = 4
HALF_WIDTH = 24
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
    dx = BOXSIZE / res_pm
    field = jax.random.normal(key, (res_pm,) * 3, dtype=jnp.float64)
    shape_fine = field.shape
    factor = FACTOR_A
    out = {}
    for family in ["sinc", "tsc", "pcs"]:
        kernel, offsets = hma.get_kernel_offsets(family, factor, HALF_WIDTH)

        f_restrict_roll = jax.jit(lambda f: hma.local_restrict_general(f, kernel, offsets, factor))
        f_restrict_mm = jax.jit(lambda f: hma.local_restrict_matmul_general(f, kernel, offsets, factor))
        t_roll = _time_call(f_restrict_roll, field)
        t_mm = _time_call(f_restrict_mm, field)

        coarse = f_restrict_roll(field)
        f_prolong_roll = jax.jit(lambda c: hma.prolongate_general(c, kernel, offsets, factor, shape_fine))
        f_prolong_mm = jax.jit(lambda c: hma.prolongate_matmul_general(c, kernel, offsets, factor, shape_fine))
        t_roll_p = _time_call(f_prolong_roll, coarse)
        t_mm_p = _time_call(f_prolong_mm, coarse)

        out[family] = {"restrict_roll_ms": t_roll * 1e3, "restrict_matmul_ms": t_mm * 1e3,
                      "prolong_roll_ms": t_roll_p * 1e3, "prolong_matmul_ms": t_mm_p * 1e3,
                      "n_taps": int(kernel.shape[0])}
        print(f"res_pm={res_pm:4d}  {family:5s}  taps={int(kernel.shape[0]):2d}  "
             f"restrict: roll={t_roll*1e3:7.3f}ms matmul={t_mm*1e3:7.3f}ms   "
             f"prolong: roll={t_roll_p*1e3:7.3f}ms matmul={t_mm_p*1e3:7.3f}ms")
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
        for use_matmul in [False, True]:
            impl = "matmul" if use_matmul else "roll"
            try:
                f_tel = jax.jit(lambda d, p: hma.long_range_force_telescoped_general(
                    d, BOXSIZE, mu_1, mu_0, FACTOR_A, FACTOR_B, p, res_pm, n_part,
                    kernel_family=family, half_width=HALF_WIDTH, use_matmul=use_matmul,
                    dtype_num=64, worder=2))
                t_tel = _time_call(f_tel, delta, pos, n_repeat=10)
                out[f"{family}_{impl}_ms"] = t_tel * 1e3
                speedup = t_matched / t_tel
                print(f"res_pm={res_pm:4d}  telescoped[{family},{impl}]: {t_tel*1e3:8.3f}ms  "
                     f"(speedup vs matched: {speedup:.3f}x)")
            except Exception as e:
                print(f"res_pm={res_pm:4d}  telescoped[{family},{impl}]: FAILED ({type(e).__name__}: {e})")
                out[f"{family}_{impl}_ms"] = None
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

    with open(RESULTS_DIR / "bench_higher_order_mass_assignment.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {RESULTS_DIR / 'bench_higher_order_mass_assignment.json'}")


if __name__ == "__main__":
    main()
