"""Follow-up to lpt_mesh_d3_pure_tone.py (D3 gate) and §8's own next-steps item 6: the original D3
test used a deliberately tiny, LINEAR-response `eta` amplitude (`amplitude_frac=1e-3`, i.e.
`|eta|<<dx`) to isolate the V1 deposit's own window function from any real nonlinear clustering
signal. But the REAL per-step-composed dynamics (§8) produce `eta` growing to `2-4.5x dx` by the
later BullFrog steps -- a regime the original D3 test never actually probed. This directly tests
whether the V1 deposit's own aliasing/window behavior changes meaningfully once `eta` is pushed
into this large, `O(1)-O(4)x dx` regime the real dynamics actually use, by sweeping
`amplitude_frac` from the original tiny value up through values matching the real dynamics.

Reuses `lpt_mesh_d3_pure_tone.d3_pure_tone` unmodified (same construction, same worder=2 V1
deposit, same recovered-amplitude measurement) -- only the amplitude sweep is new.
"""
import json
from pathlib import Path

import numpy as onp

from lpt_mesh_d3_pure_tone import d3_pure_tone, cic_window_analytic

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    res = 64
    dx = 1000.0 / res
    # n_modes chosen to bracket the k<0.1 science band at this (coarser, D3-gate) resolution's own
    # k_F=2*pi/1000=0.00628, plus one higher mode for contrast -- matches n_modes already used in
    # the original D3 gate.
    n_modes_test = [2, 8, 20]
    amplitude_fracs = [1e-3, 0.1, 0.5, 1.0, 2.0, 3.0, 4.5]  # 4.5 matches §8's own worst max|eta|/dx

    print(f"=== D3 large-amplitude sweep: res={res} dx={dx:.4f} ===", flush=True)
    out = {}
    for n_mode in n_modes_test:
        print(f"\n--- n_mode={n_mode} ---", flush=True)
        rows_this_mode = []
        for amp_frac in amplitude_fracs:
            rows = d3_pure_tone(res, dx, [n_mode], amplitude_frac=amp_frac)
            r = rows[0]
            ratio_to_1pass = r["window_measured"] / r["window_analytic_1pass"]
            print(f"  amplitude_frac={amp_frac:.4f} (|eta|/dx={amp_frac:.4f}): "
                 f"window_measured={r['window_measured']:.5f}  "
                 f"analytic_1pass={r['window_analytic_1pass']:.5f}  "
                 f"ratio_measured/analytic={ratio_to_1pass:.5f}", flush=True)
            rows_this_mode.append(dict(amplitude_frac=amp_frac, **r, ratio_to_1pass=ratio_to_1pass))
        out[str(n_mode)] = rows_this_mode

    with open(RESULTS_DIR / "lpt_mesh_d3_large_amplitude.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
