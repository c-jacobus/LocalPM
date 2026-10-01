"""Run the pair-force-corrected dynamics for ONE res_pm only, in its own fresh process -- avoids
the same-process res_pm=768->1024 OOM seen in `run_pairforce_corrected_meshres_compare.py` (that
script's own main() loops both resolutions in one Python process; JAX does not release the first
resolution's device memory/allocator state cleanly before the second resolution's much larger FFT-
Poisson kernel build, which is exactly where it failed). The original `quijote_meshres_sweep_run.py`
already established the "one resolution per process" convention for the same underlying reason;
this just re-applies it here. No `hyppm/` files touched.
"""
import sys

from run_pairforce_corrected_meshres_compare import load_fit, run_corrected

if __name__ == "__main__":
    res_pm = int(sys.argv[1])
    c1, c2 = load_fit(res_pm)
    run_corrected(res_pm, c1, c2)
    print("DONE", flush=True)
