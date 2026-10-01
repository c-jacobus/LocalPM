"""Per direct critique: the momentum residual at res_particle=384 (1.56e-10) is ~7-8 orders above
this project's own established momentum-exact floor (~1e-17-1e-18). "More particles" alone doesn't
obviously buy seven orders -- check the actual SCALING: run the identical config at
res_particle in {192, 256, 384} and see whether the residual grows as sqrt(N) (accumulation,
benign, matches float64 roundoff-accumulation theory) or as N or faster (something else, meaning
the "just accumulation" diagnosis was wrong and needs real investigation).

Reuses `abacus_forward_model_compare.py`'s own build_delta_ini/COSMO_KWARGS, but calls
`run_no_split_production` with `check_momentum=True` directly (not swallowed) to CAPTURE the
actual ratio via the AssertionError message, at N_p=6, matched scaling, apply_correction=True
(same config family as the res_pm=384 test, just varying particle count).
"""
import re
import time
import json

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm import hyperbolic
from run_no_split_production import run_no_split_production
from abacus_forward_model_compare import build_delta_ini, COSMO_KWARGS, BOXSIZE, ZD_SEED
from hyppm.ic.local_2lpt import fft_2lpt

CS = 1.0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0 / 1.1  # z_final=0.1, matches the original res_pm=384 test
N_P = 6


def run_one(res):
    t0 = time.time()
    dj, delta_ini = build_delta_ini(res, BOXSIZE, ZD_SEED)
    psi_1, psi_2_ex = fft_2lpt(delta_ini, BOXSIZE, aliased=False)
    q = jnp.asarray(onp.asarray(dj.q)).reshape(-1, 3)
    n_part_tot = int(q.shape[0])
    grad_phi_ini = psi_1.reshape(-1, 3)
    grad_inv_mu2 = psi_2_ex.reshape(-1, 3)

    k_f = 2 * onp.pi / BOXSIZE
    tau = float(hyperbolic.critical_damping(CS, k_f))

    try:
        run_no_split_production(dj.cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, res, A_INI, A_END,
                                N_P, cs=CS, tau=tau, apply_correction=True, check_momentum=True)
        ratio = 0.0  # passed at tol=1e-10 -- report as below-floor, not literally zero
        print(f"res={res}: n_part={n_part_tot} PASSED (ratio < 1e-10), {time.time()-t0:.1f}s",
             flush=True)
    except AssertionError as e:
        m = re.search(r"=\s*([\d.eE+-]+)\s*>=", str(e))
        ratio = float(m.group(1))
        print(f"res={res}: n_part={n_part_tot} ratio={ratio:.4e}, {time.time()-t0:.1f}s", flush=True)
    return n_part_tot, ratio


def main():
    results = {}
    for res in (192, 256, 384):
        n_part, ratio = run_one(res)
        results[res] = dict(n_part=n_part, ratio=ratio)

    print("\n--- scaling check ---", flush=True)
    ns = onp.array([results[r]["n_part"] for r in (192, 256, 384)], dtype=float)
    ratios = onp.array([results[r]["ratio"] for r in (192, 256, 384)])
    print(f"n_part: {ns}", flush=True)
    print(f"ratio:  {ratios}", flush=True)
    if onp.all(ratios > 0):
        log_n = onp.log(ns)
        log_r = onp.log(ratios)
        slope = onp.polyfit(log_n, log_r, 1)[0]
        print(f"fitted power-law exponent (ratio ~ n_part^p): p={slope:.3f} "
             f"(random-walk/sqrt(N) roundoff accumulation predicts p~0.5; note dx also changes "
             f"with res here, so substep count changes too -- p!=0.5 doesn't alone falsify "
             f"'benign accumulation', but p>>0.5, e.g. approaching 1, would be a real red flag)",
             flush=True)
        results["fitted_exponent"] = float(slope)

    with open("/global/u1/c/cjacobus/LocalPM/results/momentum_scaling_check.json", "w") as f:
        json.dump({str(k): v for k, v in results.items()}, f, indent=2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
