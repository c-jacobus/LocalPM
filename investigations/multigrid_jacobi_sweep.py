"""Jacobi-coarse-correction V-cycle sweep, per the user's explicit next step after the exhaustive
tau/half_width exploration found no tuning of the damped-leapfrog smoother beats plain
no-correction relaxation. Sweeps `omega` (Jacobi relaxation weight) and `k_coarse` (Jacobi
iteration count) at the SAME fixed 50-fine-pass-per-step budget used throughout this
investigation, so every number is directly comparable to the established baselines: plain
no-correction = (1-r=0.0463, P_ratio dev=0.391); best hyperbolic-smoother multigrid found
(mult_coarse->infinity limit) = (1-r=0.0463, P_ratio dev=0.391, i.e. asymptotically THE SAME as
no-correction, never better).

Takes an `--omega` argument so multiple instances can run concurrently across the node's GPUs
(pin each with CUDA_VISIBLE_DEVICES) -- per the user's own instruction to use all available GPUs
for independent work rather than restricting to one.
"""
import argparse
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm import hyperbolic
from multigrid_hyperbolic import run_multigrid_jacobi
import multigrid_vs_reference as ref_mod
from multigrid_smoothing_sweep import build_ic, K_FINE, N_VCYCLES

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--omega", type=float, required=True)
    args = ap.parse_args()
    omega = args.omega

    cosmo, q, grad_phi_ini, grad_inv_mu2 = build_ic()
    n_part_tot = q.shape[0]

    print(f"[omega={omega}] building matched-operator monolithic reference")
    pos_mono = ref_mod._monolithic_matched(cosmo, q, grad_phi_ini, grad_inv_mu2)

    tau_fine = float(hyperbolic.critical_damping(ref_mod.CS, 1.0 * ref_mod.K_F))
    rows = []
    for k_coarse in [10, 30, 100, 300, 1000, 3000]:
        out = run_multigrid_jacobi(cosmo, q, grad_phi_ini, grad_inv_mu2, ref_mod.BOXSIZE, ref_mod.RES_PM,
                                   ref_mod.A_INI, ref_mod.A_END, ref_mod.N_P, cs=ref_mod.CS,
                                   tau_fine=tau_fine, factor=ref_mod.FACTOR, half_width=ref_mod.HALF_WIDTH,
                                   omega=omega, k_fine=K_FINE, k_coarse=k_coarse,
                                   n_vcycles_per_step=N_VCYCLES, check_momentum=False)
        pos = onp.asarray(jnp.asarray(out["pos"]).reshape(-1, 3))
        label = f"omega={omega} k_coarse={k_coarse}"
        max_1mr, max_pdev = ref_mod._kresolved(pos, pos_mono, n_part_tot, label)
        rows.append({"omega": omega, "k_coarse": k_coarse, "max_1mr": max_1mr, "max_pdev": max_pdev})

    print(f"[omega={omega}] baseline -- plain no-correction: 1-r=0.0463, P_ratio dev=0.391")
    out_path = RESULTS_DIR / f"multigrid_jacobi_sweep_omega{omega}.json"
    with open(out_path, "w") as f:
        json.dump({"tau_fine": tau_fine, "rows": rows}, f, indent=2)
    print(f"[omega={omega}] saved -> {out_path}")


if __name__ == "__main__":
    main()
