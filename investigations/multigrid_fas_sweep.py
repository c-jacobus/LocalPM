"""Test the Full Approximation Scheme (`run_multigrid_fas`) against the SAME fixed 50-fine-pass
budget and baselines used throughout this investigation: plain no-correction relaxation
(1-r=0.0463, P_ratio dev=0.391), and the correction-scheme V-cycle's own best results (hyperbolic
smoother: 0.427/... wait -- best was ~0.395 at the mult_coarse->infinity limit; Jacobi: 0.427
exact fixed point, both WORSE than no correction).

Since the coarse level now carries genuine PERSISTENT state sourced by the FULL restricted
density (not a one-shot residual), its own damping (tau_coarse) and per-V-cycle substep count
(k_coarse) play a different role than in the correction scheme: `tau_coarse` should track ITS OWN
elliptic-relaxation regime (analogous to how tau_fine=critical_damping(cs,K_F) is already
confirmed optimal for the fine level), and `k_coarse` controls how much elapsed time the coarse
level's own leapfrog advances per V-cycle -- swept jointly since neither was determined a priori.
"""
import argparse
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm import hyperbolic
from multigrid_hyperbolic import run_multigrid_fas
import multigrid_vs_reference as ref_mod
from multigrid_smoothing_sweep import build_ic, K_FINE, N_VCYCLES

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau_coarse_mult", type=float, required=True)
    args = ap.parse_args()
    tau_coarse_mult = args.tau_coarse_mult

    cosmo, q, grad_phi_ini, grad_inv_mu2 = build_ic()
    n_part_tot = q.shape[0]

    print(f"[tcm={tau_coarse_mult}] building matched-operator monolithic reference")
    pos_mono = ref_mod._monolithic_matched(cosmo, q, grad_phi_ini, grad_inv_mu2)

    tau_fine = float(hyperbolic.critical_damping(ref_mod.CS, 1.0 * ref_mod.K_F))
    rows = []
    if True:
        tau_coarse = float(hyperbolic.critical_damping(ref_mod.CS, tau_coarse_mult * ref_mod.K_F))
        for k_coarse in [2, 5, 10, 20]:
            out = run_multigrid_fas(cosmo, q, grad_phi_ini, grad_inv_mu2, ref_mod.BOXSIZE, ref_mod.RES_PM,
                                    ref_mod.A_INI, ref_mod.A_END, ref_mod.N_P, cs=ref_mod.CS,
                                    tau_fine=tau_fine, tau_coarse=tau_coarse, factor=ref_mod.FACTOR,
                                    half_width=ref_mod.HALF_WIDTH, k_fine=K_FINE, k_coarse=k_coarse,
                                    n_vcycles_per_step=N_VCYCLES, check_momentum=False)
            pos = onp.asarray(jnp.asarray(out["pos"]).reshape(-1, 3))
            label = f"tcm={tau_coarse_mult} k_coarse={k_coarse}"
            max_1mr, max_pdev = ref_mod._kresolved(pos, pos_mono, n_part_tot, label)
            rows.append({"tau_coarse_mult": tau_coarse_mult, "k_coarse": k_coarse,
                        "tau_coarse": tau_coarse, "max_1mr": max_1mr, "max_pdev": max_pdev})

    best = min(rows, key=lambda r: r["max_pdev"])
    print(f"[tcm={tau_coarse_mult}] best: {best}")
    print("baselines -- plain no-correction: 1-r=0.0463, P_ratio dev=0.391; "
         "best CS (hyperbolic, mult_coarse->inf): 1-r=0.0463, P_ratio dev=0.3910 (asymptotic, never beats); "
         "best CS (Jacobi, exact fixed pt): 1-r=0.057, P_ratio dev=0.427 (worse)")

    out_path = RESULTS_DIR / f"multigrid_fas_sweep_tcm{tau_coarse_mult}.json"
    with open(out_path, "w") as f:
        json.dump({"tau_fine": tau_fine, "rows": rows, "best": best}, f, indent=2)
    print(f"[tcm={tau_coarse_mult}] saved -> {out_path}")


if __name__ == "__main__":
    main()
