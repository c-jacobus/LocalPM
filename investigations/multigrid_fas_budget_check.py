"""Does FAS's advantage over plain no-correction relaxation GROW as the fine-pass budget shrinks
further -- the actual multigrid speedup signature (coarse-level help should matter MORE when the
fine level has less of its own budget to work with)? Compares FAS (best config found:
tau_coarse_mult=0.5, k_coarse=2) against plain no-correction relaxation at budgets from 50 down to
10 total fine passes/step (n_vcycles varied, k_fine=5 fixed), same monolithic reference.
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm import hyperbolic
from multigrid_hyperbolic import run_multigrid_fas, run_multigrid
import multigrid_vs_reference as ref_mod
from multigrid_smoothing_sweep import build_ic

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")

K_FINE = 5
TAU_COARSE_MULT = 0.5
K_COARSE = 2


def main():
    cosmo, q, grad_phi_ini, grad_inv_mu2 = build_ic()
    n_part_tot = q.shape[0]

    print("--- building matched-operator monolithic reference ---")
    pos_mono = ref_mod._monolithic_matched(cosmo, q, grad_phi_ini, grad_inv_mu2)

    tau_fine = float(hyperbolic.critical_damping(ref_mod.CS, 1.0 * ref_mod.K_F))
    tau_coarse = float(hyperbolic.critical_damping(ref_mod.CS, TAU_COARSE_MULT * ref_mod.K_F))

    rows = []
    for n_vcycles in [10, 6, 4, 2]:
        total_fine = K_FINE * n_vcycles
        out_plain = run_multigrid(cosmo, q, grad_phi_ini, grad_inv_mu2, ref_mod.BOXSIZE, ref_mod.RES_PM,
                                  ref_mod.A_INI, ref_mod.A_END, ref_mod.N_P, cs=ref_mod.CS,
                                  tau_fine=tau_fine, tau_coarse=tau_fine, factor=ref_mod.FACTOR,
                                  half_width=ref_mod.HALF_WIDTH, k_fine=K_FINE, k_coarse=0,
                                  n_vcycles_per_step=n_vcycles, check_momentum=False)
        pos_plain = onp.asarray(jnp.asarray(out_plain["pos"]).reshape(-1, 3))
        _, pdev_plain = ref_mod._kresolved(pos_plain, pos_mono, n_part_tot, f"plain total_fine={total_fine}")

        out_fas = run_multigrid_fas(cosmo, q, grad_phi_ini, grad_inv_mu2, ref_mod.BOXSIZE, ref_mod.RES_PM,
                                    ref_mod.A_INI, ref_mod.A_END, ref_mod.N_P, cs=ref_mod.CS,
                                    tau_fine=tau_fine, tau_coarse=tau_coarse, factor=ref_mod.FACTOR,
                                    half_width=ref_mod.HALF_WIDTH, k_fine=K_FINE, k_coarse=K_COARSE,
                                    n_vcycles_per_step=n_vcycles, check_momentum=False)
        pos_fas = onp.asarray(jnp.asarray(out_fas["pos"]).reshape(-1, 3))
        _, pdev_fas = ref_mod._kresolved(pos_fas, pos_mono, n_part_tot, f"FAS   total_fine={total_fine}")

        rel_improvement = (pdev_plain - pdev_fas) / pdev_plain
        print(f"  total_fine={total_fine:>3}: plain={pdev_plain:.4f}  FAS={pdev_fas:.4f}  "
             f"rel_improvement={rel_improvement:+.1%}")
        rows.append({"n_vcycles": n_vcycles, "total_fine": total_fine,
                    "pdev_plain": pdev_plain, "pdev_fas": pdev_fas, "rel_improvement": rel_improvement})

    with open(RESULTS_DIR / "multigrid_fas_budget_check.json", "w") as f:
        json.dump({"rows": rows}, f, indent=2)
    print(f"\nsaved -> {RESULTS_DIR / 'multigrid_fas_budget_check.json'}")


if __name__ == "__main__":
    main()
