"""Follow-up to multigrid_smoothing_sweep2.py: at mult_fine=1.0 (confirmed optimal -- the ORIGINAL
box-fundamental-tuned damping this project already uses for run_no_split), increasing mult_coarse
(the coarse-correction channel's own damping, in units of K_F) monotonically improved accuracy all
the way to the edge of that sweep (mult_coarse=32, P_ratio dev=0.395, almost matching the plain
no-correction baseline's 0.391) with NO sign of plateauing. Pushes mult_coarse further to find
where the trend actually turns over (or whether it crosses the baseline and multigrid genuinely
wins), fixing mult_fine=1.0.
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm import hyperbolic
from multigrid_hyperbolic import run_multigrid
import multigrid_vs_reference as ref_mod
from multigrid_smoothing_sweep import build_ic, K_FINE, N_VCYCLES, K_COARSE

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")


def main():
    cosmo, q, grad_phi_ini, grad_inv_mu2 = build_ic()
    n_part_tot = q.shape[0]

    print("--- building matched-operator monolithic reference ---")
    pos_mono = ref_mod._monolithic_matched(cosmo, q, grad_phi_ini, grad_inv_mu2)

    tau_fine = float(hyperbolic.critical_damping(ref_mod.CS, 1.0 * ref_mod.K_F))
    mult_coarses = [32.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0]
    rows = []
    for mult_coarse in mult_coarses:
        tau_coarse = float(hyperbolic.critical_damping(ref_mod.CS, mult_coarse * ref_mod.K_F))
        out = run_multigrid(cosmo, q, grad_phi_ini, grad_inv_mu2, ref_mod.BOXSIZE, ref_mod.RES_PM,
                            ref_mod.A_INI, ref_mod.A_END, ref_mod.N_P, cs=ref_mod.CS,
                            tau_fine=tau_fine, tau_coarse=tau_coarse, factor=ref_mod.FACTOR,
                            half_width=ref_mod.HALF_WIDTH, k_fine=K_FINE, k_coarse=K_COARSE,
                            n_vcycles_per_step=N_VCYCLES, check_momentum=False)
        pos = onp.asarray(jnp.asarray(out["pos"]).reshape(-1, 3))
        label = f"mult_coarse={mult_coarse}"
        max_1mr, max_pdev = ref_mod._kresolved(pos, pos_mono, n_part_tot, label)
        rows.append({"mult_coarse": mult_coarse, "tau_coarse": tau_coarse,
                    "max_1mr": max_1mr, "max_pdev": max_pdev})

    print("\nbaselines -- plain no-correction: 1-r=0.0463, P_ratio dev=0.391; "
         "sweep2 best (mult_coarse=32): 1-r=0.0475, P_ratio dev=0.3951")

    with open(RESULTS_DIR / "multigrid_smoothing_sweep3.json", "w") as f:
        json.dump({"tau_fine": tau_fine, "rows": rows}, f, indent=2)
    print(f"\nsaved -> {RESULTS_DIR / 'multigrid_smoothing_sweep3.json'}")


if __name__ == "__main__":
    main()
