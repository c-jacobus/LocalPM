"""Final check before concluding the tau/smoothing-wavelength exploration: re-test `half_width`
(the restriction/prolongation FIR support -- the "coarse boundary volume" lesson from #2) at the
NOW-CORRECT tau regime (mult_fine=1.0, mult_coarse=256 -- near the sweep3 plateau, not the
catastrophically-overdamped Nyquist-tied regime the FIRST half_width test used, where the coarse
channel was already so broken half_width couldn't matter). If wider support doesn't help HERE
either, the "coarse boundary volume" lesson genuinely doesn't transfer to this V-cycle, and the
tau/half_width exploration is complete -- time to try Jacobi relaxation instead, per the user's
own explicit contingency.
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
    tau_coarse = float(hyperbolic.critical_damping(ref_mod.CS, 256.0 * ref_mod.K_F))
    rows = []
    for half_width in [4, 8, 16, 24, 32, 48]:
        out = run_multigrid(cosmo, q, grad_phi_ini, grad_inv_mu2, ref_mod.BOXSIZE, ref_mod.RES_PM,
                            ref_mod.A_INI, ref_mod.A_END, ref_mod.N_P, cs=ref_mod.CS,
                            tau_fine=tau_fine, tau_coarse=tau_coarse, factor=ref_mod.FACTOR,
                            half_width=half_width, k_fine=K_FINE, k_coarse=K_COARSE,
                            n_vcycles_per_step=N_VCYCLES, check_momentum=False)
        pos = onp.asarray(jnp.asarray(out["pos"]).reshape(-1, 3))
        label = f"half_width={half_width}"
        max_1mr, max_pdev = ref_mod._kresolved(pos, pos_mono, n_part_tot, label)
        rows.append({"half_width": half_width, "max_1mr": max_1mr, "max_pdev": max_pdev})

    print("\nbaseline -- plain no-correction: 1-r=0.0463, P_ratio dev=0.391")

    with open(RESULTS_DIR / "multigrid_halfwidth_sweep2.json", "w") as f:
        json.dump({"tau_fine": tau_fine, "tau_coarse": tau_coarse, "rows": rows}, f, indent=2)
    print(f"\nsaved -> {RESULTS_DIR / 'multigrid_halfwidth_sweep2.json'}")


if __name__ == "__main__":
    main()
