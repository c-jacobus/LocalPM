"""Is the multigrid_vs_reference.py result (V-cycle correction slightly WORSE than plain truncated
relaxation at the same fine-pass budget) a genuine negative, or an artifact of one specific
(k_fine, k_coarse, n_vcycles) split of the fixed 50-fine-pass budget? Ablates the split at FIXED
total fine passes=50 and a separate k_coarse sweep, reusing the exact same IC/config/reference as
multigrid_vs_reference.py (imported, not duplicated) to stay directly comparable.
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ

from hyppm import driver, forcesplit, hyperbolic
from multigrid_hyperbolic import run_multigrid
import multigrid_vs_reference as ref_mod

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")


def main():
    dj = DiscoDJ(dim=3, res=ref_mod.RES, boxsize=ref_mod.BOXSIZE, cosmo=ref_mod.COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables()
            .with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=ref_mod.SEED, convert_to_numpy=False)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
    cosmo = dj.cosmo
    q = jnp.asarray(dj.q).reshape(-1, 3)
    grad_phi_ini, grad_inv_mu2 = forcesplit.extract_kernels(dj._lpt.psi)
    grad_phi_ini = jnp.asarray(grad_phi_ini).reshape(-1, 3)
    grad_inv_mu2 = jnp.asarray(grad_inv_mu2).reshape(-1, 3)
    n_part_tot = q.shape[0]
    tau = float(hyperbolic.critical_damping(ref_mod.CS, ref_mod.K_F))

    print("--- building matched-operator monolithic reference (shared across all configs below) ---")
    pos_mono = ref_mod._monolithic_matched(cosmo, q, grad_phi_ini, grad_inv_mu2)

    TOTAL_FINE = 50
    configs = [
        # (k_fine, n_vcycles, k_coarse) -- k_fine*n_vcycles = TOTAL_FINE for every row
        (5, 10, 10),    # multigrid_vs_reference.py's own original config
        (5, 10, 30),    # same split, MUCH more coarse relaxation per correction
        (5, 10, 100),   # coarse channel relaxed close to full convergence every cycle
        (25, 2, 10),    # few, thorough V-cycles -- more fine smoothing between corrections
        (25, 2, 100),
        (10, 5, 50),
        (50, 1, 0),     # the plain (no-correction) baseline itself, for reference in this same table
        (50, 1, 200),   # single correction, heavily-relaxed coarse channel
    ]

    rows = []
    for k_fine, n_vcycles, k_coarse in configs:
        assert k_fine * n_vcycles == TOTAL_FINE
        out = run_multigrid(cosmo, q, grad_phi_ini, grad_inv_mu2, ref_mod.BOXSIZE, ref_mod.RES_PM,
                            ref_mod.A_INI, ref_mod.A_END, ref_mod.N_P, cs=ref_mod.CS,
                            tau_fine=tau, tau_coarse=tau,
                            factor=ref_mod.FACTOR, half_width=ref_mod.HALF_WIDTH,
                            k_fine=k_fine, k_coarse=k_coarse, n_vcycles_per_step=n_vcycles,
                            check_momentum=False)
        pos = onp.asarray(jnp.asarray(out["pos"]).reshape(-1, 3))
        label = f"k_fine={k_fine} n_vcycles={n_vcycles} k_coarse={k_coarse}"
        max_1mr, max_pdev = ref_mod._kresolved(pos, pos_mono, n_part_tot, label)
        rows.append({"k_fine": k_fine, "n_vcycles": n_vcycles, "k_coarse": k_coarse,
                    "max_1mr": max_1mr, "max_pdev": max_pdev})

    with open(RESULTS_DIR / "multigrid_ablation.json", "w") as f:
        json.dump({"total_fine_passes": TOTAL_FINE, "rows": rows}, f, indent=2)
    print(f"\nsaved -> {RESULTS_DIR / 'multigrid_ablation.json'}")


if __name__ == "__main__":
    main()
