"""Follow-up to multigrid_smoothing_sweep.py: that sweep tied tau to a FRACTION OF EACH LEVEL'S
OWN NYQUIST and found a clear, monotonic, mechanistically-explained result -- EVERY tested value
(frac>=0.1) was far WORSE than the established baselines (plain no-correction 0.39, original
box-fundamental-tau multigrid 0.44), worsening monotonically as frac grew. Mechanism: for a fixed
tau, modes with k > tau/(2cs) are UNDERDAMPED (k-independent decay rate tau/2); modes with
k < tau/(2cs) are OVERDAMPED, decaying at ~(cs*k)^2/tau -- SLOWER as tau grows. Tying tau to a
sizeable fraction of a level's own Nyquist pushes the underdamped/overdamped boundary AT OR ABOVE
that level's entire resolvable spectrum, making EVERYTHING on that mesh overdamped and relaxing
far too slowly within the few substeps a V-cycle actually spends there. The clear trend (weaker
damping -> better, within that sweep) points toward the scale the ORIGINAL working config already
used (tau tied to the BOX FUNDAMENTAL k_F, 48x below k_Nyq_fine) being much closer to right. This
script re-centers the sweep on k_F instead of each level's own Nyquist, including tau=0 (fully
undamped) as an edge case, to find the genuine optimum before concluding either way.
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

    print(f"\nre-centered sweep: tau = critical_damping(cs, mult * K_F), K_F={ref_mod.K_F:.5f} "
         f"(box fundamental -- what the ORIGINAL working multigrid config, and run_no_split "
         f"itself, both already use at mult=1)")
    mults = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    rows = []
    for mult_fine in mults:
        for mult_coarse in mults:
            tau_fine = float(hyperbolic.critical_damping(ref_mod.CS, mult_fine * ref_mod.K_F))
            tau_coarse = float(hyperbolic.critical_damping(ref_mod.CS, mult_coarse * ref_mod.K_F))
            out = run_multigrid(cosmo, q, grad_phi_ini, grad_inv_mu2, ref_mod.BOXSIZE, ref_mod.RES_PM,
                                ref_mod.A_INI, ref_mod.A_END, ref_mod.N_P, cs=ref_mod.CS,
                                tau_fine=tau_fine, tau_coarse=tau_coarse, factor=ref_mod.FACTOR,
                                half_width=ref_mod.HALF_WIDTH, k_fine=K_FINE, k_coarse=K_COARSE,
                                n_vcycles_per_step=N_VCYCLES, check_momentum=False)
            pos = onp.asarray(jnp.asarray(out["pos"]).reshape(-1, 3))
            label = f"mult_fine={mult_fine} mult_coarse={mult_coarse}"
            max_1mr, max_pdev = ref_mod._kresolved(pos, pos_mono, n_part_tot, label)
            rows.append({"mult_fine": mult_fine, "mult_coarse": mult_coarse,
                        "tau_fine": tau_fine, "tau_coarse": tau_coarse,
                        "max_1mr": max_1mr, "max_pdev": max_pdev})

    best = min(rows, key=lambda r: r["max_pdev"])
    print(f"\nbest config: {best}")
    print("baselines -- plain no-correction: 1-r=0.0463, P_ratio dev=0.391; "
         "original shared-tau (mult=1,1) multigrid: 1-r=0.0527, P_ratio dev=0.4359")

    with open(RESULTS_DIR / "multigrid_smoothing_sweep2.json", "w") as f:
        json.dump({"k_f": ref_mod.K_F, "rows": rows, "best": best}, f, indent=2)
    print(f"\nsaved -> {RESULTS_DIR / 'multigrid_smoothing_sweep2.json'}")


if __name__ == "__main__":
    main()
