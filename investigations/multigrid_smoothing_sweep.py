"""Per the user's explicit follow-up request: test the multigrid V-cycle "with no k-split, as
intended" -- i.e. explore each level's own SMOOTHING WAVELENGTH (the damping `tau`, previously
shared and inherited from `run_no_split`'s own box-fundamental-tuned `critical_damping(cs,k_F)`,
NOT any force-split's `k_split` concept, which doesn't exist here) AS A FUNCTION OF THAT LEVEL'S
OWN SCALE, rather than one value shared by both levels -- this directly tests
`multigrid_hyperbolic.py`'s own recorded leading hypothesis for the negative result: classical
multigrid needs the smoother to preferentially damp HIGH-frequency (near-that-level's-own-Nyquist)
error, not the box's longest mode.

Also combines the lesson from #2 (mixed-resolution-mesh debugging, this session): a too-small
"support"/volume for a coarse-graining operator measurably hurts accuracy (the buffer-width
investigation's own established mechanism -- wider support/buffer decays boundary error). Applied
here to the restriction/prolongation `half_width` (how many fine cells each coarse cell's own
value is built from) -- the "coarse boundary volume" this sweep's second half tests.

Same IC/config/reference machinery as `multigrid_vs_reference.py` (imported, not duplicated) --
SAME fixed 50-fine-pass-per-step budget throughout, so every number here is directly comparable to
the established baselines: plain no-correction = (1-r=0.0463, P_ratio dev=0.391); original
box-fundamental-tau multigrid = (1-r=0.0527, P_ratio dev=0.436).
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ

from hyppm import forcesplit, hyperbolic
from multigrid_hyperbolic import run_multigrid
import multigrid_vs_reference as ref_mod

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")

K_FINE, N_VCYCLES, K_COARSE = 5, 10, 10   # same split as the original (worst-tested) config
K_NYQ_FINE = onp.pi / ref_mod.DX
K_NYQ_COARSE = onp.pi / (ref_mod.DX * ref_mod.FACTOR)


def build_ic():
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
    return cosmo, q, grad_phi_ini, grad_inv_mu2


def main():
    cosmo, q, grad_phi_ini, grad_inv_mu2 = build_ic()
    n_part_tot = q.shape[0]

    print("--- building matched-operator monolithic reference (shared across all configs below) ---")
    pos_mono = ref_mod._monolithic_matched(cosmo, q, grad_phi_ini, grad_inv_mu2)

    print(f"\nK_Nyq_fine={K_NYQ_FINE:.4f}  K_Nyq_coarse={K_NYQ_COARSE:.4f}  "
         f"(box fundamental K_F={ref_mod.K_F:.4f}, {K_NYQ_FINE/ref_mod.K_F:.1f}x smaller than "
         f"K_Nyq_fine -- the ORIGINAL shared tau targeted a MUCH longer wavelength than either "
         f"level's own Nyquist)")

    print("\n=== Part A: smoothing wavelength (tau_fine, tau_coarse) as a function of scale, "
         f"fixed budget (k_fine={K_FINE}, n_vcycles={N_VCYCLES}, k_coarse={K_COARSE}, half_width=8) ===")
    fracs = [0.1, 0.25, 0.5, 1.0, 2.0]
    rows_a = []
    for frac_fine in fracs:
        for frac_coarse in fracs:
            tau_fine = float(hyperbolic.critical_damping(ref_mod.CS, frac_fine * K_NYQ_FINE))
            tau_coarse = float(hyperbolic.critical_damping(ref_mod.CS, frac_coarse * K_NYQ_COARSE))
            out = run_multigrid(cosmo, q, grad_phi_ini, grad_inv_mu2, ref_mod.BOXSIZE, ref_mod.RES_PM,
                                ref_mod.A_INI, ref_mod.A_END, ref_mod.N_P, cs=ref_mod.CS,
                                tau_fine=tau_fine, tau_coarse=tau_coarse, factor=ref_mod.FACTOR,
                                half_width=ref_mod.HALF_WIDTH, k_fine=K_FINE, k_coarse=K_COARSE,
                                n_vcycles_per_step=N_VCYCLES, check_momentum=False)
            pos = onp.asarray(jnp.asarray(out["pos"]).reshape(-1, 3))
            label = f"frac_fine={frac_fine} frac_coarse={frac_coarse}"
            max_1mr, max_pdev = ref_mod._kresolved(pos, pos_mono, n_part_tot, label)
            rows_a.append({"frac_fine": frac_fine, "frac_coarse": frac_coarse,
                          "tau_fine": tau_fine, "tau_coarse": tau_coarse,
                          "max_1mr": max_1mr, "max_pdev": max_pdev})

    best = min(rows_a, key=lambda r: r["max_pdev"])
    print(f"\nbest Part-A config: {best}")
    print(f"baseline for comparison -- plain no-correction: 1-r=0.0463, P_ratio dev=0.391; "
         f"original shared-tau multigrid: 1-r=0.0527, P_ratio dev=0.4359")

    print(f"\n=== Part B: coarse boundary volume (half_width) sweep at the BEST tau combo found "
         f"above (frac_fine={best['frac_fine']}, frac_coarse={best['frac_coarse']}) ===")
    tau_fine_best = best["tau_fine"]
    tau_coarse_best = best["tau_coarse"]
    rows_b = []
    for half_width in [4, 8, 16, 24, 32]:
        out = run_multigrid(cosmo, q, grad_phi_ini, grad_inv_mu2, ref_mod.BOXSIZE, ref_mod.RES_PM,
                            ref_mod.A_INI, ref_mod.A_END, ref_mod.N_P, cs=ref_mod.CS,
                            tau_fine=tau_fine_best, tau_coarse=tau_coarse_best, factor=ref_mod.FACTOR,
                            half_width=half_width, k_fine=K_FINE, k_coarse=K_COARSE,
                            n_vcycles_per_step=N_VCYCLES, check_momentum=False)
        pos = onp.asarray(jnp.asarray(out["pos"]).reshape(-1, 3))
        label = f"half_width={half_width}"
        max_1mr, max_pdev = ref_mod._kresolved(pos, pos_mono, n_part_tot, label)
        rows_b.append({"half_width": half_width, "max_1mr": max_1mr, "max_pdev": max_pdev})

    with open(RESULTS_DIR / "multigrid_smoothing_sweep.json", "w") as f:
        json.dump({"k_nyq_fine": K_NYQ_FINE, "k_nyq_coarse": K_NYQ_COARSE,
                  "part_a_tau_sweep": rows_a, "part_b_halfwidth_sweep": rows_b,
                  "best_part_a": best}, f, indent=2)
    print(f"\nsaved -> {RESULTS_DIR / 'multigrid_smoothing_sweep.json'}")


if __name__ == "__main__":
    main()
