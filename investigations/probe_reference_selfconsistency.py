"""Self-consistency check: run DISCO-DJ's OWN unsplit-FFT reference BullFrog twice, at two
different N_p, and compare them to EACH OTHER (no hyppm involved at all). If the reference
disagrees with itself at high k by a similar amount to how our split-force result disagrees with
the reference, that's strong evidence the residual mismatch is intrinsic chaotic/discreteness
divergence between any two slightly-different N-body integrations at small scales/z=0 -- not an
accuracy defect specific to the split-force scheme.
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter

from hyppm import driver, diagnostics

RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/ksplit_probe")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RES = 256
BOXSIZE = 1000.0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
RES_PM = 192
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)
SEED = 0


def main():
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables()
            .with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=False)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
    n_part_tot = RES ** 3

    results = {}
    for n_p in [6, 10, 20]:
        print(f"=== DISCO-DJ reference, N_p={n_p} ===")
        X_final, P_final, a_final = dj.run_nbody(
            a_ini=A_INI, a_end=A_END, n_steps=n_p, time_var="D", stepper="bullfrog", method="pm",
            res_pm=RES_PM, antialias=0, grad_kernel_order=4, laplace_kernel_order=0, worder=2,
            deconvolve=False, nlpt_order_ics=2, exact_growth=True, convert_to_numpy=False)
        pos = jnp.asarray(X_final).reshape(-1, 3)
        mesh0 = jnp.zeros((RES,) * 3, dtype=jnp.float64)
        delta = onp.asarray(scatter(mesh0, pos, n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2))
        results[n_p] = delta

    pairs = [(6, 10), (6, 20), (10, 20)]
    summary = {}
    for a, b in pairs:
        k_r, r_k, n_modes_r = diagnostics.cross_correlation_coefficient(results[a], results[b], BOXSIZE)
        k_t, p_a, n_modes_t = diagnostics.power_spectrum(results[a], BOXSIZE)
        _, p_b, _ = diagnostics.power_spectrum(results[b], BOXSIZE)
        with onp.errstate(divide="ignore", invalid="ignore"):
            t_k = p_a / p_b
        entry = {}
        for kt in [0.1, 0.3, 0.5, 0.75, 1.0]:
            mask_r = (n_modes_r > 0) & (k_r <= kt)
            mask_t = (n_modes_t > 0) & (k_t <= kt)
            entry[f"k<{kt}"] = {
                "max_1-r(k)": float(onp.max(1 - r_k[mask_r])) if onp.any(mask_r) else None,
                "max_|P_ratio-1|": float(onp.max(onp.abs(t_k[mask_t] - 1))) if onp.any(mask_t) else None,
            }
        summary[f"Np{a}_vs_Np{b}"] = entry
        print(f"--- N_p={a} vs N_p={b} (both DISCO-DJ reference, no hyppm) ---")
        for k, v in entry.items():
            print(f"  {k}: max_1-r(k)={v['max_1-r(k)']:.5f}  max_|P_ratio-1|={v['max_|P_ratio-1|']:.5f}")

    with open(RESULTS_DIR / "reference_selfconsistency.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
