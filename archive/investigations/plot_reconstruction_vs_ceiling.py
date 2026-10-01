"""Item 4 of the user's ordered plan: every reconstruction r(k) should be quoted against the
forward model's OWN ceiling at the same configuration, not against 1.0 -- that comparison tells
you whether the sampler has anything left to give. The ceiling (forward(delta_true) vs the real
Abacus matter field, i.e. the model evaluated at the EXACT true ICs with zero inference error) was
already computed as a byproduct of `abacus_transfer_function_calibration.py`'s own sanity check
(`r_before`), at the reconstruction's own RES=64/BOX=2000/N_p=4 configuration -- reused directly
here, not recomputed.
"""
import json
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")


def main():
    with open(RESULTS_DIR / "abacus_transfer_function_calibration.json") as f:
        tk = json.load(f)
    with open(RESULTS_DIR / "abacus_joint_param_posterior.json") as f:
        recon = json.load(f)
    with open(RESULTS_DIR / "abacus_joint_bias_inference_measured_noise.json") as f:
        recon_measured_noise = json.load(f)

    # Ceiling r(k): forward(delta_true) vs real matter_true, computed at the T(k) script's own
    # 16-bin convention -- recompute here directly from the cached fields for a clean, independent
    # k-binning matched to the reconstruction's own 12-bin convention, rather than reusing the
    # printed 16-bin table verbatim.
    from hyppm.diagnostics import cross_correlation_coefficient, power_spectrum
    chain = onp.load("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_chunked_highres/"
                     "ic_recovery_no_bias_real_matter_chain.npz")
    matter_true = chain["matter_true"].astype(onp.float64)

    from hyppm.inference import sampler_premise_forward as spf
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from abacus_ic_recovery_test import patch_abacus_cosmology
    patch_abacus_cosmology()
    forward = spf.get_forward(64, 2000.0, 4)
    delta_true = jnp.asarray(chain["delta_true"].astype(onp.float64))
    pred_at_truth = onp.asarray(forward(delta_true))

    k_ceiling, r_ceiling, _ = cross_correlation_coefficient(pred_at_truth, matter_true, 2000.0,
                                                             n_bins=12)

    k_recon = onp.asarray(recon["k_late"])
    r_recon = onp.asarray(recon["r_late"])
    k_recon_mn = onp.asarray(recon_measured_noise["k_late"])
    r_recon_mn = onp.asarray(recon_measured_noise["r_late"])

    fig, ax = plt.subplots(figsize=(9, 6))
    valid_c = k_ceiling > 0
    ax.plot(k_ceiling[valid_c], r_ceiling[valid_c], "--", color="black", lw=2,
           label="forward-model CEILING (forward(true IC) vs true matter, zero inference error)")
    ax.plot(k_recon_mn[k_recon_mn > 0], r_recon_mn[k_recon_mn > 0], "o-", color="#2a6f97",
           label="reconstruction: measured-noise, fixed b1")
    ax.plot(k_recon[k_recon > 0], r_recon[k_recon > 0], "s-", color="#c1440e",
           label="reconstruction: joint (b1, noise_std) posterior, chain 2")
    ax.axhline(1.0, color="gray", lw=0.6, ls=":")
    ax.axhspan(0.99, 1.01, color="gray", alpha=0.08)
    ax.set_xscale("log")
    ax.set_xlabel("k [h/Mpc] (log scale)")
    ax.set_ylabel("r(k), late-time, vs real Abacus matter field")
    ax.set_title("Reconstruction vs its own forward-model ceiling (RES=64, BOX=2000, N_p=4)")
    ax.legend(fontsize=9, loc="lower left")
    ax.set_ylim(-0.05, 1.05)

    fig.tight_layout()
    out_path = RESULTS_DIR / "reconstruction_vs_ceiling.png"
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    print(f"saved {out_path}", flush=True)

    print(f"\n{'k':>8s} {'r_ceiling':>10s} {'r_recon(measured-noise)':>24s} "
         f"{'r_recon(joint-b1)':>18s}", flush=True)
    for i in range(len(k_ceiling)):
        if not valid_c[i]:
            continue
        rm = onp.interp(k_ceiling[i], k_recon_mn[k_recon_mn > 0], r_recon_mn[k_recon_mn > 0])
        rj = onp.interp(k_ceiling[i], k_recon[k_recon > 0], r_recon[k_recon > 0])
        frac_mn = rm / r_ceiling[i] if r_ceiling[i] != 0 else onp.nan
        frac_j = rj / r_ceiling[i] if r_ceiling[i] != 0 else onp.nan
        print(f"{k_ceiling[i]:8.4f} {r_ceiling[i]:10.4f} {rm:14.4f} ({frac_mn*100:5.1f}% of ceiling) "
             f"{rj:8.4f} ({frac_j*100:5.1f}% of ceiling)", flush=True)

    print("DONE", flush=True)


if __name__ == "__main__":
    main()
