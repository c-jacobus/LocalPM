"""Same figures as `plot_hmc_chunked_no_bias.py`, for the REDONE chain
(`hmc_chunked_no_bias_v2_fixed_whitening.py`, fixed whitening) -- separate output filenames
(`*_v2_fixed_*`) so the ORIGINAL (buggy-whitening) chain's own figures are kept for direct
before/after comparison, not overwritten. Reads `HMC_SEED` the same way the chain script does."""
import os
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hyppm.diagnostics import power_spectrum, cross_correlation_coefficient
from whitened_fourier_coords import build_whitening
from hmc_chunked_no_bias import RES_LOCAL as _RES_LOCAL_DEFAULT, RES_CORE as _RES_CORE_DEFAULT, \
    BUF_CELLS as _BUF_CELLS_DEFAULT, DX as _DX_DEFAULT

SEED = int(os.environ.get("HMC_SEED", "0"))
# seed0's own run predates the HMC_SEED/CACHE_DIR-suffix parameterization -- its cache has no
# "_seed0" suffix. Every later seed (7, etc.) does.
_seed0_dir = Path("/pscratch/sd/c/cjacobus/hyppm_runs/hmc_chunked_no_bias_v2_fixed")
_seeded_dir = Path(f"/pscratch/sd/c/cjacobus/hyppm_runs/hmc_chunked_no_bias_v2_fixed_seed{SEED}")
CACHE_DIR = _seed0_dir if (SEED == 0 and _seed0_dir.exists()) else _seeded_dir
RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")
TAG = f"v2_fixed_seed{SEED}"


def load_state():
    final_path = CACHE_DIR / "chain_final.npz"
    ckpt_path = CACHE_DIR / "chain_checkpoint.npz"
    if final_path.exists():
        d = dict(onp.load(final_path))
        d["_source"] = "final"
        return d
    d = dict(onp.load(ckpt_path))
    d["_source"] = "checkpoint"
    return d


def main():
    d = load_state()
    print(f"loaded chain state from: {d['_source']}", flush=True)
    RES_LOCAL = int(d["RES_LOCAL"]) if "RES_LOCAL" in d else _RES_LOCAL_DEFAULT
    RES_CORE = int(d["RES_CORE"]) if "RES_CORE" in d else _RES_CORE_DEFAULT
    BUF_CELLS = int(d["BUF_CELLS"]) if "BUF_CELLS" in d else _BUF_CELLS_DEFAULT
    DX = float(d["DX"]) if "DX" in d else _DX_DEFAULT
    boxsize_local = RES_LOCAL * DX

    s_to_delta, delta_to_s, log_prior_whitened = build_whitening(RES_LOCAL, boxsize_local)

    s_current = jnp.asarray(d["s_final"] if "s_final" in d else d["s"])
    delta_ini_recovered = onp.asarray(s_to_delta(s_current))

    have_truth = True
    from hmc_chunked_no_bias import build_forward_model
    m2 = build_forward_model()
    forward2, bare_delta_to_gp_gm2 = m2["forward"], m2["bare_delta_to_gp_gm"]
    if "delta_ini_true_bare" in d:
        delta_ini_true = onp.asarray(d["delta_ini_true_bare"])
        delta_final_obs = onp.asarray(d["delta_final_obs"])
        core_mask_3d = onp.asarray(d["core_mask_3d"]).astype(bool)
    else:
        # checkpoint-only (no cached truth/observation fields) -- rebuild them the same way
        # `finalize_hmc_chunked_no_bias.py` does for the ORIGINAL chain, so a preliminary
        # in-progress check can still produce the full comparison.
        print("checkpoint has no truth/observation fields -- rebuilding via build_forward_model()",
             flush=True)
        delta_ini_true = onp.asarray(m2["delta_ini_true_bare"])
        core_mask_3d = onp.asarray(m2["core_mask_3d"])
        gp_true, gm_true = bare_delta_to_gp_gm2(jnp.asarray(delta_ini_true))
        delta_final_obs = onp.asarray(forward2(gp_true, gm_true))
    if have_truth:
        gp_rec, gm_rec = bare_delta_to_gp_gm2(jnp.asarray(delta_ini_recovered))
        delta_final_recovered = onp.asarray(forward2(gp_rec, gm_rec))
    else:
        print("WARNING: no truth/observation fields cached", flush=True)

    lo, hi = BUF_CELLS, BUF_CELLS + RES_CORE
    z_mid = RES_CORE // 2

    def core_slice(field3d):
        return field3d[lo:hi, lo:hi, lo + z_mid]

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.3))
    vmax_ic = onp.percentile(onp.abs(delta_ini_recovered[lo:hi, lo:hi, lo:hi]), 99)
    if have_truth:
        vmax_ic = max(vmax_ic, onp.percentile(onp.abs(delta_ini_true[lo:hi, lo:hi, lo:hi]), 99))
        im = axes[0].imshow(core_slice(delta_ini_true), origin="lower", cmap="RdBu_r",
                            vmin=-vmax_ic, vmax=vmax_ic)
        axes[0].set_title("true IC (real Abacus, bare)")
        plt.colorbar(im, ax=axes[0], fraction=0.046)
    else:
        axes[0].axis("off")
    im = axes[1].imshow(core_slice(delta_ini_recovered), origin="lower", cmap="RdBu_r",
                        vmin=-vmax_ic, vmax=vmax_ic)
    axes[1].set_title(f"recovered IC (chain, {d['_source']}, seed={SEED}, FIXED whitening)")
    plt.colorbar(im, ax=axes[1], fraction=0.046)
    for ax in axes:
        ax.set_xlabel("x [cells]"); ax.set_ylabel("y [cells]")
    fig.suptitle("IC density slices, core region, one z-slice (fixed whitening)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"hmc_chunked_no_bias_{TAG}_ic_slices.png", dpi=140)
    print(f"saved hmc_chunked_no_bias_{TAG}_ic_slices.png", flush=True)

    fig2, axes2 = plt.subplots(1, 2, figsize=(9, 4.3))
    if have_truth:
        vmax_f = max(onp.percentile(onp.abs(delta_final_obs[lo:hi, lo:hi, lo:hi]), 99),
                    onp.percentile(onp.abs(delta_final_recovered[lo:hi, lo:hi, lo:hi]), 99))
        im = axes2[0].imshow(core_slice(delta_final_obs), origin="lower", cmap="RdBu_r",
                             vmin=-vmax_f, vmax=vmax_f)
        axes2[0].set_title("true final density (forward(true IC))")
        plt.colorbar(im, ax=axes2[0], fraction=0.046)
        im = axes2[1].imshow(core_slice(delta_final_recovered), origin="lower", cmap="RdBu_r",
                             vmin=-vmax_f, vmax=vmax_f)
        axes2[1].set_title(f"forward(recovered), {d['_source']}, FIXED whitening")
        plt.colorbar(im, ax=axes2[1], fraction=0.046)
        for ax in axes2:
            ax.set_xlabel("x [cells]"); ax.set_ylabel("y [cells]")
    else:
        for ax in axes2:
            ax.axis("off")
    fig2.suptitle("Final (late-time) density slices, core region (fixed whitening)")
    fig2.tight_layout()
    fig2.savefig(RESULTS_DIR / f"hmc_chunked_no_bias_{TAG}_latetime_slices.png", dpi=140)
    print(f"saved hmc_chunked_no_bias_{TAG}_latetime_slices.png", flush=True)

    n_bins = RES_LOCAL // 4
    fig3, axes3 = plt.subplots(1, 2, figsize=(10, 4.3))
    if have_truth:
        k, p_true, _ = power_spectrum(delta_ini_true, boxsize_local, n_bins=n_bins)
        _, p_rec, _ = power_spectrum(delta_ini_recovered, boxsize_local, n_bins=n_bins)
        r_k, _, _ = cross_correlation_coefficient(delta_ini_true, delta_ini_recovered, boxsize_local,
                                                   n_bins=n_bins)
        axes3[0].loglog(k, p_true, "k-", label="true")
        axes3[0].loglog(k, p_rec, "r--", label="recovered")
        axes3[0].set_xlabel("k [h/Mpc]"); axes3[0].set_ylabel("P(k)")
        axes3[0].legend(); axes3[0].set_title("IC power spectrum")
        axes3[1].semilogx(k, r_k, "b-o", ms=3)
        axes3[1].axhline(1.0, color="gray", ls=":")
        axes3[1].set_xlabel("k [h/Mpc]"); axes3[1].set_ylabel("r(k)")
        axes3[1].set_ylim(-0.2, 1.05)
        axes3[1].set_title("IC cross-correlation r(k)")
    else:
        for ax in axes3:
            ax.axis("off")
    fig3.suptitle(f"IC-level spectral diagnostics ({d['_source']}, iter={int(d.get('it', -1))+1}, "
                 f"seed={SEED}, FIXED whitening)")
    fig3.tight_layout()
    fig3.savefig(RESULTS_DIR / f"hmc_chunked_no_bias_{TAG}_ic_pk_rk.png", dpi=140)
    print(f"saved hmc_chunked_no_bias_{TAG}_ic_pk_rk.png", flush=True)

    fig3b, axes3b = plt.subplots(1, 2, figsize=(10, 4.3))
    if have_truth:
        k2, p_true_f, _ = power_spectrum(delta_final_obs, boxsize_local, n_bins=n_bins)
        _, p_rec_f, _ = power_spectrum(delta_final_recovered, boxsize_local, n_bins=n_bins)
        r_k_f, _, _ = cross_correlation_coefficient(delta_final_obs, delta_final_recovered,
                                                     boxsize_local, n_bins=n_bins)
        axes3b[0].loglog(k2, p_true_f, "k-", label="true (forward(true IC))")
        axes3b[0].loglog(k2, p_rec_f, "r--", label="forward(recovered)")
        axes3b[0].set_xlabel("k [h/Mpc]"); axes3b[0].set_ylabel("P(k)")
        axes3b[0].legend(); axes3b[0].set_title("Late-time power spectrum")
        axes3b[1].semilogx(k2, r_k_f, "b-o", ms=3)
        axes3b[1].axhline(1.0, color="gray", ls=":")
        axes3b[1].set_xlabel("k [h/Mpc]"); axes3b[1].set_ylabel("r(k)")
        axes3b[1].set_ylim(-0.2, 1.05)
        axes3b[1].set_title("Late-time cross-correlation r(k)")
    else:
        for ax in axes3b:
            ax.axis("off")
    fig3b.suptitle(f"Late-time spectral diagnostics ({d['_source']}, "
                   f"iter={int(d.get('it', -1))+1}, seed={SEED}, FIXED whitening)")
    fig3b.tight_layout()
    fig3b.savefig(RESULTS_DIR / f"hmc_chunked_no_bias_{TAG}_latetime_pk_rk.png", dpi=140)
    print(f"saved hmc_chunked_no_bias_{TAG}_latetime_pk_rk.png", flush=True)

    if "logps" in d and len(d["logps"]) > 0:
        fig4, ax4 = plt.subplots(figsize=(6, 4))
        ax4.plot(onp.arange(1, len(d["logps"]) + 1), d["logps"], "o-", ms=4)
        ax4.set_xlabel("iteration"); ax4.set_ylabel("log posterior")
        ax4.set_title(f"HMC chain log-posterior trace, seed={SEED}, FIXED whitening (accept_rate="
                      f"{float(onp.mean(d['accs'])) if 'accs' in d else float('nan'):.2f})")
        fig4.tight_layout()
        fig4.savefig(RESULTS_DIR / f"hmc_chunked_no_bias_{TAG}_logpost_trace.png", dpi=140)
        print(f"saved hmc_chunked_no_bias_{TAG}_logpost_trace.png", flush=True)

    print("DONE", flush=True)


if __name__ == "__main__":
    main()
