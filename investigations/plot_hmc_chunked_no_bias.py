"""Field/slice + spectral-ratio figures for `hmc_chunked_no_bias.py`'s own chain. Works on either
the final result (`chain_final.npz`) or an in-progress checkpoint (`chain_checkpoint.npz`, which
lacks the true/observed fields -- those are re-derived from the SAME setup code if only the
checkpoint is available yet)."""
import sys
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hyppm.diagnostics import power_spectrum, cross_power_spectrum, cross_correlation_coefficient
from whitened_fourier_coords import build_whitening

CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/hmc_chunked_no_bias")
RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")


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
    RES_LOCAL = int(d["RES_LOCAL"]) if "RES_LOCAL" in d else 204
    RES_CORE = int(d["RES_CORE"]) if "RES_CORE" in d else 144
    BUF_CELLS = int(d["BUF_CELLS"]) if "BUF_CELLS" in d else 30
    DX = float(d["DX"]) if "DX" in d else (2000.0 / 576.0)
    boxsize_local = RES_LOCAL * DX

    s_to_delta, delta_to_s, log_prior_whitened = build_whitening(RES_LOCAL, boxsize_local)

    s_current = jnp.asarray(d["s_final"] if "s_final" in d else d["s"])
    delta_ini_recovered = onp.asarray(s_to_delta(s_current))

    have_truth = "delta_ini_true_bare" in d
    if have_truth:
        delta_ini_true = onp.asarray(d["delta_ini_true_bare"])
        delta_final_obs = onp.asarray(d["delta_final_obs"])
        core_mask_3d = onp.asarray(d["core_mask_3d"]).astype(bool)
        # forward(recovered) computed ONCE here, reused by both the late-time slice figure and
        # the late-time spectral figure below (one extra forward pass, ~20s -- cheap relative to
        # the chain itself).
        from hmc_chunked_no_bias import build_forward_model
        m2 = build_forward_model()
        forward2, bare_delta_to_gp_gm2 = m2["forward"], m2["bare_delta_to_gp_gm"]
        gp_rec, gm_rec = bare_delta_to_gp_gm2(jnp.asarray(delta_ini_recovered))
        delta_final_recovered = onp.asarray(forward2(gp_rec, gm_rec))
    else:
        print("WARNING: checkpoint has no truth/observation fields cached -- IC-level slice/"
             "spectral panels only; late-time panels skipped.", flush=True)

    lo, hi = BUF_CELLS, BUF_CELLS + RES_CORE
    z_mid = RES_CORE // 2

    def core_slice(field3d):
        return field3d[lo:hi, lo:hi, lo + z_mid]

    # --- Figure 1: density slices (IC true/recovered; late-time true/recovered-forward if avail) ---
    n_panels = 2 if not have_truth else 2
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
    axes[1].set_title(f"recovered IC (chain, {d['_source']})")
    plt.colorbar(im, ax=axes[1], fraction=0.046)
    for ax in axes:
        ax.set_xlabel("x [cells]"); ax.set_ylabel("y [cells]")
    fig.suptitle("IC density slices, core region, one z-slice")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "hmc_chunked_no_bias_ic_slices.png", dpi=140)
    print(f"saved {RESULTS_DIR / 'hmc_chunked_no_bias_ic_slices.png'}", flush=True)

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
        axes2[1].set_title(f"forward(recovered), {d['_source']}")
        plt.colorbar(im, ax=axes2[1], fraction=0.046)
        for ax in axes2:
            ax.set_xlabel("x [cells]"); ax.set_ylabel("y [cells]")
    else:
        for ax in axes2:
            ax.axis("off")
    fig2.suptitle("Final (late-time) density slices, core region")
    fig2.tight_layout()
    fig2.savefig(RESULTS_DIR / "hmc_chunked_no_bias_latetime_slices.png", dpi=140)
    print(f"saved {RESULTS_DIR / 'hmc_chunked_no_bias_latetime_slices.png'}", flush=True)

    # --- Figure 2: spectral ratios, full local mesh (matching this project's own established
    # convention -- P(k)/r(k) on the local chunk mesh including buffer, not a sub-cube) ---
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
    fig3.suptitle(f"IC-level spectral diagnostics ({d['_source']}, iter={int(d.get('it', -1))+1})")
    fig3.tight_layout()
    fig3.savefig(RESULTS_DIR / "hmc_chunked_no_bias_ic_pk_rk.png", dpi=140)
    print(f"saved {RESULTS_DIR / 'hmc_chunked_no_bias_ic_pk_rk.png'}", flush=True)

    # --- Figure 2b: late-time spectral ratios, same convention ---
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
                   f"iter={int(d.get('it', -1))+1})")
    fig3b.tight_layout()
    fig3b.savefig(RESULTS_DIR / "hmc_chunked_no_bias_latetime_pk_rk.png", dpi=140)
    print(f"saved {RESULTS_DIR / 'hmc_chunked_no_bias_latetime_pk_rk.png'}", flush=True)

    # --- Figure 3: logp trace ---
    if "logps" in d and len(d["logps"]) > 0:
        fig4, ax4 = plt.subplots(figsize=(6, 4))
        ax4.plot(onp.arange(1, len(d["logps"]) + 1), d["logps"], "o-", ms=4)
        ax4.set_xlabel("iteration"); ax4.set_ylabel("log posterior")
        ax4.set_title(f"HMC chain log-posterior trace (accept_rate="
                      f"{float(onp.mean(d['accs'])) if 'accs' in d else float('nan'):.2f})")
        fig4.tight_layout()
        fig4.savefig(RESULTS_DIR / "hmc_chunked_no_bias_logpost_trace.png", dpi=140)
        print(f"saved {RESULTS_DIR / 'hmc_chunked_no_bias_logpost_trace.png'}", flush=True)

    print("DONE", flush=True)


if __name__ == "__main__":
    main()
