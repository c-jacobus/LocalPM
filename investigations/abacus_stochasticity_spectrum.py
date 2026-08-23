"""Item 2 of the user's ordered plan: replace the scalar real-space noise_std with the proper
stochasticity spectrum P_err(k) = P_hh(k) - P_hm(k)^2/P_mm(k) -- the residual power after the
OPTIMAL linear filter, computed directly from the halo+matter products already on disk
(`bias_layer_products.npz`). A single real-space scalar std collapses this whole spectrum into one
number DOMINATED by the high-k modes (which vastly outnumber low-k ones in a 3D FFT), so low-k data
gets the SAME (over-)inflated noise as high-k data -- directly implicated in the joint-bias chain's
own weak low-k recovery (lowest bin r=0.608-0.699, vs 0.94-0.96 at the 2nd/3rd bins).
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from discodj.core.grids import get_fourier_grid

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_chunked_highres")

RES = 64
BOXSIZE = 2000.0


def compute_stochasticity_spectrum(delta_matter, delta_halo, boxsize, n_bins=16):
    res = delta_matter.shape[0]
    fm = onp.fft.rfftn(delta_matter)
    fh = onp.fft.rfftn(delta_halo)
    grid = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=False, full=False,
                            relative=False, dtype_num=64, with_jax=False)
    kmag = onp.asarray(grid["|k|"])
    norm = res ** 6 / boxsize ** 3  # matches make_log_prior's own Var(delta_hat(k)) convention

    k_edges = onp.linspace(1e-6, kmag.max(), n_bins + 1)
    k_c = onp.zeros(n_bins)
    P_err = onp.full(n_bins, onp.nan)
    P_hh_b = onp.zeros(n_bins)
    P_hm_b = onp.zeros(n_bins)
    P_mm_b = onp.zeros(n_bins)
    n_modes = onp.zeros(n_bins, dtype=int)
    for i in range(n_bins):
        mask = (kmag >= k_edges[i]) & (kmag < k_edges[i + 1]) & (kmag > 0)
        n = int(mask.sum())
        n_modes[i] = n
        if n == 0:
            continue
        k_c[i] = kmag[mask].mean()
        Pmm = onp.mean(onp.abs(fm[mask]) ** 2) / norm
        Pmh = onp.mean((fm[mask] * onp.conj(fh[mask])).real) / norm
        Phh = onp.mean(onp.abs(fh[mask]) ** 2) / norm
        P_hh_b[i], P_hm_b[i], P_mm_b[i] = Phh, Pmh, Pmm
        P_err[i] = max(Phh - Pmh ** 2 / Pmm, 1e-12) if Pmm > 0 else onp.nan
    return k_c, P_err, P_hh_b, P_hm_b, P_mm_b, n_modes


def build_noise_grid(k_c, P_err, boxsize, res):
    """Interpolate the binned P_err(k) onto the full 3D Fourier grid (log-log, flat-extrapolated
    at the edges), mirroring `build_p_target_grid`'s own smooth-function-on-grid convention."""
    valid = onp.isfinite(P_err) & (P_err > 0) & (k_c > 0)
    k_valid, P_valid = k_c[valid], P_err[valid]
    grid = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                            relative=False, dtype_num=64, with_jax=False)
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*grid["k_vecs"])))
    log_kmag = onp.log(onp.clip(kmag, k_valid.min(), k_valid.max()))
    log_P = onp.interp(log_kmag, onp.log(k_valid), onp.log(P_valid))
    P_grid = onp.where(kmag > 0, onp.exp(log_P), onp.inf)
    return jnp.asarray(P_grid)


def main():
    bias = onp.load(CACHE_DIR / "bias_layer_products.npz")
    delta_halo = bias["delta_halo"].astype(onp.float64)
    matter_true = bias["delta_matter_true"].astype(onp.float64)
    b1_ceiling = float(bias["b1_final"])
    noise_std_shot = float(bias["noise_std_shot"])

    k_c, P_err, P_hh, P_hm, P_mm, n_modes = compute_stochasticity_spectrum(
        matter_true, delta_halo, BOXSIZE, n_bins=16)

    r_k = onp.where((P_mm > 0) & (P_hh > 0), P_hm / onp.sqrt(P_mm * P_hh), onp.nan)
    print("=== Stochasticity spectrum P_err(k) = P_hh - P_hm^2/P_mm ===", flush=True)
    print(f"{'k':>8s} {'P_hh':>10s} {'P_hm':>10s} {'P_mm':>10s} {'r_hm':>7s} {'P_err':>10s} "
         f"{'n_modes':>8s}", flush=True)
    for i in range(len(k_c)):
        if n_modes[i] == 0:
            continue
        print(f"{k_c[i]:8.4f} {P_hh[i]:10.3e} {P_hm[i]:10.3e} {P_mm[i]:10.3e} {r_k[i]:7.4f} "
             f"{P_err[i]:10.3e} {n_modes[i]:8d}", flush=True)

    # Compare against the OLD flat real-space scalar noise model, using the CORRECT real-space-
    # variance <-> flat-P(k) relation for i.i.d. white noise: P_white(k) = sigma^2 * dx^3 (the
    # SAME "Var(delta)=P_shot/dx^3" convention already established elsewhere in this project for
    # shot noise -- NOT sqrt(P(k)*norm), which is `Var(delta_hat(k))`'s own inverse relation and
    # answers a different question).
    valid = onp.isfinite(P_err) & (P_err > 0)
    dx = BOXSIZE / RES
    P_white_measured_total_noise = 0.1583 ** 2 * dx ** 3
    P_white_shot_only = noise_std_shot ** 2 * dx ** 3
    mean_P_err = float(onp.average(P_err[valid], weights=n_modes[valid]))
    print(f"\nOLD flat real-space noise, converted to the SAME P(k) units:", flush=True)
    print(f"  measured-total-noise scalar (0.1583) -> P_white={P_white_measured_total_noise:.3e}",
         flush=True)
    print(f"  shot-noise-only scalar ({noise_std_shot:.4f}) -> P_white={P_white_shot_only:.3e}",
         flush=True)
    print(f"  mode-count-weighted mean of the PROPER P_err(k) = {mean_P_err:.3e}", flush=True)
    print(f"\nP_err(k) at low k (k={k_c[valid][0]:.4f}) = {P_err[valid][0]:.3e}  vs high k "
         f"(k={k_c[valid][-1]:.4f}) = {P_err[valid][-1]:.3e}", flush=True)
    print(f"how much too LOOSE was the old flat (measured-total-noise) model, per k: "
         f"low-k factor={P_white_measured_total_noise/P_err[valid][0]:.1f}x  "
         f"high-k factor={P_white_measured_total_noise/P_err[valid][-1]:.1f}x", flush=True)
    print(f"NOTE: P_err(k) here is NOT monotonic and NOT simply 'smaller at low k' -- it declines "
         f"from low k to a mid-range minimum, then RISES to a second, real peak near "
         f"k~0.09-0.10 (close to this resolution's own k_Nyquist=0.1005) before falling off at "
         f"the highest k tested. The flat scalar was too loose at EVERY k tested, but "
         f"MORE SEVERELY so at high k than at low k -- the opposite of a naive "
         f"'low-k is over-penalized by mode-count-weighted averaging' expectation for this specific "
         f"measured spectrum.", flush=True)

    P_err_grid = build_noise_grid(k_c, P_err, BOXSIZE, RES)
    onp.savez(CACHE_DIR / "stochasticity_spectrum.npz",
             P_err_grid=onp.asarray(P_err_grid).astype(onp.float32),
             k_bins=k_c, P_err_bins=P_err, r_hm=r_k)

    result = dict(k_bins=k_c.tolist(), P_err=P_err.tolist(), P_hh=P_hh.tolist(),
                 P_hm=P_hm.tolist(), P_mm=P_mm.tolist(), r_hm=r_k.tolist(),
                 n_modes=n_modes.tolist(), mean_P_err=mean_P_err,
                 P_white_measured_total_noise=P_white_measured_total_noise,
                 P_white_shot_only=P_white_shot_only, noise_std_shot=noise_std_shot)
    with open(RESULTS_DIR / "abacus_stochasticity_spectrum.json", "w") as f:
        json.dump(result, f, indent=2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
    valid_plot = n_modes > 0
    ax1.plot(k_c[valid_plot], P_err[valid_plot], "o-", color="#c1440e",
             label="proper P_err(k) (measured)")
    ax1.axhline(P_white_shot_only, color="gray", lw=0.8, ls="--",
               label=f"flat shot-noise-only scalar, as P(k)")
    ax1.axhline(P_white_measured_total_noise, color="black", lw=0.8, ls=":",
               label=f"flat measured-total-noise scalar, as P(k)")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("k [h/Mpc] (log scale)")
    ax1.set_ylabel(r"$P_{\rm err}(k)$  [(Mpc/h)$^3$]")
    ax1.set_title("Proper P_err(k) vs the old flat scalars (converted to the same P(k) units)")
    ax1.legend(fontsize=8)

    ax2.plot(k_c[valid_plot], r_k[valid_plot], "o-", color="#2a6f97")
    ax2.axhline(1.0, color="black", lw=0.8, ls=":")
    ax2.set_xscale("log")
    ax2.set_xlabel("k [h/Mpc] (log scale)")
    ax2.set_ylabel("r_hm(k) (halo-matter cross-correlation)")
    ax2.set_title("Bias-ceiling scan's own r(k) -- source of the k-dependence")

    fig.tight_layout()
    out_path = RESULTS_DIR / "abacus_stochasticity_spectrum.png"
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    print(f"\nsaved {out_path}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
