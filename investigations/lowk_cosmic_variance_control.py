"""Decisive control for the "P_ratio~0.6 at the lowest k" seen in `abacus_tiled_pk_comparison.png`
-- per direct user request to fix this to sub-5% everywhere. Before treating it as an architecture
defect to chase, test the much simpler explanation this project's own standing rules already flag
repeatedly: our tiled result and Abacus's own real box are TWO INDEPENDENT, UNMATCHED-PHASE
realizations of the same target power spectrum (unlike every other low-k comparison this project
has done, which always compared our own result against a reference sharing the SAME phases). At
the very lowest k (few Fourier modes per bin, BOXSIZE=1000 Mpc/h means k_fundamental=0.00628), a
plain cosmic-variance argument (FKP: relative P(k) error ~ sqrt(2/N_modes)) predicts O(50-100%)
scatter between any two independent realizations, entirely independent of whether either
forward model is accurate.

Direct test: generate TWO independent linear Gaussian density fields (different seeds, ZERO
dynamics, zero architecture involved at all) at the exact same RES=512/BOXSIZE=1000/Abacus
cosmology as the tiled comparison, and run the identical P(k) ratio + binning
(`hyppm.diagnostics._k_bins`/`_bin_radially`, n_bins=40) used in `abacus_tiled_assemble_compare.
py`. If this reproduces a comparably large, comparably SMOOTH (not point-to-point-random) low-k
depression with no dynamics or architecture involved at all, that is decisive: the low-k behavior
in the real comparison is (at least predominantly) cosmic variance from phase mismatch, not
something a code/architecture fix can close -- no single-box comparison against an independent
realization can be pushed below this floor; it can only be reduced by averaging over many
realizations, which is a different kind of validation than what this figure shows.
"""
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from discodj import DiscoDJ
from hyppm.diagnostics import _k_bins, _bin_radially

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "p_suite"

BOXSIZE = 1000.0
RES = 512
COSMO_KWARGS = dict(Omega_c=0.26589017566477285, Omega_b=0.049301692328524445, h=0.6736,
                   n_s=0.9649, sigma8=0.8079)   # Abacus's own real cosmology, matching
                                                # abacus_tiled_extract.py exactly


def build_linear_delta(seed):
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = dj.with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu")
    dj = dj.with_ics(white_noise_space="real", seed=seed, convert_to_numpy=True)
    phi = jnp.fft.irfftn(dj._ics["fphi"])
    delta = onp.asarray(dj.get_delta_from_phi(phi))
    return delta


def power_binned(delta, n_bins=None):
    shape = delta.shape
    if n_bins is None:
        n_bins = shape[0] // 2   # fine bins -- resolve k as finely as the mesh allows
    delta_k = onp.fft.rfftn(delta)
    power = onp.abs(delta_k) ** 2 * (BOXSIZE ** 3) / (RES ** 6)
    kmag, bin_edges = _k_bins(shape, BOXSIZE, n_bins=n_bins)
    centers, p_binned, n_modes = _bin_radially(power, kmag, bin_edges)
    return centers, p_binned, n_modes


def load_abacus_kavg():
    from astropy.table import Table
    from abacus_forward_model_compare import POWER_DIR
    t = Table.read(f"{POWER_DIR}/pack9/power_nfft2048.csv", format="ascii.ecsv")
    kavg = onp.asarray(t["kavg"], dtype=onp.float64)
    valid = ~onp.isnan(kavg) & (kavg > 0)
    return kavg[valid]


def main():
    t0 = time.time()
    print("=== building two INDEPENDENT linear Gaussian fields, zero dynamics, "
         "SAME target P(k)/cosmology/resolution/boxsize as the Abacus comparison ===", flush=True)
    delta_1 = build_linear_delta(seed=1001)
    delta_2 = build_linear_delta(seed=2002)
    print(f"... built both, {time.time()-t0:.1f}s", flush=True)

    k1, p1, n1 = power_binned(delta_1)   # fine binning, n_bins=RES//2=256
    k2, p2, n2 = power_binned(delta_2)
    valid1 = n1 > 0
    valid2 = n2 > 0

    kavg_abacus = load_abacus_kavg()
    kavg_abacus = kavg_abacus[kavg_abacus <= k1[valid1].max()]
    p1_interp = onp.interp(kavg_abacus, k1[valid1], p1[valid1])
    p2_interp = onp.interp(kavg_abacus, k2[valid2], p2[valid2])
    n1_interp = onp.interp(kavg_abacus, k1[valid1], n1[valid1])   # approx mode count at that k
    ratio = p2_interp / p1_interp
    k = kavg_abacus
    n_modes = n1_interp

    print("\n=== pure cosmic-variance control: P_ratio between two INDEPENDENT Gaussian draws "
         "of the SAME power spectrum (no dynamics, no architecture), evaluated at ABACUS'S OWN "
         "real kavg grid for a true apples-to-apples comparison ===", flush=True)
    print(f"{'k':>8}  {'n_modes':>8}  {'ratio':>8}  {'FKP pred. rel.err':>18}", flush=True)
    fkp_pred = []
    for ki, ri, ni in zip(k[:15], ratio[:15], n_modes[:15]):
        pred = float(onp.sqrt(2.0 / max(ni, 1)))
        fkp_pred.append(pred)
        print(f"{ki:8.5f}  {ni:8.0f}  {ri:8.4f}  {pred*100:16.1f}%", flush=True)

    import json
    with open(RESULTS_DIR / "lowk_cosmic_variance_control.json", "w") as f:
        json.dump({
            "note": "two independent linear Gaussian draws of the SAME target P(k), zero "
                   "dynamics -- tests whether cosmic variance alone explains the low-k P_ratio "
                   "behavior seen when comparing our tiled result to real (unmatched-phase) "
                   "Abacus data",
            "k": k.tolist(), "ratio": ratio.tolist(), "n_modes": n_modes.tolist(),
            "k_fundamental": float(2 * onp.pi / BOXSIZE),
        }, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    ax = axes[0]
    ax.semilogx(k, ratio, "o-", ms=3, color="tab:purple",
               label="P_ratio: two independent Gaussian draws\n(zero dynamics, zero architecture)")
    ax.axhline(1.0, color="black", ls=":", lw=1)
    ax.axvline(2 * onp.pi / BOXSIZE, color="gray", ls="--", lw=1, label="k_fundamental")
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("P_ratio")
    ax.set_title("Pure sample-variance control:\nsame target P(k), independent phases, NO dynamics")
    ax.legend(fontsize=8)
    ax.set_ylim(0.3, 1.7)

    ax = axes[1]
    ax.loglog(k[:20], n_modes[:20], "o-", ms=4, label="N_modes per bin (fine binning, "
             "interpolated onto Abacus's own kavg)")
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("N_modes")
    ax.set_title("Mode count at low k\n(few modes -> large FKP sample variance)")
    ax.legend(fontsize=8)

    outpath = RESULTS_DIR / "lowk_cosmic_variance_control.png"
    fig.savefig(outpath, dpi=150)
    print(f"\nSaved {outpath}", flush=True)
    print(f"total wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
