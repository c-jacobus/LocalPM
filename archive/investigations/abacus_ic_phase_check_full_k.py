"""Direct test of the user's hypothesis ("IC generation or transfer mechanisms may contribute
[to the r(k) decline] systematically... it seems unlikely that P(k) can be so solid while r(k)
lags to this degree"): does a phase-level (r(k)) mismatch between our own `fft_2lpt`-derived
displacement and Abacus's OWN REAL displacement field (`ic_disp_N576.asdf`) already exist AT THE
IC LEVEL, before any dynamics -- extended to the FULL k range up to this grid's own native
Nyquist, not just the k<0.1/k<0.3/k<=k_Nyq/2 aggregate bins `abacus_ic_compare.py` already
checked (which found 1-r~5e-12 at k<0.1, machine precision).

If r(k) stays ~1 all the way to k_Nyq here, the IC/psi_1 stage is clean and the later decline must
be introduced downstream (2LPT S2 term, super-box Fourier-upsampling, or the dynamics/force-solve
itself). If r(k) already declines HERE, that is direct, dynamics-free evidence of an IC-generation/
transfer-function phase inconsistency -- exactly the mechanism the user is asking about.

Also checks: Abacus's own header confirms `ZD_qPLT=0` (PLT lattice correction NOT applied for this
box) -- so a PLT mismatch is not actually in play for `ph000`; this test doesn't assume that answer,
it just measures the real r(k)/P_ratio(k) directly, per-k-bin, log-spaced, full range.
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

import abacusnbody.data.asdf as abasdf  # noqa: F401 -- registers the blosc ASDF compressor plugin
import asdf

from discodj.core.grids import get_fourier_grid

from hyppm.ic.local_2lpt import fft_2lpt

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")
IC_DIR = "/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/ic/AbacusSummit_base_c000_ph000"
DENS_PATH = f"{IC_DIR}/ic_dens_N576.asdf"
DISP_PATH = f"{IC_DIR}/ic_disp_N576.asdf"


def load_abacus_ic():
    with asdf.open(DENS_PATH, lazy_load=False) as af:
        density = onp.asarray(af.tree["data"]["density"], dtype=onp.float64)
        header = dict(af.tree["header"])
    with asdf.open(DISP_PATH, lazy_load=False) as af:
        disp = onp.asarray(af.tree["data"]["displacements"], dtype=onp.float64)
    return density, disp, header


def binned_r_and_ratio(P_a, P_b, cross, kmag, k_edges):
    n_bins = len(k_edges) - 1
    k_c = onp.zeros(n_bins)
    r_k = onp.full(n_bins, onp.nan)
    P_ratio = onp.full(n_bins, onp.nan)
    n_modes = onp.zeros(n_bins, dtype=int)
    flat_k = kmag.ravel()
    flat_a = P_a.ravel()
    flat_b = P_b.ravel()
    flat_c = cross.ravel()
    for i in range(n_bins):
        lo, hi = k_edges[i], k_edges[i + 1]
        mask = (flat_k >= lo) & (flat_k < hi)
        n = int(mask.sum())
        n_modes[i] = n
        if n == 0:
            k_c[i] = 0.5 * (lo + hi)
            continue
        k_c[i] = flat_k[mask].mean()
        Pa = flat_a[mask].mean()
        Pb = flat_b[mask].mean()
        C = flat_c[mask].mean().real
        if Pa > 0 and Pb > 0:
            r_k[i] = C / onp.sqrt(Pa * Pb)
            P_ratio[i] = Pa / Pb
    return k_c, r_k, P_ratio, n_modes


def main():
    t0 = time.time()
    print("=== Loading Abacus's own real IC density + displacement (N=576) ===", flush=True)
    density, disp_abacus, header = load_abacus_ic()
    boxsize = float(header["BoxSize"])
    res = density.shape[0]
    print(f"density shape={density.shape}  disp shape={disp_abacus.shape}", flush=True)
    print(f"BoxSize={boxsize}  InitialRedshift={header['InitialRedshift']}  "
         f"ZD_qPLT={header.get('ZD_qPLT')}  ZD_qPLT_rescale={header.get('ZD_qPLT_rescale')}",
         flush=True)

    print("\n=== Computing psi_1 (+psi_2_ex) from Abacus's OWN density via fft_2lpt ===", flush=True)
    delta_ini = jnp.asarray(density)
    psi_1, psi_2_ex = fft_2lpt(delta_ini, boxsize, aliased=True)
    psi_1 = onp.asarray(psi_1)
    psi_2_ex = onp.asarray(psi_2_ex)
    psi_total = psi_1 + psi_2_ex
    print(f"psi_1 std={psi_1.std():.4f}  psi_2_ex std={psi_2_ex.std():.4f}  "
         f"psi_total std={psi_total.std():.4f}  (abacus disp std={disp_abacus.std():.4f})",
         flush=True)

    k_vecs = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=True)["k_vecs"]
    kmag = onp.sqrt(sum(onp.asarray(k) ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    k_nyq = onp.pi * res / boxsize
    k_fund = 2 * onp.pi / boxsize
    print(f"\nres={res} boxsize={boxsize} dx={boxsize / res:.4f} k_F={k_fund:.4f} "
         f"k_Nyq={k_nyq:.4f}", flush=True)

    # log-spaced bins from just above k_F to k_Nyq, per standing log-k plotting instruction
    k_edges = onp.logspace(onp.log10(k_fund * 0.8), onp.log10(k_nyq * 1.001), 60)

    results = {}
    for label, mine in [("psi_1 (ZA only)", psi_1), ("psi_1+psi_2_ex (full 2LPT)", psi_total)]:
        f_mine = [onp.fft.rfftn(mine[..., ax]) for ax in range(3)]
        f_abacus = [onp.fft.rfftn(disp_abacus[..., ax]) for ax in range(3)]
        P_mine = sum(onp.abs(f) ** 2 for f in f_mine)
        P_abacus = sum(onp.abs(f) ** 2 for f in f_abacus)
        cross = sum(f_mine[ax] * onp.conj(f_abacus[ax]) for ax in range(3))

        k_c, r_k, P_ratio, n_modes = binned_r_and_ratio(P_mine, P_abacus, cross, kmag, k_edges)
        results[label] = dict(k=k_c, r_k=r_k, P_ratio=P_ratio, n_modes=n_modes)

        print(f"\n--- {label} vs Abacus's own REAL displacement field, full k range ---",
             flush=True)
        print(f"{'k':>9s} {'r(k)':>9s} {'P_ratio':>9s} {'n_modes':>9s}", flush=True)
        for kk, rr, pp, nn in zip(k_c, r_k, P_ratio, n_modes):
            if nn == 0:
                continue
            flag = "  <-- 1% off" if onp.isfinite(rr) and abs(rr - 1) > 0.01 else ""
            print(f"{kk:9.4f} {rr:9.5f} {pp:9.4f} {nn:9d}{flag}", flush=True)

        valid = n_modes > 0
        first_decline = None
        for kk, rr in zip(k_c[valid], r_k[valid]):
            if onp.isfinite(rr) and rr < 0.99:
                first_decline = kk
                break
        print(f"  first k where r(k)<0.99: "
             f"{first_decline if first_decline is not None else 'never (clean to k_Nyq)'}",
             flush=True)
        print(f"  first k where r(k)<0.90: ", end="", flush=True)
        fk90 = None
        for kk, rr in zip(k_c[valid], r_k[valid]):
            if onp.isfinite(rr) and rr < 0.90:
                fk90 = kk
                break
        print(fk90 if fk90 is not None else "never (clean to k_Nyq)", flush=True)

    # --- Figure: log-k, full range to k_Nyq ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 9), sharex=True)
    colors = {"psi_1 (ZA only)": "#2a6f97", "psi_1+psi_2_ex (full 2LPT)": "#c1440e"}
    for label, r in results.items():
        valid = r["n_modes"] > 0
        ax1.plot(r["k"][valid], r["P_ratio"][valid], "o-", ms=3, lw=1, color=colors[label],
                 label=label)
        ax2.plot(r["k"][valid], r["r_k"][valid], "o-", ms=3, lw=1, color=colors[label],
                 label=label)
    ax1.axhline(1.0, color="black", lw=0.8, ls=":")
    ax1.axhspan(0.99, 1.01, color="gray", alpha=0.15)
    ax1.set_xscale("log")
    ax1.set_ylabel(r"$P_{\rm mine}/P_{\rm Abacus\ real\ IC}$")
    ax1.set_title(f"IC-level (no dynamics) check vs Abacus's REAL displacement field, N={res}, "
                 f"BoxSize={boxsize:.0f} Mpc/h")
    ax1.legend(fontsize=9)

    ax2.axhline(1.0, color="black", lw=0.8, ls=":")
    ax2.axhspan(0.99, 1.01, color="gray", alpha=0.15, label="1% target band")
    ax2.axvline(k_nyq, color="gray", lw=0.8, ls="-.", label=r"$k_{\rm Nyq}$")
    ax2.set_xscale("log")
    ax2.set_xlabel("k [h/Mpc] (log scale)")
    ax2.set_ylabel(r"$r(k)$")
    ax2.set_title("r(k) vs Abacus's REAL displacement field -- IC level, no dynamics")
    ax2.legend(fontsize=9)
    ax2.set_ylim(-0.1, 1.05)

    fig.tight_layout()
    out_path = RESULTS_DIR / "abacus_ic_phase_check_full_k.png"
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    print(f"\nsaved {out_path}", flush=True)

    print(f"\ntotal wall time: {time.time() - t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
