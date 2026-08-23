"""Adds a bare-2LPT baseline (no N-body dynamics at all -- just the initial-conditions-level 2nd
order Lagrangian perturbation theory prediction evaluated at a=1) to the tiled-lightcone P(k)/r(k)
comparison, per explicit user request: "make a new figure showing the P(k) and r(k) relative to an
additional 2LPT baseline vs the target DISCO-DJ."

This contextualizes the tiled architecture's own accuracy: if 2LPT-vs-target error is much LARGER
than tiled-vs-target error, that shows the 6-step BullFrog dynamics (even chunked/tiled) is adding
real nonlinear information beyond the IC-level approximation; if comparable, the tiled architecture
isn't buying much over bare 2LPT. Cheap and fast -- no dynamics, no GPU needed, just crop the SAME
core kernels already used for the periodic-ablation/spectral-reference baselines and evaluate the
2LPT displacement directly.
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
from discodj.core.scatter_and_gather import scatter
from hyppm import forcesplit

from fast_diagnostics import power_spectrum_fast, cross_correlation_coefficient_fast
from lightcone_512_tiled_periodic_and_spectral import _crop_core, BOXSIZE_CORE, COSMO_KWARGS
from lightcone_512_tiled_extract import A_INI, CACHE_DIR

RES = 512
K_NYQ = onp.pi * RES / BOXSIZE_CORE
K_HALF_NYQ = K_NYQ / 2

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TILED_SUFFIX = "_sw10"  # the promoted, fixed tiled result


def scatter_to_mesh(pos, boxsize=BOXSIZE_CORE, res=RES):
    pos = jnp.asarray(pos, dtype=jnp.float64)
    n_part = pos.shape[0]
    mesh0 = jnp.zeros((res,) * 3, dtype=jnp.float64)
    return onp.asarray(scatter(mesh0, pos, n_part, res, boxsize, dtype_num=64, worder=2,
                               chunk_size=None))


def build_2lpt_baseline():
    t0 = time.time()
    q_core, gp_core, gm_core = _crop_core()
    n_part = q_core.shape[0]
    print(f"... core kernels ready, n_part={n_part}, {time.time()-t0:.1f}s", flush=True)

    cosmo = DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_CORE, cosmo=COSMO_KWARGS,
                    precision="double").with_timetables().cosmo
    D1 = float(forcesplit.growth_D(cosmo, 1.0))
    E1 = float(forcesplit.growth_E(cosmo, 1.0))
    print(f"... D(a=1)={D1:.6f} (should be exactly 1.0), E(a=1)={E1:.6f}", flush=True)

    x_2lpt = q_core + D1 * gp_core + E1 * gm_core
    delta_2lpt = scatter_to_mesh(x_2lpt)
    print(f"... 2LPT baseline built + scattered, {time.time()-t0:.1f}s total", flush=True)
    return delta_2lpt


def load_tiled_owned():
    from lightcone_512_tiled_assemble_compare import load_subchunk_owned
    from lightcone_512_tiled_extract import N_CHUNKS_PER_AXIS
    all_pos = []
    for ix in range(N_CHUNKS_PER_AXIS):
        for iy in range(N_CHUNKS_PER_AXIS):
            for iz in range(N_CHUNKS_PER_AXIS):
                all_pos.append(load_subchunk_owned(ix, iy, iz, suffix=TILED_SUFFIX))
    pos_tiled = onp.concatenate(all_pos, axis=0)
    return scatter_to_mesh(pos_tiled)


def report(label, delta_a, delta_b, name_a, name_b):
    k, r, n = cross_correlation_coefficient_fast(delta_a, delta_b, BOXSIZE_CORE)
    _, p_a, _ = power_spectrum_fast(delta_a, BOXSIZE_CORE)
    _, p_b, _ = power_spectrum_fast(delta_b, BOXSIZE_CORE)
    ratio = onp.where(p_a > 0, p_b / p_a, onp.nan)
    valid = (n > 0) & (k <= K_HALF_NYQ)
    band = valid & (k < 0.1)
    print(f"\n{label} ({name_a} vs {name_b}):", flush=True)
    print(f"  k<=k_Nyq/2={K_HALF_NYQ:.3f}: max(1-r)={onp.nanmax(1-r[valid]):.4e}, "
         f"max|P_ratio-1|={onp.nanmax(onp.abs(ratio[valid]-1)):.4e}", flush=True)
    print(f"  k<0.1 (science band):        max(1-r)={onp.nanmax(1-r[band]):.4e}, "
         f"max|P_ratio-1|={onp.nanmax(onp.abs(ratio[band]-1)):.4e}", flush=True)
    return k, r, ratio, n


def main():
    t0 = time.time()
    print("=== building bare-2LPT baseline (a=1, no dynamics) ===", flush=True)
    delta_2lpt = build_2lpt_baseline()

    print("\n=== loading tiled assembly (shell_width=10, the promoted fix) ===", flush=True)
    delta_tiled = load_tiled_owned()
    print(f"... tiled assembled+scattered, {time.time()-t0:.1f}s", flush=True)

    with onp.load(CACHE_DIR / "periodic_ablation_tiled_core.npz") as d:
        pos_periodic = d["pos"]
    delta_periodic = scatter_to_mesh(pos_periodic)
    print(f"... periodic-ablation scattered, {time.time()-t0:.1f}s", flush=True)

    with onp.load(CACHE_DIR / "spectral_reference_tiled_core.npz") as d:
        pos_spectral = d["pos"]
    delta_spectral = scatter_to_mesh(pos_spectral)
    print(f"... spectral-reference (target DISCO-DJ) scattered, {time.time()-t0:.1f}s", flush=True)

    k_2s, r_2s, ratio_2s, n_2s = report("2LPT vs spectral-reference (target DISCO-DJ)",
                                        delta_spectral, delta_2lpt, "spectral", "2LPT")
    k_ts, r_ts, ratio_ts, n_ts = report("tiled (sw10) vs spectral-reference (target DISCO-DJ)",
                                        delta_spectral, delta_tiled, "spectral", "tiled")
    k_ps, r_ps, ratio_ps, n_ps = report("periodic-ablation vs spectral-reference (target DISCO-DJ)",
                                        delta_spectral, delta_periodic, "spectral", "periodic")
    k_2p, r_2p, ratio_2p, n_2p = report("2LPT vs periodic-ablation (same-discretization control)",
                                        delta_periodic, delta_2lpt, "periodic", "2LPT")

    k_arr = k_ts

    fig, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
    ax = axes[0, 0]
    for name, delta, ls in [("tiled (sw10)", delta_tiled, "-"), ("periodic", delta_periodic, "--"),
                            ("spectral (target DISCO-DJ)", delta_spectral, ":"),
                            ("bare 2LPT", delta_2lpt, "-.")]:
        k, p, n = power_spectrum_fast(delta, BOXSIZE_CORE)
        v = (n > 0) & (k <= K_NYQ)
        ax.loglog(k[v], p[v], ls, label=name)
    ax.axvline(0.1, color="gray", ls=":", lw=1)
    ax.axvline(K_HALF_NYQ, color="gray", ls="--", lw=1)
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("P(k) [(Mpc/h)^3]")
    ax.set_title("P(k): tiled, periodic, bare 2LPT vs target DISCO-DJ\nRES=512, BOXSIZE=1000 Mpc/h")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    for label, k, r, n in [("2LPT vs target", k_2s, r_2s, n_2s),
                           ("tiled (sw10) vs target", k_ts, r_ts, n_ts),
                           ("periodic vs target", k_ps, r_ps, n_ps)]:
        v = (n > 0) & (k <= K_HALF_NYQ)
        ax.semilogx(k[v], 1 - r[v], label=label)
    ax.axvline(0.1, color="gray", ls=":", lw=1)
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("1 - r(k)")
    ax.set_yscale("log")
    ax.set_title("Phase accuracy vs target DISCO-DJ (lower = better)")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    for label, ratio, k, n in [("2LPT/target", ratio_2s, k_2s, n_2s),
                               ("tiled(sw10)/target", ratio_ts, k_ts, n_ts),
                               ("periodic/target", ratio_ps, k_ps, n_ps)]:
        v = (n > 0) & (k <= K_HALF_NYQ)
        ax.semilogx(k[v], ratio[v], label=label)
    ax.axhline(1.0, color="gray", ls="--", lw=1)
    ax.axvline(0.1, color="gray", ls=":", lw=1)
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("P_ratio(k)")
    ax.set_title("Amplitude ratio vs target DISCO-DJ")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    valid = (n_2s > 0) & (k_2s <= 0.1)
    ax.semilogx(k_2s[valid], 1 - r_2s[valid], "o-", ms=3, label="1-r: 2LPT vs target")
    valid_t = (n_ts > 0) & (k_ts <= 0.1)
    ax.semilogx(k_ts[valid_t], 1 - r_ts[valid_t], "s-", ms=3, label="1-r: tiled(sw10) vs target")
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("1-r(k)")
    ax.set_yscale("log")
    ax.set_title("Science band (k<0.1): does tiling beat bare 2LPT?")
    ax.legend(fontsize=8)

    outpath = RESULTS_DIR / "lightcone_512_tiled_vs_2lpt_baseline.png"
    fig.savefig(outpath, dpi=150)
    print(f"\nSaved {outpath}", flush=True)
    print(f"total wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
