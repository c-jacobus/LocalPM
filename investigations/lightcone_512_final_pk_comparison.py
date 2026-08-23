"""Task #103 (final): P(k)/r(k) comparison at RES_SUB_CORE=512, boxsize=1000 Mpc/h, between:
  (a) our real ghost-mesh-decoupled open-boundary lightcone chunk (buffer=100+inflow BC),
  (b) a periodic ablation reference (SAME core kernels, local FD gradient, no chunking/buffer),
  (c) a DISCO-DJ spectral-gradient reference (SAME core kernels, grad_kernel_order=4),
  (d) pmwd (different seed -- P(k) SHAPE ONLY, per the user's own explicit choice, no r(k)).

(a),(b),(c) share the exact same 2LPT realization and BullFrog schedule -- genuinely phase-matched,
r(k)-comparable. See NOTES_512_pk_comparison_RESUME.md for the full provenance of each input file
and the (already-verified) `pos_full` coordinate convention for (a).

Pure post-processing -- no dynamics, no field solver. CPU/light-GPU scatter + FFT only.
"""
import os
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from discodj.core.scatter_and_gather import scatter
from hyppm import diagnostics

CACHE_DIR = Path(os.environ.get("SCRATCH", "/tmp")) / "hyppm_runs" / "lightcone_cache_res512"
RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BOXSIZE = 1000.0
RES = 512
K_NYQ = onp.pi * RES / BOXSIZE   # 1.608
K_HALF_NYQ = K_NYQ / 2            # 0.804 -- this project's own quoting convention
PMWD_POS_PATH = "/pscratch/sd/c/cjacobus/pmwd_meshratio1/pmwd_1gpc_512_z0_00_56366163.npy"


def scatter_to_mesh(pos, boxsize=BOXSIZE, res=RES, chunk_size=None):
    """chunk_size=None (unchunked): DISCO-DJ's `scatter` reshapes positions into
    (n_chunks, chunk_size, ...) internally, which requires chunk_size to exactly divide n_part --
    our masked chunk-core count (~134M but not exactly 512^3) has no guaranteed nice
    factorization, so a fixed chunk_size (e.g. n_part//64) can fail outright (measured: "does not
    evenly divide"). Unchunked is safe here because this script only ever holds ONE position array
    resident at a time (each field loaded/scattered/deleted in turn), unlike the dynamics drivers
    upstream which needed chunking to fit multiple large simultaneous arrays."""
    pos = jnp.asarray(pos, dtype=jnp.float64)
    n_part = pos.shape[0]
    mesh0 = jnp.zeros((res,) * 3, dtype=jnp.float64)
    return scatter(mesh0, pos, n_part, res, boxsize, dtype_num=64, worder=2, chunk_size=chunk_size)


def load_chunk_core():
    with onp.load(CACHE_DIR / "chunk_0_0_lightcone_res512_decoupled_b100_diag.npz") as d:
        pos_full = d["pos_full"]
        crossed_full = d["crossed_full"]
    in_core = (
        crossed_full
        & onp.all(pos_full >= 0.0, axis=-1)
        & onp.all(pos_full < BOXSIZE, axis=-1)
    )
    n_total, n_core = pos_full.shape[0], int(in_core.sum())
    print(f"chunk: {n_total} total, {n_core} in core ({100*n_core/n_total:.1f}%)", flush=True)
    return pos_full[in_core]


def load_pos(npz_name, key="pos"):
    with onp.load(CACHE_DIR / npz_name) as d:
        return d[key]


def main():
    t0 = time.time()

    print("=== loading + scattering all fields ===", flush=True)
    pos_chunk = load_chunk_core()
    delta_chunk = onp.asarray(scatter_to_mesh(pos_chunk))
    print(f"... chunk scattered, {time.time()-t0:.1f}s", flush=True)
    del pos_chunk

    pos_periodic = load_pos("periodic_ablation_res512_b100match.npz")
    delta_periodic = onp.asarray(scatter_to_mesh(pos_periodic))
    print(f"... periodic ablation scattered, {time.time()-t0:.1f}s", flush=True)
    del pos_periodic

    pos_spectral = load_pos("spectral_reference_res512_b100match.npz")
    delta_spectral = onp.asarray(scatter_to_mesh(pos_spectral))
    print(f"... spectral reference scattered, {time.time()-t0:.1f}s", flush=True)
    del pos_spectral

    pos_pmwd = onp.load(PMWD_POS_PATH).reshape(-1, 3).astype(onp.float64)
    delta_pmwd = onp.asarray(scatter_to_mesh(pos_pmwd))
    print(f"... pmwd scattered, {time.time()-t0:.1f}s", flush=True)
    del pos_pmwd

    fields = {"chunk": delta_chunk, "periodic": delta_periodic, "spectral": delta_spectral,
             "pmwd": delta_pmwd}
    pk = {}
    for name, d in fields.items():
        k, p, n = diagnostics.power_spectrum(jnp.asarray(d), BOXSIZE)
        pk[name] = (onp.asarray(k), onp.asarray(p), onp.asarray(n))
    k_arr = pk["chunk"][0]

    def rk(a, b):
        _, r, n = diagnostics.cross_correlation_coefficient(jnp.asarray(fields[a]),
                                                             jnp.asarray(fields[b]), BOXSIZE)
        return onp.asarray(r), onp.asarray(n)

    r_chunk_periodic, n_cp = rk("chunk", "periodic")
    r_chunk_spectral, n_cs = rk("chunk", "spectral")
    r_periodic_spectral, n_ps = rk("periodic", "spectral")

    def report(label, r, n, p_a, p_b):
        valid = (n > 0) & (k_arr <= K_HALF_NYQ)
        band = valid & (k_arr < 0.1)
        ratio = onp.where(p_a > 0, p_b / p_a, onp.nan)
        print(f"\n{label}:")
        print(f"  k<=k_Nyq/2={K_HALF_NYQ:.3f}: max(1-r)={onp.nanmax(1-r[valid]):.4e}, "
             f"max|P_ratio-1|={onp.nanmax(onp.abs(ratio[valid]-1)):.4e}")
        print(f"  k<0.1 (science band):        max(1-r)={onp.nanmax(1-r[band]):.4e}, "
             f"max|P_ratio-1|={onp.nanmax(onp.abs(ratio[band]-1)):.4e}")

    print("\n=== k-resolved comparisons (k<=k_Nyquist/2 per this project's own convention) ===")
    report("chunk vs periodic-ablation (architecture-specific error)", r_chunk_periodic, n_cp,
           pk["periodic"][1], pk["chunk"][1])
    report("chunk vs spectral-gradient (combined: architecture + FD-vs-spectral)",
           r_chunk_spectral, n_cs, pk["spectral"][1], pk["chunk"][1])
    report("periodic-ablation vs spectral-gradient (pure FD-vs-spectral systematic)",
           r_periodic_spectral, n_ps, pk["spectral"][1], pk["periodic"][1])

    # pmwd: P(k) shape/amplitude only, no r(k) (different seed -- not phase-matched)
    valid_pmwd = (pk["pmwd"][2] > 0) & (pk["chunk"][2] > 0) & (k_arr <= 0.5)
    ratio_pmwd = onp.where(pk["chunk"][1] > 0, pk["pmwd"][1] / pk["chunk"][1], onp.nan)
    print(f"\nchunk vs pmwd (P(k) SHAPE ONLY, different seed): "
         f"k<0.5 max|P_ratio-1|={onp.nanmax(onp.abs(ratio_pmwd[valid_pmwd]-1)):.4e}")

    # --- Figure 1: P(k) overlay + ratios vs chunk, phase-matched pairs ---
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
    ax = axes[0, 0]
    valid_all = (pk["chunk"][2] > 0)
    for name, ls in [("chunk", "-"), ("periodic", "--"), ("spectral", ":"), ("pmwd", "-.")]:
        k, p, n = pk[name]
        v = (n > 0) & (k <= K_NYQ)
        ax.loglog(k[v], p[v], ls, label=name)
    ax.axvline(0.1, color="gray", ls=":", lw=1)
    ax.axvline(K_HALF_NYQ, color="gray", ls="--", lw=1)
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("P(k) [(Mpc/h)^3]")
    ax.set_title("P(k), RES=512, BOXSIZE=1000 Mpc/h")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    v = (n_cp > 0) & (k_arr <= K_HALF_NYQ)
    ax.semilogx(k_arr[v], 1 - r_chunk_periodic[v], label="chunk vs periodic-ablation")
    v = (n_cs > 0) & (k_arr <= K_HALF_NYQ)
    ax.semilogx(k_arr[v], 1 - r_chunk_spectral[v], label="chunk vs spectral")
    v = (n_ps > 0) & (k_arr <= K_HALF_NYQ)
    ax.semilogx(k_arr[v], 1 - r_periodic_spectral[v], label="periodic vs spectral")
    ax.axvline(0.1, color="gray", ls=":", lw=1)
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("1 - r(k)")
    ax.set_yscale("log")
    ax.set_title("Phase accuracy (lower = better)")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    for name, r, n in [("chunk/periodic", r_chunk_periodic, n_cp),
                       ("chunk/spectral", r_chunk_spectral, n_cs),
                       ("periodic/spectral", r_periodic_spectral, n_ps)]:
        v = (n > 0) & (k_arr <= K_HALF_NYQ)
        p_num = pk[name.split("/")[0]][1]
        p_den = pk[name.split("/")[1]][1]
        ratio = onp.where(p_den > 0, p_num / p_den, onp.nan)
        ax.semilogx(k_arr[v], ratio[v], label=name)
    ax.axhline(1.0, color="gray", ls="--", lw=1)
    ax.axvline(0.1, color="gray", ls=":", lw=1)
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("P_ratio(k)")
    ax.set_title("Amplitude ratio (phase-matched pairs)")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    v = valid_pmwd
    ax.semilogx(k_arr[v], ratio_pmwd[v])
    ax.axhline(1.0, color="gray", ls="--", lw=1)
    ax.axvline(0.1, color="gray", ls=":", lw=1)
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("P_pmwd / P_chunk")
    ax.set_title("chunk vs pmwd -- SHAPE ONLY (different seed, no r(k))")

    outpath = RESULTS_DIR / "lightcone_512_chunk_pk_comparison.png"
    fig.savefig(outpath, dpi=150)
    print(f"\nSaved {outpath}")
    print(f"total wall time: {time.time()-t0:.1f}s")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
