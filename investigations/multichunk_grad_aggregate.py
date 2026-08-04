"""Aggregate the 8 chunks' saved (mono, tiled) gradients into the accumulation-ratio and
k-resolved diagnostics (RESULTS.md, twenty-first session, multi-chunk gradient assembly)."""
import json
from pathlib import Path

import numpy as onp

import buffer_width_test as bwt
from multi_chunk_tiling import N_CHUNKS_PER_AXIS
from kband_gradient_diagnostics import kbinned_vector_diagnostics

CACHE_DIR = Path("/scratch/users/jacobus/hyppm_runs/multichunk_grad_cache")
RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
K_SCIENCE_MAX = 0.1


def lowpass_vector_field(vec, boxsize, res, k_max):
    kfreq = onp.fft.fftfreq(res, d=boxsize / res) * 2 * onp.pi
    kx, ky, kz = onp.meshgrid(kfreq, kfreq, kfreq, indexing="ij")
    k_mag = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    mask = k_mag < k_max
    out = onp.zeros_like(vec)
    for i in range(3):
        f = onp.fft.fftn(vec[..., i])
        f[~mask] = 0.0
        out[..., i] = onp.real(onp.fft.ifftn(f))
    return out


def main():
    g_mono_sum = onp.zeros((bwt.RES_SUPER,) * 3 + (3,))
    g_tiled_sum = onp.zeros((bwt.RES_SUPER,) * 3 + (3,))
    per_chunk_error_norms = []
    e_chunks_bandlimited = []

    for ix in range(N_CHUNKS_PER_AXIS):
        for iy in range(N_CHUNKS_PER_AXIS):
            for iz in range(N_CHUNKS_PER_AXIS):
                g_mono = onp.load(CACHE_DIR / f"g_mono_{ix}{iy}{iz}.npy")
                g_tiled = onp.load(CACHE_DIR / f"g_tiled_{ix}{iy}{iz}.npy")
                e_i = g_tiled - g_mono
                norm_e_i = float(onp.linalg.norm(e_i))
                per_chunk_error_norms.append(norm_e_i)
                print(f"chunk ({ix},{iy},{iz}): ||e_i||={norm_e_i:.6e}  ||g_mono_i||={onp.linalg.norm(g_mono):.6e}  "
                      f"||g_tiled_i||={onp.linalg.norm(g_tiled):.6e}")
                g_mono_sum += g_mono
                g_tiled_sum += g_tiled
                e_chunks_bandlimited.append(lowpass_vector_field(e_i, bwt.BOXSIZE_SUPER, bwt.RES_SUPER, K_SCIENCE_MAX))

    sum_of_norms = float(sum(per_chunk_error_norms))
    e_assembled = g_tiled_sum - g_mono_sum
    norm_of_sum = float(onp.linalg.norm(e_assembled))
    accumulation_ratio = norm_of_sum / sum_of_norms
    print(f"\n[FULL FIELD, all k -- diagnostic only per this project's own k-resolved rule]")
    print(f"sum_i ||e_i|| = {sum_of_norms:.6e}")
    print(f"||sum_i e_i|| (assembled error) = {norm_of_sum:.6e}")
    print(f"accumulation ratio (1.0=fully correlated, ~1/sqrt(8)=0.354=independent averaging) = {accumulation_ratio:.4f}")

    per_chunk_error_norms_bl = [float(onp.linalg.norm(e)) for e in e_chunks_bandlimited]
    sum_of_norms_bl = float(sum(per_chunk_error_norms_bl))
    e_assembled_bl = sum(e_chunks_bandlimited)
    norm_of_sum_bl = float(onp.linalg.norm(e_assembled_bl))
    accumulation_ratio_bl = norm_of_sum_bl / sum_of_norms_bl
    print(f"\n[BAND-LIMITED, k<{K_SCIENCE_MAX} -- the actual FLI-relevant question]")
    print(f"sum_i ||e_i|| (band-limited) = {sum_of_norms_bl:.6e}")
    print(f"||sum_i e_i|| (assembled error, band-limited) = {norm_of_sum_bl:.6e}")
    print(f"accumulation ratio, band-limited = {accumulation_ratio_bl:.4f}")

    corr_assembled = float(onp.corrcoef(g_mono_sum.ravel(), g_tiled_sum.ravel())[0, 1])
    rows = kbinned_vector_diagnostics(g_tiled_sum, g_mono_sum, bwt.BOXSIZE_SUPER, bwt.RES_SUPER, K_SCIENCE_MAX)
    print(f"\nk-resolved r(k), ASSEMBLED gradient (sum of 8 chunks) vs monolithic total gradient, k<{K_SCIENCE_MAX}:")
    for r in rows:
        print(f"  k={r['k']:.4f} (n={r['n_modes']:5d})  r={r['r']:.4f}  amp_ratio={r['amp_ratio']:.4f}")
    print(f"\n(real-space corr, for reference only: {corr_assembled:.4f})")

    with open(RESULTS_DIR / "multi_chunk_assembly_grad.json", "w") as f:
        json.dump({"per_chunk_error_norms": per_chunk_error_norms, "sum_of_norms": sum_of_norms,
                  "norm_of_sum": norm_of_sum, "accumulation_ratio": accumulation_ratio,
                  "per_chunk_error_norms_bandlimited": per_chunk_error_norms_bl,
                  "sum_of_norms_bandlimited": sum_of_norms_bl, "norm_of_sum_bandlimited": norm_of_sum_bl,
                  "accumulation_ratio_bandlimited": accumulation_ratio_bl,
                  "corr_assembled": corr_assembled, "rows_kresolved": rows}, f, indent=2)


if __name__ == "__main__":
    main()
