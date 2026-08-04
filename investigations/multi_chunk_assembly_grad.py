"""The multi-chunk tiling assembly test, gradient part (RESULTS.md, twenty-first session). Since
the 8 chunk cores exactly partition the super-box with no overlap, the "total" observable
L_total = sum_i L_i(core_i) [L_i = 0.5*sum(core_i**2)] decomposes additively -- so the TRUE
(monolithic) gradient of L_total w.r.t. the full IC field is exactly the sum of the 8 "true"
per-chunk gradients g_mono_i = d(L_i)/d(grad_phi_ini_full), each computable from the SAME single
monolithic forward pass with a different cotangent (restricted to core_i). This gives a clean,
decisive test for whether the tiled scheme's per-chunk gradient ERRORS e_i = g_tiled_i - g_mono_i
accumulate coherently (||sum_i e_i|| ~ sum_i ||e_i||, i.e. correlated/same-sign, seams) or average
down (||sum_i e_i|| << sum_i ||e_i||, i.e. independent/random-sign) when assembled.
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter

import buffer_width_test as bwt
from checkpointed_monolithic import run_no_split_checkpointed
from multi_chunk_tiling import chunk_bounds, BUF_CELLS, N_CHUNKS_PER_AXIS
from kband_gradient_diagnostics import kbinned_vector_diagnostics

RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

K_SCIENCE_MAX = 0.1


def lowpass_vector_field(vec, boxsize, res, k_max):
    """Zero out all Fourier power at k>=k_max, per Cartesian component. Used so the per-chunk
    error accumulation test (does e_i sum coherently or cancel?) is answered IN THE SCIENCE BAND,
    not conflated with whatever happens at chaotic high-k -- the same k-resolved discipline this
    project's own standing rule requires, applied here to a vector-field accumulation question
    rather than a single real-space norm."""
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


def scalar_mono_chunk(grad_phi_ini_full, grad_inv_mu2_full, cosmo, q_full, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z):
    out = run_no_split_checkpointed(cosmo, q_full, grad_phi_ini_full, grad_inv_mu2_full,
                                    bwt.BOXSIZE_SUPER, bwt.RES_SUPER, bwt.A_INI, bwt.A_END, bwt.N_P,
                                    cs=bwt.CS, tau=bwt.TAU, use_checkpoint=True)
    pos = out["pos"].reshape(-1, 3)
    mesh = jnp.zeros((bwt.RES_SUPER,) * 3, dtype=jnp.float64)
    delta = scatter(mesh, pos, q_full.shape[0], bwt.RES_SUPER, bwt.BOXSIZE_SUPER, dtype_num=64, worder=2)
    core = delta[lo_x:hi_x, lo_y:hi_y, lo_z:hi_z]
    return 0.5 * jnp.sum(core ** 2)


def scalar_tiled_chunk(grad_phi_ini_full, grad_inv_mu2_full, cosmo, q_grid, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z):
    from checkpointed_multi_chunk import run_open_buffered_subbox_general_checkpointed
    pos_c, n_part_c, boxsize_c, res_c = run_open_buffered_subbox_general_checkpointed(
        cosmo, q_grid, grad_phi_ini_full, grad_inv_mu2_full,
        lo_x - BUF_CELLS, hi_x + BUF_CELLS, lo_y - BUF_CELLS, hi_y + BUF_CELLS,
        lo_z - BUF_CELLS, hi_z + BUF_CELLS, use_checkpoint=True)
    mesh_c = jnp.zeros((res_c,) * 3, dtype=jnp.float64)
    delta_c_full = scatter(mesh_c, pos_c, n_part_c, res_c, boxsize_c, dtype_num=64, worder=2)
    b = BUF_CELLS
    core = delta_c_full[b:b + bwt.RES_SUB_CORE, b:b + bwt.RES_SUB_CORE, b:b + bwt.RES_SUB_CORE]
    return 0.5 * jnp.sum(core ** 2)


def main():
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()
    q_full = q_grid.reshape(-1, 3)

    g_mono_sum = onp.zeros((bwt.RES_SUPER,) * 3 + (3,))
    g_tiled_sum = onp.zeros((bwt.RES_SUPER,) * 3 + (3,))
    per_chunk_error_norms = []
    g_mono_chunks = []
    g_tiled_chunks = []

    for ix in range(N_CHUNKS_PER_AXIS):
        for iy in range(N_CHUNKS_PER_AXIS):
            for iz in range(N_CHUNKS_PER_AXIS):
                lo_x, hi_x, lo_y, hi_y, lo_z, hi_z = chunk_bounds(ix, iy, iz)
                print(f"=== chunk ({ix},{iy},{iz}) grad ===")

                g_mono_phi, _ = jax.grad(scalar_mono_chunk, argnums=(0, 1))(
                    grad_phi_ini_grid.reshape(-1, 3), grad_inv_mu2_grid.reshape(-1, 3), cosmo, q_full,
                    lo_x, hi_x, lo_y, hi_y, lo_z, hi_z)
                g_mono_phi = onp.asarray(g_mono_phi).reshape(bwt.RES_SUPER, bwt.RES_SUPER, bwt.RES_SUPER, 3)

                g_tiled_phi, _ = jax.grad(scalar_tiled_chunk, argnums=(0, 1))(
                    grad_phi_ini_grid, grad_inv_mu2_grid, cosmo, q_grid, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z)
                g_tiled_phi = onp.asarray(g_tiled_phi)

                e_i = g_tiled_phi - g_mono_phi
                norm_e_i = float(onp.linalg.norm(e_i))
                per_chunk_error_norms.append(norm_e_i)
                print(f"  ||e_i|| = {norm_e_i:.6e}  ||g_mono_i|| = {onp.linalg.norm(g_mono_phi):.6e}  "
                      f"||g_tiled_i|| = {onp.linalg.norm(g_tiled_phi):.6e}")

                g_mono_sum += g_mono_phi
                g_tiled_sum += g_tiled_phi
                g_mono_chunks.append(g_mono_phi)
                g_tiled_chunks.append(g_tiled_phi)

    sum_of_norms = float(sum(per_chunk_error_norms))
    e_assembled = g_tiled_sum - g_mono_sum
    norm_of_sum = float(onp.linalg.norm(e_assembled))
    accumulation_ratio = norm_of_sum / sum_of_norms

    print(f"\n[FULL FIELD, all k -- diagnostic only per this project's own k-resolved rule]")
    print(f"sum_i ||e_i|| = {sum_of_norms:.6e}")
    print(f"||sum_i e_i|| (assembled error) = {norm_of_sum:.6e}")
    print(f"accumulation ratio (1.0=fully correlated/coherent, ~1/sqrt(8)=0.354=independent averaging) "
          f"= {accumulation_ratio:.4f}")

    # band-limited (k<0.1) version of the SAME accumulation question -- the one that actually
    # matters for FLI, per this session's own standing rule (don't let an all-k real-space norm
    # decide this; the full-field number above is a diagnostic only)
    e_chunks_bandlimited = [lowpass_vector_field(g_tiled_chunks[i] - g_mono_chunks[i],
                                                 bwt.BOXSIZE_SUPER, bwt.RES_SUPER, K_SCIENCE_MAX)
                           for i in range(len(g_mono_chunks))]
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
    print(f"\nreal-space corr (assembled gradient vs monolithic total gradient) = {corr_assembled:.4f}")

    with open(RESULTS_DIR / "multi_chunk_assembly_grad.json", "w") as f:
        json.dump({"per_chunk_error_norms": per_chunk_error_norms, "sum_of_norms": sum_of_norms,
                  "norm_of_sum": norm_of_sum, "accumulation_ratio": accumulation_ratio,
                  "per_chunk_error_norms_bandlimited": per_chunk_error_norms_bl,
                  "sum_of_norms_bandlimited": sum_of_norms_bl, "norm_of_sum_bandlimited": norm_of_sum_bl,
                  "accumulation_ratio_bandlimited": accumulation_ratio_bl,
                  "corr_assembled": corr_assembled, "rows_kresolved": rows}, f, indent=2)


if __name__ == "__main__":
    main()
