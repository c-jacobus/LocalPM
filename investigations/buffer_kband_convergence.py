"""k-binned buffer convergence in the SCIENCE BAND (RESULTS.md, "twenty-first session"). Extends
the twentieth session's k-band re-measurement: (1) reports the LOWEST individual modes (not
bin-averaged) separately, since the previous run's first bin averaged k=0.00628 (k_F(core), the
mode a 10 Gpc box actually exists to probe) together with higher-k modes up to 0.018, potentially
masking how the single most fundamental mode behaves; (2) overlays the predicted `e^{-k*b}`
boundary-decay factor against each bin's measured `1-r(k)`, to test the user's design-rule
hypothesis (`epsilon(k,b) ~ max(epsilon_2LPT(k), C*e^{-k*b})`) directly against data; (3) extends
the buffer scan to b in {50, 75, 100, 200, 400} to test smoothness (is 50->100->200 a genuine
exponential, not a two-point illusion?) and the proposed epsilon_2LPT floor (does b=400 still sit
at ~3e-4, confirming buffer alone cannot do better than the ghosts' own accuracy?).
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter

import buffer_width_test as bwt

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "p_suite"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

B_LIST = [50.0, 75.0, 100.0, 200.0, 400.0]
K_SCIENCE_MAX = 0.1
N_LOWEST_MODES = 4


def lowest_individual_modes(delta_test, delta_ref, boxsize, res, n_modes, b):
    """The n_modes LOWEST individual (unbinned) Fourier modes: 1-r, amp_ratio, and the e^{-k*b}
    prediction for comparison, each reported on its own (not shell-averaged)."""
    fdelta_test = onp.fft.fftn(delta_test)
    fdelta_ref = onp.fft.fftn(delta_ref)
    kfreq = onp.fft.fftfreq(res, d=boxsize / res) * 2 * onp.pi
    kx, ky, kz = onp.meshgrid(kfreq, kfreq, kfreq, indexing="ij")
    k_mag = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)

    flat_idx = onp.argsort(k_mag, axis=None)
    seen_k = []
    rows = []
    for idx in flat_idx:
        k = k_mag.flat[idx]
        if k < 1e-8:
            continue
        if any(abs(k - sk) < 1e-6 for sk in seen_k):
            continue
        ijk = onp.unravel_index(idx, k_mag.shape)
        ft, fr = fdelta_test[ijk], fdelta_ref[ijk]
        amp_ratio = float(abs(ft) / (abs(fr) + 1e-300))
        phase_diff = float(onp.angle(ft) - onp.angle(fr))
        phase_diff = (phase_diff + onp.pi) % (2 * onp.pi) - onp.pi
        rows.append({"k": float(k), "amp_ratio": amp_ratio, "phase_diff_deg": onp.degrees(phase_diff),
                    "e_neg_kb_predicted": float(onp.exp(-k * b))})
        seen_k.append(k)
        if len(seen_k) >= n_modes:
            break
    return rows


def kbinned_diagnostics(delta_test, delta_ref, boxsize, res, k_max, b, n_bins=8):
    """Radially-binned 1-r(k) and amplitude ratio, k < k_max, with the e^{-k*b} prediction
    overlaid at each bin's own mean k (an ABSOLUTE-scale prediction, not fit -- C is unknown, so
    this is a shape/scale check, not a normalized fit)."""
    fdelta_test = onp.fft.fftn(delta_test)
    fdelta_ref = onp.fft.fftn(delta_ref)
    kfreq = onp.fft.fftfreq(res, d=boxsize / res) * 2 * onp.pi
    kx, ky, kz = onp.meshgrid(kfreq, kfreq, kfreq, indexing="ij")
    k_mag = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)

    k_f = 2 * onp.pi / boxsize
    bin_edges = onp.linspace(k_f, k_max, n_bins + 1)
    rows = []
    for i in range(n_bins):
        mask = (k_mag >= bin_edges[i]) & (k_mag < bin_edges[i + 1])
        n = int(mask.sum())
        if n == 0:
            continue
        ft = fdelta_test[mask]
        fr = fdelta_ref[mask]
        cross = onp.sum(ft * onp.conj(fr))
        p_test = onp.sum(onp.abs(ft) ** 2)
        p_ref = onp.sum(onp.abs(fr) ** 2)
        r_k = onp.abs(cross) / (onp.sqrt(p_test * p_ref) + 1e-300)
        amp_ratio = onp.sqrt(p_test / (p_ref + 1e-300))
        k_mean = float(k_mag[mask].mean())
        rows.append({"k": k_mean, "n_modes": n, "one_minus_r": float(1 - r_k),
                    "amp_ratio": float(amp_ratio), "e_neg_kb_predicted": float(onp.exp(-k_mean * b))})
    return rows


def main():
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()
    pos_super, n_part_super = bwt.run_reference_super(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid)
    mesh_super = jnp.zeros((bwt.RES_SUPER,) * 3, dtype=jnp.float64)
    delta_super = scatter(mesh_super, pos_super, n_part_super, bwt.RES_SUPER, bwt.BOXSIZE_SUPER, dtype_num=64, worder=2)
    delta_ref_core = onp.asarray(delta_super[bwt.LO_CORE:bwt.HI_CORE, bwt.LO_CORE:bwt.HI_CORE, bwt.LO_CORE:bwt.HI_CORE])

    pos_b, n_part_b, boxsize_b, res_b = bwt.run_periodic_subbox(
        cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, bwt.LO_CORE, bwt.HI_CORE)
    mesh_b = jnp.zeros((res_b,) * 3, dtype=jnp.float64)
    delta_b = onp.asarray(scatter(mesh_b, pos_b, n_part_b, res_b, boxsize_b, dtype_num=64, worder=2))
    rel_rms_b = float(onp.linalg.norm(delta_b - delta_ref_core) / (onp.linalg.norm(delta_ref_core) + 1e-300))
    lowest_b = lowest_individual_modes(delta_b, delta_ref_core, bwt.BOXSIZE_SUB_CORE, bwt.RES_SUB_CORE, N_LOWEST_MODES, 0)
    print(f"periodic sub-box: rel_rms={rel_rms_b:.4f}")
    print("  lowest individual modes:")
    for r in lowest_b:
        print(f"    k={r['k']:.5f}  amp_ratio={r['amp_ratio']:.4f}  phase_diff={r['phase_diff_deg']:.2f} deg")

    results = {"periodic": {"rel_rms": rel_rms_b, "lowest_modes": lowest_b}}
    for b in B_LIST:
        buf_cells = int(round(b / bwt.DX))
        lo_cb, hi_cb = bwt.LO_CORE - buf_cells, bwt.HI_CORE + buf_cells
        pos_c, n_part_c, boxsize_c, res_c = bwt.run_open_buffered_subbox(
            cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_cb, hi_cb)
        mesh_c = jnp.zeros((res_c,) * 3, dtype=jnp.float64)
        delta_c_full = onp.asarray(scatter(mesh_c, pos_c, n_part_c, res_c, boxsize_c, dtype_num=64, worder=2))
        delta_c_core = delta_c_full[buf_cells:buf_cells + bwt.RES_SUB_CORE,
                                    buf_cells:buf_cells + bwt.RES_SUB_CORE,
                                    buf_cells:buf_cells + bwt.RES_SUB_CORE]
        rel_rms = float(onp.linalg.norm(delta_c_core - delta_ref_core) / (onp.linalg.norm(delta_ref_core) + 1e-300))
        rows = kbinned_diagnostics(delta_c_core, delta_ref_core, bwt.BOXSIZE_SUB_CORE, bwt.RES_SUB_CORE, K_SCIENCE_MAX, b)
        lowest = lowest_individual_modes(delta_c_core, delta_ref_core, bwt.BOXSIZE_SUB_CORE, bwt.RES_SUB_CORE, N_LOWEST_MODES, b)

        print(f"\nb={b}: rel_rms={rel_rms:.4f}")
        print("  lowest individual modes (k_F(core)={:.5f} is the first):".format(2 * onp.pi / bwt.BOXSIZE_SUB_CORE))
        for r in lowest:
            print(f"    k={r['k']:.5f}  amp_ratio={r['amp_ratio']:.4f}  phase_diff={r['phase_diff_deg']:.2f} deg  "
                  f"e^-kb_pred={r['e_neg_kb_predicted']:.4e}")
        print("  binned (k, 1-r, amp_ratio, e^-kb prediction):")
        for r in rows:
            print(f"    k={r['k']:.4f} (n={r['n_modes']:3d})  1-r={r['one_minus_r']:.5f}  "
                  f"amp_ratio={r['amp_ratio']:.4f}  e^-kb_pred={r['e_neg_kb_predicted']:.4e}")
        max_1mr = max(r["one_minus_r"] for r in rows)
        max_ampdev = max(abs(r["amp_ratio"] - 1) for r in rows)
        print(f"  --> max(1-r) k<0.1: {max_1mr:.5f}   max|amp_ratio-1| k<0.1: {max_ampdev:.5f}")
        results[str(b)] = {"rel_rms": rel_rms, "rows": rows, "lowest_modes": lowest,
                           "max_1mr_science_band": max_1mr, "max_ampdev_science_band": max_ampdev}

    with open(RESULTS_DIR / "buffer_kband_convergence.json", "w") as f:
        json.dump({"config": {"k_science_max": K_SCIENCE_MAX, "b_list": B_LIST,
                              "k_f_core": 2 * onp.pi / bwt.BOXSIZE_SUB_CORE},
                  "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
