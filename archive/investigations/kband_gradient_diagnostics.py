"""k-resolved diagnostics for a VECTOR field's agreement (RESULTS.md, twenty-first session,
re-analysis after the user's critique: r=0.80/rel_rms=0.745 were real-space scalars over a field
containing chaotic small scales -- exactly the failure mode the project's own k-resolved rule
exists to catch). Extends buffer_kband_convergence.kbinned_diagnostics's r(k)/amplitude-ratio
definitions to a (res,res,res,3) vector field by summing the cross/power spectra over the 3
Cartesian components within each k-bin, rather than treating each component independently.
"""
import numpy as onp


def kbinned_vector_diagnostics(vec_test, vec_ref, boxsize, res, k_max, n_bins=8):
    """vec_test, vec_ref: (res,res,res,3) real arrays (e.g. a gradient field). Returns per-bin
    r(k) and amplitude ratio, using the natural vector generalization: cross = sum_i <fft_test_i,
    fft_ref_i>, power = sum_i |fft_i|^2, summed over the 3 components AND all modes in the bin."""
    kfreq = onp.fft.fftfreq(res, d=boxsize / res) * 2 * onp.pi
    kx, ky, kz = onp.meshgrid(kfreq, kfreq, kfreq, indexing="ij")
    k_mag = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)

    fft_test = [onp.fft.fftn(vec_test[..., i]) for i in range(3)]
    fft_ref = [onp.fft.fftn(vec_ref[..., i]) for i in range(3)]

    k_f = 2 * onp.pi / boxsize
    bin_edges = onp.linspace(k_f, k_max, n_bins + 1)
    rows = []
    for b in range(n_bins):
        mask = (k_mag >= bin_edges[b]) & (k_mag < bin_edges[b + 1])
        n = int(mask.sum())
        if n == 0:
            continue
        cross = sum(onp.sum(fft_test[i][mask] * onp.conj(fft_ref[i][mask])) for i in range(3))
        p_test = sum(onp.sum(onp.abs(fft_test[i][mask]) ** 2) for i in range(3))
        p_ref = sum(onp.sum(onp.abs(fft_ref[i][mask]) ** 2) for i in range(3))
        r_k = onp.abs(cross) / (onp.sqrt(p_test * p_ref) + 1e-300)
        amp_ratio = onp.sqrt(p_test / (p_ref + 1e-300))
        rows.append({"k": float(k_mag[mask].mean()), "n_modes": n * 3, "r": float(r_k),
                    "amp_ratio": float(amp_ratio)})
    return rows
