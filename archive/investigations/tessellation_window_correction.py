"""A concrete attempt at the fix TESSELATION_RESULTS.md's T10 section names as the natural next
step: correct tessellation's own RAW (undeconvolved) density -- the density actually fed to
`field_subcycle` as the gravity source, never deconvolved anywhere in the dynamics loop, exactly
like CIC's own raw density isn't either -- by the MEASURED ratio of its own implicit window to
CIC's, estimated once from a clean, dynamics-free comparison at the near-regular early-time
configuration (`window_ratio_kprofile.json`, `tessellation_window_correction.py`'s own sibling
diagnostic). Since BOTH sides of that measurement were deconvolved by the identical CIC-formula
`deconvolve_full`, that common factor cancels in the RATIO -- `ratio(k) = P_tess_deconv/P_cic_deconv
= P_raw_tess(k)/P_raw_cic(k)` exactly, so it directly gives the raw-to-raw correction needed,
with no extra deconvolution math required here.
"""
import json
from pathlib import Path

import numpy as onp
import jax.numpy as jnp

CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/tessellation")


def load_correction_profile():
    with open(CACHE_DIR / "window_ratio_kprofile.json") as f:
        data = json.load(f)
    k_arr = onp.array(data["k"])
    ratio_arr = onp.array(data["P_ratio"])
    order = onp.argsort(k_arr)
    return k_arr[order], ratio_arr[order]


def apply_window_correction(delta, boxsize, k_arr, ratio_arr):
    """delta: (res,res,res) real-space density (JAX or numpy). Multiplies each Fourier mode by
    `1/sqrt(ratio(|k|))` -- boosting tessellation's own raw high-k power back toward CIC's.
    Ratio is clamped to 1.0 (no correction) outside the measured k range, and to a floor to avoid
    dividing by a near-zero measured ratio at the very top of the measured band."""
    delta_np = onp.asarray(delta)
    res = delta_np.shape[0]
    freqs = 2 * onp.pi * onp.fft.fftfreq(res, d=boxsize / res)
    kx, ky, kz = onp.meshgrid(freqs, freqs, freqs, indexing="ij")
    k_mag = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)

    ratio_clamped = onp.clip(ratio_arr, 0.05, None)
    sqrt_inv_ratio = onp.interp(k_mag.ravel(), k_arr, onp.sqrt(1.0 / ratio_clamped),
                                left=1.0, right=1.0).reshape(k_mag.shape)

    delta_k = onp.fft.fftn(delta_np)
    delta_k_corrected = delta_k * sqrt_inv_ratio
    delta_corrected = onp.fft.ifftn(delta_k_corrected).real
    return delta_corrected
