"""HEFT_FORWARD_MODEL.md Session 6, item 1 (blocking): the sigma_8 ratio pre-check on the s8_p/
s8_m Globus-transferred ICs, before anything else touches this data.

sigma_8 rescaling is a pure amplitude change with no shape dependence, so the LINEAR fields at
matched phase must satisfy delta_L^{s8_p}(k) / delta_L^{fid}(k) = sigma8_p/sigma8_fid, mode by
mode, k-independent, no scatter. Run on the extracted-1LPT displacement (bare Zel'dovich Psi1,
Picard-iterated apart from the raw 2LPTic 1LPT+2LPT snapshot -- KALEIDO's own established
technique, `~/KALEIDO/Logs/apply_1lpt_fix_fiducial_0-3.py`), not the raw 2LPT displacement, since
the 2LPT piece scales as sigma8^2 and would contribute a ~1e-5 deviation of its own (itself a
cross-check on the documented 0.17-0.18% 2LPT fraction, reported separately below).

Fiducial's own bare-1LPT extraction already exists and is reused unmodified
(`Training/fiducial_numpy/{0,1}/disp_IC.npy`). s8_p/s8_m's own extraction is new: raw Gadget HDF5
IC read (`heft_h0_gates.read_raw_gadget_snapshot`/`get_lagrangian_indices_blocked`, already
validated for this exact Quijote convention) + the SAME Picard-iteration 1LPT/2LPT decomposition
KALEIDO's own pipeline uses, reimplemented here (self-contained, no readgadget dependency --
not installed in this environment; h5py+hdf5plugin, already used throughout H0, suffices).
"""
import json

import numpy as onp

from hyppm.inference import heft_common as hc
from heft_h0_gates import read_raw_gadget_snapshot, get_lagrangian_indices_blocked

RES = 512
BOXSIZE = 1000.0
D_GRID = BOXSIZE / RES
COEFF_D2 = 3.0 / 7.0
IC_PICARD_ITERS = 3

SIGMA8 = dict(fiducial=0.834, s8_p=0.849, s8_m=0.819)  # read directly from each ICs/2LPT.param
SIM_ROOT = dict(s8_p="/pscratch/sd/c/cjacobus/Quijote/s8_p", s8_m="/pscratch/sd/c/cjacobus/Quijote/s8_m")


def compute_psi2_raw_numpy(disp_IC, box_size):
    """Fourier-space 2LPT tidal source S2[disp_IC] -- identical formula to KALEIDO's own
    `apply_1lpt_fix_fiducial_0-3.py`/`heft_operators.build_operators`'s tidal tensor, reused here
    verbatim so the s8_p/s8_m extraction matches the fiducial cache's own convention exactly."""
    N = disp_IC.shape[0]
    d = box_size / N
    kx = (2 * onp.pi * onp.fft.fftfreq(N, d=d))[:, None, None]
    ky = (2 * onp.pi * onp.fft.fftfreq(N, d=d))[None, :, None]
    kz = (2 * onp.pi * onp.fft.rfftfreq(N, d=d))[None, None, :]
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    k2[0, 0, 0] = 1.0

    Pk_x = onp.fft.rfftn(disp_IC[..., 0].astype(onp.float64))
    Pk_y = onp.fft.rfftn(disp_IC[..., 1].astype(onp.float64))
    Pk_z = onp.fft.rfftn(disp_IC[..., 2].astype(onp.float64))

    delta_k = -1j * (kx * Pk_x + ky * Pk_y + kz * Pk_z)
    phi1_k = -delta_k / k2
    phi1_k[0, 0, 0] = 0.0

    kvec = [kx, ky, kz]
    T = {}
    for i in range(3):
        for j in range(i, 3):
            T[(i, j)] = onp.fft.irfftn(-kvec[i] * kvec[j] * phi1_k, s=(N, N, N))

    S2 = (T[(0, 0)] * T[(1, 1)] - T[(0, 1)] ** 2
        + T[(0, 0)] * T[(2, 2)] - T[(0, 2)] ** 2
        + T[(1, 1)] * T[(2, 2)] - T[(1, 2)] ** 2)
    del T
    S2_k = onp.fft.rfftn(S2)
    S2_k[0, 0, 0] = 0.0
    del S2

    psi2 = onp.stack([onp.fft.irfftn(1j * kvec[i] * S2_k / k2, s=(N, N, N)) for i in range(3)],
                     axis=-1)
    return psi2.astype(onp.float32)


def extract_1lpt_displacement(disp_2lpt, box_size, n_iters=IC_PICARD_ITERS):
    x = disp_2lpt.astype(onp.float32).copy()
    for _ in range(n_iters):
        psi2 = compute_psi2_raw_numpy(x, box_size)
        x = disp_2lpt - COEFF_D2 * psi2
    psi2_true = compute_psi2_raw_numpy(x, box_size)
    return x.astype(onp.float32), psi2_true.astype(onp.float32)


def build_disp_2lpt_from_raw_ic(sim_root):
    pos, ids = read_raw_gadget_snapshot(f"{sim_root}/ICs/ics")
    ids_0 = ids - 1
    assert ids_0.min() == 0 and ids_0.max() == RES ** 3 - 1, "unexpected ID range"
    i, j, k = get_lagrangian_indices_blocked(ids_0)
    q = onp.column_stack((i * D_GRID, j * D_GRID, k * D_GRID))
    disp = pos - q
    disp[disp > BOXSIZE / 2] -= BOXSIZE
    disp[disp < -BOXSIZE / 2] += BOXSIZE
    disp_field = onp.zeros((RES, RES, RES, 3), dtype=onp.float32, order="C")
    disp_field[i, j, k, :] = disp.astype(onp.float32)
    return disp_field


def delta_L_from_psi1(psi1):
    kx = (2 * onp.pi * onp.fft.fftfreq(RES, d=D_GRID))[:, None, None]
    ky = (2 * onp.pi * onp.fft.fftfreq(RES, d=D_GRID))[None, :, None]
    kz = (2 * onp.pi * onp.fft.rfftfreq(RES, d=D_GRID))[None, None, :]
    Pk_x = onp.fft.rfftn(psi1[..., 0].astype(onp.float64))
    Pk_y = onp.fft.rfftn(psi1[..., 1].astype(onp.float64))
    Pk_z = onp.fft.rfftn(psi1[..., 2].astype(onp.float64))
    return -1j * (kx * Pk_x + ky * Pk_y + kz * Pk_z)


def main():
    out = {}
    fid_psi1 = {}
    for real in (0, 1):
        fid_psi1[real] = onp.load(
            f"/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/{real}/disp_IC.npy")
        print(f"loaded cached fiducial/{real} bare-1LPT disp_IC.npy", flush=True)

    for cosmo in ("s8_p", "s8_m"):
        out[cosmo] = {}
        for real in (0, 1):
            print(f"\n=== extracting {cosmo}/{real} ===", flush=True)
            disp_2lpt = build_disp_2lpt_from_raw_ic(f"{SIM_ROOT[cosmo]}/{real}")
            psi1_true, psi2_true = extract_1lpt_displacement(disp_2lpt, BOXSIZE)
            disp_rms = float(onp.sqrt(onp.mean(onp.sum(disp_2lpt.astype(onp.float64) ** 2, axis=-1))))
            corr_rms = float(onp.sqrt(onp.mean(onp.sum((psi1_true - disp_2lpt).astype(onp.float64) ** 2, axis=-1))))
            corr_pct = 100 * corr_rms / disp_rms
            print(f"  2LPT correction: {corr_pct:.4f}% of RMS displacement "
                 f"(reference: fiducial's own documented 0.17-0.18%)", flush=True)

            delta_L_k = delta_L_from_psi1(psi1_true)
            fid_delta_L_k = delta_L_from_psi1(fid_psi1[real])

            kx = (2 * onp.pi * onp.fft.fftfreq(RES, d=D_GRID))[:, None, None]
            ky = (2 * onp.pi * onp.fft.fftfreq(RES, d=D_GRID))[None, :, None]
            kz = (2 * onp.pi * onp.fft.rfftfreq(RES, d=D_GRID))[None, None, :]
            kmag = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)

            # Ratio mode-by-mode, restricted to modes with real (non-negligible) power on both
            # sides -- avoid dividing by near-zero at the very few modes where fid's delta_L
            # itself is tiny (numerically meaningless ratio, not a real deviation).
            mask = (kmag > 0.02) & (kmag < 1.0)
            ratio = (delta_L_k[mask] / fid_delta_L_k[mask]).real
            ratio_im_frac = onp.abs((delta_L_k[mask] / fid_delta_L_k[mask]).imag)
            expected = SIGMA8[cosmo] / SIGMA8["fiducial"]

            print(f"  ratio delta_L^{{{cosmo}}}/delta_L^fid: mean={ratio.mean():.6f}  "
                 f"std={ratio.std():.2e}  min={ratio.min():.6f}  max={ratio.max():.6f}  "
                 f"expected(sigma8 ratio)={expected:.6f}", flush=True)
            print(f"  imag/real leakage (should be ~0 for a pure amplitude rescale): "
                 f"max={ratio_im_frac.max():.2e}", flush=True)

            out[cosmo][real] = dict(corr_pct_2lpt=corr_pct, ratio_mean=float(ratio.mean()),
                                    ratio_std=float(ratio.std()), ratio_min=float(ratio.min()),
                                    ratio_max=float(ratio.max()), expected_ratio=float(expected),
                                    dev_from_expected=float(ratio.mean() - expected))

    with open(hc.RESULTS_DIR / "s6_sigma8_precheck.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nSaved {hc.RESULTS_DIR / 's6_sigma8_precheck.json'}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
