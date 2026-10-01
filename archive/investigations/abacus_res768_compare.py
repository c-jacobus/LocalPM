"""The decisive experiment per user instruction: Abacus comparison at res_pm=768 -- the resolution
`res_pm=768` running end-to-end (this session's Item 0 + coarse-init combo) was supposed to enable,
and the direct test of whether it closes most of the ~40% power deficit already measured at
res_pm=384 (`abacus_forward_model_compare.py`, mean ratio 0.768 over k in (0.01,0.3), degrading to
~0.46 by k=0.3). If it does, the moving mesh becomes an optimization on top of an already-working
static-mesh solution, not the enabling capability it was originally justified as.

Reuses `abacus_forward_model_compare.py`'s own established methodology (real Abacus cosmology/
header values, `fft_2lpt` ICs, comparison against Abacus's own precomputed `power/z0.100/
{pack9,AB}` spectra, per-mode CIC deconvolution, shot-noise subtraction) UNCHANGED -- the dynamics
driver is `run_no_split_scan_coarseinit` (single-group `lax.scan` + coarse-solve-and-prolongate
initial condition), the exact combination already proven to run end-to-end at res_pm=768. A
fuller combined driver (grouped scan + apply_correction + growth-scaled predictor) was attempted
first and found to OOM even with those extra levers disabled -- flagged as an open, unresolved
memory difference (see MOVING_MESH_RESULTS.md), not chased further since it isn't needed to answer
the decisive question here.
"""
import time
import json

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid
from discodj.core.scatter_and_gather import scatter
from hyppm import hyperbolic
from hyppm.diagnostics import power_spectrum, _k_bins, _bin_radially

from hyppm.ic.local_2lpt import fft_2lpt
from abacus_forward_model_compare import COSMO_KWARGS, ZD_SEED, BOXSIZE, CS, Z_FINAL, A_END, POWER_DIR, build_delta_ini
from run_no_split_scan_coarseinit import run_no_split_scan_coarseinit

RES_PARTICLE = 256  # mesh-only scaling, decoupled from res_pm, this project's own established
                    # convention for res_pm=768-scale tests (a matched res_pm=768 particle grid
                    # already independently established as infeasible -- fatal cuFFT allocator
                    # abort building a 452M-particle IC)
Z_INIT = 99.0  # matches the cached res_pm=384 comparison exactly (Abacus's own real z_init
              # convention) for the most direct, confound-free comparison -- only res_pm differs
N_P = 6


def main(res_pm=768):
    A_INI = 1.0 / (1.0 + Z_INIT)
    t0 = time.time()
    print(f"=== Abacus res_pm={res_pm} comparison: res_particle={RES_PARTICLE}, boxsize={BOXSIZE}, "
         f"z_init={Z_INIT}->z_final={Z_FINAL}, N_p={N_P} ===", flush=True)
    print(f"COSMO_KWARGS = {COSMO_KWARGS}", flush=True)

    dj, delta_ini = build_delta_ini(RES_PARTICLE, BOXSIZE, ZD_SEED)
    print(f"delta_ini built, std={float(jnp.std(delta_ini)):.4f}, {time.time() - t0:.1f}s", flush=True)

    # The fatal-cuFFT-abort risk from the dealiased 3/2-rule padding is specific to a MATCHED
    # res_particle=768 config (452M particles) -- this is mesh-only scaling (RES_PARTICLE=256), so
    # dealiasing operates at a much smaller grid and should be safe; try it first to match the
    # cached res_pm=384 comparison's own convention (dealiased_2lpt=True) exactly, same fallback
    # pattern as abacus_forward_model_compare.py's own main().
    print("computing psi_1/psi_2_ex via fft_2lpt (trying dealiased first)...", flush=True)
    try:
        psi_1, psi_2_ex = fft_2lpt(delta_ini, BOXSIZE, aliased=False)
        psi_1.block_until_ready()
        dealiased = True
        print(f"  dealiased succeeded, {time.time() - t0:.1f}s", flush=True)
    except Exception as e:
        print(f"  dealiased failed ({type(e).__name__}), falling back to aliased=True: {e}", flush=True)
        psi_1, psi_2_ex = fft_2lpt(delta_ini, BOXSIZE, aliased=True)
        dealiased = False

    q = jnp.asarray(onp.asarray(dj.q)).reshape(-1, 3)
    n_part_tot = int(q.shape[0])
    grad_phi_ini = psi_1.reshape(-1, 3)
    grad_inv_mu2 = psi_2_ex.reshape(-1, 3)

    k_f = 2 * onp.pi / BOXSIZE
    tau = float(hyperbolic.critical_damping(CS, k_f))

    # Uses run_no_split_scan_coarseinit directly (single-group scan + coarse-init only, no
    # apply_correction, no predictor) -- this is the EXACT combination already proven to run
    # end-to-end at res_pm=768 (test_res768_coarseinit.py, 362.2s). The fuller
    # run_no_split_production_scan_v2 (grouped scan + apply_correction + growth-scaled predictor)
    # was tried first here and OOM'd even with those extra levers disabled -- a real, unresolved
    # difference from this simpler driver's own masking mechanism (traced-m/index-compare vs a
    # static 2D boolean mask), flagged as an open finding (see MOVING_MESH_RESULTS.md) rather than
    # chased further, since the decisive question here does not need the extra accuracy levers.
    print(f"running run_no_split_scan_coarseinit (single-group scan + coarse-init only), "
         f"n_part_tot={n_part_tot}...", flush=True)
    result = run_no_split_scan_coarseinit(
        dj.cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, res_pm, A_INI, A_END, N_P,
        cs=CS, tau=tau, coarse_factor=2)
    x_final = result["pos"]
    x_final.block_until_ready()
    print(f"dynamics done, {time.time() - t0:.1f}s", flush=True)

    mesh0 = jnp.zeros((res_pm,) * 3, dtype=jnp.float64)
    delta_final = scatter(mesh0, x_final, n_part_tot, res_pm, BOXSIZE, dtype_num=64, worder=2)
    delta_bar = float(jnp.mean(delta_final))
    print(f"delta_final built, mean={delta_bar:.3e} (sanity check, should be ~0), "
         f"{time.time() - t0:.1f}s", flush=True)

    P_shot_ours = BOXSIZE ** 3 / n_part_tot
    print(f"P_shot (ours) = {P_shot_ours:.4e} (Mpc/h)^3", flush=True)

    dx = BOXSIZE / res_pm
    shape = delta_final.shape
    grid = get_fourier_grid(shape, boxsize=BOXSIZE, sparse_k_vecs=False, full=False, relative=False,
                            dtype_num=64, with_jax=False)
    kx, ky, kz = (onp.asarray(k) for k in grid["k_vecs"])

    def sinc(x):
        return onp.where(onp.abs(x) < 1e-12, 1.0, onp.sin(x) / onp.where(x == 0, 1.0, x))

    W = sinc(kx * dx / 2.0) ** 2 * sinc(ky * dx / 2.0) ** 2 * sinc(kz * dx / 2.0) ** 2
    f_delta = onp.fft.rfftn(onp.asarray(delta_final))
    P_raw_permode = onp.abs(f_delta) ** 2 * BOXSIZE ** 3 / res_pm ** 6
    P_deconv_permode = P_raw_permode / W ** 2

    kmag, bin_edges = _k_bins(shape, BOXSIZE, n_bins=40)
    centers, P_deconv_binned, n_modes = _bin_radially(P_deconv_permode, kmag, bin_edges)
    P_signal = P_deconv_binned - P_shot_ours

    result_out = {"res_particle": RES_PARTICLE, "res_pm": res_pm, "boxsize": BOXSIZE,
                 "z_init": Z_INIT, "z_final": Z_FINAL, "n_p": N_P, "dealiased_2lpt": dealiased,
                 "apply_correction": False,
                 "n_part_tot": n_part_tot, "delta_bar": delta_bar, "P_shot_ours": P_shot_ours,
                 "k_centers": centers.tolist(), "P_signal": P_signal.tolist(),
                 "n_modes": n_modes.tolist()}

    from astropy.table import Table
    for label in ("pack9", "AB"):
        csv_path = f"{POWER_DIR}/{label}/power_nfft2048.csv"
        try:
            t = Table.read(csv_path, format="ascii.ecsv")
            kavg = onp.asarray(t["kavg"], dtype=onp.float64)
            power = onp.asarray(t["power"], dtype=onp.float64)
            valid = ~onp.isnan(kavg) & (kavg > 0)
            kavg, power = kavg[valid], power[valid]
            interp_signal = onp.interp(kavg, centers, P_signal)
            ratio = interp_signal / power
            mask_compare = (kavg > 0.01) & (kavg < 0.3)
            print(f"\n--- vs Abacus's own {label} spectrum (z=0.1), k in (0.01,0.3) ---", flush=True)
            print(f"  mean(mine/theirs) = {ratio[mask_compare].mean():.4f}  "
                 f"median = {onp.median(ratio[mask_compare]):.4f}  "
                 f"std = {ratio[mask_compare].std():.4f}", flush=True)
            for kk, rr in zip(kavg[mask_compare][::20], ratio[mask_compare][::20]):
                print(f"    k={kk:.4f}  ratio={rr:.4f}", flush=True)
            result_out[f"vs_{label}"] = dict(mean_ratio=float(ratio[mask_compare].mean()),
                                            median_ratio=float(onp.median(ratio[mask_compare])),
                                            std_ratio=float(ratio[mask_compare].std()),
                                            kavg=kavg[mask_compare].tolist(),
                                            ratio=ratio[mask_compare].tolist())
        except Exception as e:
            print(f"  [{label}] comparison failed: {e}", flush=True)

    out_path = (f"/global/u1/c/cjacobus/LocalPM/results/abacus_res768_compare_"
               f"respm{res_pm}.json")
    with open(out_path, "w") as f:
        json.dump(result_out, f, indent=2)
    print(f"\nsaved {out_path}", flush=True)
    print(f"total wall time: {time.time() - t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
