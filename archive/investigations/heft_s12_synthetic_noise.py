"""HEFT_FORWARD_MODEL.md Session 12, item 3: measure (do not assume) the Delta_ln_sigma8(sigma)
scaling exponent for halo-member COM displacement error, via a synthetic-noise-injection test.

Mechanism under test: a random per-halo COM displacement with rms sigma (per Cartesian component)
damps that halo's contribution to the field as <exp(i k.eps)> = exp(-k^2 sigma^2/2) (exact, for an
isotropic Gaussian eps with iid N(0,sigma^2) components -- k.eps ~ N(0, sigma^2 |k|^2)). If
(1-T) ~ sigma^2 and (by the established scale-independence of the sigma_8 bias mechanism)
Delta_ln_sigma8 ~ sigma^2 too, reducing the current ~1.3% bias to the 0.3% gate needs sigma ->
sigma/sqrt(4.3) = 2.1x tighter COM accuracy. If the true exponent is 1 (linear, e.g. if the
dominant effect is an INCOHERENT scatter/noise excess rather than a coherent damping), the same
reduction needs sigma/4.3, i.e. a full 4.3x improvement. This script measures the exponent directly
rather than assuming either.

No new hyppm/BullFrog advection: takes the ALREADY-CACHED floor displacement (Quijote's real
disp_z0.0.npy) and FoF catalog, CHEFT-collapses it exactly as the headline pipeline does, then
perturbs EVERY already-collapsed halo's single COM value by one random 3-vector (rms=sigma per
component, shared/nested across sigma via a single unit-Gaussian draw scaled by sigma, to reduce
noise-to-noise scatter when fitting the exponent) -- a pure post-processing step on the cached
floor field. Only the (cheap) TSC-deposit/operator-advection step is repeated per sigma value, not
any new gravity solve or 2LPT/BullFrog dynamics.
"""
import json

import numpy as onp

from hyppm.inference import heft_common as hc
import heft_operators as ops
import heft_transfer as ht
from collapse_roc import build_fof_catalog
from heft_h3_fit import build_delta_L, N_MIN
from heft_s8_sigma8_bias import (build_fiducial_d_i_k, build_cosmo_d_floor_k, project_orthogonal,
                                 FIDUCIAL_B, NAMES, K_FIT, LAM_FRAC)
from heft_s6_sigma8_precheck import SIGMA8

import os

RES = hc.RES_PARTICLE
SIGMA_LIST = [0.0, 0.02, 0.05, 0.08, 0.12, 0.16, 0.20, 0.28, 0.40]  # Mpc/h, per-component rms
SEED = int(os.environ.get("HEFT_S12_SEED", "12345"))


def main():
    q_grid = hc.load_q_grid().astype(onp.float64)
    psi_floor = onp.load(hc.QUIJOTE_DIR / "disp_z0.0.npy").astype(onp.float64)
    group_id = build_fof_catalog()

    print("=== building TRUE fiducial floor/model + s8_p/s8_m (for S, n_bar, projection basis) "
         "===", flush=True)
    d_floor_fid, d_model_fid, d_t_floor_fid, n_bar = build_fiducial_d_i_k()
    d_floor_p = build_cosmo_d_floor_k("s8_p", 0)
    d_floor_m = build_cosmo_d_floor_k("s8_m", 0)

    kx, ky, kz, k2 = ops._fourier_grid(RES, hc.BOXSIZE)
    kmag = onp.sqrt(k2)
    dlnsigma8 = onp.log(SIGMA8["s8_p"]) - onp.log(SIGMA8["s8_m"])
    norm = hc.BOXSIZE ** 3 / RES ** 6
    one_over_nbar = 1.0 / n_bar

    dg_floor_fid = sum(FIDUCIAL_B[n] * d_floor_fid[n] for n in NAMES)
    dg_floor_p = sum(FIDUCIAL_B[n] * d_floor_p[n] for n in NAMES)
    dg_floor_m = sum(FIDUCIAL_B[n] * d_floor_m[n] for n in NAMES)
    S = ((dg_floor_p - dg_floor_m) / dlnsigma8).ravel()

    sel = (kmag.ravel() > 0) & (kmag.ravel() < K_FIT)
    basis_floor = [d_floor_fid[n].ravel() for n in NAMES]
    S_perp, _ = project_orthogonal(S, basis_floor, sel)

    edges = ht.shell_bin_edges(kmag, RES)
    idx = ht._bin_index(kmag, edges)

    delta_L = build_delta_L()
    lam = LAM_FRAC * hc.K_NYQ_PART
    op_fields = ops.build_operators(delta_L, hc.BOXSIZE, lam)
    batch_size = RES ** 3 // 4

    n_part = RES ** 3
    rho_bar_val = n_part / RES ** 3

    def to_cm(mesh):
        f = mesh / rho_bar_val
        return f - f.mean()

    psi_floor_c_true = ops.collapse_psi_to_halo_com(psi_floor, q_grid, group_id, hc.BOXSIZE,
                                                    n_min=N_MIN)

    rng = onp.random.default_rng(SEED)
    n_groups = int(group_id.max()) + 1
    counts = onp.bincount(group_id, minlength=n_groups)
    valid = counts >= N_MIN
    z_unit = rng.standard_normal((n_groups, 3))  # shared unit draw, scaled by sigma below

    results = []
    for sigma in SIGMA_LIST:
        if sigma > 0:
            shift_by_group = onp.where(valid[:, None], sigma * z_unit, 0.0)
            shift = shift_by_group[group_id].reshape(RES, RES, RES, 3)
            psi_floor_c_synth = psi_floor_c_true + shift
        else:
            psi_floor_c_synth = psi_floor_c_true

        op_synth = ops.advect_operators(op_fields, psi_floor_c_synth, q_grid, hc.BOXSIZE, RES,
                                        worder=hc.WORDER, batch_size=batch_size)
        d_floor_synth_k = {n: onp.fft.rfftn(to_cm(op_synth[n])) for n in NAMES}

        dg_floor_synth = sum(FIDUCIAL_B[n] * d_floor_synth_k[n] for n in NAMES)
        delta_M_synth = (dg_floor_synth - dg_floor_fid).ravel()
        delta_M_perp, _ = project_orthogonal(delta_M_synth, basis_floor, sel)

        crows = ht.composite_transfer(d_floor_fid, d_floor_synth_k, FIDUCIAL_B, kmag, RES,
                                      hc.BOXSIZE, NAMES)
        Pn_by_bin = {row["k"]: row["P_n"] for row in crows}

        numerator = 0.0
        denom = 0.0
        for b in range(len(edges) - 1):
            bsel = (idx == b) & sel
            n_modes = int(bsel.sum())
            if n_modes < 1:
                continue
            k_mid = 0.5 * (edges[b] + edges[b + 1])
            Pn_k = Pn_by_bin.get(k_mid, ht.nearest_row(crows, k_mid)["P_n"])
            W_k = 1.0 / (Pn_k + one_over_nbar)
            dM = delta_M_perp[bsel]
            Sv = S_perp[bsel]
            cross_shell = onp.sum((dM * onp.conj(Sv)).real) * norm
            auto_S_shell = onp.sum(onp.abs(Sv) ** 2) * norm
            numerator += W_k * cross_shell
            denom += W_k * auto_S_shell
        dln = -numerator / denom if denom > 0 else onp.nan

        row_06 = ht.nearest_row(crows, 0.6)
        row_03 = ht.nearest_row(crows, 0.3)
        print(f"sigma={sigma:.3f} Mpc/h: Delta_ln_sigma8={dln*100:.4f}%  "
             f"T(k=0.6)={row_06['T']:.5f} (1-T)={1-row_06['T']:.5f}  "
             f"T(k=0.3)={row_03['T']:.5f} (1-T)={1-row_03['T']:.5f}", flush=True)
        results.append(dict(sigma=float(sigma), delta_lnsigma8=float(dln),
                            T_k06=float(row_06["T"]), oneminusT_k06=float(1 - row_06["T"]),
                            T_k03=float(row_03["T"]), oneminusT_k03=float(1 - row_03["T"])))

    sig = onp.array([r["sigma"] for r in results if r["sigma"] > 0])
    dl = onp.array([abs(r["delta_lnsigma8"]) for r in results if r["sigma"] > 0])
    logsig = onp.log(sig)
    logdl = onp.log(dl)
    p_M, c_M = onp.polyfit(logsig, logdl, 1)

    oneminusT = onp.array([abs(r["oneminusT_k06"]) for r in results if r["sigma"] > 0])
    p_T, c_T = onp.polyfit(logsig, onp.log(oneminusT), 1)

    print(f"\n=== FIT: |Delta_ln_sigma8(sigma)| ~ sigma^p ===", flush=True)
    print(f"  Delta_ln_sigma8: p = {p_M:.3f}  (quadratic damping predicts 2; linear/incoherent "
         f"predicts 1)", flush=True)
    print(f"  |1-T(k=0.6)|:    p = {p_T:.3f}", flush=True)
    print(f"  sigma=0 floor (numerical baseline, should be ~0): "
         f"Delta_ln_sigma8={results[0]['delta_lnsigma8']*100:.4f}%", flush=True)

    sigma_current = 0.164  # Mpc/h, established Session-3-era halo-member COM displacement rms
    reduction_factor = 1.2006 / 0.3  # headline bias %/ gate %, Session 8/9's own numbers
    sigma_required = sigma_current / (reduction_factor ** (1.0 / p_M))
    improvement_factor = sigma_current / sigma_required
    print(f"\n  Applying fitted exponent p={p_M:.3f} to sigma_current={sigma_current} Mpc/h: "
         f"sigma_required={sigma_required:.4f} Mpc/h -> {improvement_factor:.2f}x "
         f"displacement-accuracy improvement needed (naive linear estimate: 3x; "
         f"quadratic-assumed estimate: 2.1x)", flush=True)

    out = dict(sigma_list=SIGMA_LIST, results=results, p_delta_lnsigma8=float(p_M),
              p_oneminusT_k06=float(p_T), sigma_current=sigma_current,
              reduction_factor=float(reduction_factor), sigma_required=float(sigma_required),
              improvement_factor=float(improvement_factor))
    with open(hc.RESULTS_DIR / f"s12_synthetic_noise_exponent_seed{SEED}.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nSaved {hc.RESULTS_DIR / 's12_synthetic_noise_exponent.json'}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
