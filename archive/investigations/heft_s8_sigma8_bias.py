"""HEFT_FORWARD_MODEL.md Session 8, item 2 (the program's result, per explicit instruction):
direct sigma_8-bias measurement, sidestepping the FROZEN-vs-FRESH b_i conditioning problem
entirely (Session 8 item 1 confirmed the wide-band constant-b_i fit's own b_delta does NOT track
the true low-k halo bias at ANY Lambda -- 0.27-0.43 vs a directly-measured 1.73-1.80 -- a real
fit-conditioning failure, not a code bug).

Define, all at the FIDUCIAL cosmology (Lambda=0.75, the established headline config):
    Delta_M(k)  = sum_i b_i * (d_i^model(k) - d_i^floor(k))      -- the model error
    S(k)        = sum_i b_i * [d_i^floor(s8_p,k) - d_i^floor(s8_m,k)] / dlnsigma8  -- signal deriv
Project BOTH onto the ORTHOGONAL COMPLEMENT of span{d_i^floor} (regress each onto the 5
d_i^floor(fiducial) basis vectors over k<k_fit, take the residual -- this is exactly "what NO
re-calibration of b_i could absorb," independent of whether the ORIGINAL b_i vector itself is a
physically meaningful bias value).
    W(k) = 1/[P_n(k) + 1/n_bar]
    Delta_ln_sigma8 / sigma_stat = - <Delta_M_perp, S_perp>_W / sqrt(<S_perp, S_perp>_W)
Gate: |Delta_sigma8| <= 0.3 sigma_stat, i.e. |this ratio| <= 0.3.
"""
import json

import numpy as onp

from hyppm.inference import heft_common as hc
import heft_operators as ops
import heft_transfer as ht
from collapse_roc import build_fof_catalog
from heft_h3_fit import build_delta_L, build_halo_target, N_MIN
from heft_s6_sigma8_precheck import SIGMA8
from heft_s6_h5_pilot import H5_DIR, build_delta_L_from_gp

LAM_FRAC = 0.75
K_FIT = 0.6
NAMES = ops.OPERATOR_NAMES
# SESSION 9 FIX: this was fit against the PRE-fix (sign-buggy) delta_L (Sessions 4-8's own
# hardcoded value, b_delta=-0.6936, b_lap=+1.1967). heft_h3_fit.build_delta_L and
# heft_s6_h5_pilot.build_delta_L_from_gp were fixed in Session 8 (delta_L now = -div(Psi), the
# standard convention) -- but this constant was NOT updated, so every call site importing it
# alongside the NOW-FIXED-sign operator fields was silently mixing an old-sign b_i with new-sign
# d_i, breaking the exact self-consistency invariance (b_i*d_i unchanged under a CONSISTENT sign
# flip) proven in Session 8. Corrected to the value fit against the fixed-sign delta_L (verified
# directly: b_delta/b_lap are the exact negatives of the old value; O_1/O_delta2/O_s2 unchanged,
# exactly as the invariance proof predicts).
FIDUCIAL_B = {"O_1": 1.0, "O_delta": 0.6935609335591083, "O_delta2": -0.1329716459991774,
             "O_s2": 0.13961477675437312, "O_lap": -1.196749689629588}


def build_fiducial_d_i_k():
    res = hc.RES_PARTICLE
    q_grid = hc.load_q_grid().astype(onp.float64)
    pos_final = onp.load(hc.CACHE_DIR / f"pos_final_respm{hc.RES_PM}.npy").astype(onp.float64)
    psi_model = hc.wrap_pm(pos_final.reshape(res, res, res, 3) - q_grid)
    psi_floor = onp.load(hc.QUIJOTE_DIR / "disp_z0.0.npy").astype(onp.float64)
    group_id = build_fof_catalog()

    psi_floor_c = ops.collapse_psi_to_halo_com(psi_floor, q_grid, group_id, hc.BOXSIZE, n_min=N_MIN)
    psi_model_c = ops.collapse_psi_to_halo_com(psi_model, q_grid, group_id, hc.BOXSIZE, n_min=N_MIN)

    delta_L = build_delta_L()
    lam = LAM_FRAC * hc.K_NYQ_PART
    op_fields = ops.build_operators(delta_L, hc.BOXSIZE, lam)
    batch_size = res ** 3 // 4
    op_floor = ops.advect_operators(op_fields, psi_floor_c, q_grid, hc.BOXSIZE, res,
                                    worder=hc.WORDER, batch_size=batch_size)
    op_model = ops.advect_operators(op_fields, psi_model_c, q_grid, hc.BOXSIZE, res,
                                    worder=hc.WORDER, batch_size=batch_size)
    n_part = res ** 3
    rho_bar_val = n_part / res ** 3

    def to_cm(mesh):
        f = mesh / rho_bar_val
        return f - f.mean()

    d_floor_k = {n: onp.fft.rfftn(to_cm(op_floor[n])) for n in NAMES}
    d_model_k = {n: onp.fft.rfftn(to_cm(op_model[n])) for n in NAMES}

    delta_t_floor, n_bar = build_halo_target(group_id, q_grid, psi_floor, n_min=N_MIN,
                                             mass_weighted=False)
    d_t_floor_k = onp.fft.rfftn(delta_t_floor - delta_t_floor.mean())
    return d_floor_k, d_model_k, d_t_floor_k, n_bar


def build_cosmo_d_floor_k(cosmo_name, realization):
    tag = f"{cosmo_name}_{realization}"
    res = hc.RES_PARTICLE
    q_grid = hc.load_q_grid().astype(onp.float64)
    gp_grid = onp.load(H5_DIR / f"gp_grid_{tag}.npy").astype(onp.float64)
    psi_floor = onp.load(hc.CACHE_DIR / f"disp_z0_h5_{tag}.npy").astype(onp.float64)
    group_id = onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse/"
                        f"fof_group_id_h5_{tag}_res512_blink0.2.npy")
    psi_floor_c = ops.collapse_psi_to_halo_com(psi_floor, q_grid, group_id, hc.BOXSIZE, n_min=N_MIN)

    delta_L = build_delta_L_from_gp(gp_grid, res, hc.BOXSIZE)
    lam = LAM_FRAC * hc.K_NYQ_PART
    op_fields = ops.build_operators(delta_L, hc.BOXSIZE, lam)
    batch_size = res ** 3 // 4
    op_floor = ops.advect_operators(op_fields, psi_floor_c, q_grid, hc.BOXSIZE, res,
                                    worder=hc.WORDER, batch_size=batch_size)
    n_part = res ** 3
    rho_bar_val = n_part / res ** 3

    def to_cm(mesh):
        f = mesh / rho_bar_val
        return f - f.mean()

    return {n: onp.fft.rfftn(to_cm(op_floor[n])) for n in NAMES}


def project_orthogonal(target_flat, basis_flats, sel):
    """Regress target[sel] onto the 5 basis vectors (real/imag stacked), return the FULL
    (all-mode) residual field with the fitted (in-span) part removed only within `sel`, and the
    ORIGINAL target elsewhere (sec 11: aggregate/operate consistently across the fit band only)."""
    X = onp.stack([b[sel] for b in basis_flats], axis=1)
    y = target_flat[sel]
    X_stacked = onp.concatenate([X.real, X.imag], axis=0)
    y_stacked = onp.concatenate([y.real, y.imag])
    coeffs, *_ = onp.linalg.lstsq(X_stacked, y_stacked, rcond=None)
    fitted = X @ coeffs
    residual = target_flat.copy()
    residual[sel] = y - fitted
    return residual, coeffs


def main():
    print("=== building fiducial d_i_k (floor, model) ===", flush=True)
    d_floor_fid, d_model_fid, d_t_floor_fid, n_bar = build_fiducial_d_i_k()
    print(f"n_bar (fiducial halo_number) = {n_bar:.4e}", flush=True)

    print("=== building s8_p/s8_m d_i_k (floor only, realization 0) ===", flush=True)
    d_floor_p = build_cosmo_d_floor_k("s8_p", 0)
    d_floor_m = build_cosmo_d_floor_k("s8_m", 0)

    res = hc.RES_PARTICLE
    kx, ky, kz, k2 = ops._fourier_grid(res, hc.BOXSIZE)
    kmag = onp.sqrt(k2)
    dlnsigma8 = onp.log(SIGMA8["s8_p"]) - onp.log(SIGMA8["s8_m"])

    # Composite fields at fiducial, using the ALREADY-established frozen b_i (Lambda=0.75,
    # k_fit=0.6) -- kept exactly as used throughout Sessions 4-7, per the formula's own
    # definition (Delta_M and S both use "b_i", the SAME vector).
    dg_floor_fid = sum(FIDUCIAL_B[n] * d_floor_fid[n] for n in NAMES)
    dg_model_fid = sum(FIDUCIAL_B[n] * d_model_fid[n] for n in NAMES)
    dg_floor_p = sum(FIDUCIAL_B[n] * d_floor_p[n] for n in NAMES)
    dg_floor_m = sum(FIDUCIAL_B[n] * d_floor_m[n] for n in NAMES)

    delta_M = (dg_model_fid - dg_floor_fid).ravel()
    S = ((dg_floor_p - dg_floor_m) / dlnsigma8).ravel()

    basis_flats = [d_floor_fid[n].ravel() for n in NAMES]
    sel = (kmag.ravel() > 0) & (kmag.ravel() < K_FIT)

    delta_M_perp, coeffs_M = project_orthogonal(delta_M, basis_flats, sel)
    S_perp, coeffs_S = project_orthogonal(S, basis_flats, sel)

    print(f"\nfraction of |Delta_M|^2 (in k<{K_FIT}) explained by the operator span: "
         f"{1 - onp.sum(onp.abs(delta_M_perp[sel])**2)/onp.sum(onp.abs(delta_M[sel])**2):.4f}",
         flush=True)
    print(f"fraction of |S|^2 (in k<{K_FIT}) explained by the operator span: "
         f"{1 - onp.sum(onp.abs(S_perp[sel])**2)/onp.sum(onp.abs(S[sel])**2):.4f}", flush=True)

    # P_n(k) at fiducial (frozen b_i), per k-shell, for the weight W(k)=1/[P_n(k)+1/n_bar].
    crows = ht.composite_transfer(d_floor_fid, d_model_fid, FIDUCIAL_B, kmag, res, hc.BOXSIZE, NAMES)
    edges = ht.shell_bin_edges(kmag, res)
    idx = ht._bin_index(kmag, edges)
    norm = hc.BOXSIZE ** 3 / res ** 6

    one_over_nbar = 1.0 / n_bar
    numerator = 0.0
    denom = 0.0
    Pn_by_bin = {row["k"]: row["P_n"] for row in crows}
    for b in range(len(edges) - 1):
        bsel = (idx == b) & sel
        n_modes = int(bsel.sum())
        if n_modes < 1:
            continue
        k_mid = 0.5 * (edges[b] + edges[b + 1])
        # nearest available P_n row for this bin (crows uses the SAME binning, so this matches
        # exactly by construction).
        Pn_k = Pn_by_bin.get(k_mid, None)
        if Pn_k is None:
            Pn_k = ht.nearest_row(crows, k_mid)["P_n"]
        W_k = 1.0 / (Pn_k + one_over_nbar)
        dM = delta_M_perp[bsel]
        Sv = S_perp[bsel]
        # per-shell aggregate cross/auto power (properly normalized), then weight by W(k) and sum.
        cross_shell = onp.sum((dM * onp.conj(Sv)).real) * norm
        auto_S_shell = onp.sum(onp.abs(Sv) ** 2) * norm
        numerator += W_k * cross_shell
        denom += W_k * auto_S_shell

    ratio = -numerator / onp.sqrt(denom) if denom > 0 else onp.nan
    print(f"\nDelta_ln_sigma8 / sigma_stat = {ratio:.5f}", flush=True)
    print(f"Gate: |Delta_sigma8| <= 0.3 sigma_stat -> |ratio| <= 0.3 -> "
         f"{'PASS' if abs(ratio) <= 0.3 else 'FAIL'}", flush=True)

    out = dict(dlnsigma8=float(dlnsigma8), n_bar=float(n_bar), ratio=float(ratio),
              frac_M_in_span=float(1 - onp.sum(onp.abs(delta_M_perp[sel])**2)/onp.sum(onp.abs(delta_M[sel])**2)),
              frac_S_in_span=float(1 - onp.sum(onp.abs(S_perp[sel])**2)/onp.sum(onp.abs(S[sel])**2)),
              gate_pass=bool(abs(ratio) <= 0.3))
    with open(hc.RESULTS_DIR / "s8_sigma8_bias.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nSaved {hc.RESULTS_DIR / 's8_sigma8_bias.json'}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
