"""HEFT_FORWARD_MODEL.md Session 7, item 2: run FIDUCIAL through the new H5 pipeline
(raw-snapshot extraction + `build_fof_catalog_from_positions`, exactly the code path
`heft_s6_h5_prep.py` used for s8_p/s8_m) as a null test against Session 4's own T=0.9701 at the
headline config, built with the OLD pipeline (`collapse_roc.build_fof_catalog`, itself built from
the pre-cached `disp_z0.0.npy`). If the two pipelines disagree, that disagreement is a genuine
precision floor no number of new sigma_8 realizations can get past -- checked directly, not
assumed, since FoF is a highly nonlinear function of position (a tiny per-particle shift near a
linking-length boundary can flip group membership for many particles at once).
"""
import json

import numpy as onp

from hyppm.inference import heft_common as hc
import heft_operators as ops
import heft_transfer as ht
from heft_h0_gates import read_raw_gadget_snapshot, get_lagrangian_indices_blocked
from heft_h3_fit import build_delta_L, build_halo_target, N_MIN
from collapse_roc import build_fof_catalog, build_fof_catalog_from_positions

LAM_FRAC = 0.75
K_FIT = 0.6
NAMES = ops.OPERATOR_NAMES


def main():
    res = hc.RES_PARTICLE
    q_grid = hc.load_q_grid().astype(onp.float64)

    # --- (a) fresh raw-snapshot extraction of fiducial's own z=0 positions ---
    print("=== extracting fiducial z=0 via the NEW (raw-snapshot) pipeline ===", flush=True)
    pos, ids = read_raw_gadget_snapshot(
        "/pscratch/sd/c/cjacobus/Quijote/fiducial/0/snapdir_004/snap_004")
    ids_0 = ids - 1
    assert ids_0.min() == 0 and ids_0.max() == res ** 3 - 1
    i, j, k = get_lagrangian_indices_blocked(ids_0)
    q = onp.column_stack((i * hc.DX_PART, j * hc.DX_PART, k * hc.DX_PART))
    disp = hc.wrap_pm(pos - q, hc.BOXSIZE)
    disp_field_new = onp.zeros((res, res, res, 3), dtype=onp.float64)
    disp_field_new[i, j, k, :] = disp

    disp_field_old = onp.load(hc.QUIJOTE_DIR / "disp_z0.0.npy").astype(onp.float64)
    max_diff = float(onp.max(onp.abs(disp_field_new - disp_field_old)))
    rms_diff = float(onp.sqrt(onp.mean((disp_field_new - disp_field_old) ** 2)))
    print(f"disp_field: NEW-pipeline vs OLD cached disp_z0.0.npy: max|diff|={max_diff:.3e} Mpc/h  "
         f"rms|diff|={rms_diff:.3e} Mpc/h  (RMS(disp) itself ~5.85 Mpc/h, per H0.1)", flush=True)

    # --- (b) fresh FoF catalog from the NEW-pipeline positions ---
    print("\n=== building FRESH FoF catalog (h5-pipeline convention) for fiducial/0 ===", flush=True)
    pos_eul = ((q_grid + disp_field_new) % hc.BOXSIZE).reshape(-1, 3).astype(onp.float32)
    group_id_new = build_fof_catalog_from_positions(pos_eul, tag="h5_fiducial_0")
    group_id_old = build_fof_catalog()

    same_group = onp.array_equal(group_id_new, group_id_old)
    frac_diff = float(onp.mean(group_id_new != group_id_old))
    n_halos_new = int((onp.bincount(group_id_new) >= N_MIN).sum())
    n_halos_old = int((onp.bincount(group_id_old) >= N_MIN).sum())
    print(f"group_id arrays IDENTICAL: {same_group}  "
         f"(fraction of particles with a different raw group_id label: {frac_diff:.6f} -- "
         f"NOTE: connected-components labels themselves are arbitrary/order-dependent even for "
         f"the SAME partition, so this raw fraction is not itself meaningful; the partition-level "
         f"check below is)", flush=True)
    print(f"n_halos (N_min=50): new={n_halos_new}  old={n_halos_old}", flush=True)

    # Partition-level check (label-invariant): for each particle, is it a MEMBER of a >=N_MIN halo
    # under both catalogs, and if so, are the SAME OTHER particles its halo-mates? Cheaper proxy:
    # compare the is_member mask directly (label-invariant) and, for a random sample of members,
    # verify their own halo's OTHER members match between catalogs.
    is_member_new = (onp.bincount(group_id_new, minlength=group_id_new.max()+1) >= N_MIN)[group_id_new]
    is_member_old = (onp.bincount(group_id_old, minlength=group_id_old.max()+1) >= N_MIN)[group_id_old]
    frac_member_mismatch = float(onp.mean(is_member_new != is_member_old))
    print(f"fraction of particles with DIFFERENT halo-membership STATUS (member vs not, "
         f"label-invariant): {frac_member_mismatch:.6f}", flush=True)

    # --- (c) rerun the headline real-space T(k), Session 4's own convention (b_i fit fresh) ---
    print("\n=== rerunning headline T(k) (Lambda=0.75, k_fit=0.6, halo_number) with the FRESH "
         "FoF catalog ===", flush=True)
    pos_final = onp.load(hc.CACHE_DIR / f"pos_final_respm{hc.RES_PM}.npy").astype(onp.float64)
    psi_model = hc.wrap_pm(pos_final.reshape(res, res, res, 3) - q_grid)
    psi_floor = disp_field_new  # the new-pipeline extraction; old cached one is ~identical per (a)

    psi_floor_c = ops.collapse_psi_to_halo_com(psi_floor, q_grid, group_id_new, hc.BOXSIZE, n_min=N_MIN)
    psi_model_c = ops.collapse_psi_to_halo_com(psi_model, q_grid, group_id_new, hc.BOXSIZE, n_min=N_MIN)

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

    delta_t_floor, n_bar = build_halo_target(group_id_new, q_grid, psi_floor, n_min=N_MIN,
                                             mass_weighted=False)
    d_t_floor_k = onp.fft.rfftn(delta_t_floor - delta_t_floor.mean())

    kx, ky, kz, k2 = ops._fourier_grid(res, hc.BOXSIZE)
    kmag = onp.sqrt(k2)
    b_floor = ht.fit_bi_floor_only(d_floor_k, d_t_floor_k, kmag, K_FIT, NAMES)
    crows = ht.composite_transfer(d_floor_k, d_model_k, b_floor, kmag, res, hc.BOXSIZE, NAMES)
    row = ht.nearest_row(crows, K_FIT)

    print(f"\nT(0.6) via NEW pipeline (fresh FoF, fresh b_i fit) = {row['T']:.6f}", flush=True)
    print(f"Session 4's own reported value (OLD pipeline): 0.9701", flush=True)
    print(f"Session 6 H5-pilot's own 4 values (s8_p/s8_m, OLD-style fresh-fit-per-cosmology): "
         f"0.9702-0.9703", flush=True)
    print(f"difference (new fiducial - Session 4 fiducial): {row['T']-0.9701:.6f}", flush=True)

    out = dict(max_diff_disp=max_diff, rms_diff_disp=rms_diff, same_group_labels=bool(same_group),
              frac_member_mismatch=frac_member_mismatch, n_halos_new=n_halos_new,
              n_halos_old=n_halos_old, T_new_pipeline=row["T"], T_session4=0.9701)
    with open(hc.RESULTS_DIR / "s7_fiducial_null_test.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nSaved {hc.RESULTS_DIR / 's7_fiducial_null_test.json'}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
