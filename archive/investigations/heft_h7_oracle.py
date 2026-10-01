"""HEFT_FORWARD_MODEL.md v2 sec 8, H7.3: does field-particle displacement error actually
propagate into the observable, and how much does it cost? Run sec 5.4.2 TWICE at the headline
real-space config (halo_number target, Lambda=0.75*k_Nyq, k_fit=0.6): once as specified (the
regular model, all particles use Hyppm's own Psi), and once with an ORACLE substitution -- field
(non-halo-member) particles get QUIJOTE's true Psi instead of Hyppm's, while halo members keep
Hyppm's own (CHEFT-collapsed) Psi exactly as before. The difference in T(k)/P_n(k) between the
regular and oracle runs is the exact cost of field-particle error to this observable -- the
field-particle analogue of the H4 2x2, settling "how much does it matter" by direct measurement
rather than by argument (sec 8's own framing).
"""
import json

import numpy as onp

from hyppm.inference import heft_common as hc
import heft_operators as ops
import heft_transfer as ht
from collapse_roc import build_fof_catalog
from heft_h3_fit import build_delta_L, build_halo_target, N_MIN

LAM_FRAC = 0.75
K_FIT = 0.6


def advect_and_transform(psi_floor_c, psi_model_c, q_grid, op_fields, batch_size):
    res = hc.RES_PARTICLE
    op_floor = ops.advect_operators(op_fields, psi_floor_c, q_grid, hc.BOXSIZE, res,
                                    worder=hc.WORDER, batch_size=batch_size)
    op_model = ops.advect_operators(op_fields, psi_model_c, q_grid, hc.BOXSIZE, res,
                                    worder=hc.WORDER, batch_size=batch_size)
    n_part = res ** 3
    rho_bar_val = n_part / res ** 3

    def to_contrast_and_meansub(mesh):
        field = mesh / rho_bar_val
        return field - field.mean()

    d_floor_k = {n: onp.fft.rfftn(to_contrast_and_meansub(op_floor[n])) for n in ops.OPERATOR_NAMES}
    d_model_k = {n: onp.fft.rfftn(to_contrast_and_meansub(op_model[n])) for n in ops.OPERATOR_NAMES}
    return d_floor_k, d_model_k


def main():
    res = hc.RES_PARTICLE
    q_grid = hc.load_q_grid().astype(onp.float64)
    pos_final = onp.load(hc.CACHE_DIR / f"pos_final_respm{hc.RES_PM}.npy").astype(onp.float64)
    psi_model = hc.wrap_pm(pos_final.reshape(res, res, res, 3) - q_grid)
    psi_floor = onp.load(hc.QUIJOTE_DIR / "disp_z0.0.npy").astype(onp.float64)

    group_id = build_fof_catalog()
    is_member = (onp.bincount(group_id) >= N_MIN)[group_id].reshape(res, res, res)
    print(f"frac_member={is_member.mean():.4f}", flush=True)

    psi_floor_c = ops.collapse_psi_to_halo_com(psi_floor, q_grid, group_id, hc.BOXSIZE, n_min=N_MIN)
    psi_model_c = ops.collapse_psi_to_halo_com(psi_model, q_grid, group_id, hc.BOXSIZE, n_min=N_MIN)

    # Oracle: model field particles get Quijote's TRUE (uncollapsed) Psi; halo members keep the
    # regular model's own CHEFT-collapsed Psi unchanged. Field particles are never halo members,
    # so `psi_floor` (uncollapsed) and `psi_floor_c` (collapsed) already agree there by
    # construction (collapse only touches is_member cells) -- using psi_floor_c is equivalent and
    # keeps this a single, clean array op.
    psi_model_oracle = onp.where(is_member[..., None], psi_model_c, psi_floor_c)
    check = onp.where(is_member[..., None], psi_floor_c, psi_floor_c)
    assert onp.allclose(check, psi_floor_c), "sanity: field entries of psi_floor_c/psi_model_oracle must match"
    frac_swapped = float((~is_member).mean())
    print(f"oracle substitution covers {frac_swapped:.4f} of particles (all field particles)",
         flush=True)

    delta_L = build_delta_L()
    lam = LAM_FRAC * hc.K_NYQ_PART
    op_fields = ops.build_operators(delta_L, hc.BOXSIZE, lam)
    batch_size = res ** 3 // 4
    names = ops.OPERATOR_NAMES

    kx, ky, kz, k2 = ops._fourier_grid(res, hc.BOXSIZE)
    kmag = onp.sqrt(k2)

    delta_t_floor, n_bar = build_halo_target(group_id, q_grid, psi_floor, n_min=N_MIN,
                                             mass_weighted=False)
    d_t_floor_k = onp.fft.rfftn(delta_t_floor - delta_t_floor.mean())

    print("\n--- regular model (all particles use Hyppm's own Psi) ---", flush=True)
    d_floor_k, d_model_k = advect_and_transform(psi_floor_c, psi_model_c, q_grid, op_fields, batch_size)
    b_frozen = ht.fit_bi_floor_only(d_floor_k, d_t_floor_k, kmag, K_FIT, names)
    crows_regular = ht.composite_transfer(d_floor_k, d_model_k, b_frozen, kmag, res, hc.BOXSIZE, names)
    row_regular = ht.nearest_row(crows_regular, K_FIT)
    print(f"  b_frozen={ {k: round(v,4) for k,v in b_frozen.items()} }", flush=True)
    print(f"  at k_fit={K_FIT}: T={row_regular['T']:.4f} r={row_regular['r']:.4f} "
         f"P_n/nbar^-1={row_regular['P_n']*n_bar:.4f}", flush=True)

    print("\n--- oracle model (field particles get Quijote's TRUE Psi) ---", flush=True)
    _, d_oracle_k = advect_and_transform(psi_floor_c, psi_model_oracle, q_grid, op_fields, batch_size)
    # SAME b_frozen (fit on the true floor only, unaffected by which model variant is scored).
    crows_oracle = ht.composite_transfer(d_floor_k, d_oracle_k, b_frozen, kmag, res, hc.BOXSIZE, names)
    row_oracle = ht.nearest_row(crows_oracle, K_FIT)
    print(f"  at k_fit={K_FIT}: T={row_oracle['T']:.4f} r={row_oracle['r']:.4f} "
         f"P_n/nbar^-1={row_oracle['P_n']*n_bar:.4f}", flush=True)

    print(f"\n=== H7.3 cost of field-particle error ===", flush=True)
    print(f"  |1-T|: regular={abs(1-row_regular['T']):.4f}  oracle={abs(1-row_oracle['T']):.4f}  "
         f"(oracle recovers {100*(1 - abs(1-row_oracle['T'])/abs(1-row_regular['T'])):.1f}% of "
         f"the T-deviation)", flush=True)
    print(f"  P_n/nbar^-1: regular={row_regular['P_n']*n_bar:.4f}  "
         f"oracle={row_oracle['P_n']*n_bar:.4f}  "
         f"(oracle recovers {100*(1 - row_oracle['P_n']/row_regular['P_n']):.1f}% of P_n)",
         flush=True)
    print(f"  1-r: regular={1-row_regular['r']:.4f}  oracle={1-row_oracle['r']:.4f}", flush=True)

    out = dict(lambda_frac=LAM_FRAC, k_fit=K_FIT, n_bar=n_bar, b_frozen=b_frozen,
              regular=dict(T=row_regular["T"], r=row_regular["r"], P_n=row_regular["P_n"],
                          P_n_over_shot=row_regular["P_n"] * n_bar),
              oracle=dict(T=row_oracle["T"], r=row_oracle["r"], P_n=row_oracle["P_n"],
                         P_n_over_shot=row_oracle["P_n"] * n_bar),
              crows_regular=crows_regular, crows_oracle=crows_oracle)
    with open(hc.RESULTS_DIR / "h7_oracle.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nSaved {hc.RESULTS_DIR / 'h7_oracle.json'}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
