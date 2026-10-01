"""HEFT_FORWARD_MODEL.md Session 6, item 4: direct test of the advection-leakage mechanism for
O_delta/O_lap's own H0.9 closure-gate deviation. To leading order in Psi, an advected (weighted)
field's Eulerian Fourier transform is

    d_i(k) ~= O_i(k) - i k . FT[ O_i(q) Psi(q) ](k)

The intrinsic term O_i(k) is bit-identical between floor and model (same Lagrangian field, same
q). The leakage term is not, and to leading order

    1 - T_i(k) ~= - Re[ sum_shell (leak_model(k) - leak_floor(k)) * conj(O_i(k)) ]
                  / sum_shell |O_i(k)|^2

If this reproduces the measured ~1.8% (O_delta) and ~87% (O_lap) deviations at k<0.05, the
leakage mechanism is confirmed directly, not just argued from the k^4-suppression argument.
"""
import numpy as onp

from hyppm.inference import heft_common as hc
import heft_operators as ops
import heft_transfer as ht
from collapse_roc import build_fof_catalog
from heft_h3_fit import build_delta_L, N_MIN

LAM_FRAC = 0.75


def leakage_term(O_field, psi, boxsize):
    """-i k . FT[O_field(q) * psi(q)](k), the leading advection correction."""
    res = O_field.shape[0]
    kx, ky, kz, _ = ops._fourier_grid(res, boxsize)
    kvec = [kx, ky, kz]
    total = onp.zeros(kx.shape, dtype=onp.complex128)
    for a in range(3):
        prod_k = onp.fft.rfftn((O_field * psi[..., a]).astype(onp.float64))
        total = total + kvec[a] * prod_k
    return -1j * total


def main():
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

    kx, ky, kz, k2 = ops._fourier_grid(res, hc.BOXSIZE)
    kmag = onp.sqrt(k2)
    edges = ht.shell_bin_edges(kmag, res)
    idx = ht._bin_index(kmag, edges)
    lowk_sel = kmag.ravel() < 0.05

    for name in ("O_delta", "O_lap"):
        O_field = op_fields[name]
        O_k = onp.fft.rfftn(O_field.astype(onp.float64))

        leak_floor = leakage_term(O_field, psi_floor_c, hc.BOXSIZE)
        leak_model = leakage_term(O_field, psi_model_c, hc.BOXSIZE)
        diff = (leak_model - leak_floor).ravel()
        O_k_flat = O_k.ravel()

        num = onp.sum((diff[lowk_sel] * onp.conj(O_k_flat[lowk_sel])).real)
        den = onp.sum(onp.abs(O_k_flat[lowk_sel]) ** 2)
        predicted_1_minus_T = -num / den

        print(f"{name}: predicted (1-T) at k<0.05 from leakage mechanism = "
             f"{predicted_1_minus_T:.4f}", flush=True)

    print("\nReference (measured, rung 3 of the O_delta ladder, k<0.05): "
         "O_delta=1.768e-02, O_lap=8.684e-01", flush=True)


if __name__ == "__main__":
    main()
