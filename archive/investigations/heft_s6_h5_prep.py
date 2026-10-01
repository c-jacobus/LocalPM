"""HEFT_FORWARD_MODEL.md Session 6, item 3: H5 pilot, prep step. For a given (cosmology,
realization) pair among {s8_p, s8_m} x {0, 1}, builds everything `heft_forward_run.py` needs
that isn't cosmology-independent: the bare-1LPT `gp_grid` (this cosmology's own D(a_ini)
normalization), runs the SAME production BullFrog config (RES_PARTICLE=512, RES_PM=768, N_P=16,
worder=3, z_ic=127->z=0) at THIS cosmology (Omega_m/h/n_s/Omega_b unchanged from fiducial --
confirmed directly from each `2LPT.param`, only Sigma8 differs), extracts the REAL Quijote z=0
floor from the raw Gadget snapshot, and builds this cosmology's own FoF halo catalog.

Usage: python3 heft_s6_h5_prep.py <s8_p|s8_m> <0|1>
"""
import sys
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm import hyperbolic

from abacus_realphase_wholebox_vs_abacus_res768 import scatter_batched, run_no_split_lowmem_fp32safe
from hyppm.inference import heft_common as hc
from heft_h0_gates import read_raw_gadget_snapshot, get_lagrangian_indices_blocked
from heft_s6_sigma8_precheck import build_disp_2lpt_from_raw_ic, extract_1lpt_displacement, SIGMA8, SIM_ROOT
from collapse_roc import build_fof_catalog_from_positions

OUT_DIR = hc.CACHE_DIR / "h5_pilot"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_cosmo_for(cosmo_name):
    kwargs = dict(hc.QUIJOTE_COSMO_KWARGS)
    kwargs["sigma8"] = SIGMA8[cosmo_name]
    dj = DiscoDJ(dim=3, res=4, boxsize=hc.BOXSIZE, cosmo=kwargs, precision="double").with_timetables()
    return dj.cosmo


def main(cosmo_name, realization):
    tag = f"{cosmo_name}_{realization}"
    sim_root = f"{SIM_ROOT[cosmo_name]}/{realization}"
    t0 = time.time()

    gp_path = OUT_DIR / f"gp_grid_{tag}.npy"
    if gp_path.exists():
        print(f"[cache hit] {gp_path}", flush=True)
    else:
        print(f"=== extracting bare 1LPT IC for {tag} ===", flush=True)
        disp_2lpt = build_disp_2lpt_from_raw_ic(sim_root)
        psi1_true, _ = extract_1lpt_displacement(disp_2lpt, hc.BOXSIZE)
        cosmo = build_cosmo_for(cosmo_name)
        D_ai = float(cosmo.Dplus(hc.A_INI))
        print(f"... D(a_ini={hc.A_INI:.6f}) = {D_ai:.6e} for {cosmo_name} (sigma8={SIGMA8[cosmo_name]})",
             flush=True)
        gp_grid = (psi1_true / D_ai).astype(onp.float32)
        onp.save(gp_path, gp_grid)
        print(f"... saved {gp_path}, {time.time()-t0:.1f}s", flush=True)

    pos_path = hc.CACHE_DIR / f"pos_final_h5_{tag}.npy"
    pi_path = hc.CACHE_DIR / f"pi_final_h5_{tag}.npy"
    if pos_path.exists() and pi_path.exists():
        print(f"[cache hit] {pos_path}", flush=True)
    else:
        print(f"=== running BullFrog dynamics for {tag} ===", flush=True)
        q_grid = hc.load_q_grid()
        gp_grid = onp.load(gp_path)
        n_part = hc.RES_PARTICLE ** 3
        q_j = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float32)
        gp_j = jnp.asarray(gp_grid.reshape(-1, 3), dtype=jnp.float32)
        gm_j = jnp.float32(0.0)
        cosmo = build_cosmo_for(cosmo_name)
        k_f_box = 2 * onp.pi / hc.BOXSIZE
        tau = float(hyperbolic.critical_damping(hc.CS, k_f_box))
        batch_size = max(1, n_part // 8)
        t1 = time.time()
        out = run_no_split_lowmem_fp32safe(cosmo, q_j, gp_j, gm_j, hc.BOXSIZE, hc.RES_PM,
                                           hc.A_INI, hc.A_END, hc.N_P, cs=hc.CS, tau=tau,
                                           dtype_num=32, worder=hc.WORDER, check_momentum=False,
                                           batch_size=batch_size)
        pos = onp.asarray(out["pos"])
        pi = onp.asarray(out["pi"])
        print(f"... dynamics done in {time.time()-t1:.1f}s, final a={out['a']:.4f}", flush=True)
        assert pos.shape[0] == n_part
        delta = onp.asarray(scatter_batched(pos, n_part, hc.RES_PARTICLE, hc.BOXSIZE, 64,
                                            hc.WORDER, batch_size=n_part // 4))
        rel_err = abs(float((delta + 1.0).sum()) - n_part) / n_part
        print(f"MASS AUDIT rel_err={rel_err:.3e}", flush=True)
        assert rel_err < 1e-8
        del delta
        onp.save(pos_path, pos.astype(onp.float32))
        onp.save(pi_path, pi.astype(onp.float32))
        print(f"... saved {pos_path}", flush=True)

    floor_path = hc.CACHE_DIR / f"disp_z0_h5_{tag}.npy"
    if floor_path.exists():
        print(f"[cache hit] {floor_path}", flush=True)
    else:
        print(f"=== extracting real z=0 floor for {tag} ===", flush=True)
        pos, ids = read_raw_gadget_snapshot(f"{sim_root}/snapdir_004/snap_004")
        ids_0 = ids - 1
        res = hc.RES_PARTICLE
        assert ids_0.min() == 0 and ids_0.max() == res ** 3 - 1
        i, j, k = get_lagrangian_indices_blocked(ids_0)
        q = onp.column_stack((i * hc.DX_PART, j * hc.DX_PART, k * hc.DX_PART))
        disp = hc.wrap_pm(pos - q, hc.BOXSIZE)
        disp_field = onp.zeros((res, res, res, 3), dtype=onp.float32)
        disp_field[i, j, k, :] = disp.astype(onp.float32)
        onp.save(floor_path, disp_field)
        print(f"... saved {floor_path}", flush=True)

        print(f"=== building FoF catalog for {tag} ===", flush=True)
        q_grid = hc.load_q_grid()
        pos_eul = ((q_grid + disp_field) % hc.BOXSIZE).reshape(-1, 3).astype(onp.float32)
        build_fof_catalog_from_positions(pos_eul, tag=f"h5_{tag}")

    print(f"=== {tag} DONE in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
