"""HEFT_FORWARD_MODEL.md Session 12, item 4 prep: real floor displacement fields + FoF catalogs at
Quijote snapnum 3 (z=0.5) / snapnum 2 (z=1.0), for the fiducial cosmology (already cached as
disp_z0.5.npy/disp_z1.0.npy -- just needs its own FoF catalog) and for s8_p/s8_m realization 0
(needs extraction from the raw Gadget snapshot at snapdir_00{snapnum}, mirroring
`heft_s6_h5_prep.py`'s own z=0 extraction step exactly, generalized to a different snapnum).

Usage: python3 heft_s12_zdep_prep.py <z>   (z in {0.5, 1.0})
"""
import sys
import time

import numpy as onp

from hyppm.inference import heft_common as hc
from heft_h0_gates import read_raw_gadget_snapshot, get_lagrangian_indices_blocked
from heft_s6_sigma8_precheck import SIM_ROOT
from collapse_roc import build_fof_catalog_from_positions

SNAPNUM_MAP = {0.5: 3, 1.0: 2}  # project convention {4:0.0, 3:0.5, 2:1.0, 1:2.0, 0:3.0}
ZDEP_DIR = hc.CACHE_DIR / "zdep"
ZDEP_DIR.mkdir(parents=True, exist_ok=True)


def prep_fiducial(z):
    tag = f"quijote_true_z{z}"
    # fiducial floor at z=0.5/1.0 is ALREADY cached (disp_z0.5.npy/disp_z1.0.npy) -- just load.
    disp_path = hc.QUIJOTE_DIR / f"disp_z{z}.npy"
    disp = onp.load(disp_path).astype(onp.float32)
    print(f"... loaded fiducial floor disp at z={z}: {disp_path}", flush=True)
    q_grid = hc.load_q_grid()
    pos_eul = ((q_grid + disp) % hc.BOXSIZE).reshape(-1, 3).astype(onp.float32)
    build_fof_catalog_from_positions(pos_eul, tag=tag)
    return disp


def prep_s8(cosmo_name, realization, z, snapnum):
    tag = f"h5_{cosmo_name}_{realization}_z{z}"
    floor_path = ZDEP_DIR / f"disp_z{z}_{cosmo_name}_{realization}.npy"
    sim_root = f"{SIM_ROOT[cosmo_name]}/{realization}"
    res = hc.RES_PARTICLE
    if floor_path.exists():
        print(f"[cache hit] {floor_path}", flush=True)
        disp_field = onp.load(floor_path)
    else:
        print(f"=== extracting real z={z} (snapnum={snapnum}) floor for {cosmo_name}_{realization} "
             f"===", flush=True)
        pos, ids = read_raw_gadget_snapshot(f"{sim_root}/snapdir_00{snapnum}/snap_00{snapnum}")
        ids_0 = ids - 1
        assert ids_0.min() == 0 and ids_0.max() == res ** 3 - 1
        i, j, k = get_lagrangian_indices_blocked(ids_0)
        q = onp.column_stack((i * hc.DX_PART, j * hc.DX_PART, k * hc.DX_PART))
        disp = hc.wrap_pm(pos - q, hc.BOXSIZE)
        disp_field = onp.zeros((res, res, res, 3), dtype=onp.float32)
        disp_field[i, j, k, :] = disp.astype(onp.float32)
        onp.save(floor_path, disp_field)
        print(f"... saved {floor_path}", flush=True)

    q_grid = hc.load_q_grid()
    pos_eul = ((q_grid + disp_field) % hc.BOXSIZE).reshape(-1, 3).astype(onp.float32)
    build_fof_catalog_from_positions(pos_eul, tag=tag)
    return disp_field


def main(z):
    snapnum = SNAPNUM_MAP[z]
    t0 = time.time()
    print(f"=== Session 12 item 4 prep: z={z} (snapnum={snapnum}) ===", flush=True)
    prep_fiducial(z)
    for cosmo_name in ("s8_p", "s8_m"):
        prep_s8(cosmo_name, 0, z, snapnum)
    print(f"=== prep DONE for z={z} in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main(float(sys.argv[1]))
