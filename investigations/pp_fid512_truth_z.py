"""Quijote fiducial 512^3 truth density at z = 0.5 and z = 1 for the harness (QH_ZEND): positions q + disp_z{z}.npy (Training numpy,
Lagrangian order), deposited with the harness's own analysis_delta (CIC on the 512 mesh, window divided out) -> OUT/fid512/delta_true_512_z{z}.npy.
Usage: QH_RES=512 python pp_fid512_truth_z.py 0.5 1.0
"""
import os
import sys

os.environ.setdefault("QH_RES", "512")
zs = [float(z) for z in sys.argv[1:]]
sys.argv = ["quijote_hr_matched_forward.py", "run", "fid512"]
import numpy as onp
import quijote_hr_matched_forward as H

Q = "/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/0"
for z in zs:
    disp = onp.load(f"{Q}/disp_z{z:.1f}.npy")
    i = onp.arange(512, dtype=onp.float32) * H.DX
    pos = disp.astype(onp.float32)
    pos[..., 0] += i[:, None, None]; pos[..., 1] += i[None, :, None]; pos[..., 2] += i[None, None, :]
    pos = onp.mod(pos.reshape(-1, 3), H.BOX)
    del disp
    d = H.analysis_delta(pos)
    rec = H.evolved_check(d, f"truth z = {z}")
    onp.save(H.OUT / f"delta_true_512_z{z:g}.npy", d)
    print("wrote", H.OUT / f"delta_true_512_z{z:g}.npy", rec, flush=True)
