"""HR sim 0 truth density at z = 1 (snapdir_002) for the harness's QH_ZEND=1.0 on the 1024 lattice: the snapshot's coordinates through
analysis_delta (CIC on 1024, window divided out, GPU, batched) -> OUT/0/delta_true_1024_z1.npy. Run with QH_RES=1024."""
import glob
import os
import sys

os.environ.setdefault("QH_RES", "1024")
sys.argv = ["quijote_hr_matched_forward.py", "run", "0"]
import numpy as onp
import quijote_hr_matched_forward as H

files = sorted(glob.glob(str(H.SIMD / "snapdir_002" / "snap_002.*.hdf5")))
import hdf5plugin  # noqa: F401
import h5py
with h5py.File(files[0], "r") as h:
    print("snapdir_002 header redshift:", float(h["Header"].attrs["Redshift"]), flush=True)
pos = H.read_particles(files, ids=False)["Coordinates"]
print(f"{pos.shape[0]} particles read", flush=True)
d = H.analysis_delta(pos)
del pos
rec = H.evolved_check(d, "truth z = 1")
onp.save(H.OUT / "delta_true_1024_z1.npy", d)
print("wrote", H.OUT / "delta_true_1024_z1.npy", rec, flush=True)
