"""Minimal reader of RAMSES particle outputs (part_NNNNN.outCCCCC, file descriptor version 1), for the galaxy-zoom visualizations
(visualizations/make_ic_galaxy_zoom.py, slurm/vis_galaxy_zoom.sbatch). No yt / pynbody in the project envs.

    P = read_particles(output_dir, fields=("position_x", ..., "family"), box=None)
    info = read_info(output_dir)

Positions are returned in h^-1 Mpc (comoving, box units x boxlen in Mpc/h), masses in h^-1 Msun, birth_time as stored (conformal).
box: optional (lo, hi) in h^-1 Mpc to keep only particles inside (applied per file, so memory stays small).
"""
import glob
import os

import numpy as np

_DT = {"d": np.float64, "i": np.int32, "b": np.int8, "q": np.int64, "f": np.float32}


def read_info(out):
    num = os.path.basename(out.rstrip("/")).split("_")[-1]
    info = {}
    for line in open(os.path.join(out, f"info_{num}.txt")):
        if "=" in line:
            k, v = [s.strip() for s in line.split("=", 1)]
            try:
                info[k] = float(v)
            except ValueError:
                info[k] = v
    return info


def _records(buf):
    """split a Fortran sequential unformatted file into its records (4-byte markers)"""
    recs, p = [], 0
    while p < len(buf):
        n = int(np.frombuffer(buf, np.int32, 1, p)[0])
        recs.append(buf[p + 4:p + 4 + n])
        p += n + 8
    return recs


def read_particles(out, fields=("position_x", "position_y", "position_z", "mass", "family"), box=None):
    info = read_info(out)
    num = os.path.basename(out.rstrip("/")).split("_")[-1]
    desc = []
    for line in open(os.path.join(out, "part_file_descriptor.txt")):
        if line.startswith("#"):
            continue
        i, name, t = [s.strip() for s in line.split(",")]
        desc.append((name, t))
    # cosmological units: H0 in km/s/Mpc; positions in box units -> h^-1 Mpc; mass in code units -> h^-1 Msun
    h = info["H0"] / 100
    L = info["unit_l"] / 3.0857e24 * h / info["aexp"]                 # box length in comoving h^-1 Mpc
    M = info["unit_d"] * info["unit_l"] ** 3 / 1.989e33 * h
    need = set(fields) | ({"position_x", "position_y", "position_z"} if box is not None else set())
    out_ = {f: [] for f in fields}
    for fn in sorted(glob.glob(os.path.join(out, f"part_{num}.out*"))):
        recs = _records(open(fn, "rb").read())
        hdr = 8
        cols = {}
        for (name, t), r in zip(desc, recs[hdr:]):
            if name in need:
                cols[name] = np.frombuffer(r, _DT[t]).copy()
        if not cols or len(next(iter(cols.values()))) == 0:
            continue
        for a in "xyz":
            if f"position_{a}" in cols:
                cols[f"position_{a}"] = cols[f"position_{a}"] * L
        if "mass" in cols:
            cols["mass"] = cols["mass"] * M
        keep = slice(None)
        if box is not None:
            lo, hi = box
            keep = np.ones(len(cols["position_x"]), bool)
            for k, a in enumerate("xyz"):
                keep &= (cols[f"position_{a}"] >= lo[k]) & (cols[f"position_{a}"] < hi[k])
        for f in fields:
            out_[f].append(cols[f][keep])
    return {f: np.concatenate(v) if v else np.zeros(0) for f, v in out_.items()}, info
