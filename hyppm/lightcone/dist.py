"""Multi-node support for the chunked mosaic inference (LH_DIST=1, one process per node, 4 GPUs each).

Pattern: REPLICATED host state + rank-local chunk groups. Every rank holds the same global host arrays and
runs the same host-side arithmetic (likelihood, optimizer, diagnostics) on identical data; the chunk groups
are split round-robin across ranks (groups[RANK::NPROC]); the host-side sums over groups (galaxy field,
IC coarse grids, gradients) are completed by `allreduce`, a psum over ALL GPUs of all nodes (NCCL over the
interconnect) through a global pmap, in 256 MB pieces. No MPI dependency (mpi4py does not build in this
environment). With LH_DIST unset this module is inert: RANK 0, NPROC 1, allreduce = identity.
"""
from hyppm.settings import ENV  # the engine's settings layer (explicit Config settings -> environment -> default)
import os

import numpy as onp

DIST = ENV.get("LH_DIST", "0") == "1"
RANK, NPROC = 0, 1
_psum = None


def init():
    """call before anything touches a JAX device."""
    global RANK, NPROC
    import jax
    if DIST:
        # one process per NODE with all its GPUs: JAX's Slurm auto-detection otherwise assumes one process per
        # GPU and gives each process only device SLURM_LOCALID (the first 2-node test saw 1 local device)
        ids = list(range(int(ENV.get("LH_LOCAL_GPUS", 4))))
        if ENV.get("LH_GPU_PER_PROC", "0") == "1":
            # 2026-11-14 (BlockFrame, one process per GPU): every process SEES all the node's GPUs and binds its own by Slurm local rank.
            # Restricting visibility instead (srun --gpus-per-task=1) breaks NCCL's intra-node transport: "Cuda failure 101 invalid
            # device ordinal" at the first ppermute (gate job 61329194).
            ids = [int(ENV["SLURM_LOCALID"])]
        if ENV.get("LH_COORD"):
            # explicit (a multi-process test on ONE node, outside srun's auto-detection)
            jax.distributed.initialize(ENV["LH_COORD"], int(ENV["LH_NPROC"]), int(ENV["LH_PID"]),
                                       local_device_ids=ids)
        else:
            jax.distributed.initialize(local_device_ids=ids)
        RANK, NPROC = jax.process_index(), jax.process_count()
        print(f"[dist] rank {RANK}/{NPROC}: {jax.local_device_count()} local / {jax.device_count()} global devices", flush=True)
    return RANK, NPROC


def local_devices(n=4):
    import jax
    return jax.local_devices()[:n]


def mine(seq):
    """this rank's share of a list of chunk groups (round-robin)."""
    return list(seq)[RANK::NPROC]


def allreduce(x, piece=1 << 26):
    """sum of a host array over all ranks (every rank gets the result)."""
    if NPROC == 1:
        return x
    import jax
    global _psum
    if _psum is None:
        _psum = jax.pmap(lambda v: jax.lax.psum(v, "i"), axis_name="i")      # over all global devices
    shp = onp.shape(x)                                 # ascontiguousarray promotes a 0-d array to 1-d
    xn = onp.ascontiguousarray(onp.asarray(x))
    flat = xn.reshape(-1)
    out = onp.empty_like(flat)
    nloc = jax.local_device_count()
    # the data sit in row 0 (local device 0) and the other local rows are zero: the psum over all global
    # devices is then exactly the sum over ranks (every device ends up with it; read device 0's shard)
    for o in range(0, flat.size, piece):
        c = flat[o:o + piece]
        buf = onp.zeros((nloc, c.size), flat.dtype)
        buf[0] = c
        r = _psum(buf)
        sh0 = [s_ for s_ in r.addressable_shards if s_.device == jax.local_devices()[0]][0]
        out[o:o + c.size] = onp.asarray(sh0.data).reshape(-1)
    return out.reshape(shp)


def allreduce_scalar(v):
    return float(allreduce(onp.asarray([v], onp.float64))[0]) if NPROC > 1 else float(v)
