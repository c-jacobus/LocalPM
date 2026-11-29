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
# LH_TRANSPORT=mpi (OPT-IN, 2026-11-20; DIFFPM_DESIGN.md sec 14 step 4; user: "Try host-staged MPI"): the processes are MPI ranks
# (mpi4py on cray-mpich, the hyperion environment) and JAX never learns about the other processes -- no jax.distributed, no NCCL, no
# compiled program spanning processes. Each process uses the GPUs it can see (srun --gpus-per-task=1 --gpu-bind=per_task:1 for one GPU per
# process; one process per node sees its 4). Every cross-process operation is a host buffer through MPI: allreduce -> COMM.Allreduce,
# the frames' halo swaps -> Sendrecv (shard.py). Gate: tests/diffpm/mpi_ring_check.py (bit-exact, 3.4-4.2 GB/s whole path).
TRANSPORT = ENV.get("LH_TRANSPORT", "jax")
assert TRANSPORT in ("jax", "mpi"), TRANSPORT
MPI_ON, COMM, _MPI = False, None, None


def init():
    """call before anything touches a JAX device."""
    global RANK, NPROC, MPI_ON, COMM, _MPI
    import jax
    if DIST and TRANSPORT == "mpi":
        from mpi4py import MPI
        _MPI, COMM = MPI, MPI.COMM_WORLD
        RANK, NPROC, MPI_ON = COMM.Get_rank(), COMM.Get_size(), True
        print(f"[dist] MPI rank {RANK}/{NPROC} on {MPI.Get_processor_name()}: {jax.local_device_count()} local device(s), host-staged "
              f"transport (no jax.distributed)", flush=True)
        return RANK, NPROC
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
    if MPI_ON:
        for o in range(0, flat.size, piece):
            COMM.Allreduce(flat[o:o + piece], out[o:o + piece], op=_MPI.SUM)
        return out.reshape(shp)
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


def swap(fwd, bwd, to_plus, to_minus):
    """MPI transport: the halo swap of the frames. fwd / bwd: (source rank, destination rank) pairs of the +axis / -axis shifts (the
    ppermute tables of the JAX transport). Sends `to_plus` along fwd and `to_minus` along bwd; returns (from_minus, from_plus), host
    arrays of the same shapes (equal blocks). Two Sendrecv: deadlock-free, and correct when both neighbours are the same rank."""
    plus, minus = dict(fwd)[RANK], dict(bwd)[RANK]
    a, b = onp.ascontiguousarray(to_plus), onp.ascontiguousarray(to_minus)
    fm, fp = onp.empty_like(a), onp.empty_like(b)
    COMM.Sendrecv(a, dest=plus, sendtag=11, recvbuf=fm, source=minus, recvtag=11)
    COMM.Sendrecv(b, dest=minus, sendtag=12, recvbuf=fp, source=plus, recvtag=12)
    return fm, fp
