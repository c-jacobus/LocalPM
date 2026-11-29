"""Step 0 of the tree-runtime plan (DIFFPM_DESIGN.md section 14): host-staged MPI between one-GPU processes.

Each rank owns one GPU, builds a float32 buffer ON THE DEVICE (a deterministic function of the rank), stages it to a host
buffer, exchanges it with both ring neighbours (Sendrecv), moves what it received back to the device and compares it there with
the neighbour's buffer recomputed locally. Gate: bit-exact; reported: the effective rate of the whole path (device -> host ->
wire -> host -> device) and of the wire alone. No jax.distributed: JAX never learns about the other processes.

  srun -n 8 --ntasks-per-node=4 --gpus-per-task=1 python tests/diffpm/mpi_ring_check.py     (MPIR_MB = buffer size, default 64)
"""
import json
import os
import time
from pathlib import Path

import numpy as onp
from mpi4py import MPI

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

MB = int(os.environ.get("MPIR_MB", "64"))
N = MB * (1 << 20) // 4
REPS = int(os.environ.get("MPIR_REPS", "10"))


@jax.jit
def make(r):
    i = jnp.arange(N, dtype=jnp.uint32)
    h = (i * jnp.uint32(2654435761) + r.astype(jnp.uint32) * jnp.uint32(40503)) ^ (i >> 7)
    return h.astype(jnp.float32) * jnp.float32(2.0 ** -32)


def sync(x):
    x.block_until_ready()
    return x


dev = jax.devices()[0]
mine = sync(make(jnp.uint32(rank)))
left, right = (rank - 1) % size, (rank + 1) % size
want_l, want_r = sync(make(jnp.uint32(left))), sync(make(jnp.uint32(right)))
send = onp.empty(N, onp.float32)
got_l, got_r = onp.empty(N, onp.float32), onp.empty(N, onp.float32)

t_all, t_wire, err = [], [], 0.0
for it in range(REPS + 1):
    comm.Barrier()
    t0 = time.perf_counter()
    send[:] = onp.asarray(mine)                                    # device -> host
    t1 = time.perf_counter()
    comm.Sendrecv(send, dest=right, sendtag=1, recvbuf=got_l, source=left, recvtag=1)
    comm.Sendrecv(send, dest=left, sendtag=2, recvbuf=got_r, source=right, recvtag=2)
    t2 = time.perf_counter()
    dl, dr = sync(jnp.asarray(got_l)), sync(jnp.asarray(got_r))    # host -> device
    t3 = time.perf_counter()
    err = max(err, float(jnp.max(jnp.abs(dl - want_l))), float(jnp.max(jnp.abs(dr - want_r))))
    if it:                                                         # the first pass warms up
        t_all.append(t3 - t0)
        t_wire.append(t2 - t1)

nbytes = 2 * N * 4                                                 # two messages received per pass
rec = dict(rank=rank, host=MPI.Get_processor_name(), device=str(dev), max_err=err,
           rate_all=nbytes / onp.median(t_all) / 1e9, rate_wire=nbytes / onp.median(t_wire) / 1e9)
recs = comm.gather(rec, root=0)
if rank == 0:
    hosts = sorted({r["host"] for r in recs})
    out = dict(mb=MB, ranks=size, nodes=len(hosts), bit_exact=all(r["max_err"] == 0.0 for r in recs),
               rate_all_GBps_min=min(r["rate_all"] for r in recs), rate_all_GBps_med=float(onp.median([r["rate_all"] for r in recs])),
               rate_wire_GBps_min=min(r["rate_wire"] for r in recs), mpi=MPI.Get_library_version().split("\n")[0],
               jax=jax.__version__, python=os.sys.executable, per_rank=recs)
    print("[mpi-ring] ranks %d nodes %d  %d MB  bit_exact %s  whole path %.2f GB/s (min) %.2f (median)  wire %.2f GB/s (min)"
          % (size, len(hosts), MB, out["bit_exact"], out["rate_all_GBps_min"], out["rate_all_GBps_med"], out["rate_wire_GBps_min"]))
    tag = os.environ.get("MPIR_TAG", "n%d" % size)
    p = Path(__file__).resolve().parents[2] / "results" / ("gate_mpi_ring_%s.json" % tag)
    p.write_text(json.dumps(out, indent=1))
    assert out["bit_exact"], "MPI ring exchange is not bit-exact"
