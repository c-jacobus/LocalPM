"""Gate for hyppm/ic/coarse_dist.py (2026-11-18): the job-wide split of the IC's global coarse stages against the single-device operators
(multilevel.apply_coarse_shared + the BAO level's kernels, multilevel.apply_coarse for c2), forward and adjoint (dot test against the
reference VJP), float64.
    python tests/diffpm/coarse_dist_check.py [NDEV] [nx,ny,nz]       (CPU: NDEV simulated host devices; on a GPU node NDEV is ignored)
    -> results/gate_coarse_dist_<backend><ndev>.json
Multi-process (srun, LH_DIST=1): every rank checks its result against the reference it computes alone."""
import json
import os
import sys
from pathlib import Path

if len(sys.argv) > 1 and os.environ.get("JAX_PLATFORMS", "") == "cpu":
    os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + f" --xla_force_host_platform_device_count={sys.argv[1]}"
os.environ.setdefault("JAX_ENABLE_X64", "1")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "investigations"))
from hyppm.lightcone import dist as DI  # noqa: E402
DI.init()
import numpy as onp  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from hyppm.ic import fftfree_ic_chunked as FIC, multilevel as ml, baolevel as bl, coarse_dist as CD  # noqa: E402

shp = tuple(int(v) for v in (sys.argv[2] if len(sys.argv) > 2 else "96,96,64").split(","))
F = FIC.load_fits(1000.0 / 512)
B = F["bao"]
x = jnp.asarray(onp.random.default_rng(1).standard_normal(shp) + 0.3, jnp.float64)       # a nonzero mean exercises the dc / raw terms
ct = [jnp.asarray(onp.random.default_rng(2 + i).standard_normal(shp), jnp.float64) for i in range(2)]

ref1 = lambda y: tuple(u + v for u, v in zip(ml.apply_coarse_shared(y, (F["cd"], F["cp"]), 12, kernel_rank=12),
                                              (bl.apply(y, B["d"], 12), bl.apply(y, B["p"], 12))))
ref2 = lambda y: (ml.apply_coarse(y - jnp.mean(y), F["c2"], 16, batched=True, kernel_rank=12),)
refb = lambda y: (bl.apply(y, B["d"], 12), bl.apply(y, B["p"], 12))
cases = dict(
    coarse1=(ref1, CD.from_specs((F["cd"], F["cp"]), 12, 12, extra_kernels=[[B["d"]["kernel"] if isinstance(B["d"], dict) else B["d"].kernel],
                                                                           [B["p"]["kernel"] if isinstance(B["p"], dict) else B["p"].kernel]])),
    c2=(ref2, CD.from_specs((F["c2"],), 16, 12)),
    bao=(refb, CD.kernels_only([[B["d"]["kernel"] if isinstance(B["d"], dict) else B["d"].kernel],
                                [B["p"]["kernel"] if isinstance(B["p"], dict) else B["p"].kernel]])),
)
rec = dict(backend=jax.default_backend(), ndev=jax.device_count(), nproc=jax.process_count(), shape=list(shp))
ok = True
for name, (ref, (fwd, bwd)) in cases.items():
    xin = x - jnp.mean(x) if name == "c2" else x
    r = jax.jit(ref)(xin)
    d = fwd(xin)
    f_err = max(float(jnp.sqrt(jnp.sum((onp.asarray(a) - onp.asarray(b)) ** 2) / jnp.sum(onp.asarray(b) ** 2))) for a, b in zip(d, r))
    cts = tuple(ct[:len(r)])
    gr = jax.vjp(ref, xin)[1](cts)[0]
    gd = bwd(xin, cts)
    b_err = float(jnp.sqrt(jnp.sum((onp.asarray(gd) - onp.asarray(gr)) ** 2) / jnp.sum(onp.asarray(gr) ** 2)))
    rec[name] = dict(fwd_rel=f_err, bwd_rel=b_err)
    ok &= f_err < 1e-11 and b_err < 1e-11
    print(f"[coarse_dist r{DI.RANK}] {name}: forward rel {f_err:.2e}, adjoint rel {b_err:.2e}", flush=True)
rec["pass"] = bool(ok)
if DI.RANK == 0:
    (REPO / "results" / f"gate_coarse_dist_{rec['backend']}{rec['ndev']}_p{rec['nproc']}.json").write_text(json.dumps(rec, indent=1))
print(f"[coarse_dist r{DI.RANK}] {'PASS' if ok else 'FAIL'}", flush=True)
