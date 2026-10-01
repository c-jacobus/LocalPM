"""Idea #4 (user's efficiency-gap critique): is `run_no_split`'s per-substep cost dominated by
unfused memory traffic rather than FLOPs, as the roofline arithmetic (measured dynamics time
implies ~55 GB/s effective bandwidth on hardware with 600-1550 GB/s peak, an 11-28x gap) suggests?

CORRECTION to the user's own specific claim before profiling: production's periodic
`operators.apply_laplacian` (the function actually in `hyperbolic.step`'s hot loop, used by
`field_subcycle`/`run_no_split`) uses `jnp.roll`, NOT `jnp.concatenate` -- the concatenate-based
version (`apply_laplacian_open_xyz`) is a DIFFERENT function used only in the open-boundary/buffer
investigations, never in the periodic production path. The underlying hypothesis (unfused stencil
memory traffic dominates the per-substep cost) is tested directly here regardless of which
primitive is actually responsible.

Uses exactly the tool the user suggested: `jax.jit(f).lower().compile().memory_analysis()` for the
compiled executable's own peak/temp memory footprint, plus inspecting the compiled HLO text for
fusion boundaries (a kernel that fuses everything into one `fusion` op has no unfused round-trips;
multiple separate ops touching the full array are the signature of unfused traffic).
"""
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

from hyppm import hyperbolic, driver
from hyppm.operators import apply_laplacian

RES_PM = 192
BOXSIZE = 1000.0
DX = BOXSIZE / RES_PM
CS = 1.0
TAU = 0.3


def one_substep(phi, phi_prev, delta_res, deta):
    return hyperbolic.step(phi, phi_prev, delta_res, DX, deta, CS, TAU)


def many_substeps(phi, phi_prev, delta_res, deta, m):
    def body(carry, _):
        p, pp = carry
        return hyperbolic.step(p, pp, delta_res, DX, deta, CS, TAU), None
    (phi_f, phi_p), _ = jax.lax.scan(body, (phi, phi_prev), None, length=m)
    return phi_f, phi_p


def main():
    n = RES_PM
    rng = onp.random.default_rng(0)
    phi = jnp.asarray(rng.normal(size=(n, n, n)))
    phi_prev = jnp.asarray(rng.normal(size=(n, n, n)))
    delta_res = jnp.asarray(rng.normal(size=(n, n, n)))
    deta = float(hyperbolic.max_stable_deta(DX, CS, safety=0.9))

    array_bytes = phi.size * phi.itemsize
    print(f"RES_PM={n}, array size = {array_bytes/1e6:.2f} MB per fp64 array "
         f"({n**3} cells x 8 bytes)")
    print(f"Minimum touch per substep (read phi, phi_prev, delta_res; write phi_next) = "
         f"{4*array_bytes/1e6:.1f} MB (if perfectly fused, 3 reads + 1 write)")

    print("\n=== Memory analysis: ONE hyperbolic.step call, jit-compiled ===")
    f1 = jax.jit(one_substep)
    lowered = f1.lower(phi, phi_prev, delta_res, deta)
    compiled = lowered.compile()
    try:
        mem = compiled.memory_analysis()
        print(f"  {mem}")
    except Exception as e:
        print(f"  memory_analysis() unavailable/errored: {e}")

    print("\n=== Memory analysis: apply_laplacian ALONE, jit-compiled ===")
    f_lap = jax.jit(apply_laplacian)
    lowered_lap = f_lap.lower(phi, DX)
    compiled_lap = lowered_lap.compile()
    try:
        mem_lap = compiled_lap.memory_analysis()
        print(f"  {mem_lap}")
    except Exception as e:
        print(f"  memory_analysis() unavailable/errored: {e}")

    print("\n=== HLO fusion inspection: how many top-level ops does hyperbolic.step compile to? ===")
    hlo_text = compiled.as_text()
    # count top-level instruction lines in the main computation (rough proxy for fusion boundaries)
    lines = [l.strip() for l in hlo_text.split("\n") if "= " in l and not l.strip().startswith("//")]
    op_kinds = {}
    for l in lines:
        for kind in ["fusion", "copy", "reduce", "custom-call", "concatenate", "dynamic-slice",
                    "dynamic-update-slice", "select", "convert"]:
            if f" {kind}(" in l or f" {kind}." in l:
                op_kinds[kind] = op_kinds.get(kind, 0) + 1
    print(f"  top-level instruction count: {len(lines)}")
    print(f"  op kind counts (rough): {op_kinds}")
    n_fusions = op_kinds.get("fusion", 0)
    print(f"  -> {n_fusions} separate 'fusion' kernels for ONE hyperbolic.step call "
         f"(1 = perfectly fused single kernel; >1 means intermediate round-trips to HBM)")

    print("\n=== Wall-clock roofline check: time m=3055 substeps (the fiducial total), infer "
         "effective bandwidth ===")
    f_many = jax.jit(lambda p, pp, d, dt: many_substeps(p, pp, d, dt, 3055))
    out = f_many(phi, phi_prev, delta_res, deta)
    jax.block_until_ready(out)  # warm-up/compile
    t0 = time.time()
    out = f_many(phi, phi_prev, delta_res, deta)
    jax.block_until_ready(out)
    dt = time.time() - t0
    total_bytes_min = 3055 * 4 * array_bytes  # 3 reads + 1 write per substep, if perfectly fused
    bw_implied = total_bytes_min / dt / 1e9
    print(f"  3055 substeps: {dt:.3f}s wall time")
    print(f"  minimum bytes moved (perfectly fused, 4x array/substep): {total_bytes_min/1e9:.2f} GB")
    print(f"  implied effective bandwidth (if perfectly fused): {bw_implied:.1f} GB/s")
    print(f"  (compare to this GPU's own peak HBM bandwidth to see the roofline gap directly)")


if __name__ == "__main__":
    main()
