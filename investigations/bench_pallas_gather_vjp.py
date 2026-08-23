"""Benchmark + memory analysis for the hand-derived custom_vjp fused gather
(`pallas_fused_gather_vjp.fused_gather_diff`) vs DISCO-DJ's own `gather()` (which carries its own
hand-derived `custom_vjp`, see `discodj/core/scatter_and_gather.py`'s `gather_jax_for_bwd`).

Three things measured, all against a loss `L = 0.5 * sum(gathered**2)` (a stand-in for what a real
HMC/NUTS field-level-inference sampler would backprop through this forward model), `jax.grad`
w.r.t. BOTH the mesh and the particle positions:

  1. Wall time of `jax.grad` (forward + backward), at the RES=256/RES_PM=512 production scale.
  2. Compile-time memory analysis (`jax.jit(f).lower(...).compile().memory_analysis()`, this
     project's own already-established profiling technique -- see CLAUDE.md/RESULTS.md's
     "Efficiency-gap follow-up" session) -- specifically `temp_size_in_bytes`, the scratch memory
     XLA allocates for intermediate values during the computation, which is exactly where any
     materialized weight/index arrays would show up.
  3. A direct resolution-ceiling test (mesh-only scaling, particles fixed at 256^3): push RES_PM up
     until each implementation's OWN grad call OOMs on a single 40GB A100, to see whether a lower
     temp/scratch footprint actually translates into a higher usable resolution, not just a smaller
     number in isolation.

IMPORTANT CAVEAT (found while building this): `dj.q` (the unperturbed Lagrangian grid) sits
EXACTLY on the RES_PM force-mesh's grid points whenever RES_PM is an integer multiple of RES (as
it always is in this project's convention) -- and DISCO-DJ's own analytic position-gradient
formula (`compute_vjp_kernel` in `scatter_and_gather.py`) uses `jnp.sign(pos - neighbor_coord)`,
which evaluates to EXACTLY 0 at an exact grid point (frac=0), silently zeroing DISCO-DJ's own
position gradient for every particle in that degenerate case (verified directly: `grad w.r.t.
positions` through DISCO-DJ's `gather()` is IDENTICALLY zero, norm 0.0, when called on raw `dj.q`
-- not a bug introduced here, a pre-existing property of DISCO-DJ's own VJP formula at this
measure-zero edge case). This is NOT what a real BullFrog step ever does (real particle positions
`x_mid = q + displacement` are essentially never exactly grid-aligned), so this benchmark
deliberately jitters `dj.q` by a random sub-cell offset before comparing gradients or timing --
otherwise the position-gradient comparison would be vacuous (0 vs 0, or a spurious "mismatch"
against a reference that is itself degenerate). Our own kernel's position-VJP does NOT have this
degeneracy (it uses an explicit one-sided finite difference, not `sign()`), so it is arguably a
more literally-correct one-sided derivative at this edge case than DISCO-DJ's own -- noted, not
exploited, since it isn't the point of this benchmark.
"""
import subprocess
import sys
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import gather as dj_gather

from pallas_fused_gather_vjp import fused_gather_diff

COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)


def dj_gather_3ch(mesh3, pos, n_part_tot, res, boxsize, chunk_size):
    return jnp.stack([
        dj_gather(mesh3[..., c], pos, n_part_tot=n_part_tot, res=res, boxsize=boxsize, dtype_num=64,
                  chunk_size=chunk_size)
        for c in range(mesh3.shape[-1])
    ], axis=-1)


def build_ic(res=256, boxsize=1000.0, seed=0, jitter=0.9):
    dj = DiscoDJ(dim=3, res=res, boxsize=boxsize, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=seed, convert_to_numpy=True)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=True))
    q_np = onp.asarray(dj.q, dtype=onp.float64).reshape(-1, 3)
    n_part_tot = q_np.shape[0]
    del dj
    onp.random.seed(seed + 1000)
    jit = onp.random.uniform(-jitter, jitter, size=q_np.shape)  # sub-cell jitter, off exact grid points
    return jnp.asarray(q_np + jit, dtype=jnp.float64), n_part_tot


def part1_grad_speed_and_correctness():
    print("=== Part 1: jax.grad wall time + correctness, RES=256/RES_PM=512/BOXSIZE=1000 ===")
    RES, BOXSIZE, RES_PM = 256, 1000.0, 512
    pos, n_part_tot = build_ic(res=RES, boxsize=BOXSIZE)
    onp.random.seed(0)
    mesh = jnp.asarray(onp.random.randn(RES_PM, RES_PM, RES_PM, 3).astype(onp.float64) * 1e-3)
    chunk_size = n_part_tot // 64

    def loss_dj(mesh_, pos_):
        return 0.5 * jnp.sum(dj_gather_3ch(mesh_, pos_, n_part_tot, RES_PM, BOXSIZE, chunk_size) ** 2)

    def loss_fused(mesh_, pos_):
        return 0.5 * jnp.sum(fused_gather_diff(mesh_, pos_, RES_PM, BOXSIZE) ** 2)

    grad_dj = jax.jit(jax.grad(loss_dj, argnums=(0, 1)))
    grad_fused = jax.jit(jax.grad(loss_fused, argnums=(0, 1)))

    g0 = grad_dj(mesh, pos)
    jax.block_until_ready(g0)
    g1 = grad_fused(mesh, pos)
    jax.block_until_ready(g1)

    rel_mesh = float(jnp.linalg.norm(g1[0] - g0[0]) / jnp.linalg.norm(g0[0]))
    rel_pos = float(jnp.linalg.norm(g1[1] - g0[1]) / jnp.linalg.norm(g0[1]))
    print(f"  correctness: rel_err(grad_mesh)={rel_mesh:.3e}  rel_err(grad_pos)={rel_pos:.3e}")

    times_dj, times_fused = [], []
    for _ in range(5):
        t0 = time.time(); g = grad_dj(mesh, pos); jax.block_until_ready(g); times_dj.append(time.time() - t0)
    for _ in range(5):
        t0 = time.time(); g = grad_fused(mesh, pos); jax.block_until_ready(g); times_fused.append(time.time() - t0)

    t_dj, t_fused = min(times_dj), min(times_fused)
    print(f"  DISCO-DJ (own custom_vjp): warm(min of 5)={t_dj:.4f}s  {times_dj}")
    print(f"  Pallas fused custom_vjp:   warm(min of 5)={t_fused:.4f}s  {times_fused}")
    print(f"  speedup: {t_dj / t_fused:.3f}x")


def part2_memory_analysis():
    print("\n=== Part 2: compile-time memory_analysis (temp_size_in_bytes), mesh-only scaling ===")
    BOXSIZE = 1000.0
    n_part_tot = 256 ** 3
    onp.random.seed(0)
    pos = jnp.asarray(onp.random.uniform(0, BOXSIZE, size=(n_part_tot, 3)), dtype=jnp.float64)

    for res_pm in (512, 640):
        mesh = jnp.asarray(onp.random.randn(res_pm, res_pm, res_pm, 3).astype(onp.float64) * 1e-3)

        def loss_dj(mesh_, pos_, res_pm=res_pm):
            return 0.5 * jnp.sum(dj_gather_3ch(mesh_, pos_, n_part_tot, res_pm, BOXSIZE, n_part_tot // 64) ** 2)

        def loss_fused(mesh_, pos_, res_pm=res_pm):
            return 0.5 * jnp.sum(fused_gather_diff(mesh_, pos_, res_pm, BOXSIZE) ** 2)

        ma_dj = jax.jit(jax.grad(loss_dj, argnums=(0, 1))).lower(mesh, pos).compile().memory_analysis()
        ma_fused = jax.jit(jax.grad(loss_fused, argnums=(0, 1))).lower(mesh, pos).compile().memory_analysis()

        print(f"  RES_PM={res_pm}:")
        print(f"    DISCO-DJ    temp_size = {ma_dj.temp_size_in_bytes / 2**30:.3f} GiB")
        print(f"    Pallas      temp_size = {ma_fused.temp_size_in_bytes / 2**30:.3f} GiB")
        print(f"    ratio (dj/fused) = {ma_dj.temp_size_in_bytes / ma_fused.temp_size_in_bytes:.2f}x")


def _single_res_test(impl, res_pm):
    """Run ONE (impl, res_pm) grad call and exit 0/1 -- meant to be invoked as a FRESH subprocess
    per test, so that one process's peak allocation never carries over into the next test's own
    memory budget (a single long-lived process repeatedly allocating huge arrays at growing sizes
    would give a misleading, fragmentation-polluted OOM boundary)."""
    BOXSIZE = 1000.0
    n_part_tot = 256 ** 3
    onp.random.seed(0)
    pos = jnp.asarray(onp.random.uniform(0, BOXSIZE, size=(n_part_tot, 3)), dtype=jnp.float64)
    mesh = jnp.asarray(onp.random.randn(res_pm, res_pm, res_pm, 3).astype(onp.float64) * 1e-3)

    if impl == "dj":
        def loss(mesh_, pos_):
            return 0.5 * jnp.sum(dj_gather_3ch(mesh_, pos_, n_part_tot, res_pm, BOXSIZE, n_part_tot // 64) ** 2)
    else:
        def loss(mesh_, pos_):
            return 0.5 * jnp.sum(fused_gather_diff(mesh_, pos_, res_pm, BOXSIZE) ** 2)

    g = jax.jit(jax.grad(loss, argnums=(0, 1)))(mesh, pos)
    jax.block_until_ready(g)
    print("RESULT: OK")


def part3_resolution_ceiling():
    print("\n=== Part 3: resolution-ceiling test (mesh-only scaling, particles fixed at 256^3) ===")
    print("    (each config run as a FRESH subprocess, to avoid cross-test memory carryover)")
    for impl, label in (("dj", "DISCO-DJ"), ("fused", "Pallas fused")):
        for res_pm in (512, 640, 768, 896, 1024):
            time.sleep(3)  # let the previous subprocess's GPU memory be fully reclaimed by the
                           # driver before launching the next one -- back-to-back subprocess
                           # launches without this were observed to give spurious OOMs even at
                           # resolutions that pass cleanly when run in isolation
            proc = subprocess.run(
                [sys.executable, __file__, "--single-test", impl, str(res_pm)],
                capture_output=True, text=True, timeout=180)
            ok = proc.returncode == 0 and "RESULT: OK" in proc.stdout
            print(f"  RES_PM={res_pm}: {label} grad {'OK' if ok else 'OOM/FAILED'}")
            if not ok:
                print("    --- stderr tail ---")
                print("\n".join(proc.stderr.splitlines()[-8:]))
                break  # once one resolution fails, higher ones will too (monotonic memory growth)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--single-test":
        _single_res_test(sys.argv[2], int(sys.argv[3]))
    elif len(sys.argv) > 1 and sys.argv[1] == "--part1":
        part1_grad_speed_and_correctness()
    elif len(sys.argv) > 1 and sys.argv[1] == "--part2":
        part2_memory_analysis()
    elif len(sys.argv) > 1 and sys.argv[1] == "--part3":
        part3_resolution_ceiling()
    else:
        # Run each part as its OWN fresh subprocess -- part 3 in particular needs the GPU
        # completely free of whatever parts 1/2 allocated in THIS process (JAX/XLA holds freed
        # device buffers in a pool rather than returning them to the driver immediately, so
        # running all three parts in one long-lived process was observed to give spuriously
        # LOWER OOM boundaries in part 3 than running it in isolation).
        for part in ("--part1", "--part2", "--part3"):
            print(f"\n########## running {part} as a fresh subprocess ##########")
            sys.stdout.flush()
            proc = subprocess.run([sys.executable, __file__, part])
            if proc.returncode != 0:
                print(f"  ({part} exited with code {proc.returncode})")
