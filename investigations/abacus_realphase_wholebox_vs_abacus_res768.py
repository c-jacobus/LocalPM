"""RES_PM=768 rerun of `abacus_realphase_wholebox_vs_abacus.py` -- per direct user follow-up: the
RES_PM=384 whole-box result showed a clean, crop-free `r(k)~0.9999` through k~0.05 but a real
`P_ratio` deficit onset around k~0.03-0.05 (`max|P_ratio-1|=0.15` by k=0.095) that the N_p sweep
already elsewhere in this project rules out as a time-resolution effect -- pointing at FORCE
(mesh) resolution instead. `ic_dens_N1152` downsamples losslessly to 768 (both even, exact
Fourier truncation, no integer-ratio requirement) at dx=2.604167 Mpc/h -- finer than 384's own
5.208333 by exactly 2x, matching (not coincidentally) the res_pm=768 dx already used in this
project's own single-global-mesh Abacus comparisons.

Same pipeline as the RES_PM=384 script in every other respect (single monolithic periodic
`run_no_split_lowmem` run, N_P=16, CS=1.0, TAU tied to the super-box's own fundamental mode,
z_init=99->z_final=0.2, wrap not drop, explicit mass-audit gate) -- ONLY the resolution changes,
so the comparison against the RES_PM=384 result is apples-to-apples on everything except the one
variable being tested (force resolution).

Abacus's own real z=0.2 field is reduced FRESH at RES_PM=768 too (not reused from the RES_PM=384
cache) -- this session's own new CLAUDE.md standing rule against comparing different-resolution
fields on a shared mesh applies here just as much as it did to our own side.
"""
import functools
import gc
import json
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from discodj import DiscoDJ
from discodj.core.grids import get_fourier_grid
from discodj.core.scatter_and_gather import scatter, gather
from hyppm import hyperbolic, forcesplit
from hyppm.diagnostics import _k_bins, _bin_radially

from hyppm.ic.local_2lpt import fft_2lpt
from lightcone_512_periodic_ablation import run_no_split_lowmem
from hyppm import driver as hyppm_driver
from hyppm import kernelsplit
from run_no_split_chunked import short_range_acceleration_chunked
from abacus_tiled_extract import COSMO_KWARGS
from abacus_density_reduction import iter_slab_files

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_realphase_wholebox_vs_abacus_res768")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

IC_DIR = "/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/ic/AbacusSummit_base_c000_ph000"
DENS_PATH = f"{IC_DIR}/ic_dens_N1152.asdf"
RES_NATIVE = 1152

BOXSIZE_SUPER = 2000.0
RES_PM = 768
DX = BOXSIZE_SUPER / RES_PM        # 2.604167
K_NYQ = onp.pi * RES_PM / BOXSIZE_SUPER   # 1.2064
Z_INIT = 99.0
A_INI = 1.0 / (1.0 + Z_INIT)
Z_FINAL = 0.2
A_END = 1.0 / (1.0 + Z_FINAL)      # 0.8333
N_P = 16
CS = 1.0
K_F_SUPER = 2 * onp.pi / BOXSIZE_SUPER
TAU = float(hyperbolic.critical_damping(CS, K_F_SUPER))
SUBSAMPLE_FRAC = 0.03


def fourier_downsample(delta, n2):
    n1 = delta.shape[0]
    assert n2 % 2 == 0 and n1 % 2 == 0
    X = onp.fft.fftn(onp.asarray(delta))
    half = n2 // 2
    idx = onp.r_[0:half + 1, n1 - half + 1:n1]
    Y = X[onp.ix_(idx, idx, idx)]
    y = onp.fft.ifftn(Y).real * (n2 / n1) ** 3
    return y


def sinc(x):
    return onp.where(onp.abs(x) < 1e-12, 1.0, onp.sin(x) / onp.where(x == 0, 1.0, x))


def deconvolve_full(delta, boxsize, worder=2):
    res = delta.shape[0]
    dx = boxsize / res
    grid = get_fourier_grid(delta.shape, boxsize=boxsize, sparse_k_vecs=False, full=False,
                            relative=False, dtype_num=64, with_jax=False)
    kx, ky, kz = (onp.asarray(k) for k in grid["k_vecs"])
    W = sinc(kx * dx / 2.0) ** worder * sinc(ky * dx / 2.0) ** worder * sinc(kz * dx / 2.0) ** worder
    f = onp.fft.rfftn(delta)
    return onp.fft.irfftn(f / W, s=delta.shape, axes=(0, 1, 2))


def build_realphase_ic(force=False):
    q_path = CACHE_DIR / f"q_grid_{RES_PM}.npy"
    gp_path = CACHE_DIR / f"gp_grid_{RES_PM}.npy"
    if q_path.exists() and gp_path.exists() and not force:
        print(f"[cache hit] {q_path}, {gp_path}", flush=True)
        return onp.load(q_path), onp.load(gp_path)

    t0 = time.time()
    import abacusnbody.data.asdf as abasdf  # noqa: F401
    import asdf
    with asdf.open(DENS_PATH, lazy_load=False) as af:
        density_native = onp.asarray(af.tree["data"]["density"], dtype=onp.float64)
    print(f"... loaded real Abacus ic_dens_N{RES_NATIVE}, {time.time()-t0:.1f}s", flush=True)

    delta_r = fourier_downsample(density_native, RES_PM)
    print(f"... downsampled {RES_NATIVE}->{RES_PM}: mean={delta_r.mean():.3e} "
         f"std={delta_r.std():.4f}, {time.time()-t0:.1f}s", flush=True)
    del density_native
    gc.collect()

    with jax.default_device(jax.devices("cpu")[0]):
        psi_1, _ = fft_2lpt(jnp.asarray(delta_r), BOXSIZE_SUPER, aliased=True)
        psi_1 = onp.asarray(psi_1)
    del delta_r
    gc.collect()

    dj_cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=COSMO_KWARGS, precision="double")
               .with_timetables())
    cosmo = dj_cosmo.cosmo
    D_ai = float(forcesplit.growth_D(cosmo, A_INI))
    print(f"... D(a_ini={A_INI:.6f}) = {D_ai:.6e}", flush=True)
    grad_phi_ini_grid = (psi_1 / D_ai).reshape(RES_PM, RES_PM, RES_PM, 3)
    del psi_1
    gc.collect()

    with jax.default_device(jax.devices("cpu")[0]):
        dj_grid = DiscoDJ(dim=3, res=RES_PM, boxsize=BOXSIZE_SUPER, cosmo=COSMO_KWARGS,
                          precision="double")
        q_grid = onp.asarray(dj_grid.q).reshape(RES_PM, RES_PM, RES_PM, 3)
    print(f"... built real-phase IC at RES_PM={RES_PM} in {time.time()-t0:.1f}s", flush=True)

    onp.save(q_path, q_grid)
    onp.save(gp_path, grad_phi_ini_grid)
    return q_grid, grad_phi_ini_grid


def build_abacus_real_field_z02(force=False):
    out_path = CACHE_DIR / f"abacus_real_delta_deconv_res{RES_PM}_z02.npy"
    if out_path.exists() and not force:
        print(f"[cache hit] {out_path}", flush=True)
        return onp.load(out_path)

    t0 = time.time()
    mesh = jnp.zeros((RES_PM,) * 3, dtype=jnp.float64)
    n_sample_total = 0
    files = list(iter_slab_files())
    print(f"{len(files)} slab files to process at RES_PM={RES_PM}", flush=True)
    from abacusnbody.data.read_abacus import read_asdf
    for i, (kind, fn) in enumerate(files):
        t1 = time.time()
        tab = read_asdf(fn, load=["pos"], verbose=False)
        pos = onp.asarray(tab["pos"], dtype=onp.float64) + BOXSIZE_SUPER / 2.0
        n = pos.shape[0]
        n_sample_total += n
        w = jnp.full((n, 1), 1.0 / SUBSAMPLE_FRAC, dtype=jnp.float64)
        mesh = scatter(mesh, jnp.asarray(pos), n, RES_PM, BOXSIZE_SUPER, dtype_num=64,
                       worder=2, weight=w)
        if i % 10 == 0 or i == len(files) - 1:
            print(f"  [{i+1}/{len(files)}] {kind} n={n} ({time.time()-t1:.1f}s) "
                 f"running_total={n_sample_total}", flush=True)
    rho_bar = float(jnp.mean(mesh))
    delta = onp.asarray(mesh / rho_bar - 1.0)
    delta_bar = float(onp.mean(delta))
    print(f"\nGATE -- delta_bar (should be ~0): {delta_bar:.3e}, n_sample_total={n_sample_total}, "
         f"{time.time()-t0:.1f}s", flush=True)
    del mesh
    gc.collect()

    delta_deconv = deconvolve_full(delta, BOXSIZE_SUPER, worder=2)
    print(f"... deconvolved, {time.time()-t0:.1f}s", flush=True)
    onp.save(out_path, delta_deconv.astype(onp.float32))
    print(f"... cached to {out_path}", flush=True)
    return delta_deconv


def power_and_cross(delta_a, delta_b, boxsize, n_bins=None):
    res = delta_a.shape[0]
    if n_bins is None:
        n_bins = res // 2
    fa = onp.fft.rfftn(delta_a)
    fb = onp.fft.rfftn(delta_b)
    Paa = onp.abs(fa) ** 2 * boxsize ** 3 / res ** 6
    Pbb = onp.abs(fb) ** 2 * boxsize ** 3 / res ** 6
    Pab = (fa * onp.conj(fb)).real * boxsize ** 3 / res ** 6
    kmag, bin_edges = _k_bins(delta_a.shape, boxsize, n_bins=n_bins)
    k, Paa_b, n_modes = _bin_radially(Paa, kmag, bin_edges)
    _, Pbb_b, _ = _bin_radially(Pbb, kmag, bin_edges)
    _, Pab_b, _ = _bin_radially(Pab, kmag, bin_edges)
    with onp.errstate(divide="ignore", invalid="ignore"):
        r = Pab_b / onp.sqrt(Paa_b * Pbb_b)
    return k, Paa_b, Pbb_b, r, n_modes


def scatter_batched(pos, n_part_tot, res, boxsize, dtype_num, worder, batch_size):
    """delta = (accumulated raw mass)/(n_part_tot/res^dim) - 1, computed by manually batching the
    PARTICLE dimension ourselves -- `chunk_size` cannot help here (established this session,
    twice, and matching this project's own prior precedent): DISCO-DJ's own `scatter_or_gather_
    core` runs `comoving_to_grid_space` on the FULL (n_part,3) position array BEFORE its own
    internal chunked scan even starts, so that one preprocessing allocation is fixed at
    `n_part*3*dtype_bytes` regardless of `chunk_size`. Manually slicing `pos` ourselves shrinks
    THAT allocation too, down to `batch_size*3*dtype_bytes`. Reuses the exact "weight=1, raw mass,
    accumulate across calls, normalize once at the end" technique already validated in
    `abacus_density_reduction.py` (GATE: `delta_bar=4.97e-17` there) -- passing a SMALLER `n_part_
    tot` (this batch's own size, not the global total) to each `scatter()` call is safe because
    the weighted/raw-mass code path only uses it for shape bookkeeping, not global normalization
    (confirmed by reading `scatter_or_gather_core`'s own source, and by that same gate passing)."""
    dtype = getattr(jnp, f"float{dtype_num}")
    dim = pos.shape[-1]
    mesh = jnp.zeros((res,) * dim, dtype=dtype)
    n = pos.shape[0]
    for lo in range(0, n, batch_size):
        hi = min(lo + batch_size, n)
        # cast per-batch, not the whole array up front -- `pos` may be a plain numpy/float32
        # array the caller never converted; casting only `batch_size` rows at a time avoids a
        # second full-size (n,3) allocation existing simultaneously with any full-size original.
        pos_b = jnp.asarray(pos[lo:hi], dtype=dtype)
        w = jnp.ones((hi - lo, 1), dtype=dtype)
        mesh = scatter(mesh, pos_b, hi - lo, res, boxsize, dtype_num=dtype_num, worder=worder,
                      weight=w)
    rho_bar = n_part_tot / (res ** dim)
    return (mesh / rho_bar - 1.0).astype(dtype)


@functools.partial(jax.jit, donate_argnums=(0,))
def _dynamic_update_slice0(out, val, lo):
    """A TRUE in-place slice update via `jax.jit(donate_argnums=(0,))` -- plain eager
    `out.at[lo:hi].set(val)` is NOT in-place outside jit: it allocates a brand-new full-size
    copy of `out` while the OLD full-size `out` is still live (both buffers momentarily
    resident), reproducing exactly the same doubling `gather_batched`'s list+concatenate
    approach was built to avoid one level up -- confirmed directly: the OOM at res_pm=768 moved
    from `jnp.concatenate` to this exact `.at[].set()` call, short by the identical 1.69GiB
    (452,984,832 float32 elements), before this fix. Donating `out`'s buffer lets XLA reuse it
    in place instead of allocating a second one."""
    return jax.lax.dynamic_update_slice_in_dim(out, val, lo, axis=0)


def kick_drift_batched(phi, x_mid, pi, dx, boxsize, res, dtype_num, worder, batch_size,
                       alpha_n, beta_n, ddrift2_n, compute_momentum_stats=False):
    """Fuses gather(acceleration) + kick (pi1=alpha*pi+beta*A) + drift (x1=x_mid+ddrift2*pi1)
    into ONE batched loop, so A_mid/pi1/x1 are never materialized as full (n_part_tot, dim)
    arrays before being written into their own preallocated output buffers.

    This replaces a two-step `short_range_acceleration_batched` then
    `pi1 = alpha_n*pi + beta_n*A_mid` -- the latter needs `pi`, `A_mid`, AND the freshly
    allocated `pi1` simultaneously live (3 full (n,3) float32 arrays, ~15.2GiB at res_pm=768),
    which is exactly what OOM'd (5.06GiB short -- one full array's worth) even after
    `gather_batched`'s own OOM (a level below this one) was fixed via buffer donation. Fusing
    the gather+kick+drift into one pass keeps only per-BATCH-sized temporaries live at that
    peak, at the cost of computing `acc_grid` (3 full mesh-sized gradient arrays, cheap --
    mesh-sized, not particle-sized) once up front, same as `short_range_acceleration_batched`
    already did.

    A first version of this fix still allocated FRESH `x1`/`pi1` buffers via `jnp.zeros` and
    OOM'd immediately at that allocation (5.06GiB short, at the very first `jnp.zeros` call,
    before any batching even started) -- `x_mid`/`pi` were already resident and the caller
    never needs their OLD values again once this function returns, so a second fresh
    (n,3)-shaped buffer for each was pure waste. Fixed by DONATING `x_mid`'s and `pi`'s own
    buffers as the output storage (writing each batch's new value back into the SAME slice it
    was read from, via `_dynamic_update_slice0`'s donation) instead of allocating new ones --
    this is safe because batches are disjoint and independent (a batch's update never depends
    on another batch's own slice), so overwriting a just-consumed slice in place while later,
    not-yet-processed slices remain untouched is exactly the same as building a fresh array.
    `x_mid`/`pi` are returned holding `x1`/`pi1` -- the caller must treat them as such.

    Momentum-conservation stats (mean/RMS of the acceleration over all particles) are
    accumulated incrementally per batch when `compute_momentum_stats=True`, so the check can
    run without ever holding the full acceleration array either -- mirrors
    `kernelsplit.assert_momentum_conserved`'s own formula exactly."""
    from hyppm.operators import gradient
    dim = phi.ndim
    n = x_mid.shape[0]
    acc_grid = [-gradient(phi, dx, axis=ax) for ax in range(dim)]
    sum_A = jnp.zeros((dim,), dtype=jnp.float64)
    sum_A2 = jnp.zeros((), dtype=jnp.float64)
    for lo in range(0, n, batch_size):
        hi = min(lo + batch_size, n)
        x_mid_b = x_mid[lo:hi]
        pi_b = pi[lo:hi]
        acc_b = jnp.stack([
            gather(acc_grid[ax], x_mid_b, n_part_tot=hi - lo, res=res, boxsize=boxsize,
                  dtype_num=dtype_num, worder=worder, chunk_size=None)
            for ax in range(dim)
        ], axis=-1)
        pi1_b = alpha_n * pi_b + beta_n * acc_b
        x1_b = x_mid_b + ddrift2_n * pi1_b
        if compute_momentum_stats:
            sum_A = sum_A + jnp.sum(acc_b.astype(jnp.float64), axis=0)
            sum_A2 = sum_A2 + jnp.sum(acc_b.astype(jnp.float64) ** 2)
        pi = _dynamic_update_slice0(pi, pi1_b, lo)         # donates pi's own buffer -> holds pi1
        x_mid = _dynamic_update_slice0(x_mid, x1_b, lo)    # donates x_mid's own buffer -> holds x1
        del acc_b, pi1_b, x1_b, x_mid_b, pi_b
        jax.block_until_ready((x_mid, pi))
    momentum_ratio = None
    if compute_momentum_stats:
        mean_A = sum_A / n
        rms_A = jnp.sqrt(sum_A2 / (n * dim))
        momentum_ratio = float(jnp.linalg.norm(mean_A) / (rms_A + 1e-300))
    return x_mid, pi, momentum_ratio


def run_no_split_lowmem_fp32safe(cosmo, q, grad_phi_ini, grad_inv_mu2_scalar, boxsize, res_pm,
                                 a_ini, a_end, n_bullfrog_steps, cs=1.0, tau=None, safety=0.9,
                                 dtype_num=32, worder=2, chunk_size=None, check_momentum=True,
                                 batch_size=None, subcycle_unroll=1, budget_frac=1.0):
    """Identical to `run_no_split_lowmem`, with ONE fix: `driver.initial_state`'s own `D_i`/`E_i`/
    `dEdD_i` are strong-typed float64 JAX scalars (from `cosmo.Dplus`/`get_interpolated_property`,
    a `precision="double"` DiscoDJ cosmology) -- combining them with float32 `q`/`grad_phi_ini`
    promotes `x0`/`pi0` to float64 under JAX's type-promotion rules BEFORE the `.astype(dtype)`
    downcast even runs, doubling peak memory at exactly this project's own already-documented
    dtype-leakage failure mode (CLAUDE.md: "a numpy.float64 scalar... was forcing float64
    promotion", fixed elsewhere via plain-Python-float casts) -- confirmed directly: this is what
    OOM'd at `RES_PM=768` (5.06GiB request failing at the `.astype(dtype)` line, right after
    `initial_state` returned float64 `x0`/`pi0` at ~10.9GiB each instead of ~5.4GiB). Fixed by
    casting `D_i`/`E_i`/`dEdD_i` to plain Python `float()` (weakly-typed in JAX, does not force
    promotion) and inlining the Zel'dovich-only (`grad_inv_mu2=0` scalar) algebra directly --
    `pi0` reduces exactly to `grad_phi_ini` itself, needing no computation at all. Everything else
    below is a byte-for-byte copy of `run_no_split_lowmem`'s own logic."""
    dx = boxsize / res_pm
    dtype = getattr(jnp, f"float{dtype_num}")
    n_part_tot = q.shape[0]
    if tau is None:
        raise ValueError("tau must be supplied")
    if batch_size is None:
        batch_size = n_part_tot   # unbatched by default (matches run_no_split_lowmem exactly)
    print(f"    [fp32safe] batch_size={batch_size} ({n_part_tot/batch_size:.1f} batches)",
         flush=True)

    schedule = hyppm_driver.bullfrog_schedule(cosmo, a_ini, a_end, n_bullfrog_steps,
                                              dtype_num=dtype_num)
    m_n, deta_n = hyppm_driver.subcycle_counts(cosmo, schedule["all_a"], dx, cs, safety=safety)
    deta_n = [float(d) for d in deta_n]
    # budget_frac: truncate the substep COUNT while holding `deta_n` at its CFL-safe value, so the
    # field solve is UNDER-RELAXED, never unstable. This is a DIFFERENT knob from the historical
    # `m_substep_multiplier` scan, which scaled `deta` to cover the same elapsed time in fewer
    # passes and therefore crossed `hyperbolic.max_stable_deta` (hard cliff at ~0.89, NaN below
    # 0.88). Same semantics as `budget_frac` in the HEFT track's own `freeze_schedule`.
    # `budget_frac=1.0` is an exact no-op (asserted below), so this is default-preserving.
    if budget_frac != 1.0:
        m_n_full = list(m_n)
        m_n = [max(4, int(round(m * budget_frac))) for m in m_n]
        print(f"    [fp32safe] budget_frac={budget_frac}: sum(m_n) {sum(m_n_full)} -> {sum(m_n)}",
              flush=True)
    else:
        print(f"    [fp32safe] budget_frac=1.0 (no-op): sum(m_n)={sum(m_n)}", flush=True)

    D_i = float(forcesplit.growth_D(cosmo, a_ini))
    print(f"    [fp32safe] D_i={D_i:.6e} (plain Python float, no float64 promotion)", flush=True)
    x = (q + D_i * grad_phi_ini).astype(dtype)
    pi = grad_phi_ini.astype(dtype)   # exact: pi0 = grad_phi_ini + dEdD_i*0 = grad_phi_ini
    del q, grad_phi_ini, grad_inv_mu2_scalar
    gc.collect()

    delta0 = scatter_batched(x, n_part_tot, res_pm, boxsize, dtype_num, worder, batch_size)
    phi = hyppm_driver.fft_poisson_solve(delta0, boxsize).astype(dtype)
    phi_prev = phi
    del delta0
    gc.collect()

    for n in range(n_bullfrog_steps):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])

        jax.clear_caches()
        x_mid = x + ddrift1_n * pi
        del x   # dead from here on -- freed early regardless of batching (cheap, real insurance)
        delta_actual = scatter_batched(x_mid, n_part_tot, res_pm, boxsize, dtype_num, worder,
                                       batch_size)

        phi, phi_prev = hyppm_driver.field_subcycle(phi, phi_prev, delta_actual, dx, deta_n[n],
                                                    cs, tau, m_n[n], unroll=subcycle_unroll)
        del delta_actual

        compute_stats = (n == 0 and check_momentum)
        x1, pi1, momentum_ratio = kick_drift_batched(phi, x_mid, pi, dx, boxsize, res_pm,
                                                      dtype_num, worder, batch_size,
                                                      alpha_n, beta_n, ddrift2_n,
                                                      compute_momentum_stats=compute_stats)
        if compute_stats:
            assert momentum_ratio < 1e-10, (
                f"momentum not conserved (run_no_split_lowmem_fp32safe, step 0): "
                f"|mean(A)|/RMS(A) = {momentum_ratio:.3e} >= tol 1e-10")
            print(f"    [fp32safe] momentum check passed: ratio={momentum_ratio:.3e}", flush=True)
        del x_mid, pi
        x, pi = x1, pi1
        # JAX dispatches asynchronously -- Python's `del` above drops the REFERENCE immediately,
        # but if the GPU is still finishing this step's ops when the NEXT step's allocations are
        # dispatched, several steps' worth of "about to be freed" buffers can be live
        # simultaneously. Blocking here forces the freeing to actually happen before proceeding --
        # the deterministic step-2-only OOM (identical to step 1's own successful call) despite
        # `jax.clear_caches()` making no difference is consistent with this, not with an XLA
        # compilation-cache or Python-reference leak.
        jax.block_until_ready((x, pi, phi, phi_prev))
        gc.collect()
        print(f"        [diag] step {n+1}/{n_bullfrog_steps} done, m_n={m_n[n]}", flush=True)

    return {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}


def main():
    t0 = time.time()
    print(f"=== building real-phase whole-box IC at RES_PM={RES_PM} ===", flush=True)
    q_grid, gp_grid = build_realphase_ic()
    n_part = RES_PM ** 3
    q_flat = q_grid.reshape(-1, 3)
    gp_flat = gp_grid.reshape(-1, 3)
    print(f"... n_part={n_part}, {time.time()-t0:.1f}s", flush=True)

    print(f"\n=== running whole-box dynamics: z_init={Z_INIT}->z_final={Z_FINAL}, N_P={N_P}, "
         f"CS={CS}, TAU={TAU:.6e}, RES_PM={RES_PM} ===", flush=True)
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=COSMO_KWARGS, precision="double")
            .with_timetables().cosmo)
    q_j = jnp.asarray(q_flat, dtype=jnp.float32)
    gp_j = jnp.asarray(gp_flat, dtype=jnp.float32)
    # Zel'dovich-only: grad_inv_mu2 is identically zero. Passing a REAL zeros_like(gp_flat) array
    # (5.4GiB at this resolution) forces `E*grad_inv_mu2`/`dEdD_i*grad_inv_mu2` inside
    # driver.initial_state to materialize full-array temporaries for a quantity that is exactly
    # zero -- this is what OOM'd the first attempt (RESOURCE_EXHAUSTED at psi_2lpt's own
    # `D*grad_phi_ini + E*grad_inv_mu2`). A scalar 0.0 broadcasts trivially instead (no full-array
    # temporary at all) and is mathematically identical -- `psi_2lpt`/`initial_state` use plain
    # `*`/`+`, no shape assertions.
    gm_j = jnp.float32(0.0)
    del q_grid, gp_grid, q_flat, gp_flat
    gc.collect()

    t1 = time.time()
    out = run_no_split_lowmem_fp32safe(cosmo, q_j, gp_j, gm_j, BOXSIZE_SUPER, RES_PM, A_INI,
                                       A_END, N_P, cs=CS, tau=TAU, dtype_num=32,
                                       chunk_size=n_part // 256, check_momentum=False,
                                       batch_size=n_part // 16)
    pos = onp.asarray(out["pos"])
    t_dyn = time.time() - t1
    print(f"... dynamics done in {t_dyn:.1f}s, pos.shape={pos.shape}, final a={out['a']:.4f}",
         flush=True)

    print("\n=== MASS AUDIT GATE ===", flush=True)
    assert pos.shape[0] == n_part, f"particle count changed: {pos.shape[0]} != {n_part}"
    print(f"particle count preserved exactly: {pos.shape[0]} == {n_part}", flush=True)

    delta_ours = onp.asarray(scatter_batched(pos, n_part, RES_PM, BOXSIZE_SUPER, 64, 2,
                                             batch_size=n_part // 16))
    mass_total = float((delta_ours + 1.0).sum())
    print(f"sum(1+delta) = {mass_total:.6f}  (expect exactly {n_part}), "
         f"rel_err={abs(mass_total-n_part)/n_part:.3e}", flush=True)
    assert abs(mass_total - n_part) / n_part < 1e-10, "mass audit FAILED"
    print("MASS AUDIT PASSED", flush=True)

    delta_ours_deconv = deconvolve_full(delta_ours, BOXSIZE_SUPER, worder=2)
    del delta_ours, pos
    gc.collect()
    onp.save(CACHE_DIR / f"our_wholebox_realphase_delta_deconv{RES_PM}.npy",
             delta_ours_deconv.astype(onp.float32))
    print(f"... deconvolved and cached, {time.time()-t0:.1f}s", flush=True)

    print(f"\n=== building/loading Abacus's OWN real z=0.2 whole-box field at RES_PM={RES_PM} "
         f"(fresh -- no resolution mismatch with our own side) ===", flush=True)
    delta_abacus = build_abacus_real_field_z02()

    print("\n=== computing P(k), r(k) -- WHOLE BOX, no crop, matched phases, matched z, "
         "matched resolution, matched code, FINER force resolution ===", flush=True)
    k, P_ours, P_abacus, r, n_modes = power_and_cross(delta_ours_deconv.astype(onp.float64),
                                                       delta_abacus.astype(onp.float64),
                                                       BOXSIZE_SUPER, n_bins=RES_PM // 2)
    valid = (n_modes > 0) & (k <= 0.5)
    ratio = onp.where(P_abacus > 0, P_ours / P_abacus, onp.nan)

    print(f"{'k':>9}  {'P_ratio':>9}  {'r(k)':>8}  {'1-r':>10}  {'n_modes':>8}", flush=True)
    rows = []
    for i in range(len(k)):
        if not valid[i]:
            continue
        print(f"{k[i]:9.5f}  {ratio[i]:9.4f}  {r[i]:8.4f}  {1-r[i]:10.4e}  {n_modes[i]:8.0f}",
             flush=True)
        rows.append({"k": float(k[i]), "P_ratio": float(ratio[i]), "r": float(r[i]),
                    "n_modes": int(n_modes[i])})

    for kmax in (0.05, 0.1, 0.15, 0.5):
        band = valid & (k <= kmax)
        dev = onp.abs(ratio[band] - 1)
        i_worst = onp.nanargmax(dev)
        k_band = k[band]
        print(f"\nk<={kmax}: mean(P_ratio)={onp.nanmean(ratio[band]):.4f}  "
             f"std={onp.nanstd(ratio[band]):.4f}  max|P_ratio-1|={dev[i_worst]:.4f} at "
             f"k={k_band[i_worst]:.5f}  max(1-r)={onp.nanmax(1-r[band]):.4e}", flush=True)

    with open(RESULTS_DIR / "abacus_realphase_wholebox_vs_abacus_res768.json", "w") as f:
        json.dump({"rows": rows, "k_nyquist": float(K_NYQ), "res_pm": RES_PM,
                  "boxsize": BOXSIZE_SUPER, "z_final": Z_FINAL, "n_p": N_P,
                  "wall_time_s": time.time() - t0}, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    ax = axes[0]
    ax.semilogx(k[valid], ratio[valid], "o-", ms=4, color="tab:blue")
    ax.axhline(1.0, color="black", ls="--", lw=1)
    ax.axvline(0.1, color="gray", ls=":", lw=1)
    ax.axvline(K_NYQ, color="red", ls=":", lw=1, label="k_Nyquist")
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("P_ratio")
    ax.set_title(f"P(k) ratio: whole-box real-phase vs Abacus's OWN real z=0.2 field\n"
                f"RES_PM={RES_PM}, dx={DX:.4f} -- no crop, matched z/phase/resolution")
    ax.legend(fontsize=8)
    ax.set_ylim(0.5, 1.5)

    ax = axes[1]
    ax.semilogx(k[valid], r[valid], "o-", ms=4, color="tab:green")
    ax.axhline(1.0, color="black", ls="--", lw=1)
    ax.axvline(0.1, color="gray", ls=":", lw=1)
    ax.axvline(K_NYQ, color="red", ls=":", lw=1, label="k_Nyquist")
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("r(k)")
    ax.set_title(f"Phase correlation r(k): whole-box real-phase vs\nAbacus's OWN real z=0.2 "
                f"field, RES_PM={RES_PM}")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)

    outpath = RESULTS_DIR / "abacus_realphase_wholebox_vs_abacus_res768.png"
    fig.savefig(outpath, dpi=150)
    print(f"\nSaved {outpath}", flush=True)
    print(f"total wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
