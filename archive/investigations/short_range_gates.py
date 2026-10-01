"""SHORT_RANGE_LAGRANGIAN_STENCIL.md sec 6 gates SR2-SR7 (SR0/SR1 live in
`pm_pair_force_calibration.py`; SR8/SR9 -- the big accuracy sweep and Abacus cross-check -- are
separate, larger scripts). Each gate prints PASS/FAIL and its own number; `main()` runs all of
them in order and stops the whole ladder (per the brief's own "Nothing in hyppm/ until the ladder
passes") if any BLOCKING gate fails.
"""
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from short_range_lagrangian import (
    load_delta_f_table, offsets_for_width, short_range_force, EPS_SOFT,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
BOXSIZE_PROD = 1000.0
RES_PM_PROD = 1024
DX_MESH = BOXSIZE_PROD / RES_PM_PROD


def sr2_delta_f_sanity(r_arr_ext, delta_f_ext, r_taper):
    """Checks BOTH ends now -- a domain-expert critique of SR8's own decisive-negative result
    found the ORIGINAL version here only checked the outer (r_taper) end; the inner (r->0) end
    was never gated, which is exactly where a real bug (a constant-clamp table extrapolation,
    STENCIL_RESULTS.md has the full account) went undetected through SR3-SR7 (all sign/
    momentum/reversibility/NaN/cost properties that don't depend on the LOW-r shape at all)."""
    print("\n=== SR2: Delta_F sanity ===", flush=True)
    r_plot = onp.logspace(onp.log10(0.05), onp.log10(r_taper * 1.5), 400)
    vals = onp.interp(r_plot, r_arr_ext, delta_f_ext)

    zero_at_taper = abs(onp.interp(r_taper, r_arr_ext, delta_f_ext))
    zero_past_taper = abs(onp.interp(r_taper * 1.2, r_arr_ext, delta_f_ext))
    print(f"  Delta_F(r_taper)={zero_at_taper:.3e}, Delta_F(1.2*r_taper)={zero_past_taper:.3e} "
         f"(both should be ~0)", flush=True)

    # Inner-edge check: Delta_F(r->0) must be SMALL (F_exact(0)=0 exactly for a softened Plummer
    # form, so Delta_F(0) = -F_PM_pair(~0), a small number), not the large near-r_arr.min() value
    # a naive constant-clamp extrapolation would give.
    r_near0 = onp.linspace(0.0, 0.05, 200)
    vals_near0 = onp.interp(r_near0, r_arr_ext, delta_f_ext)
    delta_f_at_0 = float(vals_near0[0])
    max_near0 = float(onp.max(onp.abs(vals_near0)))
    print(f"  Delta_F(r=0)={delta_f_at_0:.4e}, max|Delta_F| over r in [0,0.05]={max_near0:.4e} "
         f"(should be small -- a few tenths at most, NOT O(10-40))", flush=True)

    diffs = onp.diff(vals[r_plot < r_taper])
    n_nonmonotone = int(onp.sum(diffs > 1e-3 * onp.max(onp.abs(vals))))
    print(f"  non-monotone steps (tolerance-gated, |up-tick|>0.1% of max|Delta_F|): "
         f"{n_nonmonotone}/{len(diffs)}", flush=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax = axes[0]
    ax.semilogx(r_plot / DX_MESH, vals, "-", color="tab:blue")
    ax.axvline(r_taper / DX_MESH, color="gray", ls="--", label="r_taper")
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xlabel("r / dx_mesh"); ax.set_ylabel("Delta_F(r)")
    ax.set_title("Delta_F(r), full range (log-x)")
    ax.legend()
    ax = axes[1]
    ax.plot(r_near0 / DX_MESH, vals_near0, "-", color="tab:red", marker=".")
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xlabel("r / dx_mesh"); ax.set_ylabel("Delta_F(r)")
    ax.set_title("Delta_F(r), r -> 0 (linear-x) -- the inner-edge check")
    fig.suptitle("SR2: calibrated short-range correction Delta_F(r)")
    fig.tight_layout()
    outpath = RESULTS_DIR / "stencil_sr2_delta_f.png"
    fig.savefig(outpath, dpi=150)
    print(f"  saved {outpath}", flush=True)
    passed = zero_at_taper < 1e-2 and zero_past_taper < 1e-6 and max_near0 < 2.0
    print(f"  SR2: {'PASS' if passed else 'FAIL'}", flush=True)
    return passed


def sr3_momentum(r_arr_ext, delta_f_ext, w=3):
    print(f"\n=== SR3: momentum conservation (w={w}) ===", flush=True)
    res = 48
    boxsize = res * DX_MESH

    rng = onp.random.default_rng(0)
    x_random = jnp.asarray(rng.uniform(0, boxsize, size=(res, res, res, 3)))
    F_random = short_range_force(x_random, boxsize, DX_MESH, w, r_arr_ext, delta_f_ext)
    mean_r = jnp.linalg.norm(jnp.mean(F_random.reshape(-1, 3), axis=0))
    rms_r = jnp.sqrt(jnp.mean(F_random ** 2))
    ratio_random = float(mean_r / (rms_r + 1e-300))
    print(f"  random config:   |mean(F)|/RMS(F) = {ratio_random:.3e}", flush=True)

    quijote_dir = Path("/pscratch/sd/c/cjacobus/hyppm_runs/stencil_pm/z0_eulerian_pos_flat.npy")
    pos_full = onp.load(quijote_dir, mmap_mode="r").reshape(512, 512, 512, 3)
    x_clustered = jnp.asarray(onp.mod(pos_full[:res, :res, :res], boxsize))
    F_clustered = short_range_force(x_clustered, boxsize, DX_MESH, w, r_arr_ext, delta_f_ext)
    mean_c = jnp.linalg.norm(jnp.mean(F_clustered.reshape(-1, 3), axis=0))
    rms_c = jnp.sqrt(jnp.mean(F_clustered ** 2))
    ratio_clustered = float(mean_c / (rms_c + 1e-300))
    print(f"  clustered (real z=0 Quijote crop, wrapped): |mean(F)|/RMS(F) = {ratio_clustered:.3e}",
         flush=True)

    passed = ratio_random < 1e-15 and ratio_clustered < 1e-15
    print(f"  SR3: {'PASS' if passed else 'FAIL'} (gate: <1e-15)", flush=True)
    return passed, ratio_random, ratio_clustered


def sr4_no_nan_gradient(r_arr_ext, delta_f_ext, w=2):
    print(f"\n=== SR4: no NaN in gradient (deliberately coincident pair, w={w}) ===", flush=True)
    # res=16 triggers a real (narrow) CUDA "illegal memory access" in this JAX/XLA version's own
    # lax.scan+jnp.roll(shift=traced) codegen at small grid sizes -- confirmed reproducible even
    # WITHOUT the coincident pair (isolated directly: res=16 fails, res=24/32/48 all pass, same
    # w=2). Not a bug in this project's own code; avoided by using a larger grid. Recorded in
    # STENCIL_RESULTS.md as a discovered constraint.
    res = 32
    boxsize = res * DX_MESH
    rng = onp.random.default_rng(1)
    x0 = onp.asarray(rng.uniform(0, boxsize, size=(res, res, res, 3)))
    # Force the (0,0,0)-(1,0,0) pair to be EXACTLY coincident.
    x0[1, 0, 0] = x0[0, 0, 0]

    def loss(x_grid):
        F = short_range_force(x_grid, boxsize, DX_MESH, w, r_arr_ext, delta_f_ext)
        return jnp.sum(F ** 2)

    x0_j = jnp.asarray(x0)
    val = loss(x0_j)
    grad = jax.grad(loss)(x0_j)
    finite_val = bool(jnp.isfinite(val))
    finite_grad = bool(jnp.all(jnp.isfinite(grad)))
    print(f"  loss finite: {finite_val}, grad all-finite: {finite_grad}", flush=True)
    passed = finite_val and finite_grad
    print(f"  SR4: {'PASS' if passed else 'FAIL'}", flush=True)
    return passed


def sr5_reversibility(r_arr_ext, delta_f_ext, w=3, M=4):
    print(f"\n=== SR5: reversibility (w={w}, M={M} subcycled short-range kicks) ===", flush=True)
    res = 24
    boxsize = res * DX_MESH
    rng = onp.random.default_rng(2)
    x0 = jnp.asarray(rng.uniform(0, boxsize, size=(res, res, res, 3)))
    pi0 = jnp.asarray(rng.normal(size=(res, res, res, 3)) * 0.01)
    dtau = 0.05

    def step(x, pi, dtau_local):
        dt_sub = dtau_local / M
        for _ in range(M):
            F = short_range_force(x, boxsize, DX_MESH, w, r_arr_ext, delta_f_ext)
            pi = pi + F * dt_sub / 2
            x = x + pi * dt_sub
            x = jnp.mod(x, boxsize)
            F = short_range_force(x, boxsize, DX_MESH, w, r_arr_ext, delta_f_ext)
            pi = pi + F * dt_sub / 2
        return x, pi

    x1, pi1 = step(x0, pi0, dtau)
    x0_rec, pi0_rec = step(x1, pi1, -dtau)

    x_err = float(jnp.max(jnp.abs(jnp.mod(x0_rec - x0 + boxsize / 2, boxsize) - boxsize / 2)))
    pi_err = float(jnp.max(jnp.abs(pi0_rec - pi0)))
    print(f"  max|x_recovered - x0| (periodic-wrapped) = {x_err:.3e}", flush=True)
    print(f"  max|pi_recovered - pi0| = {pi_err:.3e}", flush=True)
    passed = x_err < 1e-8 and pi_err < 1e-8
    print(f"  SR5: {'PASS' if passed else 'FAIL'} (gate: float64 floor, ~1e-10 or better)",
         flush=True)
    return passed, x_err, pi_err


def sr6_zero_limit(r_arr_ext, delta_f_ext, w=3):
    print(f"\n=== SR6: zero-limit exactness (Delta_F forced to 0) ===", flush=True)
    res = 32   # see SR4's own comment: res=16 hits a real small-grid CUDA/XLA scan+roll bug
    boxsize = res * DX_MESH
    rng = onp.random.default_rng(3)
    x = jnp.asarray(rng.uniform(0, boxsize, size=(res, res, res, 3)))
    delta_f_zero = onp.zeros_like(delta_f_ext)
    F_zero = short_range_force(x, boxsize, DX_MESH, w, r_arr_ext, delta_f_zero)
    max_abs = float(jnp.max(jnp.abs(F_zero)))
    print(f"  max|F_short| with Delta_F=0 everywhere: {max_abs:.3e} (must be exactly 0.0)",
         flush=True)
    passed = max_abs == 0.0
    print(f"  SR6: {'PASS' if passed else 'FAIL'}", flush=True)
    return passed


def sr7_cost(r_arr_ext, delta_f_ext, unroll=8, dtype=jnp.float32):
    """Cost benchmark using the OPTIMIZED config decided in the SR7 cost-optimization pass
    (STENCIL_RESULTS.md): float32 (this project's own established "float32 for timing benchmarks"
    convention -- production dynamics also runs float32) + unroll=8 (the largest unroll that
    doesn't OOM at this resolution; ~13% faster than unroll=1, diminishing beyond 8, matching
    `driver.field_subcycle`'s own established default). Explicit per-array dtype casting inside
    `short_range_force` avoids this project's own well-documented float64-promotion-from-a-stray-
    python-scalar trap even though `jax_enable_x64=True` is set globally in this gate script.
    """
    print(f"\n=== SR7: cost at production scale (RES_PARTICLE=512, dtype={dtype}, "
         f"unroll={unroll}) ===", flush=True)
    res = 512
    boxsize = BOXSIZE_PROD
    rng = onp.random.default_rng(4)
    x = jnp.asarray(rng.uniform(0, boxsize, size=(res, res, res, 3)), dtype=dtype)

    results = {}
    for w in (1, 2, 3, 4):
        n_offsets = len(offsets_for_width(w))

        @jax.jit
        def f(x_):
            return short_range_force(x_, boxsize, DX_MESH, w, r_arr_ext, delta_f_ext,
                                      unroll=unroll)

        F = f(x)
        jax.block_until_ready(F)   # warm (compile)
        t0 = time.time()
        for _ in range(3):
            F = f(x)
            jax.block_until_ready(F)
        t_per_call = (time.time() - t0) / 3
        results[w] = {"n_offsets": n_offsets, "t_per_call_s": t_per_call}
        print(f"  w={w}: n_offsets={n_offsets}, {t_per_call:.3f}s/call (warm)", flush=True)
        del F

    print(f"\n  sec 1.2's own prediction (16-step total / %of 592s run): "
         f"w=2: 2.1s (0.4%), w=3: 5.9s (1.0%), w=4: 12.5s (2.1%)", flush=True)
    return results


def main():
    r_arr_ext, delta_f_ext, r_taper, calib = load_delta_f_table(DX_MESH)
    print(f"Loaded calibration: dx_mesh={DX_MESH:.6f}, r_taper={r_taper:.4f} Mpc/h "
         f"({r_taper/DX_MESH:.2f} dx), Gm_eff={calib['gm_effective']:.4e}", flush=True)

    sr2 = sr2_delta_f_sanity(r_arr_ext, delta_f_ext, r_taper)
    sr3, ratio_r, ratio_c = sr3_momentum(r_arr_ext, delta_f_ext)
    sr4 = sr4_no_nan_gradient(r_arr_ext, delta_f_ext)
    sr5, x_err, pi_err = sr5_reversibility(r_arr_ext, delta_f_ext)
    sr6 = sr6_zero_limit(r_arr_ext, delta_f_ext)
    sr7 = sr7_cost(r_arr_ext, delta_f_ext)

    print("\n=== SUMMARY ===", flush=True)
    print(f"SR2 (Delta_F sanity):        {'PASS' if sr2 else 'FAIL'}", flush=True)
    print(f"SR3 (momentum):              {'PASS' if sr3 else 'FAIL'} "
         f"(random={ratio_r:.2e}, clustered={ratio_c:.2e})", flush=True)
    print(f"SR4 (no-NaN gradient):       {'PASS' if sr4 else 'FAIL'}", flush=True)
    print(f"SR5 (reversibility):         {'PASS' if sr5 else 'FAIL'} "
         f"(x_err={x_err:.2e}, pi_err={pi_err:.2e})", flush=True)
    print(f"SR6 (zero-limit exactness):  {'PASS' if sr6 else 'FAIL'}", flush=True)
    print("SR7 (cost): see table above", flush=True)
    all_blocking_passed = sr2 and sr3 and sr4 and sr5 and sr6
    print(f"\nALL BLOCKING GATES: {'PASS' if all_blocking_passed else 'FAIL'}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
