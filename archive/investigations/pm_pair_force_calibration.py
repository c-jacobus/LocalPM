"""SHORT_RANGE_LAGRANGIAN_STENCIL.md sec 3.1: measure (not derive) the mesh channel's own
effective pair force `F_PM_pair(r)`, by depositing two unit-mass particles on the actual
production mesh (CIC deposit -> relaxed field solve -> CIC gather), reading the force on each,
and averaging over sub-cell placement and orientation.

Uses the EXACT production discretization (dx_mesh = 1000/1024 = 0.9765625 Mpc/h, worder=2 CIC)
but a smaller TEST mesh for cheap repeated evaluation -- valid because the discrete Green's
function this calibration measures depends only on `dx_mesh` (not on the overall box size), as
long as periodicity doesn't leak in at the `r` range tested (`r` up to `4*dx_mesh~3.9` Mpc/h,
utterly negligible next to any reasonable test box).

The RELAXED field-solve steady state (`apply_laplacian(phi,dx)=delta_res`, this project's own
"fully relaxes within a BullFrog step" regime at N_P=16) is computed via the discrete Laplacian's
own analytic eigenvalues (`lambda_disc(k) = -2*(3-cos(kx*dx)-cos(ky*dx)-cos(kz*dx))/dx^2`,
verified to reproduce `operators.lambda_max`'s own `12/dx^2` at Nyquist) rather than by actually
running `driver.field_subcycle` for thousands of substeps -- mathematically exact for the
fully-relaxed limit, and orders of magnitude cheaper for a calibration grid needing hundreds of
evaluations. Verified directly against a real many-substep `field_subcycle` run in `main()`
before being trusted for the full grid (SR0, an added gate not in the original numbered list --
this shortcut is new machinery the design brief didn't need to specify, so it earns its own
check).

Softening: Quijote's own Gadget-3 run uses `SofteningHalo=50` (comoving kpc/h, confirmed via
`UnitLength_in_cm=3.08568e21`=1 kpc in
`/pscratch/sd/c/cjacobus/Quijote/fiducial/0/extra_files/parameters-usedvalues`) = 0.05 Mpc/h --
read directly, not assumed, per sec 3.2's own instruction.

Gm_effective is extracted from the LARGE-r tail of the measured F_PM_pair(r) itself (where PM
already matches the true 1/r^2 law to a few percent, per SR1's own gate) rather than derived from
cosmological constants -- this guarantees `Delta_F -> 0` at large r by construction, and sidesteps
ever needing to work out this project's own `grad^2 phi = delta` normalization convention in
physical units by hand.
"""
import json
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter, gather
from hyppm import driver as hyppm_driver
from hyppm import hyperbolic
from hyppm.operators import gradient

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/stencil_pm")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

BOXSIZE_PROD = 1000.0
RES_PARTICLE_PROD = 512
RES_PM_PROD = 1024
DX_MESH = BOXSIZE_PROD / RES_PM_PROD          # 0.9765625 Mpc/h
RHO_BAR_CELL = (RES_PARTICLE_PROD / RES_PM_PROD) ** 3   # 0.125 -- particles/cell, dx-dependent only

EPS_SOFT = 0.05    # Mpc/h, Quijote's own Plummer-equivalent softening (SofteningHalo=50 kpc/h)

RES_PM_TEST = 96
BOXSIZE_TEST = RES_PM_TEST * DX_MESH          # matches dx_mesh exactly, small for cheap evaluation


def lambda_disc_grid(res, dx):
    freqs = 2 * onp.pi * onp.fft.fftfreq(res, d=dx)
    kx, ky, kz = onp.meshgrid(freqs, freqs, freqs, indexing="ij")
    lam = -2.0 * (3.0 - onp.cos(kx * dx) - onp.cos(ky * dx) - onp.cos(kz * dx)) / dx ** 2
    return lam


def relaxed_phi_fast(delta, dx, lam=None):
    """Exact steady-state solution of `apply_laplacian(phi,dx) = delta - mean(delta)`, via the
    discrete Laplacian's own analytic eigenvalues. Equivalent to what `driver.field_subcycle`
    converges to given enough substeps (see main()'s own SR0 verification)."""
    res = delta.shape[0]
    if lam is None:
        lam = lambda_disc_grid(res, dx)
    delta_proj = delta - onp.mean(delta)
    delta_k = onp.fft.fftn(delta_proj)
    with onp.errstate(divide="ignore", invalid="ignore"):
        phi_k = onp.where(lam != 0, delta_k / onp.where(lam == 0, 1.0, lam), 0.0)
    phi_k[0, 0, 0] = 0.0
    return onp.fft.ifftn(phi_k).real


def deposit_two_particles(pos_a, pos_b, res_pm, boxsize):
    """CIC-deposit two unit-weight particles, matching production's own worder=2 convention and
    weight=1 raw-mass-accumulation technique, normalized by the PRODUCTION rho_bar_cell (NOT a
    rho_bar derived from these 2 test particles) -- see module docstring."""
    pos = jnp.asarray(onp.stack([pos_a, pos_b], axis=0), dtype=jnp.float64)
    w = jnp.ones((2, 1), dtype=jnp.float64)
    mesh0 = jnp.zeros((res_pm,) * 3, dtype=jnp.float64)
    mesh = scatter(mesh0, pos, 2, res_pm, boxsize, dtype_num=64, worder=2, weight=w)
    delta = onp.asarray(mesh) / RHO_BAR_CELL - 1.0
    return delta


def force_on_particle(phi, pos, res_pm, boxsize, dx):
    acc = [gather(-gradient(phi, dx, axis=ax), jnp.asarray(pos)[None, :], n_part_tot=1,
                  res=res_pm, boxsize=boxsize, dtype_num=64, worder=2, chunk_size=None)
          for ax in range(3)]
    return onp.array([float(a[0]) for a in acc])


def measure_pair_force_at_r(r, res_pm=RES_PM_TEST, boxsize=BOXSIZE_TEST, n_orient=6, n_subcell=3,
                            lam=None, seed=0):
    """Radial component of the force on particle B due to particle A, averaged over sub-cell
    placements and orientations (sec 3.1 point 4) -- the discrete force is anisotropic and
    depends on where in the cell the particles sit; this averaging is the whole point."""
    rng = onp.random.default_rng(seed)
    center = onp.array([boxsize / 2, boxsize / 2, boxsize / 2])
    vals = []
    for i_sub in range(n_subcell):
        sub_offset = rng.uniform(0, DX_MESH, size=3)
        for i_orient in range(n_orient):
            if i_orient == 0:
                direction = onp.array([1.0, 0.0, 0.0])
            elif i_orient == 1:
                direction = onp.array([1.0, 1.0, 1.0]) / onp.sqrt(3)
            else:
                v = rng.normal(size=3)
                direction = v / onp.linalg.norm(v)
            pos_a = (center + sub_offset) % boxsize
            pos_b = (pos_a + direction * r) % boxsize
            delta = deposit_two_particles(pos_a, pos_b, res_pm, boxsize)
            phi = relaxed_phi_fast(delta, DX_MESH, lam=lam)
            acc_b = force_on_particle(phi, pos_b, res_pm, boxsize, DX_MESH)
            f_radial = float(onp.dot(acc_b, direction))
            vals.append(f_radial)
    vals = onp.array(vals)
    return float(onp.mean(vals)), float(onp.std(vals)), vals


def verify_relaxed_phi_shortcut():
    """SR0 (new, not in the original numbered list): confirm the fast lambda_disc-based relaxed
    solve matches a REAL, many-substep `driver.field_subcycle` run before trusting it for the
    full calibration grid."""
    res = 32
    dx = DX_MESH
    boxsize = res * dx
    rng = onp.random.default_rng(1)
    pos = jnp.asarray(rng.uniform(0, boxsize, size=(50, 3)))
    mesh0 = jnp.zeros((res,) * 3, dtype=jnp.float64)
    delta = onp.asarray(scatter(mesh0, pos, 50, res, boxsize, dtype_num=64, worder=2,
                               weight=jnp.ones((50, 1), dtype=jnp.float64))) / RHO_BAR_CELL - 1.0

    phi_fast = relaxed_phi_fast(delta, dx)

    cs = 1.0
    tau = float(hyperbolic.critical_damping(cs, 2 * onp.pi / boxsize))
    deta_max = float(hyperbolic.max_stable_deta(dx, cs, safety=0.9))
    phi0 = jnp.zeros((res,) * 3, dtype=jnp.float64)
    phi_relaxed, _ = hyppm_driver.field_subcycle(phi0, phi0, jnp.asarray(delta), dx,
                                                 deta_max, cs, tau, 20000, unroll=8)
    phi_relaxed = onp.asarray(phi_relaxed) - onp.asarray(phi_relaxed).mean()
    phi_fast_c = phi_fast - phi_fast.mean()
    rel_diff = onp.max(onp.abs(phi_relaxed - phi_fast_c)) / (onp.std(phi_fast_c) + 1e-300)
    print(f"SR0 (relaxed-phi shortcut vs real field_subcycle, 20000 substeps): "
         f"max_abs_diff/std(phi) = {rel_diff:.3e}", flush=True)
    return rel_diff


def main():
    t0 = time.time()
    print(f"=== pair-force calibration: dx_mesh={DX_MESH:.6f}, RES_PM_TEST={RES_PM_TEST}, "
         f"BOXSIZE_TEST={BOXSIZE_TEST:.4f}, RHO_BAR_CELL={RHO_BAR_CELL:.6f}, "
         f"EPS_SOFT={EPS_SOFT} Mpc/h ===", flush=True)

    rel_diff = verify_relaxed_phi_shortcut()
    assert rel_diff < 1e-6, f"SR0 FAILED: relaxed-phi shortcut does not match field_subcycle ({rel_diff:.3e})"
    print("SR0 PASSED", flush=True)

    lam = lambda_disc_grid(RES_PM_TEST, DX_MESH)
    r_grid = onp.logspace(onp.log10(0.1 * DX_MESH), onp.log10(4.0 * DX_MESH), 28)

    rows = []
    for r in r_grid:
        mean_f, std_f, _ = measure_pair_force_at_r(float(r), lam=lam)
        rows.append({"r": float(r), "r_over_dx": float(r / DX_MESH), "F_PM_pair": mean_f,
                    "F_PM_pair_std": std_f})
        print(f"  r={r:.4f} ({r/DX_MESH:.3f} dx)  F_PM_pair={mean_f:.6e}  "
             f"scatter={std_f:.3e}  ({time.time()-t0:.1f}s)", flush=True)

    r_arr = onp.array([row["r"] for row in rows])
    f_arr = onp.array([row["F_PM_pair"] for row in rows])
    tail = r_arr > 3.0 * DX_MESH
    if not onp.any(tail):
        tail = r_arr > r_arr.max() * 0.8
    gm_eff_samples = -f_arr[tail] * r_arr[tail] ** 2
    gm_eff = float(onp.mean(gm_eff_samples))
    gm_eff_std = float(onp.std(gm_eff_samples))
    print(f"\nGm_effective (from r>3dx tail, n={tail.sum()}): {gm_eff:.6e} +/- {gm_eff_std:.3e} "
         f"({100*gm_eff_std/abs(gm_eff):.2f}%)", flush=True)

    for row in rows:
        r = row["r"]
        f_exact = -gm_eff * r / (r ** 2 + EPS_SOFT ** 2) ** 1.5
        row["F_exact"] = f_exact
        row["Delta_F_raw"] = f_exact - row["F_PM_pair"]

    sr1_far_field_dev = []
    for row in rows:
        if row["r"] > 3.0 * DX_MESH:
            f_pm = row["F_PM_pair"]
            f_pure = -gm_eff / row["r"] ** 2
            sr1_far_field_dev.append(abs(f_pm - f_pure) / abs(f_pure))
    sr1_max_dev = float(onp.max(sr1_far_field_dev)) if sr1_far_field_dev else float("nan")
    print(f"SR1: max relative deviation of F_PM_pair from -Gm/r^2 at r>3dx: {sr1_max_dev:.4f} "
         f"({'PASS' if sr1_max_dev < 0.05 else 'MARGINAL/FAIL'} vs 5% gate)", flush=True)

    out = {
        "dx_mesh": DX_MESH, "res_pm_test": RES_PM_TEST, "boxsize_test": BOXSIZE_TEST,
        "rho_bar_cell": RHO_BAR_CELL, "eps_soft": EPS_SOFT,
        "gm_effective": gm_eff, "gm_effective_std": gm_eff_std,
        "sr0_relaxed_phi_shortcut_reldiff": rel_diff,
        "sr1_max_far_field_dev": sr1_max_dev,
        "rows": rows,
    }
    with open(CACHE_DIR / "pm_pair_force_calibration.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {CACHE_DIR / 'pm_pair_force_calibration.json'}, total {time.time()-t0:.1f}s",
         flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
