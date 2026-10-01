"""Domain-expert redirect (item 3 of 4): retarget `kernelsplit.refit_composite_ratio` from
matching a SPECTRAL reference on the same mesh (its current target, `T3d(k)`, a pure analytic
FD-gradient-vs-continuum ratio that never sees the CIC deposit/gather window at all) to minimizing
the REAL, MEASURED pair-force error against `-Gm/r^2` -- the Hockney-Eastwood optimal-influence-
function program, using `pm_pair_force_calibration.py`'s own already-validated measurement
apparatus (real deposit -> relaxed solve -> gather, through the ACTUAL production pipeline,
averaged over sub-cell placement and orientation) as the objective, not a derived formula.

The correction is `phi_corrected = phi + c1*delta_actual + c2*apply_laplacian(delta_actual, dx)`
(`c0` pinned at 1, matching `refit_composite_ratio`'s own convention), so the corrected FORCE is
EXACTLY LINEAR in `(c1, c2)`:

    F_corrected(r) = F0(r) + c1*F1(r) + c2*F2(r)

where F0 = force gathered from `phi` (the plain, uncorrected relaxed solve -- exactly what
`pm_pair_force_calibration.measure_pair_force_at_r` already measures), F1 = force gathered from
`delta_actual` directly, F2 = force gathered from `apply_laplacian(delta_actual, dx)`. All three
are measured at the SAME two-particle configurations (same sub-cell/orientation samples), so
`(c1, c2)` reduce to an ordinary 2-parameter linear least-squares fit against the REAL measured
force curves -- no k-space inversion of the pair-force measurement needed, and no assumption that
a single multiplicative k-space filter can represent whatever CIC-aliasing structure the real
measurement contains (it can, exactly, for this specific 2-parameter family, since the correction
IS defined as a multiplicative filter in k-space and the pair force is measured through the exact
same real-space pipeline that filter will actually run in).

Target is the PURE, unsoftened `-Gm_eff/r^2` (Gm_eff extracted from F0's own measured far-field
tail, exactly as `pm_pair_force_calibration.py` already does) -- softening is a separate,
additive, physically-motivated lever (per-step eps_soft, caustic-flagged adaptive softening),
deliberately NOT folded into this fit.
"""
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

from discodj.core.scatter_and_gather import gather
from hyppm.operators import gradient, apply_laplacian

import pm_pair_force_calibration as pfc

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
BOXSIZE_PROD = 1000.0


def force_from_field(field, pos, res_pm, boxsize, dx):
    """-gradient(field) gathered at `pos` -- generalizes `pfc.force_on_particle` to any field,
    not just phi."""
    field_j = jnp.asarray(field)
    acc = [gather(-gradient(field_j, dx, axis=ax), jnp.asarray(pos)[None, :], n_part_tot=1,
                  res=res_pm, boxsize=boxsize, dtype_num=64, worder=2, chunk_size=None)
          for ax in range(3)]
    return onp.array([float(a[0]) for a in acc])


def measure_basis_forces_at_r(r, res_pm, boxsize, dx, n_orient=6, n_subcell=3, lam=None, seed=0):
    """Radial F0 (from phi), F1 (from delta directly), F2 (from laplacian(delta)) at the same
    two-particle placements `pfc.measure_pair_force_at_r` uses -- same averaging convention."""
    rng = onp.random.default_rng(seed)
    center = onp.array([boxsize / 2, boxsize / 2, boxsize / 2])
    f0v, f1v, f2v = [], [], []
    for i_sub in range(n_subcell):
        sub_offset = rng.uniform(0, dx, size=3)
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
            delta = pfc.deposit_two_particles(pos_a, pos_b, res_pm, boxsize)
            phi = pfc.relaxed_phi_fast(delta, dx, lam=lam)
            lap_delta = onp.asarray(apply_laplacian(jnp.asarray(delta), dx))

            F0 = force_from_field(phi, pos_b, res_pm, boxsize, dx)
            F1 = force_from_field(delta, pos_b, res_pm, boxsize, dx)
            F2 = force_from_field(lap_delta, pos_b, res_pm, boxsize, dx)
            f0v.append(float(onp.dot(F0, direction)))
            f1v.append(float(onp.dot(F1, direction)))
            f2v.append(float(onp.dot(F2, direction)))
    return float(onp.mean(f0v)), float(onp.mean(f1v)), float(onp.mean(f2v))


def fit_for_res_pm(res_pm_target, res_pm_test=96):
    t0 = time.time()
    dx_mesh = BOXSIZE_PROD / res_pm_target
    boxsize_test = res_pm_test * dx_mesh
    print(f"=== fitting pair-force-targeted composite ratio: res_pm_target={res_pm_target}, "
         f"dx_mesh={dx_mesh:.6f}, res_pm_test={res_pm_test} ===", flush=True)

    lam = pfc.lambda_disc_grid(res_pm_test, dx_mesh)
    r_grid = onp.logspace(onp.log10(0.1 * dx_mesh), onp.log10(4.0 * dx_mesh), 28)

    rows = []
    for r in r_grid:
        f0, f1, f2 = measure_basis_forces_at_r(float(r), res_pm_test, boxsize_test, dx_mesh, lam=lam)
        rows.append({"r": float(r), "F0": f0, "F1": f1, "F2": f2})
        print(f"  r={r:.4f} ({r/dx_mesh:.3f} dx)  F0={f0:.6e}  F1={f1:.6e}  F2={f2:.6e}  "
             f"({time.time()-t0:.1f}s)", flush=True)

    r_arr = onp.array([row["r"] for row in rows])
    f0_arr = onp.array([row["F0"] for row in rows])
    f1_arr = onp.array([row["F1"] for row in rows])
    f2_arr = onp.array([row["F2"] for row in rows])

    tail = r_arr > 3.0 * dx_mesh
    gm_eff = float(onp.mean(-f0_arr[tail] * r_arr[tail] ** 2))
    target = -gm_eff / r_arr ** 2
    print(f"  Gm_effective (from F0's own r>3dx tail): {gm_eff:.6e}", flush=True)

    design = onp.stack([f1_arr / onp.abs(target), f2_arr / onp.abs(target)], axis=-1)
    rhs = (target - f0_arr) / onp.abs(target)
    (c1, c2), *_ = onp.linalg.lstsq(design, rhs, rcond=None)
    c1, c2 = float(c1), float(c2)

    f_corrected = f0_arr + c1 * f1_arr + c2 * f2_arr
    rel_before = onp.abs(f0_arr / target - 1)
    rel_after = onp.abs(f_corrected / target - 1)
    print(f"  FIT: c0=1.0, c1={c1:.6e}, c2={c2:.6e}", flush=True)
    print(f"  max relative pair-force error: before={rel_before.max():.4f}, "
         f"after={rel_after.max():.4f}", flush=True)
    print(f"  mean relative pair-force error: before={rel_before.mean():.4f}, "
         f"after={rel_after.mean():.4f}", flush=True)

    out = {"res_pm_target": res_pm_target, "res_pm_test": res_pm_test, "dx_mesh": dx_mesh,
          "c0": 1.0, "c1": c1, "c2": c2, "gm_effective": gm_eff,
          "r": r_arr.tolist(), "F0": f0_arr.tolist(), "F1": f1_arr.tolist(),
          "F2": f2_arr.tolist(), "F_corrected": f_corrected.tolist(), "target": target.tolist(),
          "rel_before": rel_before.tolist(), "rel_after": rel_after.tolist()}
    out_path = pfc.CACHE_DIR / f"pm_pair_force_fit_composite_ratio_respm{res_pm_target}.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"  Saved {out_path}, {time.time()-t0:.1f}s", flush=True)
    return out


def plot_fit(results):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    colors = plt.cm.viridis(onp.linspace(0.15, 0.85, len(results)))

    ax = axes[0]
    for res, colr in zip(results, colors):
        r = onp.array(res["r"]); dx = res["dx_mesh"]
        ax.loglog(r / dx, onp.abs(onp.array(res["F0"])), "o--", ms=4, color=colr, alpha=0.5,
                 label=f"res_pm={res['res_pm_target']} uncorrected")
        ax.loglog(r / dx, onp.abs(onp.array(res["F_corrected"])), "s-", ms=4, color=colr,
                 label=f"res_pm={res['res_pm_target']} corrected")
        ax.loglog(r / dx, onp.abs(onp.array(res["target"])), "k:", lw=1)
    ax.set_xlabel("r / dx_mesh"); ax.set_ylabel("|F_PM_pair(r)|")
    ax.set_title("Measured pair force vs r (dotted: -Gm_eff/r^2 target)")
    ax.legend(fontsize=7)

    ax = axes[1]
    for res, colr in zip(results, colors):
        r = onp.array(res["r"]); dx = res["dx_mesh"]
        ax.semilogx(r / dx, res["rel_before"], "o--", ms=4, color=colr, alpha=0.5,
                   label=f"res_pm={res['res_pm_target']} uncorrected")
        ax.semilogx(r / dx, res["rel_after"], "s-", ms=4, color=colr,
                   label=f"res_pm={res['res_pm_target']} corrected")
    ax.axhline(0.0, color="black", ls="--", lw=1)
    ax.set_xlabel("r / dx_mesh"); ax.set_ylabel("relative pair-force error |F/F_target - 1|")
    ax.set_title("Pair-force error before/after the retargeted composite-ratio fit")
    ax.legend(fontsize=7)
    ax.set_ylim(0, 1.0)

    outpath = RESULTS_DIR / "pm_pair_force_fit_composite_ratio.png"
    fig.savefig(outpath, dpi=150)
    print(f"Saved {outpath}", flush=True)


def main():
    results = [fit_for_res_pm(res_pm) for res_pm in (768, 1024)]
    plot_fit(results)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
