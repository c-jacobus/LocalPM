"""Session-2, priority #1 (per a domain-expert critique of HC2): AUC is a rank statistic, blind to
monotone rescaling -- it can't tell "right places, wrong depth" from "right places, right depth".
The amplitude-sensitive discriminator HC2 should have used: restrict to FoF particles with
M>=1e13, compare the distribution of ln(mu) between model and Quijote-truth.

Reports, for a given model's cached z=0 positions:
  - <ln mu_model> - <ln mu_true> (mean log-offset -- a negative value means under-collapsed)
  - high-tail fractions P(mu>10), P(mu>100), both sides
  - the calibration curve <mu_model | mu_true> in log-mu bins (slope < 1 => under-collapse)
Uses cached data only (FoF catalog, model positions, Quijote truth) -- no new dynamics.
"""
import sys
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from collapse_roc import build_fof_catalog, group_sizes_and_labels, M_MIN_LIST
from deformation import wrap_pm, deformation_tensor, invariants_from_F, softened_cbrt_absJ
from quijote_realphase_wholebox_compare import BOXSIZE_SUPER, RES_PM as RES_PARTICLE
from quijote_realphase_wholebox_compare import CACHE_DIR as WHOLEBOX_CACHE_DIR

CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse")
QUIJOTE_DIR = Path("/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/0")
DX_PART = BOXSIZE_SUPER / RES_PARTICLE


def build_q_flat():
    idx = onp.arange(RES_PARTICLE) * DX_PART
    qx, qy, qz = onp.meshgrid(idx, idx, idx, indexing="ij")
    return onp.stack([qx, qy, qz], axis=-1).reshape(-1, 3).astype(onp.float32)


def compute_mu_field(x_flat, q_flat, eJ=1e-3, chunk=None):
    """mu(q) = 1/sqrt(J^2+eJ^2), computed on the full (res,res,res) grid at once (F needs the
    whole grid for its own central differences -- no chunking possible here, unlike the deposit)."""
    res = RES_PARTICLE
    x_grid = jnp.asarray(x_flat.reshape(res, res, res, 3))
    q_grid = jnp.asarray(q_flat.reshape(res, res, res, 3))
    psi = wrap_pm(x_grid - q_grid, BOXSIZE_SUPER)
    F = deformation_tensor(psi, DX_PART, BOXSIZE_SUPER)
    _, _, _, J = invariants_from_F(F)
    mu = 1.0 / jnp.sqrt(J ** 2 + eJ ** 2)
    return onp.asarray(mu).reshape(-1)


def report(mu_model, mu_true, halo_mask, label):
    lm = onp.log(mu_model[halo_mask])
    lt = onp.log(mu_true[halo_mask])
    offset = float(onp.mean(lm) - onp.mean(lt))
    print(f"\n=== {label} (n_halo_particles={onp.sum(halo_mask)}) ===")
    print(f"<ln mu_model> = {onp.mean(lm):.4f}, <ln mu_true> = {onp.mean(lt):.4f}, "
         f"offset (model-true) = {offset:.4f}  ({'UNDER' if offset < 0 else 'OVER'}-collapsed, "
         f"on average, in log space)")
    for thresh in (10, 100):
        f_model = float(onp.mean(mu_model[halo_mask] > thresh))
        f_true = float(onp.mean(mu_true[halo_mask] > thresh))
        print(f"P(mu>{thresh}): model={f_model:.4f}, true={f_true:.4f}, "
             f"ratio(model/true)={f_model/max(f_true,1e-12):.4f}")

    # calibration curve: bin by ln(mu_true), report mean mu_model in each bin, plus the implied
    # slope of a log-log linear fit (slope<1 => under-collapse, systematically worse at high mu)
    lt_all = onp.log(mu_true[halo_mask])
    lm_all = onp.log(mu_model[halo_mask])
    bins = onp.linspace(onp.percentile(lt_all, 1), onp.percentile(lt_all, 99), 11)
    print("Calibration curve <ln mu_model | ln mu_true bin>:")
    bin_centers, bin_means_model, bin_counts = [], [], []
    for i in range(len(bins) - 1):
        sel = (lt_all >= bins[i]) & (lt_all < bins[i + 1])
        if onp.sum(sel) < 10:
            continue
        c = 0.5 * (bins[i] + bins[i + 1])
        bin_centers.append(c)
        bin_means_model.append(float(onp.mean(lm_all[sel])))
        bin_counts.append(int(onp.sum(sel)))
        print(f"  ln(mu_true)~{c:.3f} (n={onp.sum(sel)}): <ln mu_model>={onp.mean(lm_all[sel]):.4f}")
    if len(bin_centers) >= 2:
        slope, intercept = onp.polyfit(bin_centers, bin_means_model, 1)
        print(f"Calibration slope (d ln mu_model / d ln mu_true) = {slope:.4f} "
             f"({'UNDER-collapse confirmed (slope<1)' if slope < 1 else 'slope>=1, no under-collapse signature'})")
    return dict(offset=offset, bin_centers=bin_centers, bin_means_model=bin_means_model,
               bin_counts=bin_counts)


def main():
    group_id = build_fof_catalog()
    _, labels = group_sizes_and_labels(group_id)
    halo_mask = labels[M_MIN_LIST[0]]  # M_min=1e13
    print(f"halo_mask (M_min={M_MIN_LIST[0]:.0e}): {onp.sum(halo_mask)} of {halo_mask.size} "
         f"particles ({100*onp.mean(halo_mask):.2f}%)", flush=True)

    q_flat = build_q_flat()

    print("\nComputing mu_true from Quijote's own real z=0 displacement field...", flush=True)
    disp_true = onp.load(QUIJOTE_DIR / "disp_z0.0.npy")
    x_true = ((q_flat.reshape(RES_PARTICLE, RES_PARTICLE, RES_PARTICLE, 3) + disp_true)
             % BOXSIZE_SUPER).reshape(-1, 3).astype(onp.float32)
    mu_true = compute_mu_field(x_true, q_flat)
    del disp_true, x_true

    results = {}
    for pos_path, label in [
        ("model_pos_respm1024.npy", "BASELINE model (no collapse mechanism)"),
        ("a3_pos_respm1024_w3_f0.1_K1.npy", "A3 (collapse-gated stencil, w=3 f=0.1)"),
    ]:
        full_path = CACHE_DIR / pos_path
        if not full_path.exists():
            print(f"[skip] {pos_path} not found", flush=True)
            continue
        print(f"\nComputing mu_model from {pos_path}...", flush=True)
        x_model = onp.load(full_path)
        mu_model = compute_mu_field(x_model, q_flat)
        results[label] = report(mu_model, mu_true, halo_mask, label)
        del x_model, mu_model

    onp.savez(CACHE_DIR / "mu_calibration_results.npz",
             **{f"{k}__{kk}": onp.asarray(vv) for k, v in results.items() for kk, vv in v.items()
                if kk != "bin_counts"})
    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
