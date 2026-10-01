"""HC2 -- the ROC discriminator that decides which arm to build (per DIFFERENTIABLE_HALO_
COLLAPSE.md section 2). Combines:
  - y(q): real FoF halo membership at z=0 (`collapse_roc.build_fof_catalog`), 3 mass thresholds.
  - s(q): s3 invariant-based collapse score from THIS PROJECT'S OWN model dynamics
    (`halo_model_positions_run.py`'s saved z=0 positions).
  - s_true(q): ceiling score, s3 computed from QUIJOTE'S OWN real z=0 displacement field.
  - s5(q): A5 excursion-set reference score (diagnostic only, not a candidate).

AUC via the Mann-Whitney-U/rank-sum identity (no sklearn available in this environment; verified
against a small hand-computed case before trusting it at scale). Computed on a large random
SUBSAMPLE (5M of 134.2M points) for tractability -- standard practice, AUC/Spearman estimates
converge quickly with sample size and every mass threshold has millions of positives even in a 5M
subsample (24% halo fraction at M_min=1e13 alone).
"""
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
from scipy.stats import rankdata, spearmanr

from deformation import wrap_pm, deformation_tensor, invariants_from_F, softened_mu, s3_indicator
from collapse_roc import build_fof_catalog, group_sizes_and_labels, M_MIN_LIST, N_MIN_LIST
from excursion_reference import excursion_score

BOXSIZE = 1000.0
RES = 512
DX = BOXSIZE / RES
QUIJOTE_DIR = Path("/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/0")
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse")
N_SUBSAMPLE = 5_000_000


def auc_from_scores(score, label):
    """Mann-Whitney U / rank-sum AUC: AUC = (sum_ranks(positives) - n_pos*(n_pos+1)/2) /
    (n_pos*n_neg). Verified against a trivial hand-computed case before trusting at scale."""
    n_pos = int(label.sum())
    n_neg = len(label) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(score)
    sum_ranks_pos = ranks[label].sum()
    auc = (sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def compute_s3_field_numpy(x_flat, q_flat, dx, boxsize, e1=0.3, e2=0.3, e3=0.3):
    """Plain-numpy version of deformation.compute_all's s3/mu (avoids JAX device transfer for a
    134M-particle field; the JAX version in deformation.py is the one actually used inside the
    differentiable forward model / arms -- this is just for the one-off HC2 scoring pass)."""
    res = round(x_flat.shape[0] ** (1 / 3))
    psi = wrap_pm((x_flat - q_flat).reshape(res, res, res, 3), boxsize)

    def central_diff(f, axis):
        plus = onp.roll(f, -1, axis=axis)
        minus = onp.roll(f, 1, axis=axis)
        return wrap_pm(plus - minus, boxsize) / (2.0 * dx)

    F = onp.stack([
        onp.stack([central_diff(psi[..., i], axis=j) for j in range(3)], axis=-1)
        for i in range(3)
    ], axis=-2)
    eye = onp.eye(3)
    A = F + eye
    a00, a01, a02 = A[..., 0, 0], A[..., 0, 1], A[..., 0, 2]
    a10, a11, a12 = A[..., 1, 0], A[..., 1, 1], A[..., 1, 2]
    a20, a21, a22 = A[..., 2, 0], A[..., 2, 1], A[..., 2, 2]
    I1 = a00 + a11 + a22
    I2 = (a00 * a11 - a01 * a10) + (a00 * a22 - a02 * a20) + (a11 * a22 - a12 * a21)
    I3 = (a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20)
         + a02 * (a10 * a21 - a11 * a20))
    J = I3
    mu = 1.0 / onp.sqrt(J ** 2 + 1e-3 ** 2)
    from scipy.special import expit as sigmoid
    s3 = sigmoid(-I1 / e1) * sigmoid(I2 / e2) * sigmoid(-I3 / e3)
    return s3.reshape(-1), mu.reshape(-1), J.reshape(-1)


def main():
    t0 = time.time()
    idx = onp.arange(RES) * DX
    qx, qy, qz = onp.meshgrid(idx, idx, idx, indexing="ij")
    q_flat = onp.stack([qx, qy, qz], axis=-1).reshape(-1, 3).astype(onp.float32)
    del qx, qy, qz

    print("=== loading FoF labels ===", flush=True)
    group_id = build_fof_catalog(force=False)
    sizes, labels = group_sizes_and_labels(group_id)
    del group_id

    print("=== model score s(q) ===", flush=True)
    x_model = onp.load(CACHE_DIR / "model_pos_respm1024.npy")
    s_model, mu_model, J_model = compute_s3_field_numpy(x_model, q_flat, DX, BOXSIZE)
    del x_model

    print("=== ceiling score s_true(q) from Quijote's own real z=0 displacement ===", flush=True)
    disp_true = onp.load(QUIJOTE_DIR / "disp_z0.0.npy")
    x_true = ((q_flat.reshape(RES, RES, RES, 3) + disp_true) % BOXSIZE).reshape(-1, 3).astype(onp.float32)
    del disp_true
    s_true, mu_true, J_true = compute_s3_field_numpy(x_true, q_flat, DX, BOXSIZE)
    del x_true

    print("=== A5 excursion-set reference score ===", flush=True)
    disp_ic = onp.load(QUIJOTE_DIR / "disp_IC.npy")
    # delta_lin(q) = -div(psi_1lpt), extrapolated to z=0 via the linear growth ratio
    def divergence(psi_field, dx):
        d = onp.zeros(psi_field.shape[:-1], dtype=onp.float32)
        for ax in range(3):
            plus = onp.roll(psi_field[..., ax], -1, axis=ax)
            minus = onp.roll(psi_field[..., ax], 1, axis=ax)
            d += wrap_pm(plus - minus, BOXSIZE) / (2.0 * dx)
        return d
    delta_lin_zic = -divergence(disp_ic, DX)
    del disp_ic
    # growth ratio D(a=1)/D(a_ic=1/128) -- reuse this project's own established cosmology/growth
    from hyppm import forcesplit
    from discodj import DiscoDJ
    QUIJOTE_COSMO_KWARGS = dict(Omega_c=0.3175 - 0.049, Omega_b=0.049, h=0.6711, n_s=0.9624,
                                sigma8=0.834)
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE, cosmo=QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables().cosmo)
    D_ic = float(forcesplit.growth_D(cosmo, 1.0 / 128.0))
    D_z0 = float(forcesplit.growth_D(cosmo, 1.0))
    delta_lin_z0 = delta_lin_zic * (D_z0 / D_ic)
    print(f"    growth ratio D(z=0)/D(z_ic=127) = {D_z0/D_ic:.4f}", flush=True)
    s5 = excursion_score(delta_lin_z0, dx=DX).reshape(-1)
    del delta_lin_zic, delta_lin_z0

    print(f"\n=== subsampling {N_SUBSAMPLE} of {len(s_model)} points for ROC/Spearman ===",
         flush=True)
    rng = onp.random.default_rng(0)
    sub_idx = rng.choice(len(s_model), size=N_SUBSAMPLE, replace=False)
    s_model_sub = s_model[sub_idx]
    s_true_sub = s_true[sub_idx]
    s5_sub = s5[sub_idx]
    mu_model_sub = mu_model[sub_idx]
    sizes_sub = sizes[sub_idx]

    results = {}
    for m_min, n_min in zip(M_MIN_LIST, N_MIN_LIST):
        y_sub = (sizes_sub >= n_min)
        n_pos = int(y_sub.sum())
        auc_model = auc_from_scores(s_model_sub, y_sub)
        auc_true = auc_from_scores(s_true_sub, y_sub)
        auc_s5 = auc_from_scores(s5_sub, y_sub)
        print(f"\nM_min={m_min:.0e} (N_min={n_min}): n_pos={n_pos} ({100*n_pos/N_SUBSAMPLE:.2f}%)",
             flush=True)
        print(f"  AUC(model s3)  = {auc_model:.4f}", flush=True)
        print(f"  AUC(ceiling s3, true disp) = {auc_true:.4f}", flush=True)
        print(f"  AUC(A5 excursion-set)      = {auc_s5:.4f}", flush=True)
        results[m_min] = dict(n_pos=n_pos, auc_model=auc_model, auc_true=auc_true, auc_s5=auc_s5)

    # Spearman(mu, host halo mass) -- for particles actually in a resolved halo (N_min=15 floor)
    in_halo = sizes_sub >= N_MIN_LIST[0]
    host_mass_sub = sizes_sub[in_halo].astype(onp.float64) * 6.6e11
    rho_spear, p_spear = spearmanr(mu_model_sub[in_halo], host_mass_sub)
    print(f"\nSpearman(mu_model, host halo mass), n={in_halo.sum()}: rho={rho_spear:.4f} "
         f"(p={p_spear:.3e})", flush=True)

    onp.savez(CACHE_DIR / "hc2_roc_results.npz", **{f"m{m}": v for m, v in results.items()},
             spearman_rho=rho_spear)
    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
