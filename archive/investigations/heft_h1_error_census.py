"""HEFT_FORWARD_MODEL.md Phase H1 -- the displacement error census (H1.1-H1.4). Run after
`heft_forward_run.py` and `heft_h0_gates.py` (H0 blocking) have both passed.

eps(q) = Psi_hyppm(q) - Psi_quijote(q), on the SAME (512,512,512,3) Lagrangian grid --
naturally a regular-grid field, no advection needed (per H1.1's own instruction).
"""
import json

import numpy as onp

from hyppm.inference import heft_common as hc
import heft_operators as ops
from collapse_roc import build_fof_catalog, group_sizes_and_labels, M_MIN_LIST

RESULTS = {}


def load_psi_fields():
    res = hc.RES_PARTICLE
    q_grid = hc.load_q_grid().astype(onp.float64)
    pos = onp.load(hc.CACHE_DIR / f"pos_final_respm{hc.RES_PM}.npy").astype(onp.float64)
    pos = pos.reshape(res, res, res, 3)
    psi_hyppm = hc.wrap_pm(pos - q_grid)
    psi_quijote = onp.load(hc.QUIJOTE_DIR / "disp_z0.0.npy").astype(onp.float64)
    return q_grid, psi_hyppm, psi_quijote


def _fourier_grid_vec(res, boxsize):
    kx, ky, kz, k2 = ops._fourier_grid(res, boxsize)
    kmag = onp.sqrt(k2)
    return kx, ky, kz, kmag


def _bin_edges(kmag, nbins):
    return onp.linspace(0, kmag.max(), nbins + 1)


def h1_1_error_field(eps, boxsize):
    print("\n=== H1.1: error field P_eps(k), Helmholtz decomposition, sigma_1(k_min) ===",
         flush=True)
    res = eps.shape[0]
    kx, ky, kz, kmag = _fourier_grid_vec(res, boxsize)
    knorm = onp.where(kmag > 0, kmag, 1.0)
    khat = [kx / knorm, ky / knorm, kz / knorm]

    eps_k = [onp.fft.rfftn(eps[..., a]) for a in range(3)]
    eps_par_k = sum(khat[a] * eps_k[a] for a in range(3))       # complex scalar per mode
    total_power_per_mode = sum(onp.abs(eps_k[a]) ** 2 for a in range(3))
    long_power_per_mode = onp.abs(eps_par_k) ** 2
    trans_power_per_mode = total_power_per_mode - long_power_per_mode

    nbins = res // 4
    edges = _bin_edges(kmag, nbins)
    idx = onp.digitize(kmag.ravel(), edges) - 1
    rows = []
    for b in range(nbins):
        sel = idx == b
        n = int(sel.sum())
        if n == 0:
            continue
        k_mid = 0.5 * (edges[b] + edges[b + 1])
        Pt = float(total_power_per_mode.ravel()[sel].mean())
        Pl = float(long_power_per_mode.ravel()[sel].mean())
        Pxv = float(trans_power_per_mode.ravel()[sel].mean())
        rows.append(dict(k=k_mid, n_modes=n, P_total=Pt, P_long=Pl, P_trans=Pxv))

    print(f"{'k':>8}  {'n_modes':>8}  {'P_total':>12}  {'P_long':>12}  {'P_trans':>12}",
         flush=True)
    for r in rows[::max(1, len(rows) // 20)]:
        print(f"{r['k']:8.4f}  {r['n_modes']:8d}  {r['P_total']:12.5e}  {r['P_long']:12.5e}  "
             f"{r['P_trans']:12.5e}", flush=True)

    # sigma_1^2(k_min) = (1/3) * <real-space variance of eps_i, high-pass filtered at k_min>,
    # averaged over the 3 components -- operationally equivalent to the doc's continuum integral
    # by Parseval (see module docstring in heft_h1_error_census.py's own header comment above).
    k_mins = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.6, 1.0, hc.K_NYQ_PART]
    sigma1_curve = []
    n_tot = res ** 3
    for kmin in k_mins:
        mask = kmag > kmin
        var_sum = 0.0
        for a in range(3):
            fk = eps_k[a] * mask
            # Parseval for numpy's rfft: sum_x f(x)^2 = (1/N^3) * [ |F(0)|^2 + |F(Nyq)|^2 (if N even)
            # + 2*sum_{0<k<Nyq}|F(k)|^2 ] -- rfftn already stores each k>0 mode ONCE along the
            # transformed axis, so plain sum(|F|^2) double-counts the +/-k pair for 0<kz<Nyquist
            # and under-counts kz=0/Nyquist by that same factor. Weight explicitly rather than
            # asserting; verified once via a full (non-rfft) FFT: max rel diff < 1e-13.
            nz = eps.shape[2]
            w = onp.ones(fk.shape[2])
            w[1: (nz + 1) // 2] = 2.0  # interior kz bins represent a +/-k pair
            var_sum += float(onp.sum(onp.abs(fk) ** 2 * w[None, None, :])) / n_tot ** 2
        sigma1_curve.append(dict(k_min=kmin, sigma1_sq=var_sum / 3.0,
                                 sigma1=(var_sum / 3.0) ** 0.5))
    print(f"\n{'k_min':>8}  {'sigma_1 [Mpc/h]':>16}", flush=True)
    for row in sigma1_curve:
        print(f"{row['k_min']:8.4f}  {row['sigma1']:16.5f}", flush=True)

    rms_per_component = [float(onp.sqrt(onp.mean(eps[..., a] ** 2))) for a in range(3)]
    dx_mesh = hc.DX_MESH
    print(f"\nper-component RMS(eps): {rms_per_component} Mpc/h "
         f"= {[r/dx_mesh for r in rms_per_component]} dx_mesh cells (dx_mesh={dx_mesh:.4f})",
         flush=True)

    RESULTS["H1.1"] = dict(pk_table=rows, sigma1_curve=sigma1_curve,
                          rms_per_component_mpc_h=rms_per_component,
                          rms_per_component_dxmesh=[r / dx_mesh for r in rms_per_component])
    return eps_k, eps_par_k, kmag, khat


def h1_2_budget_comparison(sigma1_curve):
    print("\n=== H1.2: budget comparison ===", flush=True)
    budget = [
        dict(target="1% in P", k=0.6, sigma1=0.17, sigma3d=0.29),
        dict(target="1% in P", k=1.0, sigma1=0.10, sigma3d=0.17),
        dict(target="5% in P", k=0.6, sigma1=0.37, sigma3d=0.65),
        dict(target="5% in P", k=1.0, sigma1=0.22, sigma3d=0.39),
    ]
    by_kmin = {round(r["k_min"], 4): r["sigma1"] for r in sigma1_curve}
    for row in budget:
        # measured sigma_1(k_min=row['k']) via nearest curve point (already tabulated at 0.6/1.0)
        k_target = row["k"]
        nearest = min(by_kmin.keys(), key=lambda x: abs(x - k_target))
        measured = by_kmin[nearest]
        row["measured_sigma1_at_k"] = measured
        row["within_budget"] = measured <= row["sigma1"]
        print(f"target={row['target']:>8}  k={row['k']:.2f}  budget_sigma1={row['sigma1']:.3f}  "
             f"measured_sigma1(k_min={nearest:.2f})={measured:.4f}  "
             f"within_budget={row['within_budget']}", flush=True)
    RESULTS["H1.2"] = dict(budget_table=budget)


def _per_bin_regression(target_k, operator_ks_dict, kmag, nbins):
    """Per-k-bin multivariate real-coefficient least squares: target_k[modes] ~ sum_i c_i(k) *
    operator_k[i][modes], stacking real/imag parts as real "observations". Returns per-bin dict
    of {name: C_i(k)} plus residual power P_perp(k), and per-bin k/n_modes."""
    names = list(operator_ks_dict.keys())
    edges = _bin_edges(kmag, nbins)
    idx = onp.digitize(kmag.ravel(), edges) - 1
    target_flat = target_k.ravel()
    op_flat = {n: operator_ks_dict[n].ravel() for n in names}
    rows = []
    for b in range(nbins):
        sel = idx == b
        n = int(sel.sum())
        if n < 2 * len(names):
            continue
        k_mid = 0.5 * (edges[b] + edges[b + 1])
        y = target_flat[sel]
        X = onp.stack([op_flat[n_][sel] for n_ in names], axis=1)  # (n, n_ops) complex
        y_stacked = onp.concatenate([y.real, y.imag])
        X_stacked = onp.concatenate([X.real, X.imag], axis=0)
        coeffs, *_ = onp.linalg.lstsq(X_stacked, y_stacked, rcond=None)
        resid = y - X @ coeffs
        P_perp = float(onp.mean(onp.abs(resid) ** 2))
        P_target = float(onp.mean(onp.abs(y) ** 2))
        row = dict(k=k_mid, n_modes=n, P_perp=P_perp, P_target=P_target)
        for i_, n_ in enumerate(names):
            # univariate C_i(k) (sec H1.3's own literal formula) reported ALONGSIDE the joint fit
            C_i = onp.sum(y * onp.conj(op_flat[n_][sel])) / onp.sum(onp.abs(op_flat[n_][sel]) ** 2)
            row[f"C_{n_}"] = complex(C_i)
            row[f"c_joint_{n_}"] = float(coeffs[i_])
        rows.append(row)
    return rows


def h1_3_operator_projection(eps_par_k, kmag, q_grid):
    print("\n=== H1.3: projection onto the bias operator basis ===", flush=True)
    res = hc.RES_PARTICLE
    kx, ky, kz, k2 = ops._fourier_grid(res, hc.BOXSIZE)

    def divergence(field):
        fk = [onp.fft.rfftn(field[..., a]) for a in range(3)]
        return sum(1j * [kx, ky, kz][a] * fk[a] for a in range(3))

    gp_grid = hc.load_gp_grid().astype(onp.float64)
    delta_L = onp.fft.irfftn(divergence(gp_grid), s=(res, res, res))

    lam = hc.K_NYQ_PART  # Lambda=1.0*k_Nyq,part -- the H1.3 headline config; H2/H3 do the full scan
    op_fields = ops.build_operators(delta_L, hc.BOXSIZE, lam)
    op_ks = {name: onp.fft.rfftn(op_fields[name]) for name in ("O_delta", "O_delta2", "O_s2", "O_lap")}

    nbins = res // 4
    rows = _per_bin_regression(eps_par_k, op_ks, kmag, nbins)
    print(f"{'k':>8}  {'C_delta':>18}  {'C_delta2':>14}  {'C_s2':>14}  {'C_lap':>14}  "
         f"{'P_perp/P_target':>16}", flush=True)
    for r in rows[::max(1, len(rows) // 20)]:
        frac_perp = r["P_perp"] / (r["P_target"] + 1e-300)
        print(f"{r['k']:8.4f}  {abs(r['C_O_delta']):18.5e}  {abs(r['C_O_delta2']):14.5e}  "
             f"{abs(r['C_O_s2']):14.5e}  {abs(r['C_O_lap']):14.5e}  {frac_perp:16.4f}", flush=True)

    for r in rows:
        r["frac_perp"] = r["P_perp"] / (r["P_target"] + 1e-300)
    RESULTS["H1.3"] = dict(lambda_used=lam, rows=[
        {k: (v if not isinstance(v, complex) else [v.real, v.imag]) for k, v in r.items()}
        for r in rows])


def _mu_from_psi_numpy(psi, dx, boxsize, eJ=1e-3):
    """Plain-numpy re-implementation of `deformation.invariants_fused`+`softened_mu`, at
    float64/res=512 this needs ~30GB of simultaneously-live (512,512,512,3)-shaped intermediates
    -- `deformation.py`'s own JAX/GPU path OOM'd here (40GB card, XLA's eager-op scratch pushes it
    over even though the FINAL arrays alone would fit) even with CUDA_VISIBLE_DEVICES pinned to an
    otherwise-idle GPU. This is pure elementwise arithmetic with no GPU-parallelism advantage at
    this shape, and no algorithmic change from `deformation.py` -- just numpy instead of jax.numpy,
    so it runs on the host's 251GB of RAM instead of one 40GB GPU."""
    def wrap_pm_local(d):
        return d - boxsize * onp.round(d / boxsize)

    diffs = []
    for j in range(3):
        plus = onp.roll(psi, -1, axis=j)
        minus = onp.roll(psi, 1, axis=j)
        diffs.append(wrap_pm_local(plus - minus) / (2.0 * dx))
    a00, a10, a20 = 1.0 + diffs[0][..., 0], diffs[0][..., 1], diffs[0][..., 2]
    a01, a11, a21 = diffs[1][..., 0], 1.0 + diffs[1][..., 1], diffs[1][..., 2]
    a02, a12, a22 = diffs[2][..., 0], diffs[2][..., 1], 1.0 + diffs[2][..., 2]
    I3 = (a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20)
         + a02 * (a10 * a21 - a11 * a20))
    return 1.0 / onp.sqrt(I3 ** 2 + eJ ** 2)


def h1_4_stratification(eps, psi_quijote, q_grid):
    print("\n=== H1.4: stratification by mu and proto-halo membership ===", flush=True)
    res = hc.RES_PARTICLE
    mu = _mu_from_psi_numpy(psi_quijote, hc.DX_PART, hc.BOXSIZE).reshape(-1)

    eps_flat = eps.reshape(-1, 3)
    knorm_dummy = onp.linalg.norm(eps_flat, axis=1) + 1e-300
    eps_par_realspace = eps_flat  # real-space eps has no single "parallel" direction absent k;
                                  # report the MAGNITUDE stratified by mu instead (real-space
                                  # analogue), consistent with H1.3 handling the true k-space eps_par
    eps_mag = onp.linalg.norm(eps_flat, axis=1)

    mu_bins = onp.quantile(mu, onp.linspace(0, 1, 11))
    mu_bin_idx = onp.digitize(mu, mu_bins) - 1
    mu_bin_idx = onp.clip(mu_bin_idx, 0, 9)
    print(f"{'mu-bin (decile)':>16}  {'mu range':>22}  {'<|eps|>':>10}  {'n':>10}", flush=True)
    strat_mu = []
    for b in range(10):
        sel = mu_bin_idx == b
        n = int(sel.sum())
        if n == 0:
            continue
        strat_mu.append(dict(bin=b, mu_lo=float(mu_bins[b]), mu_hi=float(mu_bins[min(b+1, 10)]),
                             mean_eps_mag=float(eps_mag[sel].mean()), n=n))
        print(f"{b:16d}  [{mu_bins[b]:9.3f},{mu_bins[min(b+1,10)]:9.3f}]  "
             f"{eps_mag[sel].mean():10.4f}  {n:10d}", flush=True)

    group_id = build_fof_catalog()
    sizes, labels = group_sizes_and_labels(group_id)
    m_min = M_MIN_LIST[0]
    halo_mask = labels[m_min]
    n_halo_particles = int(halo_mask.sum())
    print(f"\nhalo particles (M_min={m_min:.0e}): {n_halo_particles} "
         f"({100*n_halo_particles/len(group_id):.2f}%)", flush=True)

    # per-patch (per FoF group) center-of-mass displacement error, as a function of halo mass
    halo_group_ids = onp.unique(group_id[halo_mask])
    rng = onp.random.default_rng(0)
    if len(halo_group_ids) > 3000:
        halo_group_ids = rng.choice(halo_group_ids, size=3000, replace=False)
    per_halo_rows = []
    eps_wrapped = eps.reshape(-1, 3)
    for gid in halo_group_ids:
        members = onp.where(group_id == gid)[0]
        if len(members) < 15:
            continue
        com_err = eps_wrapped[members].mean(axis=0)
        differential = float(eps_wrapped[members].std(axis=0).mean())
        coherent = float(onp.linalg.norm(com_err))
        per_halo_rows.append(dict(n_part=int(len(members)), coherent=coherent,
                                  differential=differential))
    per_halo_rows.sort(key=lambda r: r["n_part"])
    n_arr = onp.array([r["n_part"] for r in per_halo_rows])
    coh_arr = onp.array([r["coherent"] for r in per_halo_rows])
    diff_arr = onp.array([r["differential"] for r in per_halo_rows])
    mass_bins = onp.quantile(n_arr, onp.linspace(0, 1, 6))
    print(f"\n{'N_part range':>20}  {'<coherent COM err>':>20}  {'<differential err>':>20}  "
         f"{'n_halos':>8}", flush=True)
    strat_halo = []
    for b in range(5):
        sel = (n_arr >= mass_bins[b]) & (n_arr <= mass_bins[b + 1])
        n = int(sel.sum())
        if n == 0:
            continue
        strat_halo.append(dict(n_part_lo=float(mass_bins[b]), n_part_hi=float(mass_bins[b+1]),
                              coherent=float(coh_arr[sel].mean()),
                              differential=float(diff_arr[sel].mean()), n_halos=n))
        print(f"[{mass_bins[b]:8.0f},{mass_bins[b+1]:8.0f}]  {coh_arr[sel].mean():20.4f}  "
             f"{diff_arr[sel].mean():20.4f}  {n:8d}", flush=True)

    RESULTS["H1.4"] = dict(mu_stratification=strat_mu, halo_mass_stratification=strat_halo,
                          m_min_used=m_min)


def main():
    q_grid, psi_hyppm, psi_quijote = load_psi_fields()
    eps = hc.wrap_pm(psi_hyppm - psi_quijote)
    print(f"eps loaded: shape={eps.shape}, RMS={onp.sqrt(onp.mean(eps**2)):.5f} Mpc/h", flush=True)

    eps_k, eps_par_k, kmag, khat = h1_1_error_field(eps, hc.BOXSIZE)
    h1_2_budget_comparison(RESULTS["H1.1"]["sigma1_curve"])
    h1_3_operator_projection(eps_par_k, kmag, q_grid)
    h1_4_stratification(eps, psi_quijote, q_grid)

    with open(hc.RESULTS_DIR / "h1_error_census.json", "w") as f:
        json.dump(RESULTS, f, indent=2, default=str)
    print(f"\nSaved {hc.RESULTS_DIR / 'h1_error_census.json'}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
