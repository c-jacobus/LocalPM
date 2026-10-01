"""HEFT_FORWARD_MODEL.md Session 12, item 2 (flagged by explicit user instruction as overdue and
the highest-priority item after tracer-dependence: "the only publication-ready result in the
program... do it before anything below"): mu-wedges for the H4 redshift-space differentiator.

heft_h4_transfer.py already established (isotropic k-shells only) that H4b_vs_H4d (Hyppm's exact
nonlinear velocity vs a Zel'dovich-only baseline -- "the differentiator") shows a real, non-trivial
T(k)/r(k)/P_n(k) signature at the RSD gate's own k_fit=0.4. But an isotropic shell average cannot
show whether that signature is actually driven by the line-of-sight (RSD) term, which is the whole
point of calling it a redshift-space differentiator: if the mechanism is real, the departure from
the real-space (H4a_vs_H4b-style) result should be concentrated in the mu~1 (line-of-sight-aligned)
wedge and largely absent in the mu~0 (transverse) wedge, where Psi_s reduces to plain Psi and the
velocity source cannot matter. A flat-in-mu result would mean the "differentiator" is not really
about redshift-space information at all.

Reuses the EXACT SAME 5 rows (H4a/b/c1/c2/d), Lambda=0.75*k_Nyq, k_fit=0.4, halo_number target, and
frozen b_i (fit ONCE on H4a only) as heft_h4_transfer.py -- no new dynamics, just a joint (k-shell,
mu-wedge) binning of the SAME already-advected composite fields instead of an isotropic k-shell-only
one. LOS = box z-axis (sec 6.1's own convention), mu = k_z/|k| (well-defined on the rfft half-space
without an extra factor of 2, since the missing negative-k_z modes are conjugates carrying the same
physical information -- mu in [0,1] already covers the full physical range).
"""
import json

import numpy as onp

from hyppm.inference import heft_common as hc
import heft_operators as ops
import heft_transfer as ht
from collapse_roc import build_fof_catalog
from heft_h3_fit import build_delta_L, build_halo_target, N_MIN
from heft_h4_rsd import build_psi_s
from heft_h4_transfer import PAIRS

LAM_FRAC = 0.75
K_FIT = 0.4
MU_EDGES = (0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0 + 1e-9)
MU_LABELS = ("transverse (mu<1/3)", "intermediate (1/3<=mu<2/3)", "line-of-sight (mu>=2/3)")


def joint_bin_index(kmag, mu, k_edges, mu_edges):
    k_idx = onp.digitize(kmag.ravel(), k_edges) - 1
    mu_idx = onp.digitize(mu.ravel(), mu_edges) - 1
    return k_idx, mu_idx


def per_operator_transfer_mu(d_floor_k, d_model_k, kmag, mu, res, boxsize, names, k_edges, mu_edges):
    """heft_transfer.per_operator_transfer, generalized to a joint (k-shell, mu-wedge) bin."""
    norm = boxsize ** 3 / res ** 6
    k_idx, mu_idx = joint_bin_index(kmag, mu, k_edges, mu_edges)
    d_floor_flat = {n: d_floor_k[n].ravel() for n in names}
    d_model_flat = {n: d_model_k[n].ravel() for n in names}
    rows = []
    for bk in range(len(k_edges) - 1):
        k_mid = 0.5 * (k_edges[bk] + k_edges[bk + 1])
        for bm in range(len(mu_edges) - 1):
            sel = (k_idx == bk) & (mu_idx == bm)
            n_modes = int(sel.sum())
            if n_modes < 5:
                continue
            row = dict(k=k_mid, mu_wedge=bm, n_modes=n_modes)
            Ts = []
            for name in names:
                df = d_floor_flat[name][sel]
                dm = d_model_flat[name][sel]
                P_floor = float(onp.mean(onp.abs(df) ** 2)) * norm
                P_model = float(onp.mean(onp.abs(dm) ** 2)) * norm
                cross = float(onp.mean((dm * onp.conj(df)).real)) * norm
                T_i = cross / P_floor if P_floor > 0 else onp.nan
                Pn_i = P_model - T_i ** 2 * P_floor if not onp.isnan(T_i) else onp.nan
                row[f"T_{name}"] = T_i
                row[f"Pn_{name}"] = Pn_i
                Ts.append(T_i)
            row["T_mean"] = float(onp.nanmean(Ts))
            row["T_std"] = float(onp.nanstd(Ts))
            rows.append(row)
    return rows


def composite_transfer_mu(d_floor_k, d_model_k, b_frozen, kmag, mu, res, boxsize, names, k_edges,
                          mu_edges):
    """heft_transfer.composite_transfer, generalized to a joint (k-shell, mu-wedge) bin -- same
    'aggregate before ratio' convention (CLAUDE.md standing rule)."""
    norm = boxsize ** 3 / res ** 6
    shape = d_floor_k[names[0]].shape
    dg_floor = onp.zeros(shape, dtype=complex)
    dg_model = onp.zeros(shape, dtype=complex)
    for name in names:
        b = b_frozen[name]
        dg_floor = dg_floor + b * d_floor_k[name]
        dg_model = dg_model + b * d_model_k[name]
    k_idx, mu_idx = joint_bin_index(kmag, mu, k_edges, mu_edges)
    df_flat = dg_floor.ravel()
    dm_flat = dg_model.ravel()
    rows = []
    for bk in range(len(k_edges) - 1):
        k_mid = 0.5 * (k_edges[bk] + k_edges[bk + 1])
        for bm in range(len(mu_edges) - 1):
            sel = (k_idx == bk) & (mu_idx == bm)
            n_modes = int(sel.sum())
            if n_modes < 5:
                continue
            df = df_flat[sel]
            dm = dm_flat[sel]
            P_floor = float(onp.mean(onp.abs(df) ** 2)) * norm
            P_model = float(onp.mean(onp.abs(dm) ** 2)) * norm
            cross = float(onp.mean((dm * onp.conj(df)).real)) * norm
            T = cross / P_floor if P_floor > 0 else onp.nan
            r = cross / onp.sqrt(P_floor * P_model) if P_floor > 0 and P_model > 0 else onp.nan
            P_n = P_model - T ** 2 * P_floor if not onp.isnan(T) else onp.nan
            rows.append(dict(k=k_mid, mu_wedge=bm, n_modes=n_modes, P_floor=P_floor,
                             P_model=P_model, T=T, r=r, P_n=P_n))
    return rows


def main():
    res = hc.RES_PARTICLE
    q_grid = hc.load_q_grid().astype(onp.float64)
    cosmo = hc.build_cosmo()
    group_id = build_fof_catalog()

    pos_final = onp.load(hc.CACHE_DIR / f"pos_final_respm{hc.RES_PM}.npy").astype(onp.float64)
    psi_hyppm = hc.wrap_pm(pos_final.reshape(res, res, res, 3) - q_grid)
    psi_quijote = onp.load(hc.QUIJOTE_DIR / "disp_z0.0.npy").astype(onp.float64)

    pi_final = onp.load(hc.CACHE_DIR / f"pi_final_respm{hc.RES_PM}.npy").astype(onp.float64)
    v_hyppm = hc.pi_to_velocity(pi_final.reshape(res, res, res, 3), hc.A_END, cosmo)
    v_quijote = onp.load(hc.QUIJOTE_DIR / "vel_z0.0.npy").astype(onp.float64)

    gp_grid = hc.load_gp_grid().astype(onp.float64)
    v_za = hc.pi_to_velocity(gp_grid, hc.A_END, cosmo)

    print("CHEFT collapse: Psi/v to halo COM/mean, both sides, before Psi_s.", flush=True)
    psi_hyppm_c = ops.collapse_psi_to_halo_com(psi_hyppm, q_grid, group_id, hc.BOXSIZE, n_min=N_MIN)
    psi_quijote_c = ops.collapse_psi_to_halo_com(psi_quijote, q_grid, group_id, hc.BOXSIZE, n_min=N_MIN)
    v_hyppm_c = ops.collapse_velocity_to_halo_mean(v_hyppm, group_id, n_min=N_MIN)
    v_quijote_c = ops.collapse_velocity_to_halo_mean(v_quijote, group_id, n_min=N_MIN)
    v_za_c = ops.collapse_velocity_to_halo_mean(v_za, group_id, n_min=N_MIN)

    rows_def = {
        "H4a": (psi_quijote_c, v_quijote_c),
        "H4b": (psi_hyppm_c, v_hyppm_c),
        "H4c1": (psi_hyppm_c, v_quijote_c),
        "H4c2": (psi_quijote_c, v_hyppm_c),
        "H4d": (psi_quijote_c, v_za_c),
    }

    delta_L = build_delta_L()
    lam = LAM_FRAC * hc.K_NYQ_PART
    op_fields = ops.build_operators(delta_L, hc.BOXSIZE, lam)
    n_part = res ** 3
    rho_bar_val = n_part / res ** 3
    batch_size = n_part // 4

    def to_contrast_and_meansub(mesh):
        field = mesh / rho_bar_val
        return field - field.mean()

    kx, ky, kz, k2 = ops._fourier_grid(res, hc.BOXSIZE)
    kmag = onp.sqrt(k2)
    kmag_safe = kmag.copy()
    kmag_safe[kmag_safe == 0] = 1.0
    mu = onp.abs(kz) / kmag_safe  # LOS = box z-axis; rfft half-space already has kz>=0
    mu[kmag == 0] = 0.0
    names = ops.OPERATOR_NAMES

    d_i_k_by_row = {}
    n_bar_a = None
    d_t_a_k = None
    for name, (psi, v) in rows_def.items():
        psi_s = build_psi_s(psi, v, cosmo)
        op_advected = ops.advect_operators(op_fields, psi_s, q_grid, hc.BOXSIZE, res,
                                           worder=hc.WORDER, batch_size=batch_size)
        d_i_k_by_row[name] = {n: onp.fft.rfftn(to_contrast_and_meansub(op_advected[n])) for n in names}
        print(f"... advected operators for {name}", flush=True)
        if name == "H4a":
            delta_t_a, n_bar_a = build_halo_target(group_id, q_grid, psi_s, n_min=N_MIN,
                                                    mass_weighted=False)
            d_t_a_k = onp.fft.rfftn(delta_t_a - delta_t_a.mean())

    b_frozen = ht.fit_bi_floor_only(d_i_k_by_row["H4a"], d_t_a_k, kmag, K_FIT, names)
    print(f"\nb_i^floor (fit on H4a only, k_fit={K_FIT}): "
         f"{ {k: round(v,4) for k,v in b_frozen.items()} }", flush=True)

    k_edges = ht.shell_bin_edges(kmag, res)

    out = {"lambda_frac": LAM_FRAC, "k_fit": K_FIT, "mu_edges": list(MU_EDGES),
          "b_frozen": b_frozen, "n_bar": n_bar_a, "pairs": {}}

    for (X, Y) in PAIRS:
        pair_label = f"{X}_vs_{Y}"
        print(f"\n=== pair {pair_label}: mu-wedge composite T(k,mu)/r(k,mu)/P_n(k,mu) ===",
             flush=True)
        d_X = d_i_k_by_row[X]
        d_Y = d_i_k_by_row[Y]
        crows_mu = composite_transfer_mu(d_X, d_Y, b_frozen, kmag, mu, res, hc.BOXSIZE, names,
                                         k_edges, MU_EDGES)
        oprows_mu = per_operator_transfer_mu(d_X, d_Y, kmag, mu, res, hc.BOXSIZE, names, k_edges,
                                             MU_EDGES)
        std_by_kmu = {(r["k"], r["mu_wedge"]): r["T_std"] for r in oprows_mu}

        # Report at the wedge closest to k_fit=0.4 for each mu wedge (the RSD-gate comparison
        # point) -- the diagnostic that decides whether the differentiator is really about the
        # line of sight.
        near_kfit = [r for r in crows_mu if abs(r["k"] - K_FIT) < 0.5 * (k_edges[1] - k_edges[0]) * 1.5]
        print(f"  at k~{K_FIT} (nearest available k-shell per mu wedge):", flush=True)
        by_wedge = {}
        for bm, mu_label in enumerate(MU_LABELS):
            cand = [r for r in near_kfit if r["mu_wedge"] == bm]
            if not cand:
                # fall back to nearest k-shell overall for this wedge
                cand_all = [r for r in crows_mu if r["mu_wedge"] == bm]
                if not cand_all:
                    print(f"    {mu_label:32s}: (no populated bin near k_fit)", flush=True)
                    continue
                row = min(cand_all, key=lambda r: abs(r["k"] - K_FIT))
            else:
                row = min(cand, key=lambda r: abs(r["k"] - K_FIT))
            dev_T = abs(1 - row["T"])
            Pn_over_shot = row["P_n"] * n_bar_a
            std_i = std_by_kmu.get((row["k"], row["mu_wedge"]), onp.nan)
            print(f"    {mu_label:32s}: k={row['k']:.3f} n_modes={row['n_modes']:6d}  "
                 f"T={row['T']:.4f} (|1-T|={dev_T:.4f})  r={row['r']:.4f}  "
                 f"P_n/shot={Pn_over_shot:.4f}  std_i(T_i)={std_i:.4f}", flush=True)
            by_wedge[mu_label] = dict(k=row["k"], n_modes=row["n_modes"], T=row["T"], r=row["r"],
                                      P_n=row["P_n"], dev_T=float(dev_T),
                                      P_n_over_shot=float(Pn_over_shot), std_i_Ti=float(std_i))

        out["pairs"][pair_label] = dict(composite_rows_mu=crows_mu, op_rows_mu=oprows_mu,
                                        at_kfit_by_wedge=by_wedge)

    print("\n=== HEADLINE: does the H4b_vs_H4d differentiator concentrate along the line of "
         "sight? ===", flush=True)
    diff = out["pairs"].get("H4b_vs_H4d", {}).get("at_kfit_by_wedge", {})
    if diff:
        for mu_label in MU_LABELS:
            if mu_label in diff:
                d = diff[mu_label]
                print(f"  {mu_label:32s}: |1-T|={d['dev_T']:.4f}  r={d['r']:.4f}", flush=True)
        trans = diff.get(MU_LABELS[0], {}).get("dev_T")
        los = diff.get(MU_LABELS[2], {}).get("dev_T")
        if trans is not None and los is not None:
            print(f"  ratio |1-T|(line-of-sight)/|1-T|(transverse) = "
                 f"{los / trans if trans != 0 else float('nan'):.3f}  "
                 f"({'concentrated along LOS -- real RSD signature' if los > trans else 'NOT concentrated along LOS -- flat/reversed, mechanism in question'})",
                 flush=True)

    with open(hc.RESULTS_DIR / "s12_mu_wedges.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nSaved {hc.RESULTS_DIR / 's12_mu_wedges.json'}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
