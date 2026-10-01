"""HEFT_FORWARD_MODEL.md H1.3, rerun on the COM error field -- per explicit domain-expert
critique of the first H1.3 pass: the per-PARTICLE eps field used there is dominated by intra-halo
scrambling (confirmed by the P_eps(k) shape check, `heft_common`-level spot check: k^3*P_eps(k)
rises monotonically toward k_Nyq with no sign of flattening/turnover, i.e. real dynamical
structure, not obviously white noise, contra one candidate hypothesis -- but the COM-level
question is logically separate and this script answers it directly rather than arguing from the
particle-level spectrum alone).

eps_COM(q) = Psi_hyppm_COM(q) - Psi_quijote_COM(q), where EACH side is independently collapsed
to its own halo's center of mass (`heft_operators.collapse_psi_to_halo_com`) using the SAME real
FoF membership. Field (non-halo) particles keep their own per-particle eps unchanged -- this
script's whole point is isolating the HALO-MEMBER population's own error at the scale the H3 halo
target actually cares about (per-halo COM), not diluting it with field particles that were never
the concern.

Since COM error is expected to correlate with halo mass (H1.4's own finding: coherent COM error
shrinks with mass), and mass correlates with the initial density peak height (~delta_L smoothed
on a Lagrangian patch scale), `C_delta` may come out materially non-zero here even though the
per-particle H1.3 found it small relative to P_eps_perp -- this is the reassuring-orthogonality
result's own most direct falsification test, run rather than assumed.
"""
import json

import numpy as onp

from hyppm.inference import heft_common as hc
import heft_operators as ops
from collapse_roc import build_fof_catalog
from heft_h3_fit import N_MIN
from heft_h1_error_census import _bin_edges, _fourier_grid_vec, _per_bin_regression

RESULTS = {}


def main():
    res = hc.RES_PARTICLE
    q_grid = hc.load_q_grid().astype(onp.float64)
    pos_final = onp.load(hc.CACHE_DIR / f"pos_final_respm{hc.RES_PM}.npy").astype(onp.float64)
    psi_hyppm = hc.wrap_pm(pos_final.reshape(res, res, res, 3) - q_grid)
    psi_quijote = onp.load(hc.QUIJOTE_DIR / "disp_z0.0.npy").astype(onp.float64)

    group_id = build_fof_catalog()
    n_halos = int((onp.bincount(group_id) >= N_MIN).sum())
    print(f"=== H1.3 rerun on COM error field: {n_halos} halos (N_MIN={N_MIN}) ===", flush=True)

    psi_hyppm_com = ops.collapse_psi_to_halo_com(psi_hyppm, q_grid, group_id, hc.BOXSIZE,
                                                 n_min=N_MIN)
    psi_quijote_com = ops.collapse_psi_to_halo_com(psi_quijote, q_grid, group_id, hc.BOXSIZE,
                                                   n_min=N_MIN)
    eps_com = hc.wrap_pm(psi_hyppm_com - psi_quijote_com)

    is_member = (onp.bincount(group_id) >= N_MIN)[group_id].reshape(res, res, res)
    rms_com_members = float(onp.sqrt(onp.mean(eps_com[is_member] ** 2)))
    rms_particle_members_before = float(onp.sqrt(onp.mean(
        hc.wrap_pm(psi_hyppm - psi_quijote)[is_member] ** 2)))
    print(f"halo-member particles: {int(is_member.sum())} ({100*is_member.mean():.1f}%)",
         flush=True)
    print(f"RMS(eps) for halo members: per-particle={rms_particle_members_before:.4f} Mpc/h -> "
         f"COM-collapsed={rms_com_members:.4f} Mpc/h "
         f"({100*rms_com_members/rms_particle_members_before:.1f}% of per-particle)", flush=True)

    kx, ky, kz, kmag = _fourier_grid_vec(res, hc.BOXSIZE)
    knorm = onp.where(kmag > 0, kmag, 1.0)
    khat = [kx / knorm, ky / knorm, kz / knorm]
    eps_k = [onp.fft.rfftn(eps_com[..., a]) for a in range(3)]
    eps_par_k = sum(khat[a] * eps_k[a] for a in range(3))

    gp_grid = hc.load_gp_grid().astype(onp.float64)
    kxg, kyg, kzg, k2g = ops._fourier_grid(res, hc.BOXSIZE)

    def divergence(field):
        fk = [onp.fft.rfftn(field[..., a]) for a in range(3)]
        return sum(1j * [kxg, kyg, kzg][a] * fk[a] for a in range(3))

    delta_L = onp.fft.irfftn(divergence(gp_grid), s=(res, res, res))
    lam = hc.K_NYQ_PART
    op_fields = ops.build_operators(delta_L, hc.BOXSIZE, lam)
    op_ks = {name: onp.fft.rfftn(op_fields[name])
             for name in ("O_delta", "O_delta2", "O_s2", "O_lap")}

    nbins = res // 4
    rows = _per_bin_regression(eps_par_k, op_ks, kmag, nbins)
    print(f"\n{'k':>8}  {'C_delta':>14}  {'C_delta2':>12}  {'C_s2':>12}  {'C_lap':>12}  "
         f"{'P_perp/P_target':>16}", flush=True)
    for r in rows[::max(1, len(rows) // 20)]:
        frac_perp = r["P_perp"] / (r["P_target"] + 1e-300)
        print(f"{r['k']:8.4f}  {abs(r['C_O_delta']):14.5e}  {abs(r['C_O_delta2']):12.5e}  "
             f"{abs(r['C_O_s2']):12.5e}  {abs(r['C_O_lap']):12.5e}  {frac_perp:16.4f}", flush=True)

    for r in rows:
        r["frac_perp"] = r["P_perp"] / (r["P_target"] + 1e-300)

    RESULTS["H1.3_COM"] = dict(
        n_halos=n_halos, frac_halo_members=float(is_member.mean()),
        rms_particle_members=rms_particle_members_before, rms_com_members=rms_com_members,
        rows=[{k: (v if not isinstance(v, complex) else [v.real, v.imag]) for k, v in r.items()}
             for r in rows])

    with open(hc.RESULTS_DIR / "h1_com_error.json", "w") as f:
        json.dump(RESULTS, f, indent=2, default=str)
    print(f"\nSaved {hc.RESULTS_DIR / 'h1_com_error.json'}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
