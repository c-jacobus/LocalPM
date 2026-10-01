"""LPT_MESH_RESULTS.md next-step item 1: root-cause the eigenclip construction's own unresolved
57%-RMS zero-clip discrepancy (the irrotationality-ratio hypothesis, ~8.3% RMS, was already tested
and found too small to explain it).

Analytic derivation (done by hand, then verified numerically here): the "reconstruct H then take
its divergence and solve a matched-symbol Poisson equation component-by-component" step is NOT the
identity even when H is UNCHANGED by clipping (n_clipped=0). Writing s_a(k)=sin(k_a*dx)/dx (the
real Fourier symbol of grad_axis, dropping the common factor of i), S2=sum_a s_a^2 (so
lambda_matched=-S2), and D(k)=sum_a s_a(k)*Psi_a_hat(k) (a real-direction projection of the
complex vector Psi_hat onto s), direct algebra on
    source_i_hat = sum_a s_a * H_ia_hat,  H_ia_hat = 0.5*(s_a*Psi_i_hat + s_i*Psi_a_hat)
gives
    source_i_hat = -0.5*(S2*Psi_i_hat + s_i*D),  Psi_clipped_i_hat = source_i_hat/lambda_matched
                 = 0.5*Psi_i_hat + 0.5*s_i*D/S2.
Decomposing Psi_hat = Psi_parallel + Psi_perp (Psi_parallel_i = s_i*(s.Psi_hat)/|s|^2, the
projection onto the real direction s(k); Psi_perp = Psi_hat - Psi_parallel, s.Psi_perp=0) gives
D = s.Psi_parallel exactly, so
    Psi_clipped = Psi_parallel + 0.5*Psi_perp
-- i.e. this pipeline passes the "discrete-gradient-aligned" part of Psi UNCHANGED but HALVES the
part of Psi misaligned with s(k), *independent of whether any eigenvalue was actually clipped*.
This is a genuine design property of the "divergence of H, matched-Poisson-solve per component"
construction, not a numerical artifact -- and it upper-bounds this mechanism's own contribution to
the zero-clip discrepancy at 0.5*(RMS fraction of Psi in the perp direction) <= 0.5 exactly (since
||Psi_perp||<=||Psi|| always). Tests this prediction directly against the real field used in
lpt_mesh_eigenclip.py, and against a literal (guaranteed n_clipped=0) run of the actual
eigenclip_project function.
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.grids import get_fourier_grid

from hyppm.ic.local_2lpt import fft_2lpt
from hyppm import forcesplit
from hyppm.driver import bullfrog_schedule

from lpt_mesh_viability import DEFAULT_COSMO_KWARGS, Z_INIT_DEFAULT, build_delta_ini_fiducial, lowpass_filter
from lpt_mesh_eigenclip import grad_axis, min_js_field, eigenclip_project


def build_step6_light_field(res=192, boxsize=1000.0):
    dx = boxsize / res
    delta_ini = build_delta_ini_fiducial(res, boxsize, DEFAULT_COSMO_KWARGS, seed=0)
    dj_cosmo = DiscoDJ(dim=3, res=4, boxsize=boxsize, cosmo=DEFAULT_COSMO_KWARGS, precision="double").with_timetables()
    psi_1, psi_2_ex = fft_2lpt(delta_ini, boxsize)
    a_ini = 1.0 / (1.0 + Z_INIT_DEFAULT)
    sched = bullfrog_schedule(dj_cosmo.cosmo, a_ini, 1.0, 6)
    all_a = sched["all_a"]
    D_nodes = onp.array([forcesplit.growth_D(dj_cosmo.cosmo, a) for a in all_a])
    E_nodes = onp.array([forcesplit.growth_E(dj_cosmo.cosmo, a) for a in all_a])

    k_vecs = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = jnp.asarray(onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs))))
    k_nyq = onp.pi / dx
    psi_1_hat = jnp.fft.rfftn(psi_1, axes=(0, 1, 2))
    psi_2_hat = jnp.fft.rfftn(psi_2_ex, axes=(0, 1, 2))

    k_s_fracs_accepted = [2.0, 0.26867986651978004, 0.05788532249433504, 0.05788532249433504,
                         0.03609443533654341]
    Psi_s_cum = jnp.zeros_like(psi_1)
    for n in range(5):
        dD = float(D_nodes[n + 1] - D_nodes[n])
        dE = float(E_nodes[n + 1] - E_nodes[n])
        k_s = k_s_fracs_accepted[n] * k_nyq
        d1_s = jnp.fft.irfftn(lowpass_filter(psi_1_hat, kmag, k_s, "gaussian"), s=(res, res, res), axes=(0, 1, 2))
        d2_s = jnp.fft.irfftn(lowpass_filter(psi_2_hat, kmag, k_s, "gaussian"), s=(res, res, res), axes=(0, 1, 2))
        Psi_s_cum = Psi_s_cum + dD * d1_s + dE * d2_s

    dD6 = float(D_nodes[6] - D_nodes[5])
    dE6 = float(E_nodes[6] - E_nodes[5])
    k_s_light = 0.02 * k_nyq
    d1_light = jnp.fft.irfftn(lowpass_filter(psi_1_hat, kmag, k_s_light, "gaussian"), s=(res, res, res), axes=(0, 1, 2))
    d2_light = jnp.fft.irfftn(lowpass_filter(psi_2_hat, kmag, k_s_light, "gaussian"), s=(res, res, res), axes=(0, 1, 2))
    Delta_light = dD6 * d1_light + dE6 * d2_light
    Psi_s_step6_light = Psi_s_cum + Delta_light
    return Psi_s_step6_light, dx, boxsize, res


def predicted_transfer(Psi_s, dx, boxsize):
    """Applies the analytically-derived zero-clip transfer function
    Psi_clipped = Psi_parallel + 0.5*Psi_perp directly in Fourier space (bypassing the tensor
    H/eigh machinery entirely), for comparison against the actual eigenclip_project pipeline."""
    res = Psi_s.shape[0]
    k_vecs = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    s_axes = [onp.sin(kv * dx) / dx for kv in k_vecs]  # broadcastable (res,res,res//2+1)-shaped
    s_full = onp.broadcast_arrays(*s_axes)
    S2 = sum(s ** 2 for s in s_full)
    eps = 1e-12 * float(onp.max(S2))
    small = S2 < eps
    S2_safe = onp.where(small, 1.0, S2)

    Psi_hat = [onp.asarray(jnp.fft.rfftn(Psi_s[..., i])) for i in range(3)]
    D = sum(s_full[i] * Psi_hat[i] for i in range(3))
    coef = D / S2_safe
    Psi_parallel = [s_full[i] * coef for i in range(3)]
    Psi_perp = [Psi_hat[i] - Psi_parallel[i] for i in range(3)]
    # at S2==0 (only the true k=0 mode for a generic field), s_i=0 for all axes too, so parallel=0
    # there regardless -- no special-casing needed beyond the safe-divide guard above.
    Psi_clipped_hat = [Psi_parallel[i] + 0.5 * Psi_perp[i] for i in range(3)]
    Psi_clipped = jnp.stack([jnp.fft.irfftn(jnp.asarray(Psi_clipped_hat[i]), s=(res, res, res))
                            for i in range(3)], axis=-1)

    # Also report the aggregate perp-power fraction (Parseval, via the SAME real-space route to
    # avoid any rfft-Hermitian-symmetry double-counting subtlety): ||0.5*Psi_perp||/||Psi|| in
    # real space, which is exactly rel_change_RMS for this pure prediction, and separately the
    # perp-fraction of total power for reporting.
    Psi_perp_real = jnp.stack([jnp.fft.irfftn(jnp.asarray(Psi_perp[i]), s=(res, res, res))
                              for i in range(3)], axis=-1)
    frac_perp_power = float(jnp.linalg.norm(Psi_perp_real) / jnp.linalg.norm(Psi_s))
    return Psi_clipped, frac_perp_power


def main():
    print("Rebuilding Psi_s_step6_light (same construction as lpt_mesh_eigenclip.py)...", flush=True)
    t0 = time.time()
    Psi_s, dx, boxsize, res = build_step6_light_field()
    print(f"  built in {time.time()-t0:.1f}s, min_Js={float(min_js_field(Psi_s, dx).min()):.4f} "
         f"(sanity check vs sec 4.8/4.7: 0.0985/0.0989)", flush=True)

    print("\n=== Analytic zero-clip transfer-function prediction ===", flush=True)
    Psi_clipped_pred, frac_perp = predicted_transfer(Psi_s, dx, boxsize)
    rel_change_pred = float(jnp.linalg.norm(Psi_clipped_pred - Psi_s) / jnp.linalg.norm(Psi_s))
    print(f"  RMS fraction of Psi in the s(k)-perpendicular direction: {frac_perp:.4f}", flush=True)
    print(f"  predicted rel_change_RMS (= 0.5 * frac_perp, upper bound 0.5): {rel_change_pred:.4f}", flush=True)

    print("\n=== Actual eigenclip_project, floor forced far below any real eigenvalue (n_clipped=0 by construction) ===", flush=True)
    Psi_clipped_actual, n_clipped = eigenclip_project(Psi_s, dx, boxsize, lambda_min_floor=-1.0e6)
    rel_change_actual = float(jnp.linalg.norm(Psi_clipped_actual - Psi_s) / jnp.linalg.norm(Psi_s))
    print(f"  n_clipped_eigs={n_clipped} (must be 0 for a genuine zero-clip test)", flush=True)
    print(f"  actual rel_change_RMS: {rel_change_actual:.4f}", flush=True)

    print("\n=== Cross-check: does the analytic prediction match the actual pipeline's own output field? ===", flush=True)
    diff_pred_vs_actual = float(jnp.linalg.norm(Psi_clipped_pred - Psi_clipped_actual) / jnp.linalg.norm(Psi_s))
    print(f"  rel diff between predicted-transfer output and actual eigenclip_project output: "
         f"{diff_pred_vs_actual:.2e}  (near machine precision confirms the derivation exactly; "
         f"anything larger points to a second, distinct mechanism)", flush=True)

    print("\n=== For reference: the originally-reported floor=-1.0 result (real clipping included) ===", flush=True)
    Psi_clipped_m1, n_clipped_m1 = eigenclip_project(Psi_s, dx, boxsize, lambda_min_floor=-1.0)
    rel_change_m1 = float(jnp.linalg.norm(Psi_clipped_m1 - Psi_s) / jnp.linalg.norm(Psi_s))
    print(f"  n_clipped_eigs={n_clipped_m1}  rel_change_RMS={rel_change_m1:.4f} "
         f"(sanity check vs sec 4.8's own reported 0.5718)", flush=True)


if __name__ == "__main__":
    main()
