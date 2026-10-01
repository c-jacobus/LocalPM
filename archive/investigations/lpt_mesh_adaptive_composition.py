"""SMOOTHED_LPT_MESH.md Phase 0/4, refined per-step composition test.

Clarifies a subtlety found while planning the full dynamical build: since every increment
`Delta_Psi_n(q)` is a function of the FIXED Lagrangian label `q` (not of an intermediate deformed
coordinate), "X_n = X_{n-1} 'o' (id+Delta_Psi_{s,n})" (design brief sec "per-step remapping (ALE)")
reduces, for THIS architecture, to a plain running sum: `Psi_s_cumulative(a_n) = sum_{m<=n}
lowpass(Delta_Psi_m, k_s_m)`. If the SAME k_s were used at every step, this is IDENTICAL (lowpass
is linear) to smoothing the FULL cumulative displacement ONCE at that k_s -- no different from the
original (already-tested, NO-GO-at-fine-dx) Phase 0 construction. The genuinely new mechanism
"per-step composition" can offer is an ADAPTIVE, time-varying k_s(a): retain MORE power (less
smoothing, larger k_s) at early steps where the CUMULATIVE deformation is still small and safe,
and smooth more aggressively only once/where later steps' own cumulative risk actually requires
it -- a non-stationary filter genuinely different from, and not reducible to, any single global
k_s. This script tests exactly that: at each BullFrog step, search for the LARGEST k_s (least
smoothing) that keeps the CUMULATIVE min_Js safely positive, fix it, and move on -- purely
geometric (Js/eta only), no dynamics/force-solve yet, mirroring Phase 0's own static-diagnostic
scope.
"""
import json
import time
from pathlib import Path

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
from lpt_mesh_operator import build_Js_K

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def grad_axis(field_component, dx, axis):
    return (jnp.roll(field_component, -1, axis=axis) - jnp.roll(field_component, 1, axis=axis)) / (2.0 * dx)


def min_js_of(Psi_s, dx):
    F = [[(1.0 if i == a else 0.0) + grad_axis(Psi_s[..., i], dx, a) for a in range(3)] for i in range(3)]
    (F00, F01, F02), (F10, F11, F12), (F20, F21, F22) = F
    J_s = (F00 * (F11 * F22 - F12 * F21) - F01 * (F10 * F22 - F12 * F20)
          + F02 * (F10 * F21 - F11 * F20))
    return float(J_s.min())


def adaptive_composition(res, dx, n_steps=6, min_js_floor=0.10, k_s_fracs_desc=None, order="2lpt", seed=0):
    """k_s_fracs_desc: candidate k_s/k_Nyq values tried in DEscending order (least smoothing
    first) at each step; the first one keeping cumulative min_Js > min_js_floor is accepted."""
    if k_s_fracs_desc is None:
        k_s_fracs_desc = onp.geomspace(2.0, 0.02, 40)  # from "almost no filtering" down to heavy

    boxsize = res * dx
    delta_ini = build_delta_ini_fiducial(res, boxsize, DEFAULT_COSMO_KWARGS, seed=seed)
    dj_cosmo = DiscoDJ(dim=3, res=4, boxsize=boxsize, cosmo=DEFAULT_COSMO_KWARGS, precision="double").with_timetables()
    psi_1, psi_2_ex = fft_2lpt(delta_ini, boxsize)
    a_ini = 1.0 / (1.0 + Z_INIT_DEFAULT)
    sched = bullfrog_schedule(dj_cosmo.cosmo, a_ini, 1.0, n_steps)
    all_a = sched["all_a"]
    D_nodes = onp.array([forcesplit.growth_D(dj_cosmo.cosmo, a) for a in all_a])
    E_nodes = onp.array([forcesplit.growth_E(dj_cosmo.cosmo, a) for a in all_a])

    k_vecs = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = jnp.asarray(onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs))))
    k_nyq = onp.pi / dx
    psi_1_hat = jnp.fft.rfftn(psi_1, axes=(0, 1, 2))
    psi_2_hat = jnp.fft.rfftn(psi_2_ex, axes=(0, 1, 2))

    Psi_s_cum = jnp.zeros_like(psi_1)
    Psi_full_cum = jnp.zeros_like(psi_1)
    rows = []
    for n in range(n_steps):
        t0 = time.time()
        dD = float(D_nodes[n + 1] - D_nodes[n])
        dE = float(E_nodes[n + 1] - E_nodes[n]) if order == "2lpt" else 0.0
        Delta_Psi_full = dD * psi_1 + (dE * psi_2_ex if order == "2lpt" else 0.0 * psi_2_ex)
        Psi_full_cum_trial = Psi_full_cum + Delta_Psi_full

        accepted = None
        for k_s_frac in k_s_fracs_desc:
            k_s = k_s_frac * k_nyq
            d1_s = jnp.fft.irfftn(lowpass_filter(psi_1_hat, kmag, k_s, "gaussian"), s=(res, res, res), axes=(0, 1, 2))
            Delta_Psi_s = dD * d1_s
            if order == "2lpt":
                d2_s = jnp.fft.irfftn(lowpass_filter(psi_2_hat, kmag, k_s, "gaussian"), s=(res, res, res), axes=(0, 1, 2))
                Delta_Psi_s = Delta_Psi_s + dE * d2_s
            Psi_s_trial = Psi_s_cum + Delta_Psi_s
            m = min_js_of(Psi_s_trial, dx)
            if m > min_js_floor:
                accepted = (k_s_frac, Psi_s_trial, m)
                break
        if accepted is None:
            print(f"  step {n+1}: NO k_s (even heaviest tried) keeps min_Js>{min_js_floor} -- FAIL", flush=True)
            rows.append(dict(step=n + 1, failed=True))
            break

        k_s_frac_chosen, Psi_s_cum, min_js = accepted
        Psi_full_cum = Psi_full_cum_trial
        eta_proxy = float(jnp.max(jnp.linalg.norm(Psi_full_cum - Psi_s_cum, axis=-1))) / dx
        sigma_ratio = float(jnp.sqrt(jnp.mean(jnp.sum(Psi_s_cum ** 2, axis=-1))
                                    / jnp.mean(jnp.sum(Psi_full_cum ** 2, axis=-1))))
        print(f"  step {n+1}/{n_steps} a={float(all_a[n+1]):.4f}: chosen k_s/kNyq={k_s_frac_chosen:.4f} "
             f"min_Js={min_js:.4f} max|eta|/dx(proxy)={eta_proxy:.4f} sigma_ratio={sigma_ratio:.4f} "
             f"({time.time()-t0:.1f}s)", flush=True)
        rows.append(dict(step=n + 1, a=float(all_a[n + 1]), k_s_frac_chosen=float(k_s_frac_chosen),
                       min_Js=min_js, eta_over_dx_proxy=eta_proxy, sigma_ratio=sigma_ratio, failed=False))
    return rows


def main():
    print("=== Adaptive per-step composition test, fine dx=5.208 Mpc/h, fiducial cosmology ===", flush=True)
    res = 192
    dx = 1000.0 / res
    for order in ["za", "2lpt"]:
        print(f"\n--- order={order} ---", flush=True)
        rows = adaptive_composition(res, dx, n_steps=6, min_js_floor=0.10, order=order)
        with open(RESULTS_DIR / f"lpt_mesh_adaptive_composition_{order}.json", "w") as f:
            json.dump(rows, f, indent=2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
