"""SMOOTHED_LPT_MESH.md, follow-up to sec 4.6's own last-2LPT-step failure: does TARGETED
(spatially-varying) smoothing -- heavier only where the light-smoothing field is dangerously
close to collapsing, light everywhere else -- rescue the step that a single GLOBAL k_s cannot,
at a much lower implementation cost than full eigenvalue-clipping (which needs a vector-Poisson
"project back to a gradient field" solve, not built here)?

Construction: blend two already-computed smoothed cumulative fields, `Psi_s_light` (least
smoothing that clears steps 1-5, per sec 4.6's own accepted schedule) and `Psi_s_heavy` (much
more aggressive smoothing, same field), with a spatially-varying weight `w(q)` built from
`Psi_s_light`'s OWN local min-eigenvalue proxy (via min_Js computed on a per-cell basis is not
directly available from a single scalar determinant field at a point without care -- proxy
instead by `Js_light` itself, since Js<epsilon is exactly the failure criterion): `w = smoothstep`
ramping from 0 (safe, Js_light comfortably >0) to 1 (dangerous, Js_light near/below the floor).
This is NOT literal eigenvalue clipping (that acts on the deformation TENSOR then needs a
Helmholtz projection back to a gradient field); this is a cheaper, lower-risk proxy that blends
already-valid GRADIENT fields directly (a convex combination of two gradients is still a
gradient, so no projection step is needed) -- explicitly scoped as a proxy, not the full idea.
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

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def grad_axis(field_component, dx, axis):
    return (jnp.roll(field_component, -1, axis=axis) - jnp.roll(field_component, 1, axis=axis)) / (2.0 * dx)


def min_js_field(Psi_s, dx):
    F = [[(1.0 if i == a else 0.0) + grad_axis(Psi_s[..., i], dx, a) for a in range(3)] for i in range(3)]
    (F00, F01, F02), (F10, F11, F12), (F20, F21, F22) = F
    return (F00 * (F11 * F22 - F12 * F21) - F01 * (F10 * F22 - F12 * F20)
           + F02 * (F10 * F21 - F11 * F20))


def main():
    res, boxsize = 192, 1000.0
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

    # Rebuild the accepted cumulative Psi_s through step 5 exactly as sec 4.6's own 2LPT run found
    # (k_s_frac_chosen: [2.0, 0.269, 0.058, 0.058, 0.036]), then attempt step 6 with a targeted blend.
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
    min_js_through5 = float(min_js_field(Psi_s_cum, dx).min())
    print(f"cumulative min_Js through step 5: {min_js_through5:.4f} (sanity check vs sec 4.6: 0.1002)", flush=True)

    # Step 6's own increment.
    dD6 = float(D_nodes[6] - D_nodes[5])
    dE6 = float(E_nodes[6] - E_nodes[5])

    for k_s_light_frac, k_s_heavy_frac in [(0.02, 0.005), (0.05, 0.01), (0.10, 0.02)]:
        k_s_light = k_s_light_frac * k_nyq
        k_s_heavy = k_s_heavy_frac * k_nyq
        d1_light = jnp.fft.irfftn(lowpass_filter(psi_1_hat, kmag, k_s_light, "gaussian"), s=(res, res, res), axes=(0, 1, 2))
        d2_light = jnp.fft.irfftn(lowpass_filter(psi_2_hat, kmag, k_s_light, "gaussian"), s=(res, res, res), axes=(0, 1, 2))
        Delta_light = dD6 * d1_light + dE6 * d2_light
        d1_heavy = jnp.fft.irfftn(lowpass_filter(psi_1_hat, kmag, k_s_heavy, "gaussian"), s=(res, res, res), axes=(0, 1, 2))
        d2_heavy = jnp.fft.irfftn(lowpass_filter(psi_2_hat, kmag, k_s_heavy, "gaussian"), s=(res, res, res), axes=(0, 1, 2))
        Delta_heavy = dD6 * d1_heavy + dE6 * d2_heavy

        Psi_s_light_trial = Psi_s_cum + Delta_light
        Js_light = min_js_field(Psi_s_light_trial, dx)
        min_js_light = float(Js_light.min())

        # Smoothstep weight: 0 where Js_light is comfortably positive (>0.15), 1 where <=0 (or very
        # negative); ramps in between. Blends the DISPLACEMENT increment (a convex combination of
        # two gradients is still a gradient -- no projection needed, unlike literal eigenvalue clip).
        lo, hi = 0.0, 0.15
        t = jnp.clip((Js_light - lo) / (hi - lo), 0.0, 1.0)
        w = 1.0 - (3 * t ** 2 - 2 * t ** 3)  # smoothstep, w=1 where Js_light<=lo, w=0 where Js_light>=hi
        w = w[..., None]

        Delta_blend = w * Delta_heavy + (1.0 - w) * Delta_light
        Psi_s_blend = Psi_s_cum + Delta_blend
        Js_blend = min_js_field(Psi_s_blend, dx)
        min_js_blend = float(Js_blend.min())
        frac_touched = float(jnp.mean(w[..., 0] > 0.5))

        sigma_light = float(jnp.sqrt(jnp.mean(jnp.sum(Delta_light ** 2, axis=-1))
                                    / jnp.mean(jnp.sum((dD6 * psi_1 + dE6 * psi_2_ex) ** 2, axis=-1))))
        sigma_blend = float(jnp.sqrt(jnp.mean(jnp.sum(Delta_blend ** 2, axis=-1))
                                    / jnp.mean(jnp.sum((dD6 * psi_1 + dE6 * psi_2_ex) ** 2, axis=-1))))

        print(f"k_s_light/kNyq={k_s_light_frac:.3f} k_s_heavy/kNyq={k_s_heavy_frac:.3f}: "
             f"min_Js(light-only)={min_js_light:.4f}  min_Js(blend)={min_js_blend:.4f}  "
             f"frac(w>0.5)={frac_touched:.4f}  sigma(light)={sigma_light:.4f} sigma(blend)={sigma_blend:.4f}",
             flush=True)


if __name__ == "__main__":
    main()
