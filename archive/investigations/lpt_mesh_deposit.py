"""SMOOTHED_LPT_MESH.md Phase 2, D1 gate only (mass conservation).

D1 -- mass conservation: deposit UNIT MASS per Lagrangian cell at s(q) = q + eta(q) (sec 3.2's V1,
"the safe default") via a CIC-like kernel, and check `sum(mesh)-N_cells` to machine precision and
`delta_bar=0` to ~1e-16. Reuses `discodj.core.scatter_and_gather.scatter` directly (already-
validated CIC with periodic wraparound) rather than a new hand-written stencil -- s=q+eta is just
an ordinary particle position, so this needs no new deposit machinery at all: this is exactly
"scatter with the true position replaced by the offset position," which `scatter()` already does
generically.

D2/D3/D4/D5 (V2 vs V1, source transfer function, gather exactness, cost) not attempted this
session -- flagged as the natural next steps, not silently skipped.
"""
import time
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.grids import get_fourier_grid
from discodj.core.scatter_and_gather import scatter

from hyppm.ic.local_2lpt import fft_2lpt
from hyppm import forcesplit

from lpt_mesh_viability import DEFAULT_COSMO_KWARGS, Z_INIT_DEFAULT, build_delta_ini_fiducial, lowpass_filter
from lpt_mesh_operator import build_Js_K

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DX_TARGET = 1000.0 / 48.0
K_S_FRAC_TARGET = 0.30


def grad_axis(field_component, dx, axis):
    return (jnp.roll(field_component, -1, axis=axis) - jnp.roll(field_component, 1, axis=axis)) / (2.0 * dx)


def build_eta_vector(psi_1, psi_2_ex, D_end, E_end, k_s, dx, kmag, res):
    """Same Cramer's-rule construction as lpt_mesh_viability.compute_F_and_eta, but returning the
    full eta VECTOR (not just |eta|/dx) -- needed to build s=q+eta for the D1 deposit test."""
    psi_1_hat = jnp.fft.rfftn(psi_1, axes=(0, 1, 2))
    psi_2_hat = jnp.fft.rfftn(psi_2_ex, axes=(0, 1, 2))
    psi_1_s = jnp.fft.irfftn(lowpass_filter(psi_1_hat, kmag, k_s, "gaussian"), s=(res, res, res), axes=(0, 1, 2))
    psi_2_s = jnp.fft.irfftn(lowpass_filter(psi_2_hat, kmag, k_s, "gaussian"), s=(res, res, res), axes=(0, 1, 2))
    Psi_s = D_end * psi_1_s + E_end * psi_2_s
    Psi_full = D_end * psi_1 + E_end * psi_2_ex

    F = [[(1.0 if i == a else 0.0) + grad_axis(Psi_s[..., i], dx, a) for a in range(3)] for i in range(3)]
    (F00, F01, F02), (F10, F11, F12), (F20, F21, F22) = F
    J_s = (F00 * (F11 * F22 - F12 * F21) - F01 * (F10 * F22 - F12 * F20)
          + F02 * (F10 * F21 - F11 * F20))
    xi = Psi_full - Psi_s
    x0, x1, x2 = xi[..., 0], xi[..., 1], xi[..., 2]
    J_s_safe = jnp.where(J_s != 0, J_s, 1.0)
    eta0 = (x0 * (F11 * F22 - F12 * F21) - F01 * (x1 * F22 - F12 * x2)
           + F02 * (x1 * F21 - F11 * x2)) / J_s_safe
    eta1 = (F00 * (x1 * F22 - F12 * x2) - x0 * (F10 * F22 - F12 * F20)
           + F02 * (F10 * x2 - x1 * F20)) / J_s_safe
    eta2 = (F00 * (F11 * x2 - x1 * F21) - F01 * (F10 * x2 - x1 * F20)
           + x0 * (F10 * F21 - F11 * F20)) / J_s_safe
    return jnp.stack([eta0, eta1, eta2], axis=-1), Psi_s, J_s


def d1_mass_conservation(res, dx, k_s_frac, seed=0):
    boxsize = res * dx
    delta_ini = build_delta_ini_fiducial(res, boxsize, DEFAULT_COSMO_KWARGS, seed=seed)
    dj_cosmo = DiscoDJ(dim=3, res=4, boxsize=boxsize, cosmo=DEFAULT_COSMO_KWARGS, precision="double").with_timetables()
    D_end = float(forcesplit.growth_D(dj_cosmo.cosmo, 1.0))
    E_end = float(forcesplit.growth_E(dj_cosmo.cosmo, 1.0))

    psi_1, psi_2_ex = fft_2lpt(delta_ini, boxsize)
    k_vecs = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = jnp.asarray(onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs))))
    k_nyq = onp.pi / dx
    k_s = k_s_frac * k_nyq

    eta, Psi_s, Js = build_eta_vector(psi_1, psi_2_ex, D_end, E_end, k_s, dx, kmag, res)

    idx = onp.arange(res) * dx
    qx, qy, qz = onp.meshgrid(idx, idx, idx, indexing="ij")
    q_grid = jnp.asarray(onp.stack([qx, qy, qz], axis=-1))

    s_pos = jnp.mod(q_grid + eta, boxsize).reshape(-1, 3)
    n_part_tot = res ** 3
    mesh0 = jnp.zeros((res, res, res), dtype=jnp.float64)

    # explicit weight=ones -> raw (unnormalized) deposited mass, exactly this project's own
    # established "weighted scatter" convention (CLAUDE.md's Abacus density-reduction fix).
    raw_mass = scatter(mesh0, s_pos, n_part_tot, res, boxsize, dtype_num=64,
                       weight=jnp.ones((n_part_tot, 1)), worder=2)
    total_mass = float(jnp.sum(raw_mass))
    delta_bar = float(jnp.mean(raw_mass)) - 1.0  # matched-scaling convention: 1 particle/cell expected
    max_abs_delta_bar_cell = float(jnp.max(jnp.abs(raw_mass - 1.0)))

    eta_over_dx = float(jnp.max(jnp.linalg.norm(eta, axis=-1)) / dx)
    return dict(res=res, dx=dx, k_s_frac=k_s_frac, total_mass=total_mass, n_part_tot=n_part_tot,
               mass_deficit=total_mass - n_part_tot, delta_bar=delta_bar,
               max_abs_cell_delta=max_abs_delta_bar_cell, max_eta_over_dx=eta_over_dx,
               Js_min=float(Js.min()), Js_max=float(Js.max()))


def main():
    print("=== D1: mass conservation of the V1 (offset-CIC) deposit ===", flush=True)
    out = []
    for res in [24, 48]:
        dx = DX_TARGET if res == 48 else 1000.0 / res
        t0 = time.time()
        row = d1_mass_conservation(res, dx, K_S_FRAC_TARGET)
        print(f"  res={res} dx={dx:.3f}: total_mass={row['total_mass']:.10f} (n_part_tot={row['n_part_tot']}) "
             f"mass_deficit={row['mass_deficit']:.3e}  delta_bar={row['delta_bar']:.3e}  "
             f"max|cell-1|={row['max_abs_cell_delta']:.3e}  max(eta/dx)={row['max_eta_over_dx']:.3f}  "
             f"Js range=[{row['Js_min']:.3f},{row['Js_max']:.3f}]  ({time.time()-t0:.1f}s)", flush=True)
        out.append(row)
    with open(RESULTS_DIR / "lpt_mesh_deposit_d1.json", "w") as f:
        json.dump(out, f, indent=2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
