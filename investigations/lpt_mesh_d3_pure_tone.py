"""SMOOTHED_LPT_MESH.md Phase 2, D3 (source transfer function / aliasing budget).

"With the CIC gather window gone (sec 3.3), measure the new source's effective window and
aliasing. Compare against W(k)^2 = prod_i sinc(k_i dx/2)^4 for worder=2. Report whether the
aliasing budget improved or worsened -- the DRP lesson says the old window was doing unpaid work,
so this could go either way."

Pure-tone test (this project's own established methodology for isolating a kernel's transfer
function, e.g. `bench_pallas_fused_gather.py`/`halfband_cascade.py`): a SYNTHETIC displacement
field `eta_x(q) = A*cos(k0*q_x)`, y/z components zero, small amplitude `A` (linear-response regime,
not the real LPT-derived eta -- deliberately, to isolate JUST the V1 deposit's own window,
decoupled from any real clustering signal). To leading order in `A`, mass conservation for a
displacement field gives `delta_continuum(q) = -div(eta) = A*k0*sin(k0*q_x)` (a pure tone at the
SAME k0, exactly). Deposit via V1 (`scatter` at `s=q+eta`), measure the RECOVERED sine amplitude
at k0 via FFT, and compare `recovered/(A*k0)` against the analytic prediction for what a SINGLE
application of the standard CIC (worder=2) mass-assignment window would give,
`W(k)=sinc(k dx/2)^2` (ONE application, since V1 has no separate gather step to apply the SAME
window a second time -- unlike the current production force channel's own `W(k)^2` from
deposit+gather, this is the direct comparison sec D3 asks for).

Normalization verified on a trivial (non-CIC) synthetic array first: `recovered_amp =
2*|FFT(delta)[n_mode,0,0]| / res**3` recovers a known sine amplitude to machine precision.
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def cic_window_analytic(k, dx):
    """Single-pass worder=2 (CIC) mass-assignment window, W(k)=sinc(k*dx/2)^2 (physics sinc)."""
    x = k * dx / (2 * onp.pi)  # numpy's sinc(x) = sin(pi x)/(pi x) = physics sinc(k dx/2) at this x
    return onp.sinc(x) ** 2


def d3_pure_tone(res, dx, n_modes, amplitude_frac=1e-3):
    boxsize = res * dx
    idx = onp.arange(res) * dx
    qx, qy, qz = onp.meshgrid(idx, idx, idx, indexing="ij")
    q_grid = onp.stack([qx, qy, qz], axis=-1)
    n_part_tot = res ** 3
    A = amplitude_frac * dx

    rows = []
    for n_mode in n_modes:
        k0 = 2 * onp.pi * n_mode / boxsize
        eta = onp.zeros_like(q_grid)
        eta[..., 0] = A * onp.cos(k0 * qx)
        s_pos = jnp.mod(jnp.asarray(q_grid + eta), boxsize).reshape(-1, 3)
        mesh0 = jnp.zeros((res, res, res), dtype=jnp.float64)
        raw_mass = scatter(mesh0, s_pos, n_part_tot, res, boxsize, dtype_num=64,
                           weight=jnp.ones((n_part_tot, 1)), worder=2)
        delta = raw_mass - 1.0
        fdelta = jnp.fft.rfftn(delta)
        recovered_amp = 2.0 * float(jnp.abs(fdelta[n_mode, 0, 0])) / res ** 3
        true_continuum_amp = A * k0
        window_measured = recovered_amp / true_continuum_amp
        window_analytic_1pass = cic_window_analytic(k0, dx)
        k_nyq = onp.pi / dx
        rows.append(dict(n_mode=int(n_mode), k0=float(k0), k0_over_knyq=float(k0 / k_nyq),
                        window_measured=float(window_measured),
                        window_analytic_1pass=float(window_analytic_1pass),
                        window_analytic_2pass=float(window_analytic_1pass ** 2)))
    return rows


def main():
    res = 64
    dx = 1000.0 / res
    n_modes = [1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 31]  # up to just below Nyquist (res/2=32)
    print(f"=== D3 pure-tone test: res={res} dx={dx:.4f} ===", flush=True)
    rows = d3_pure_tone(res, dx, n_modes)
    for r in rows:
        print(f"  n_mode={r['n_mode']:2d} k0/kNyq={r['k0_over_knyq']:.3f}: "
             f"measured={r['window_measured']:.5f}  analytic_1pass={r['window_analytic_1pass']:.5f} "
             f"analytic_2pass={r['window_analytic_2pass']:.5f}", flush=True)
    with open(RESULTS_DIR / "lpt_mesh_d3_pure_tone.json", "w") as f:
        json.dump(rows, f, indent=2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
