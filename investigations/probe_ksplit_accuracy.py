"""Parametrized comparison harness: run hyppm split-force vs. DISCO-DJ reference at a given
(res, res_pm, worder, deconvolve, n_p, cs) config, report r(k)/P(k) agreement at various k
thresholds. Used to hunt for the source of the residual-channel's high-k error and how to reduce
it (target: <10% error in both r(k) and P/P_FFT for k < K_TARGET).

Usage: python probe_ksplit_accuracy.py --res 256 --res_pm 192 --worder 2 --deconvolve 0 --k_target 0.75
"""
import argparse
import json
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter, gather, deconvolve_mak
from discodj.core.grids import get_fourier_grid
from discodj.core.kernels import gradient_kernel

from hyppm import driver, forcesplit, diagnostics

RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/ksplit_probe")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def hyperbolic_acceleration_spectral_order4(phi_res, pos, dx, boxsize, res_pm, dtype_num=64, worder=2):
    """Diagnostic-only replacement (see investigate_gate_e_gradorder.py): spectral 4th-order
    gradient instead of operators.gradient's local 2nd-order central difference."""
    dim = phi_res.ndim
    n_part_tot = pos.shape[0]
    k_vecs = get_fourier_grid((res_pm,) * dim, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=dtype_num, with_jax=True)["k_vecs"]
    fphi = jnp.fft.rfftn(phi_res)
    acc_grid = []
    for ax in range(dim):
        grad_k = gradient_kernel(k_vecs, axis=ax, order=4, with_jax=True)
        acc_grid.append(-jnp.fft.irfftn(grad_k * fphi, s=phi_res.shape))
    return jnp.stack([
        gather(acc_grid[ax], pos, n_part_tot=n_part_tot, res=res_pm, boxsize=boxsize,
               dtype_num=dtype_num, worder=worder)
        for ax in range(dim)
    ], axis=-1)

BOXSIZE = 1000.0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
import os
A_END = float(os.environ.get("A_END_OVERRIDE", 1.0))
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)
SEED = 0


def run_once(res, res_pm, n_p, cs, worder, deconvolve, res_viz=None, label="", tau=None, res_pm_ref=None,
            zero_2lpt_force=False):
    res_viz = res_viz or res
    res_pm_ref = res_pm_ref or res_pm  # allow decoupling OUR solver's res_pm from the reference's
    k_split_pred = 1.0 / (driver.HUBBLE_DISTANCE * cs * onp.sqrt(0.01))

    t0 = time.time()
    dj = DiscoDJ(dim=3, res=res, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables()
            .with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=False)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
    cosmo = dj.cosmo
    q = jnp.asarray(dj.q, dtype=jnp.float64).reshape(-1, 3)
    grad_phi_ini_mesh, grad_inv_mu2_mesh = forcesplit.extract_kernels(dj._lpt.psi)
    grad_phi_ini = jnp.asarray(grad_phi_ini_mesh, dtype=jnp.float64).reshape(-1, 3)
    grad_inv_mu2 = jnp.asarray(grad_inv_mu2_mesh, dtype=jnp.float64).reshape(-1, 3)
    n_part_tot = q.shape[0]

    force_kernels = None
    if zero_2lpt_force:
        force_kernels = (jnp.zeros_like(grad_phi_ini), jnp.zeros_like(grad_inv_mu2))

    if tau is not None:
        out_ours = driver.run(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, res_pm, A_INI, A_END, n_p,
                              cs, tau=tau, safety=0.9, dtype_num=64, worder=worder,
                              force_kernels=force_kernels)
    else:
        out_ours = driver.run(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, res_pm, A_INI, A_END, n_p,
                              cs, k_split=k_split_pred, safety=0.9, dtype_num=64, worder=worder,
                              force_kernels=force_kernels)
    pos_ours = jnp.asarray(out_ours["pos"]).reshape(-1, 3)

    X_final, P_final, a_final = dj.run_nbody(
        a_ini=A_INI, a_end=A_END, n_steps=n_p, time_var="D", stepper="bullfrog", method="pm",
        res_pm=res_pm_ref, antialias=0, grad_kernel_order=4, laplace_kernel_order=0, worder=worder,
        deconvolve=False, nlpt_order_ics=2, exact_growth=True, convert_to_numpy=False)
    pos_fft = jnp.asarray(X_final).reshape(-1, 3)

    mesh0 = jnp.zeros((res_viz,) * 3, dtype=jnp.float64)
    delta_ours = scatter(mesh0, pos_ours, n_part_tot, res_viz, BOXSIZE, dtype_num=64, worder=worder)
    delta_fft = scatter(mesh0, pos_fft, n_part_tot, res_viz, BOXSIZE, dtype_num=64, worder=worder)
    if deconvolve:
        delta_ours = deconvolve_mak(delta_ours, double_exponent=True, worder=worder, with_jax=True)
        delta_fft = deconvolve_mak(delta_fft, double_exponent=True, worder=worder, with_jax=True)
    delta_ours = onp.asarray(delta_ours)
    delta_fft = onp.asarray(delta_fft)

    k_r, r_k, n_modes_r = diagnostics.cross_correlation_coefficient(delta_ours, delta_fft, BOXSIZE)
    k_t, p_ours, n_modes_t = diagnostics.power_spectrum(delta_ours, BOXSIZE)
    _, p_fft, _ = diagnostics.power_spectrum(delta_fft, BOXSIZE)
    with onp.errstate(divide="ignore", invalid="ignore"):
        t_k = p_ours / p_fft

    elapsed = time.time() - t0
    result = {
        "label": label, "res": res, "res_pm": res_pm, "res_viz": res_viz, "n_p": n_p, "cs": cs,
        "worder": worder, "deconvolve": bool(deconvolve), "wall_time_s": elapsed,
        "k_r": k_r.tolist(), "r_k": r_k.tolist(), "n_modes_r": n_modes_r.tolist(),
        "k_t": k_t.tolist(), "t_k": t_k.tolist(), "n_modes_t": n_modes_t.tolist(),
    }
    return result


def summarize(result, k_targets=(0.1, 0.3, 0.5, 0.75, 1.0)):
    k_r = onp.array(result["k_r"]); r_k = onp.array(result["r_k"]); nm_r = onp.array(result["n_modes_r"])
    k_t = onp.array(result["k_t"]); t_k = onp.array(result["t_k"]); nm_t = onp.array(result["n_modes_t"])
    out = {}
    for kt in k_targets:
        mask_r = (nm_r > 0) & (k_r <= kt)
        mask_t = (nm_t > 0) & (k_t <= kt)
        max_1mr = float(onp.max(1 - r_k[mask_r])) if onp.any(mask_r) else float("nan")
        max_pdev = float(onp.max(onp.abs(t_k[mask_t] - 1))) if onp.any(mask_t) else float("nan")
        out[f"k<{kt}"] = {"max_1-r(k)": max_1mr, "max_|P_ratio-1|": max_pdev}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--res_pm", type=int, default=192)
    ap.add_argument("--res_viz", type=int, default=None)
    ap.add_argument("--n_p", type=int, default=6)
    ap.add_argument("--cs", type=float, default=1.0 / 30)
    ap.add_argument("--worder", type=int, default=2)
    ap.add_argument("--deconvolve", type=int, default=0)
    ap.add_argument("--label", type=str, default="")
    ap.add_argument("--spectral_grad", type=int, default=0, help="monkey-patch hyperbolic_acceleration to use a spectral order-4 gradient instead of the local order-2 one")
    ap.add_argument("--tau", type=float, default=None, help="override the damping coefficient directly (default: None -> driver.run's own critical damping)")
    ap.add_argument("--res_pm_ref", type=int, default=None, help="decouple DISCO-DJ reference's own res_pm from ours (default: same as --res_pm)")
    ap.add_argument("--zero_2lpt_force", type=int, default=0, help="zero the analytic 2LPT force/residual-subtraction kernels (unsplit hyperbolic ablation, real 2LPT ICs still used)")
    args = ap.parse_args()

    if args.spectral_grad:
        forcesplit.hyperbolic_acceleration = hyperbolic_acceleration_spectral_order4

    label = args.label or f"res{args.res}_respm{args.res_pm}_w{args.worder}_dc{args.deconvolve}"
    result = run_once(args.res, args.res_pm, args.n_p, args.cs, args.worder, args.deconvolve,
                      res_viz=args.res_viz, label=label, tau=args.tau, res_pm_ref=args.res_pm_ref,
                      zero_2lpt_force=bool(args.zero_2lpt_force))
    summary = summarize(result)
    print(f"=== {label} (wall_time={result['wall_time_s']:.1f}s) ===")
    for k, v in summary.items():
        print(f"  {k}: max_1-r(k)={v['max_1-r(k)']:.5f}  max_|P_ratio-1|={v['max_|P_ratio-1|']:.5f}")

    with open(RESULTS_DIR / f"{label}.json", "w") as f:
        json.dump({"config": {k: v for k, v in vars(args).items()}, "summary": summary, "full": result}, f)


if __name__ == "__main__":
    main()
