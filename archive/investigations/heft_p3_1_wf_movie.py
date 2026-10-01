"""Animation of P3.1's MAP convergence starting from the ATLAS Wiener-filter warm start.

Two stages, selected by argv[1]:
  `run`   -- redo the WF -> MAP fit of `heft_p3_1_wf_warmstart.py`, capturing a snapshot every
             iteration (a real-space slice of the reconstructed delta_L, the per-k-shell r/A
             table, and the loss), saved to an .npz.
  `movie` -- render that .npz to an .mp4 (matplotlib's ffmpeg writer; /usr/bin/ffmpeg).

Split in two so the expensive optimization is paid once and the figure can be re-styled cheaply.
"""
import sys
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_diff_forward import RES, BOXSIZE, build_q_grid, make_forward, make_loglik
from hyppm.inference.heft_prior import build_whitening_heft, build_p_lin_grid
from hyppm.inference.fisher_mass_matrix_lib import build_mass_hat
from hyppm.inference.heft_p3_1_map import (TRUE_BIAS, _FISHER_K_CENTERS, _FISHER_VALS_REF, NOISE_FRAC_REF,
                           rAcosdphi_by_kshell, assert_descent_direction, run_map_lbfgs,
                           gate_table, summarize_r)
from hyppm.inference.heft_p3_1_wf_warmstart import calibrate_response, shell_to_grid

OUT_NPZ = Path("/pscratch/sd/c/cjacobus/hyppm_runs/heft_p3_1_wf_movie.npz")
OUT_MP4 = Path("/global/u1/c/cjacobus/LocalPM/results/heft_p3_1_wf_map_convergence.mp4")


def stage_run(noise_frac=1e-6, n_iters=250):
    print(f"=== WF -> MAP with per-iteration snapshots (noise_frac={noise_frac:.1e}, "
          f"n_iters={n_iters}) ===", flush=True)
    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)
    forward = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, TRUE_BIAS)
    s_hat_to_x_hat, x_hat_to_s_hat, log_prior_whitened, draw_prior_s_hat = build_whitening_heft(
        RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)

    rng = onp.random.default_rng(0)
    s_hat_true = draw_prior_s_hat(rng)
    d_target = jax.lax.stop_gradient(forward(s_hat_true))
    var_d = float(jnp.var(d_target))
    noise_var = var_d * noise_frac + 1e-12
    log_likelihood = make_loglik(forward, d_target, noise_var)

    def neg_log_post_x(x_hat):
        return -(log_prior_whitened(x_hat) + log_likelihood(x_hat_to_s_hat(x_hat)))

    val_and_grad = jax.value_and_grad(neg_log_post_x)

    k_vecs = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    k_f, k_nyq = 2 * onp.pi / BOXSIZE, onp.pi * RES / BOXSIZE
    k_edges_report = onp.geomspace(k_f, k_nyq * 1.001, 6)
    k_edges_cal = onp.geomspace(k_f, k_nyq * 1.001, 9)

    print("--- calibrating T(k), N_eff(k) on independent draws (no truth used) ---", flush=True)
    T_shell, N_shell = calibrate_response(forward, draw_prior_s_hat,
                                          onp.random.default_rng(777), kmag, k_edges_cal)
    p_lin, _, _ = build_p_lin_grid(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    norm = RES ** 6 / BOXSIZE ** 3
    S_grid = onp.asarray(p_lin) * norm
    S_grid = onp.where(onp.isfinite(S_grid), S_grid, 0.0)
    T_grid = shell_to_grid(T_shell, kmag, k_edges_cal)
    N_grid = shell_to_grid(N_shell, kmag, k_edges_cal)
    d_hat = onp.asarray(jnp.fft.rfftn(d_target))
    denom = T_grid ** 2 * S_grid + N_grid
    wf_kernel = onp.where(denom > 0, T_grid * S_grid / onp.where(denom > 0, denom, 1.0), 0.0)
    s_hat_wf = jnp.asarray(wf_kernel * d_hat)
    x_wf = s_hat_to_x_hat(s_hat_wf)

    gate_table(x_wf, x_hat_to_s_hat, s_hat_true, kmag, k_edges_report, "WIENER FILTER alone")

    fisher_scaled = _FISHER_VALS_REF * (var_d * NOISE_FRAC_REF + 1e-6) / noise_var
    mass_hat = build_mass_hat(_FISHER_K_CENTERS, fisher_scaled, RES, BOXSIZE)
    _, g0 = val_and_grad(x_wf)
    assert_descent_direction(neg_log_post_x, x_wf, g0, mass_hat, label=", WF start")

    zmid = RES // 2
    delta_true = onp.asarray(jnp.fft.irfftn(s_hat_true, s=(RES, RES, RES)))
    frames_slice, frames_r, frames_A, frames_loss, frames_it = [], [], [], [], []

    def snap(it, x, f_cur):
        s_cur = x_hat_to_s_hat(x)
        d_cur = onp.asarray(jnp.fft.irfftn(s_cur, s=(RES, RES, RES)))
        tbl = rAcosdphi_by_kshell(s_cur, s_hat_true, kmag, k_edges_report)
        frames_slice.append(d_cur[:, :, zmid])
        frames_r.append([row[3] for row in tbl])
        frames_A.append([row[4] for row in tbl])
        frames_loss.append(f_cur)
        frames_it.append(it)

    snap(-1, x_wf, float(neg_log_post_x(x_wf)))     # frame 0 = the WF start itself
    print("\n--- MAP optimization from the WF warm start (L-BFGS), snapshotting ---", flush=True)
    t0 = time.time()
    x_final = run_map_lbfgs(neg_log_post_x, val_and_grad, x_wf, mass_hat, s_hat_true,
                            x_hat_to_s_hat, kmag, k_edges_report, n_iters, label="wf",
                            on_iter=snap)
    print(f"  optimization wall time: {time.time()-t0:.1f}s", flush=True)
    gate_table(x_final, x_hat_to_s_hat, s_hat_true, kmag, k_edges_report, "MAP from WF, final")

    tbl_wf = rAcosdphi_by_kshell(x_hat_to_s_hat(x_wf), s_hat_true, kmag, k_edges_report)
    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    onp.savez_compressed(
        OUT_NPZ,
        delta_true_slice=delta_true[:, :, zmid],
        frames_slice=onp.asarray(frames_slice), frames_r=onp.asarray(frames_r),
        frames_A=onp.asarray(frames_A), frames_loss=onp.asarray(frames_loss),
        frames_it=onp.asarray(frames_it), k_edges=k_edges_report,
        r_wf=onp.asarray([row[3] for row in tbl_wf]),
        n_modes=onp.asarray([row[2] for row in tbl_wf]),
        boxsize=BOXSIZE, res=RES, noise_frac=noise_frac)
    print(f"\nsaved {len(frames_it)} frames -> {OUT_NPZ}", flush=True)


def stage_movie(fps=20):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import animation
    plt.rcParams.update({                       # PRD style, this project's own convention
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 12, "axes.labelsize": 14, "axes.titlesize": 15,
        "xtick.labelsize": 11, "ytick.labelsize": 11,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "axes.edgecolor": "black", "axes.linewidth": 1.2,
        "savefig.facecolor": "white", "axes.facecolor": "white", "text.color": "black"})

    d = onp.load(OUT_NPZ)
    truth = d["delta_true_slice"]
    fr = d["frames_slice"]; rr = d["frames_r"]; loss = d["frames_loss"]; its = d["frames_it"]
    k_edges = d["k_edges"]; r_wf = d["r_wf"]; boxsize = float(d["boxsize"])
    k_cen = onp.sqrt(k_edges[:-1] * k_edges[1:])
    vmax = float(onp.percentile(onp.abs(truth), 99.5))

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 9.4))
    ext = [0, boxsize, 0, boxsize]

    ax = axes[0, 0]
    ax.imshow(truth.T, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax, extent=ext)
    ax.set_title(r"truth $\delta_{\rm L}$")
    ax.set_xlabel(r"$x\ [h^{-1}\,{\rm Mpc}]$"); ax.set_ylabel(r"$y\ [h^{-1}\,{\rm Mpc}]$")

    ax = axes[0, 1]
    im = ax.imshow(fr[0].T, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax, extent=ext)
    ttl = ax.set_title("reconstruction")
    ax.set_xlabel(r"$x\ [h^{-1}\,{\rm Mpc}]$")

    ax = axes[1, 0]
    ax.semilogx(k_cen, r_wf, "o--", color="0.55", lw=1.6, ms=5,
                label="Wiener filter (start)")
    (ln_r,) = ax.semilogx(k_cen, rr[0], "o-", color="crimson", lw=2.0, ms=6, label="MAP")
    ax.axhline(0.999, color="k", ls=":", lw=1.2, label=r"gate $r>0.999$")
    ax.set_xlabel(r"$k\ [h\,{\rm Mpc}^{-1}]$"); ax.set_ylabel(r"$r(k)$")
    ax.set_ylim(0.55, 1.02); ax.legend(fontsize=10, loc="lower left", frameon=False)

    ax = axes[1, 1]
    ax.semilogy(onp.arange(len(loss)), loss, "-", color="navy", lw=1.6)
    (pt,) = ax.semilogy([0], [loss[0]], "o", color="crimson", ms=7)
    ax.set_xlabel("iteration"); ax.set_ylabel(r"$-\ln\,P(s\,|\,d)$")

    fig.suptitle("HEFT P3.1: MAP convergence from an ATLAS Wiener-filter warm start", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    def update(i):
        im.set_data(fr[i].T)
        ln_r.set_ydata(rr[i])
        pt.set_data([i], [loss[i]])
        lab = "Wiener-filter start" if its[i] < 0 else f"MAP iteration {int(its[i])}"
        r_unw = float(onp.mean(rr[i])); r_min = float(onp.min(rr[i]))
        ttl.set_text(f"{lab}\n" + r"$r_{\rm unw}$=" + f"{r_unw:.5f}  " +
                     r"$r_{\rm worst}$=" + f"{r_min:.5f}")
        return im, ln_r, pt, ttl

    anim = animation.FuncAnimation(fig, update, frames=len(fr), blit=False)
    OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    writer = animation.FFMpegWriter(fps=fps, bitrate=2400,
                                    metadata=dict(title="HEFT P3.1 WF->MAP convergence"))
    anim.save(str(OUT_MP4), writer=writer, dpi=130)
    print(f"wrote {OUT_MP4}  ({len(fr)} frames @ {fps} fps)", flush=True)


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "run"
    if stage == "run":
        stage_run(noise_frac=float(sys.argv[2]) if len(sys.argv) > 2 else 1e-6,
                  n_iters=int(sys.argv[3]) if len(sys.argv) > 3 else 250)
    else:
        stage_movie()
