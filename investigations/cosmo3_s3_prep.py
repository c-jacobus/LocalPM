"""SAMPLING_RESULTS 9.66: data and gates for the S3 field chains (ladder with its own calibrated virial widths, no PGD, coloured model-error noise, CAMB).
  prep : ph3001's true phases in S3's partial coordinates (its own Fisher's A_K) for CAMB; the S3 self-mock at the truth with the train-box coefficients and noise drawn with N(k) = rho(k) / n_bar.
  grad : U at the truth, dU/d(u, theta) vs finite differences, time and GPU memory."""
import os, sys, time, subprocess
import numpy as onp
MODE_ = sys.argv[1]; sys.argv = [sys.argv[0], "import"]; import cosmo3 as C3; import jax, jax.numpy as jnp; M = C3.M; log = M.log; t0 = time.time()
R = "/pscratch/sd/c/cjacobus/hyppm_runs"; km = M.kgrid(); pos = km > 0; F_ = onp.load(M.FISHER_FILE); A_K = F_ / (1.0 + F_)
w = onp.full(km.shape, 2.0); w[..., 0] = 1.0; w[..., -1] = 1.0
shells = lambda a, ed: onp.array([(w * a)[(km > l) & (km <= u)].sum() / w[(km > l) & (km <= u)].sum() for l, u in zip(ed[:-1], ed[1:])])
gpu = lambda: subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0")], capture_output=True, text=True).stdout.strip()
PO, T3, Ut, vgt = C3.build(); th0 = T3.theta_of(M.OM_TRUE); sf = onp.asarray(PO.p0["sqrt_var"]); Sc, vf, tb = T3.pack(jnp.asarray(th0)); Sc = onp.asarray(Sc); ratio = onp.where(pos, Sc / onp.where(sf > 0, sf, 1.0), 1.0)
log(f"[s3] ABSOLUTE truth theta {onp.round(th0, 4)}, sigma_8 {float(T3.jit_s8(jnp.asarray(th0))):.4f}; tracer {M.TRACER}, channels {M.BM_K}, noise shape {os.environ.get('OM_NOISE_SHAPE')}, n_bar {M.N_BAR:.4e}")
if MODE_ == "prep":
    z = onp.load(f"{R}/abacus_heft_fixed_a1.0177/data_ph3001_sat.npz"); dLk = onp.fft.rfftn(z["s"]) * sf * (1.0177 / 1.0165); ua = onp.fft.irfftn(onp.where(pos, dLk / onp.where(Sc > 0, sf ** A_K * Sc ** (1 - A_K), 1.0), 0.0), s=M.SHAPE)
    onp.savez(f"{R}/abacus_heft_fixed_a1.0177/data_ph3001_sat_camb_s3x.npz", data=z["data"], s=ua)
    cA, cC = M.BIAS_POST(jnp.asarray(ua), jnp.asarray(Sc), vf, tb, jnp.asarray(z["data"])); cA = onp.asarray(cA); log(f"[s3] coefficients that fit ph3001 at its true phases and the truth (posterior mean, prior included): {onp.round(cA, 4)} +- {onp.round(onp.sqrt(onp.diag(onp.asarray(cC))), 4)}; prior centre {os.environ['OM_BM_MU']}")
    w0 = jnp.asarray(onp.random.default_rng(M.SEED).standard_normal(M.SHAPE)); u = onp.fft.irfftn(onp.fft.rfftn(onp.asarray(w0)) * ratio ** A_K, s=M.SHAPE)
    G = onp.asarray(M.GALAXY_CH(w0, jnp.asarray(Sc), vf, tb)); c = cA.copy(); g = onp.einsum("i,i...->...", c, G); log(f"[s3] mock field mean before normalising {g.mean():.4f}"); c = c / g.mean(); g = g / g.mean()        # the mock's TRUE coefficients: those that fit ph3001 in THIS forward (so the mock has Abacus's signal), normalised to a mean-1 field
    rho = onp.interp(km, M.NOISE_SHAPE["k"], M.NOISE_SHAPE["rho"]); nz = onp.fft.irfftn(onp.fft.rfftn(onp.random.default_rng(12350).standard_normal(g.shape)) * onp.sqrt(rho), s=M.SHAPE) / onp.sqrt(M.N_BAR * M.DX ** 3); data = g + nz
    log(f"[s3] ABSOLUTE self-mock: channel means {onp.round(G.mean((1, 2, 3)), 4)}; noiseless field mean {g.mean():.4f}, sigma {g.std():.3f}; data sigma {data.std():.3f}, skew {((data - data.mean()) ** 3).mean() / data.std() ** 3:+.2f}, max {data.max():.1f}")
    onp.savez(f"{R}/abacus_heft_fixed_a1.0177/data_mocks3_s{M.SEED}_camb.npz", data=data, s=u, c_true=c); log(f"[s3] mock's true coefficients {onp.round(c, 4)}")
    pw = lambda d: onp.abs(onp.fft.rfftn(d / d.mean() - 1.0)) ** 2 * M.BOX ** 3 / M.RES ** 6; e2 = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4]; log(f"[s3] P0 self-mock / Abacus at k {e2}: {onp.round(shells(pw(data), e2) / shells(pw(z['data']), e2), 3)}; Abacus data mean {z['data'].mean():.4f} sigma {z['data'].std():.3f}")
if MODE_ == "grad":
    import gc; jax.clear_caches(); gc.collect(); log(f"[grad] caches cleared; GPU {gpu()}")
    s = jnp.asarray(PO.s_true); th = jnp.asarray(th0); u0, (gs, gt) = vgt(s, th); gt = onp.asarray(gt); log(f"[grad] U(truth) {float(u0):.1f} (1/2 |u|^2 {0.5 * float(jnp.sum(s * s)):.1f}); dU/dtheta {onp.round(gt, 2)}; GPU {gpu()}")
    for i, hs in enumerate(((3e-4, 1e-4), (1e-3, 3e-4), (1e-3, 3e-4))):
        for h_ in hs:
            e = onp.zeros(3); e[i] = h_; fd = (float(Ut(s, th + e)) - float(Ut(s, th - e))) / (2 * h_); log(f"[grad] dU/d{C3.NAMES[i]}, h {h_}: FD {fd:.3f} adjoint {gt[i]:.3f} rel {abs(fd / gt[i] - 1):.1e}")
    v = jnp.asarray(onp.random.default_rng(5).standard_normal(M.SHAPE)); ad = float(jnp.vdot(gs, v))
    for h_ in (3e-3, 1e-3):
        fd = (float(Ut(s + h_ * v, th)) - float(Ut(s - h_ * v, th))) / (2 * h_); log(f"[grad] dU/du . v, h {h_}: FD {fd:.2f} adjoint {ad:.2f} rel {abs(fd / ad - 1):.1e}")
    t1 = time.time(); [vgt(s, th)[0].block_until_ready() for _ in range(3)]; log(f"[grad] {(time.time() - t1) / 3:.2f} s per gradient; GPU {gpu()} ({time.time() - t0:.0f}s total)")
