"""SAMPLING_RESULTS 9.62: gates and data for the field chains with PGD, ln alpha sampled.
  matter : with OM_VIR_ALPHA=0, the forward's own pgd_kick on ph3001's true phases, real space, against REALISTIC_HALO_MODEL 7.57's table (P/P untouched).
  prep   : (a) ph3001's true phases in partial coordinates for CAMB, delta = S_fid^a S^(1-a) u (fixes the flaw of 9.59); (b) the self-mock with CAMB and PGD at the prior's centre, draws frozen by THIS seed (the chains use another); writes both data files.
  grad   : U at the truth and dU/d(u, theta) against finite differences, ln alpha included."""
import os, sys, json, time
import numpy as onp
MODE_ = sys.argv[1]; sys.argv = [sys.argv[0], "import"]; import cosmo3 as C3; import jax, jax.numpy as jnp; M = C3.M; log = M.log; t0 = time.time()
from hyppm.paint import deposit_plain
R = "/pscratch/sd/c/cjacobus/hyppm_runs"; km = M.kgrid(); pos = km > 0; F_ = onp.load(M.FISHER_FILE); A_K = F_ / (1.0 + F_)
w = onp.full(km.shape, 2.0); w[..., 0] = 1.0; w[..., -1] = 1.0
def shells(a, ed):
    return onp.array([(w * a)[(km > l) & (km <= u)].sum() / w[(km > l) & (km <= u)].sum() for l, u in zip(ed[:-1], ed[1:])])
if MODE_ == "matter":
    PO = M.Posterior(); assert M.VIR_ALPHA == 0.0; nb, l2 = M._SPLIT["fns"]; dL = jnp.fft.irfftn(jnp.fft.rfftn(PO.s_true) * PO.p0["sqrt_var"], s=M.SHAPE); x, pi = jax.jit(lambda d: nb(*l2(d), PO.p0["tab"]))(dL)
    dep = lambda p: onp.asarray(deposit_plain(jnp.mod(p, M.BOX), jnp.ones((p.shape[0], 1)), M.RES, M.BOX, worder=2)); pw = lambda d: onp.abs(onp.fft.rfftn(d / d.mean() - 1.0)) ** 2 * M.BOX ** 3 / M.RES ** 6
    d0 = dep(x); ed = [0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8]; P0 = shells(pw(d0), ed); rec = onp.array([0.990 / 0.948, 1.000 / 0.924, 1.016 / 0.886, 1.029 / 0.832, 1.032 / 0.781, 1.016 / 0.707]); log(f"[matter] ABSOLUTE evolved real-space field: sigma {d0.std() / d0.mean():.3f}")
    for al in (0.1, 0.05, 0.015):
        p = M.PGD_KICK(x, x, al); r = shells(pw(dep(p)), ed) / P0; S_ = onp.asarray(jnp.mod(p - x + M.BOX / 2, M.BOX) - M.BOX / 2); log(f"[matter] alpha {al}: |S| rms {onp.sqrt((S_ ** 2).sum(1).mean()):.3f} Mpc/h (record at 0.1: 0.59); P / P_untouched at k {ed}: {onp.round(r, 3)}" + (f"; record {onp.round(rec, 3)}" if al == 0.1 else ""))
    sys.exit(0)
PO, T3, Ut, vgt = C3.build(); th0 = T3.theta_of(M.OM_TRUE); th4 = onp.r_[th0, C3.PGD_MU]; sf = onp.asarray(PO.p0["sqrt_var"]); Sc, vf, tb = T3.pack(jnp.asarray(th4)); Sc = onp.asarray(Sc); ratio = onp.where(pos, Sc / onp.where(sf > 0, sf, 1.0), 1.0)
if MODE_ == "prep":
    assert not os.environ.get("OM_DATA_FILE")
    w0 = jnp.asarray(onp.random.default_rng(M.SEED).standard_normal(M.SHAPE)); assert onp.allclose(onp.asarray(w0), onp.asarray(PO.s_true)); u = onp.fft.irfftn(onp.fft.rfftn(onp.asarray(w0)) * ratio ** A_K, s=M.SHAPE); G = M.GALAXY_CH(w0, jnp.asarray(Sc), vf, tb); m = onp.asarray(jnp.mean(G, axis=(1, 2, 3))); x = onp.array([float(v) for v in os.environ["OM_BM_MU"].split(",")])[1:]; G = onp.asarray(G)
    g = G[0] + sum(x[i] * (G[i + 1] - m[i + 1] / m[0] * G[0]) for i in range(4)); log(f"[prep] channel means {onp.round(m, 4)}; mean-1 field mean {g.mean():.4f}"); data = g + onp.random.default_rng(12350).standard_normal(g.shape) / onp.sqrt(M.N_BAR * M.DX ** 3); data = data / data.mean()
    log(f"[prep] ABSOLUTE self-mock: field mean {data.mean():.4f}, sigma {data.std():.3f}, skew {((data - data.mean()) ** 3).mean() / data.std() ** 3:+.2f}, max {data.max():.1f}; noiseless sigma {g.std():.3f}"); onp.savez(f"{R}/abacus_heft_fixed_a1.0177/data_mockpgd_s{M.SEED}_camb.npz", data=data, s=u)
    z = onp.load(f"{R}/abacus_heft_fixed_a1.0177/data_ph3001_sat.npz"); dLk = onp.fft.rfftn(z["s"]) * sf * (1.0177 / 1.0165); ua = onp.fft.irfftn(onp.where(pos, dLk / onp.where(Sc > 0, sf ** A_K * Sc ** (1 - A_K), 1.0), 0.0), s=M.SHAPE); onp.savez(f"{R}/abacus_heft_fixed_a1.0177/data_ph3001_sat_campart.npz", data=z["data"], s=ua)
    ed = [0.02, 0.05, 0.08, 0.11, 0.15, 0.2, 0.3, 0.4, 0.6, 1.0, 1.6]; Pa = shells(onp.abs(dLk) ** 2 / (Sc ** 2 + (Sc == 0)) / M.RES ** 3, ed); log(f"[prep] ABSOLUTE Abacus true phases, whitened by CAMB per band {ed}: {onp.round(Pa, 3)}"); pw = lambda d: onp.abs(onp.fft.rfftn(d / d.mean() - 1.0)) ** 2 * M.BOX ** 3 / M.RES ** 6; e2 = [0.05, 0.1, 0.2, 0.3, 0.4]; log(f"[prep] P0 self-mock / Abacus at k {e2}: {onp.round(shells(pw(data), e2) / shells(pw(z['data']), e2), 3)}")
if MODE_ == "grad":
    s = jnp.asarray(PO.s_true); th = jnp.asarray(th4); u0, (gs, gt) = vgt(s, th); gt = onp.asarray(gt); u_prior = 0.5 * float(jnp.sum(s * s)); log(f"[grad] U(truth) {float(u0):.1f}; dU/dtheta {onp.round(gt, 2)}; alpha {onp.exp(th4[3]):.4f}; sigma_8 {float(T3.jit_s8(th)):.4f}")
    for i, hs in enumerate(((3e-4, 1e-4), (1e-3, 3e-4), (1e-3, 3e-4), (3e-2, 1e-2))):
        for h_ in hs:
            e = onp.zeros(4); e[i] = h_; fd = (float(Ut(s, th + e)) - float(Ut(s, th - e))) / (2 * h_); log(f"[grad] dU/d{C3.NAMES[i]}, h {h_}: FD {fd:.3f} adjoint {gt[i]:.3f} rel {abs(fd / gt[i] - 1):.1e}")
    v = jnp.asarray(onp.random.default_rng(5).standard_normal(M.SHAPE)); ad = float(jnp.vdot(gs, v))
    for h_ in (3e-3, 1e-3):
        fd = (float(Ut(s + h_ * v, th)) - float(Ut(s - h_ * v, th))) / (2 * h_); log(f"[grad] dU/du . v, h {h_}: FD {fd:.2f} adjoint {ad:.2f} rel {abs(fd / ad - 1):.1e}")
    t1 = time.time(); [vgt(s, th)[0].block_until_ready() for _ in range(3)]; log(f"[grad] {(time.time() - t1) / 3:.2f} s per gradient ({time.time() - t0:.0f}s total)")
