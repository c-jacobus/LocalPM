"""MULTISCALE_LIKELIHOOD.md Route B on the collapse model, and T1's chains (one rung = plain HMC).

Target: the sec 58.9 unconditional posterior (likelihood band `k_max = 0.6`, factor-6 taper, every
mode sampled) for rung beta = 1; hotter rungs taper the likelihood further at
`k_max(beta) = K_HOT * (0.6 / K_HOT)^beta`. Engine: `hs_pt_engine.ScalePT`, gated by T2 (G3/G4).
Mass `M = 1 + F(k)` from the run's `fisher_narrow.json`, rung by rung scaled by that rung's taper
(`1 + W_j F`), the sec 58 convention.

For T1 (one rung): every iteration records the chain state's initial field inside the planted
patch and its correlation with the truth `s_A` and with the planted start `s_B` there, plus the
whole-box shell r/A of the running mean (plan §8.3 metrics, aggregated before ratioing).

usage: python hs_scale_pt.py SEED START(npz name in the run dir) N_ITER L_LEAP N_RUNGS TAG [K_HOT]
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.tracer import hs_collapse_anneal as A
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_map import rAcosdphi_by_kshell
from hyppm.inference.heft_p3_1_map_improve import hermitian_weight, smoothstep_taper
from hyppm.tracer.hs_marginal_noise import FISHER
from hs_pt_engine import ScalePT

R = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
OUTJ = Path(__file__).resolve().parent.parent / "results"
RES, BOX, N_BAR = 128, 250.0, 3.0e-4
K_EDGES = np.array([0.0251, 0.0578, 0.1327, 0.3049, 0.7014, 1.6085])


def main():
    seed, start = int(sys.argv[1]), sys.argv[2]
    n_iter, n_leap, n_rungs, tag = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
    k_hot = float(sys.argv[7]) if len(sys.argv) > 7 else 0.3
    dx = BOX / RES
    cosmo = hc.build_cosmo()
    B, tau, masses, bvec, sig_los, gamma = A.load_collapse_config()
    assert A.BARRIER_KIND == "sc"
    fwd = A.make_collapse_forward_at_s(cosmo, RES, BOX, hc.A_INI, 1.0, 8, B, tau, sig_los)
    s2x, x2s, log_prior, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    x_true = s2x(draw(np.random.default_rng(seed))).at[0, 0, 0].set(0.0)
    s_true = x2s(x_true)
    kv = get_fourier_grid((RES,) * 3, boxsize=BOX, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = np.sqrt(sum(k ** 2 for k in np.broadcast_arrays(*kv)))
    wH = jnp.asarray(hermitian_weight((RES, RES, RES // 2 + 1)))
    noise_var = 1.0 / (N_BAR * dx ** 3)
    norm_ll = 1.0 / (RES ** 3 * noise_var)
    d_clean = fwd(x2s(x_true), bvec, None, 8.0)
    D = jnp.fft.rfftn(d_clean + jnp.asarray(np.random.default_rng(12345).normal(
        scale=np.sqrt(noise_var), size=d_clean.shape)))
    run = FISHER[seed]

    def U(x, W):
        rk = jnp.fft.rfftn(fwd(x2s(x), bvec, None, 8.0)) - D
        rpow = wH * jnp.abs(rk) ** 2
        return -log_prior(x) + 0.5 * norm_ll * jnp.sum(W * rpow), rpow
    vg = jax.jit(jax.value_and_grad(U, has_aux=True))
    pu = jax.jit(lambda x: -log_prior(x))

    def rpg(x, W):
        (u, rpow), g = vg(x, W)
        return rpow, jnp.conj(g), pu(x), None

    def kmax_of(beta):
        return 0.6 * (k_hot / 0.6) ** (1.0 - beta) if beta < 1.0 else 0.6

    taper_cache = {}

    def taper(beta):
        b = round(float(beta), 6)
        if b not in taper_cache:
            taper_cache[b] = jnp.asarray(smoothstep_taper(kmag, kmax_of(b), 6.0) ** 2)
        return taper_cache[b]

    sh = json.load(open(R / run / "fisher_narrow.json"))["shells"]
    F = np.zeros(kmag.shape)
    for r in sh:
        F[(kmag >= r["k_lo"]) & (kmag < r["k_hi"])] = max(r["F"], 0.0)
    F = jnp.asarray(F)
    betas = list(np.linspace(1.0, 0.0, n_rungs)) if n_rungs > 1 else [1.0]
    band = jnp.asarray(kmag > 0)
    # PT_EPS fixes the step and switches adaptation off: two synchronously coupled chains then share
    # the SAME leapfrog map, so under a contracting target they can coalesce exactly (with adapted
    # steps they settle on different eps and cannot)
    eps_fixed = os.environ.get("PT_EPS")
    pt = ScalePT(rpg, pu, taper, norm_ll, lambda r: s2x(draw(r)), 1.0 + F, band, betas,
                 n_leap=n_leap, eps0=float(eps_fixed) if eps_fixed else 0.034,
                 seed=int(os.environ.get("PT_RNG", 1000 + seed)))
    # NB: with the default stream, chains that share a truth seed share momentum and accept draws
    # -- a SYNCHRONOUS COUPLING. Their coalescence is the couplings contraction diagnostic (Heng &
    # Jacob 2019); PT_RNG gives an independent stream for the uncoupled version of the test.
    x0 = jnp.asarray(np.load(R / run / f"band_hmc_{start}.npz")["x_last"])
    pt.init([x0 for _ in betas])
    # patch diagnostics (T1)
    pz = R / run / "T1_patch.npz"
    patch = None
    if pz.exists():
        z = np.load(pz)
        w = z["w"]
        inside = w > 0.5
        # the planted difference is a 5.9 Mpc/h displacement of the peak patch: compare the patch
        # SMOOTHED at 6 Mpc/h (raw fields are dominated by small-scale modes that become prior draws
        # within one iteration), for single states and for the RUNNING MEAN -- the estimator whose
        # agreement between the two chains is the unimodality test
        g6 = jnp.asarray(np.exp(-0.5 * (kmag * 6.0) ** 2))

        def sm_patch(xx):
            return np.asarray(jnp.fft.irfftn(x2s(jnp.asarray(xx)) * g6, s=(RES,) * 3))[inside]
        dl_A, dl_B = sm_patch(z["x_A"]), sm_patch(z["x_B"])
        patch = (inside, dl_A, dl_B, sm_patch)
        mean_patch_hist = []
    mean = np.zeros(kmag.shape, complex)
    n_mean, n_burn = 0, int(os.environ.get('PT_BURN', max(5, n_iter // 8)))
    hist = []
    t0 = time.time()
    print(f"  seed {seed} start {start} rungs {n_rungs} (k_max {[round(kmax_of(b), 3) for b in betas]})"
          f" L {n_leap} U0 {pt.rungs[0].u:.1f}", flush=True)
    for it in range(n_iter):
        for j, r in enumerate(pt.rungs):
            pt.M = 1.0 + r.W * F
            pt.hmc_step(r, adapt=(it < 12) and not eps_fixed)
        if n_rungs > 1:
            pt.swap_sweep()
        cold = pt.rungs[0]
        xc = np.asarray(cold.x)
        if it >= n_burn:
            mean += xc
            n_mean += 1
        rec = dict(it=it, U=cold.u, acc=cold.acc[-1], eps=cold.eps)
        if patch is not None:
            inside, dl_A, dl_B, sm_patch = patch
            dl = sm_patch(xc)
            rec["patch_r_A"] = float(np.corrcoef(dl, dl_A)[0, 1])
            rec["patch_r_B"] = float(np.corrcoef(dl, dl_B)[0, 1])
            if n_mean:
                dm = sm_patch(mean / n_mean)
                rec["mean_patch_r_A"] = float(np.corrcoef(dm, dl_A)[0, 1])
                rec["mean_patch_r_B"] = float(np.corrcoef(dm, dl_B)[0, 1])
                if it % 5 == 0:
                    mean_patch_hist.append((it, dm.astype(np.float32)))
        if n_mean:
            tb = rAcosdphi_by_kshell(x2s(jnp.asarray(mean / n_mean)), s_true, kmag, K_EDGES)
            rec["mean_r"] = [float(t[3]) for t in tb]
            rec["mean_A"] = [float(t[4]) for t in tb]
            rec["mean_cos"] = [float(t[5]) for t in tb]
            rec["sqrt_rA"] = [float(np.sqrt(max(t[3] * t[4], 0))) for t in tb]
        if n_rungs > 1:
            rec["pt"] = pt.status()
        hist.append(rec)
        if it % 2 == 0 or it == n_iter - 1:
            msg = f"    it {it:3d} acc {rec['acc']:.2f} eps {rec['eps']:.4f} U {rec['U']:.1f}"
            if patch is not None:
                msg += f"  patch(6Mpc) r(A) {rec['patch_r_A']:+.3f} r(B) {rec['patch_r_B']:+.3f}"
                if "mean_patch_r_A" in rec:
                    msg += (f"  MEAN r(A) {rec['mean_patch_r_A']:+.3f} "
                            f"r(B) {rec['mean_patch_r_B']:+.3f}")
            if n_mean:
                msg += "  mean sqrt(rA) " + " ".join(f"{v:.3f}" for v in rec["sqrt_rA"][:4])
                msg += "  |r-A| " + " ".join(f"{abs(a - b):.2f}" for a, b in
                                             zip(rec["mean_r"][:4], rec["mean_A"][:4]))
            if n_rungs > 1:
                st = rec["pt"]
                msg += f"  swaps {[round(v, 2) for v in st['swap_acc']]} RT {st['round_trips']}"
            print(msg + f"  ({time.time()-t0:.0f}s)", flush=True)
        if it % 10 == 0 or it == n_iter - 1:
            OUTJ.mkdir(parents=True, exist_ok=True)
            json.dump(dict(seed=seed, start=start, n_rungs=n_rungs, n_leap=n_leap, k_hot=k_hot,
                           hist=hist), open(OUTJ / f"scale_pt_{tag}.json", "w"))
            extra = {}
            if patch is not None and mean_patch_hist:
                extra = dict(mean_patch_its=np.array([a for a, _ in mean_patch_hist]),
                             mean_patch=np.stack([b for _, b in mean_patch_hist]))
            np.savez_compressed(R / run / f"scale_pt_{tag}.npz", mean=mean / max(n_mean, 1),
                                x_last=xc, n_mean=n_mean, **extra)
    print(f"  done ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
