"""Route B with a LOCAL ladder on the collapse model: T1 with swaps (plan §8.2, "the headline").

Rungs differ only inside the T1 patch (`T1_patch.npz`: the truth's strongest-peak region, where
the planted start s_B displaces the peak by 5.9 Mpc/h):

    U_beta(x) = -log prior(x) + (1 / 2 sigma^2) sum_x w_beta(x) rW(x)^2,
    rW = irfftn(taper_0.6(k) * r_hat(k)),   w_beta(x) = 1 - (1 - beta) p(x)

With w = 1 this IS the sec 58.9 target (band k_max = 0.6, factor-6 taper) by Parseval, so the cold
rung targets exactly what the plain T1 chains sample and the two are directly comparable. Each hotter
rung inflates the noise inside the patch by 1/w_beta (a valid, normalisable posterior); the hottest
ignores the patch's data and samples it from the prior conditioned on its surroundings.
`hs_pt_engine.ScalePT` runs it unchanged (real-space weight maps as the "tapers", real-space rW^2
cached as the residual quantity), validated on T2 by `hs_t2_localpt.py`.

usage: python hs_local_pt.py SEED START N_SWEEPS L_LEAP N_RUNGS TAG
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
from hyppm.inference.heft_p3_1_map_improve import smoothstep_taper
from hyppm.tracer.hs_marginal_noise import FISHER
from hs_pt_engine import ScalePT

R = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
OUTJ = Path(__file__).resolve().parent.parent / "results"
RES, BOX, N_BAR = 128, 250.0, 3.0e-4
K_EDGES = np.array([0.0251, 0.0578, 0.1327, 0.3049, 0.7014, 1.6085])


def main():
    seed, start = int(sys.argv[1]), sys.argv[2]
    n_sweep, n_leap, n_rungs, tag = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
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
    noise_var = 1.0 / (N_BAR * dx ** 3)
    d_clean = fwd(x2s(x_true), bvec, None, 8.0)
    D = jnp.fft.rfftn(d_clean + jnp.asarray(np.random.default_rng(12345).normal(
        scale=np.sqrt(noise_var), size=d_clean.shape)))
    tap = jnp.asarray(smoothstep_taper(kmag, 0.6, 6.0))
    run = FISHER[seed]

    def U(x, w):
        rk = jnp.fft.rfftn(fwd(x2s(x), bvec, None, 8.0)) - D
        rW = jnp.fft.irfftn(tap * rk, s=(RES,) * 3)
        r2 = rW ** 2
        return -log_prior(x) + 0.5 / noise_var * jnp.sum(w * r2), r2
    vg = jax.jit(jax.value_and_grad(U, has_aux=True))
    pu = jax.jit(lambda x: -log_prior(x))

    def rpg(x, w):
        (u, r2), g = vg(x, w)
        return r2, jnp.conj(g), pu(x), None

    z = np.load(R / run / "T1_patch.npz")
    p = z["w"].astype(np.float64)
    inside = p > 0.5
    maps = {}

    def weight(beta):
        b = round(float(beta), 6)
        if b not in maps:
            maps[b] = jnp.asarray(1.0 - (1.0 - b) * p)
        return maps[b]

    sh = json.load(open(R / run / "fisher_narrow.json"))["shells"]
    F = np.zeros(kmag.shape)
    for r in sh:
        F[(kmag >= r["k_lo"]) & (kmag < r["k_hi"])] = max(r["F"], 0.0)
    M = jnp.asarray(1.0 + F)
    betas = list(np.linspace(1.0, 0.0, n_rungs))
    pt = ScalePT(rpg, pu, weight, 1.0 / noise_var, lambda r: s2x(draw(r)), M,
                 jnp.asarray(kmag > 0), betas, n_leap=n_leap, eps0=0.034, seed=2000 + seed)
    x0 = jnp.asarray(np.load(R / run / f"band_hmc_{start}.npz")["x_last"])
    pt.init([x0 for _ in betas])
    # gate: the cold rung's U must equal the sec 58.9 target's U (k-space form) at the start
    Wl = jnp.asarray(smoothstep_taper(kmag, 0.6, 6.0) ** 2 *
                     np.asarray(__import__("hyppm.inference.heft_p3_1_map_improve", fromlist=["hermitian_weight"]).hermitian_weight(
                         (RES, RES, RES // 2 + 1))))
    rk0 = jnp.fft.rfftn(fwd(x2s(x0), bvec, None, 8.0)) - D
    u_k = float(-log_prior(x0) + 0.5 / (RES ** 3 * noise_var) * jnp.sum(Wl * jnp.abs(rk0) ** 2))
    print(f"  [gate] cold-rung U (real-space weights) {pt.rungs[0].u:.4f} vs sec-58.9 target "
          f"(k-space) {u_k:.4f}: rel {abs(pt.rungs[0].u / u_k - 1):.1e}", flush=True)
    g6 = jnp.asarray(np.exp(-0.5 * (kmag * 6.0) ** 2))

    def sm_patch(xx):
        return np.asarray(jnp.fft.irfftn(x2s(jnp.asarray(xx)) * g6, s=(RES,) * 3))[inside]
    dl_A, dl_B = sm_patch(z["x_A"]), sm_patch(z["x_B"])
    mean = np.zeros(kmag.shape, complex)
    n_mean, n_burn = 0, int(os.environ.get("PT_BURN", 5))
    hist = []
    t0 = time.time()
    print(f"  seed {seed} start {start} LOCAL ladder, {n_rungs} rungs (patch R {float(z['R'])} "
          f"Mpc/h), L {n_leap}", flush=True)
    for sw in range(n_sweep):
        for r in pt.rungs:
            pt.hmc_step(r, adapt=sw < 10)
        pt.swap_sweep()
        if sw == 12:
            pt.adapt_schedule()
        xc = np.asarray(pt.rungs[0].x)
        if sw >= n_burn:
            mean += xc
            n_mean += 1
        rec = dict(sweep=sw, U=pt.rungs[0].u, status=pt.status(),
                   patch_r_A=[float(np.corrcoef(sm_patch(r.x), dl_A)[0, 1]) for r in pt.rungs],
                   patch_r_B=[float(np.corrcoef(sm_patch(r.x), dl_B)[0, 1]) for r in pt.rungs],
                   index=list(pt.index))
        if n_mean:
            dm = sm_patch(mean / n_mean)
            rec["mean_patch_r_A"] = float(np.corrcoef(dm, dl_A)[0, 1])
            rec["mean_patch_r_B"] = float(np.corrcoef(dm, dl_B)[0, 1])
        hist.append(rec)
        st = rec["status"]
        print(f"    sweep {sw:3d} U {rec['U']:.1f} hmc acc {[round(v, 2) for v in st['hmc_acc']]} "
              f"swaps {[round(v, 2) for v in st['swap_acc']]} RT {st['round_trips']} betas "
              f"{[round(b, 2) for b in st['betas']]} | patch r(A) per rung "
              f"{[round(v, 2) for v in rec['patch_r_A']]} r(B) {[round(v, 2) for v in rec['patch_r_B']]}"
              + (f" | COLD MEAN r(A) {rec['mean_patch_r_A']:+.3f} r(B) {rec['mean_patch_r_B']:+.3f}"
                 if n_mean else "") + f"  ({time.time()-t0:.0f}s)", flush=True)
        if sw % 5 == 0 or sw == n_sweep - 1:
            OUTJ.mkdir(parents=True, exist_ok=True)
            json.dump(dict(seed=seed, start=start, n_rungs=n_rungs, hist=hist),
                      open(OUTJ / f"local_pt_{tag}.json", "w"))
            np.savez_compressed(R / run / f"local_pt_{tag}.npz", mean=mean / max(n_mean, 1),
                                x_last=xc, n_mean=n_mean)
    print(f"  done ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
