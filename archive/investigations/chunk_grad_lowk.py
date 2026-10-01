"""Does the chunked gradient carry information about modes LONGER than a chunk?

This is the decisive test for the open question left by `chunk_infer_parallel.py`: the chunked
MAP converges to `r = 0.9999` through the band but leaves the box fundamental swinging between
iterations. Two explanations are possible and they have opposite implications:

  (a) the optimiser simply has not converged that mode yet -- a budget problem, or
  (b) the chunked GRADIENT carries no information about it -- a structural problem no amount of
      iterating can fix.

The test distinguishes them without any optimisation at all: compute the gradient of the SAME
loss two ways at the same point -- once monolithically on the whole box, once assembled from
chunks -- and compare them k-resolved. If (b), the chunked gradient's correlation with the
monolithic one collapses at low k; if (a), the two agree everywhere and the problem is the
optimiser.

Expectation, stated in advance so the measurement can contradict it: a PERIODIC patch cannot
represent a mode whose wavelength exceeds the patch, because such a mode appears inside the patch
as a near-linear ramp and a periodic box has no linear ramp. So the patch's forward should be
blind to super-patch modes and the low-k gradient should be suppressed. The buffer should push
the blindness to longer wavelengths but not remove it -- the patch is still periodic, just bigger.

Usage: CG_RES=256 CG_BUFS=8,16,32,64 python3 chunk_grad_lowk.py
"""
import gc
import json
import os
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.inference import heft_common as hc
from hyppm import driver, forcesplit, hyperbolic
from hyppm.operators import gradient
from hyppm.paint_gather import gather_multi, scatter_multi_scan
from hyppm.inference.heft_operators_jax import build_operators_jax, OPERATOR_NAMES
from hyppm.ic.local_2lpt import fft_2lpt_psi1
from discodj import DiscoDJ

BOX = 1000.0
RES_G = int(os.environ.get("CG_RES", 256))
N_CHUNK = 2
BUFS = [int(v) for v in os.environ.get("CG_BUFS", "8,16,32,64").split(",")]
N_P = int(os.environ.get("CG_NP", 4))
CHUNK = 400_000
CS = 1.0
DT = jnp.float32
BIAS = dict(O_1=1.0, O_delta=0.8, O_delta2=0.3, O_s2=0.2, O_lap=0.1)
CACHE = Path(hc.CACHE_DIR) / "chunk_infer"
OUT = Path(os.environ.get("HYPPM_OUT", "../results"))
NC = RES_G // N_CHUNK
DX = BOX / RES_G
K_CHUNK = 2 * onp.pi / (NC * DX)      # the fundamental of ONE core
K_F = 2 * onp.pi / BOX                 # the fundamental of the whole box


def kmag_of(res, boxsize):
    kf = 2 * onp.pi / boxsize
    kx = onp.fft.fftfreq(res, d=1.0 / res) * kf
    kz = onp.fft.rfftfreq(res, d=1.0 / res) * kf
    return onp.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + kz[None, None, :] ** 2)


def make_forward(res, boxsize, cosmo, n_p):
    dx = boxsize / res
    tau = float(hyperbolic.critical_damping(CS, 2 * 2 * onp.pi / boxsize))
    lam_filt = onp.pi / (2 * dx)
    _s = driver.bullfrog_schedule(cosmo, hc.A_INI, 1.0, n_p, dtype_num=64)
    _m, _d = driver.subcycle_counts(cosmo, _s["all_a"], dx, CS)
    sch = {k: [float(v) for v in _s[k]] for k in ("alpha", "beta", "ddrift1", "ddrift2")}
    m_n, deta_n = [int(v) for v in _m], [float(v) for v in _d]
    n = res ** 3

    def build_q():
        i = jnp.arange(res, dtype=jnp.float64) * dx
        return jnp.stack(jnp.meshgrid(i, i, i, indexing="ij"), axis=-1).reshape(-1, 3)

    def fwd(dL):
        ops = build_operators_jax(dL, boxsize, lam_filt)
        w = sum(BIAS[nm] * ops[nm] for nm in OPERATOR_NAMES).reshape(-1).astype(DT)
        del ops
        psi1 = fft_2lpt_psi1(dL, boxsize).reshape(-1, 3)
        x, pi = driver.initial_state(cosmo, build_q(), psi1, 0.0, hc.A_INI)
        x, pi = x.astype(DT), pi.astype(DT)
        del psi1
        phi = jnp.zeros((res,) * 3, dtype=DT)
        phi_prev = phi

        def step(i, x, pi, phi, phi_prev):
            x_mid = x + DT(sch["ddrift1"][i]) * pi
            d = scatter_multi_scan(x_mid, jnp.ones((n, 1), dtype=DT), res, boxsize, CHUNK)[0]
            d = d / (n / res ** 3) - 1.0
            phi, phi_prev = driver.field_subcycle(phi, phi_prev, d, dx, deta_n[i], CS, tau,
                                                  m_n[i])
            acc = jnp.stack([-gradient(phi, dx, axis=a) for a in range(3)], axis=0)
            A = gather_multi(acc, x_mid, res, boxsize, CHUNK)
            pi = DT(sch["alpha"][i]) * pi + DT(sch["beta"][i]) * A
            return x_mid + DT(sch["ddrift2"][i]) * pi, pi, phi, phi_prev

        ck = jax.checkpoint(step, static_argnums=0)
        for i in range(n_p):
            x, pi, phi, phi_prev = ck(i, x, pi, phi, phi_prev)
        mesh = scatter_multi_scan(x, w.reshape(-1, 1), res, boxsize, CHUNK)[0]
        return mesh.astype(jnp.float64) / (n / res ** 3)

    return fwd


def kbin(A, B, kmag, edges):
    out = []
    for i in range(len(edges) - 1):
        m = (kmag >= edges[i]) & (kmag < edges[i + 1])
        if m.sum() < 6:
            continue
        pa = float(onp.sum(onp.abs(A[m]) ** 2)); pb = float(onp.sum(onp.abs(B[m]) ** 2))
        cx = float(onp.sum((A[m] * onp.conj(B[m])).real))
        out.append([float(0.5 * (edges[i] + edges[i + 1])),
                    float(cx / onp.sqrt(max(pa * pb, 1e-300))),
                    float(onp.sqrt(pa / max(pb, 1e-300)))])
    return out


def main():
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOX, cosmo=hc.QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables()).cosmo
    print(f"=== chunked-gradient fidelity vs k, global {RES_G}^3 / {BOX:.0f} Mpc ===")
    print(f"    cores {N_CHUNK}^3 of {NC*DX:.0f} Mpc   k_F(box)={K_F:.5f}   "
          f"k_F(core)={K_CHUNK:.5f} h/Mpc", flush=True)

    dL_true = onp.load(CACHE / f"dL_true_{RES_G}.npy")
    dL = jnp.asarray(dL_true * (0.05 / onp.std(dL_true)))

    fwd_g = make_forward(RES_G, BOX, cosmo, N_P)
    t0 = time.time()
    data = jax.jit(fwd_g)(dL)
    rng = onp.random.default_rng(3)
    sigma = 0.10 * float(jnp.std(data))
    data = data + jnp.asarray(sigma * rng.normal(size=(RES_G,) * 3))
    print(f"    data built monolithically in {time.time()-t0:.1f}s", flush=True)

    # evaluate the gradient AWAY from the truth, where a real chain sits
    rng2 = onp.random.default_rng(17)
    dL_eval = dL + jnp.asarray(0.3 * float(jnp.std(dL)) * rng2.normal(size=(RES_G,) * 3))

    def loss_mono(d):
        return 0.5 * jnp.sum((fwd_g(d) - data) ** 2) / sigma ** 2

    t0 = time.time()
    g_mono = jax.jit(jax.grad(loss_mono))(dL_eval)
    jax.block_until_ready(g_mono)
    print(f"    monolithic gradient {time.time()-t0:.1f}s", flush=True)
    G = onp.fft.rfftn(onp.asarray(g_mono))
    kmag = kmag_of(RES_G, BOX)
    edges = onp.concatenate([[K_F * 0.9], onp.geomspace(K_F * 1.6, onp.pi * RES_G / BOX / 4, 11)])

    rows = {}
    for buf in BUFS:
        NL = NC + 2 * buf
        BOX_L = NL * DX
        fwd_l = make_forward(NL, BOX_L, cosmo, N_P)

        def chunk_loss(dL_patch, data_core):
            core = fwd_l(dL_patch)[buf:buf + NC, buf:buf + NC, buf:buf + NC]
            return 0.5 * jnp.sum((core - data_core) ** 2) / sigma ** 2

        vg = jax.jit(jax.value_and_grad(chunk_loss))
        g_ch = jnp.zeros((RES_G,) * 3)
        t0 = time.time()
        for a in range(N_CHUNK):
            for b in range(N_CHUNK):
                for c in range(N_CHUNK):
                    o = (a * NC, b * NC, c * NC)
                    ii = jnp.arange(o[0] - buf, o[0] - buf + NL) % RES_G
                    jj = jnp.arange(o[1] - buf, o[1] - buf + NL) % RES_G
                    kk = jnp.arange(o[2] - buf, o[2] - buf + NL) % RES_G
                    patch = dL_eval[ii][:, jj][:, :, kk]
                    core = jax.lax.dynamic_slice(data, o, (NC, NC, NC))
                    _f, gi = vg(patch, core)
                    I, J, K = jnp.meshgrid(ii, jj, kk, indexing="ij")
                    g_ch = g_ch.at[I, J, K].add(gi)
                    del patch, core, gi
        jax.block_until_ready(g_ch)
        tbl = kbin(onp.fft.rfftn(onp.asarray(g_ch)), G, kmag, edges)
        rows[buf] = dict(buf=buf, patch=NL, box_l=BOX_L, wall=time.time() - t0, table=tbl)
        print(f"    buf={buf:3d} ({NL}^3 patch, {BOX_L:.0f} Mpc, {time.time()-t0:.0f}s)",
              flush=True)
        print(f"        k      r(g_chunk, g_mono)   |g_chunk|/|g_mono|", flush=True)
        for k, r, amp in tbl:
            tag = "  <- super-chunk" if k < K_CHUNK else ""
            print(f"      {k:.5f}     {r:+.4f}            {amp:.4f}{tag}", flush=True)
        del fwd_l, vg, g_ch
        gc.collect()

    with open(OUT / "chunk_grad_lowk.json", "w") as fh:
        json.dump(dict(res=RES_G, n_chunk=N_CHUNK ** 3, k_f_box=K_F, k_f_core=K_CHUNK,
                       n_p=N_P, results=list(rows.values())), fh, indent=1)
    print(f"\n    wrote {OUT/'chunk_grad_lowk.json'}", flush=True)


if __name__ == "__main__":
    main()
