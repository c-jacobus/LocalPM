"""The N_steps / k_max anneal, run on the OPEN-BOUNDARY chunked forward.

WHY THIS EXISTS. `chunk_infer_anneal.py` has the anneal (rungs of `N_P` with the band slaved,
`k_max(s) = k_final * s / N_max`) but evolves each patch as a buffered-PERIODIC box; measured
here, its chunk faces carry a `7-8x` seam because each chunk's boundary sees its own opposite face
rather than its neighbour (PHASE_RESULTS.md sec 22). `chunk_infer_openbc.py` has the right
forward -- `hyppm.chunked.run_chunk`, open Dirichlet boundaries, 2LPT ghosts on a decimated mesh,
particle-inflow BC -- but only a single fixed `(N_P, k_max)`. Neither alone can answer whether the
anneal helps at production scale on the architecture this project is actually about.

This module takes the forward from the second and the schedule from the first. It reuses
`chunk_infer_openbc`'s constants and helpers directly rather than copying them, so there is one
definition of the open-BC geometry, not two that can drift.

TWO DIFFERENCES FROM `chunk_infer_openbc.py`, both required by the anneal:

  * `_core_np` takes `n_p` as an argument instead of reading the module global, so one rung's
    forward is a different function from another's rather than a mutated global.
  * the likelihood is BAND-LIMITED ON THE ASSEMBLED GLOBAL RESIDUAL,
    `-2 lnL = ||F_kmax(M(delta_L) - d)||^2 / sigma^2`, not a sum of per-chunk real-space chi^2.
    The anneal's whole mechanism is moving `k_max`, and a per-chunk unfiltered chi^2 has no
    `k_max` to move. This costs a second sweep per evaluation (assemble forward, then push the
    cotangent back through each chunk) -- the same two-sweep structure `chunk_infer_anneal.py`
    uses.

`run_chunk` IS jit-traceable now, including with the particle-inflow BC active
(`tests/test_v_run_chunk_jit.py::test_v3`, bit-identical to eager). That was the documented
blocker on `chunk_infer_openbc.py`'s own parallel sweep and it was removed by adding `schedule=`;
the chunks are still spread across devices by committing each one's inputs to its own device,
which needs no identical-shape constraint and so tolerates the per-chunk geometry that `pmap`
would not.

    CO_RES=256 CO_BUF=12 CA_RUNGS=1,2,4,8 CA_ITERS=10,10,10,30 python3 chunk_infer_openbc_anneal.py
    CO_RES=256 CO_BUF=12 CA_RUNGS=8       CA_ITERS=60          python3 chunk_infer_openbc_anneal.py
"""
import gc
import json
import os
import time

import numpy as onp
import jax
import jax.numpy as jnp

import chunk_infer_openbc as CO
from hyppm import bullfrog, chunked, calibration as cal
from hyppm.inference import heft_common as hc
from discodj import DiscoDJ
from hyppm.paint_gather import scatter_multi_scan

BOX, RES_G, NC, NL, BUF, DX = CO.BOX, CO.RES_G, CO.NC, CO.NL, CO.BUF, CO.DX
BOX_L, RES_GH, DX_GH = CO.BOX_L, CO.RES_GH, CO.DX_GH
A_INI, CS, SHELL, WS0 = CO.A_INI, CO.CS, CO.SHELL, CO.WS0
CHUNK_LOCAL = CO.CHUNK_LOCAL

RUNGS = [int(v) for v in os.environ.get("CA_RUNGS", "1,2,4,8").split(",")]
ITERS = [int(v) for v in os.environ.get("CA_ITERS", "10,10,10,30").split(",")]
N_MAX = int(os.environ.get("CA_NMAX", max(RUNGS)))
K_FINAL = float(os.environ.get("CA_KMAX", CO.K_MAX))
TAPER = float(os.environ.get("CA_TAPER", 0.15))
SIGMA_IC = float(os.environ.get("CA_SIGMA_IC", 0))
TAG = os.environ.get("CA_TAG", "obc_anneal" if len(RUNGS) > 1 else "obc_control")
OUT = CO.OUT
# tag-specific, or an anneal run and its control would overwrite each other's frames
FRAMES = OUT / f"chunk_infer_{TAG}_frames"
FRAMES.mkdir(parents=True, exist_ok=True)
assert len(RUNGS) == len(ITERS), "one iteration budget per rung"


def band_filter(kmag, k_max):
    lo, hi = k_max, k_max * (1.0 + TAPER)
    t = onp.clip((kmag - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
    return jnp.asarray(1.0 - t * t * (3.0 - 2.0 * t))


def _core_np(cosmo, origin, q_loc, q_gh, psi1_patch, W_patch, gp_ghost, n_p, schedule):
    """One chunk's open-BC core density at step count `n_p`. Mirrors `chunk_infer_openbc._core`,
    with `n_p`/`schedule` as arguments so each rung gets its own function."""
    lo_x, lo_y, lo_z = (o - BUF for o in origin)
    n = NL ** 3
    x, _a, _b, _c = chunked.run_chunk(
        cosmo, q_loc, psi1_patch.reshape(-1, 3), jnp.zeros((n, 3)),
        q_gh, gp_ghost.reshape(-1, 3), jnp.zeros((RES_GH ** 3, 3)),
        NL, BOX_L, DX, RES_GH, BOX, DX_GH,
        lo_x, lo_x + NL, lo_y, lo_y + NL, lo_z, lo_z + NL,
        A_INI, 1.0, n_p, cs=CS, shell_width=SHELL,
        chunk_size_local=CHUNK_LOCAL, chunk_size_ghost=None, n_chunks_ghost=1,
        apply_correction=CO.APPLY_CORR, correction_coeffs=CO.CORR,
        warmstart_step0=WS0, warmstart_per_step=0, use_checkpoint=True, schedule=schedule)
    mesh = scatter_multi_scan(x, W_patch.reshape(-1, 1), NL, BOX_L, CHUNK_LOCAL)[0]
    return (mesh / (n / NL ** 3))[BUF:BUF + NC, BUF:BUF + NC, BUF:BUF + NC]


def main():
    t_all = time.time()
    devs = jax.local_devices()
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOX, cosmo=hc.QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables()).cosmo
    print(f"=== open-BC chunked MAP [{TAG}]: {RES_G}^3 / {BOX:.0f} Mpc, "
          f"{CO.N_CHUNK**3} cores of {NC*DX:.0f} Mpc (+{BUF} buf = {BUF*DX:.0f} Mpc -> {NL}^3), "
          f"{len(devs)} GPUs, ghost factor {CO.GF}, inflow shell {SHELL} ===", flush=True)
    print(f"    rungs N_P={RUNGS}  iters={ITERS}  k_final={K_FINAL:.4f}  "
          f"k_max(s)=k_final*s/{N_MAX}", flush=True)

    _d = onp.load(CO.CACHE / f"dL_true_{RES_G}.npy")
    _s0 = float(onp.std(_d))
    scale = (SIGMA_IC / _s0) if SIGMA_IC > 0 else 1.0
    _d_host = _d * scale
    del _d
    print(f"    IC amplitude: cached std={_s0:.4f}, scale={scale:.4g} -> std={_s0*scale:.4f}"
          + ("  (TRUE amplitude)" if SIGMA_IC <= 0 else "  (RESCALED -- near-linear mock)"),
          flush=True)
    import whitened_fourier_coords as wfc
    _ptp = CO.CACHE / f"p_target_{RES_G}_{int(BOX)}.npy"
    if _ptp.exists():
        _p_tgt = onp.load(_ptp)
    else:
        _pt, _w = wfc.build_p_target_grid(RES_G, BOX)
        _p_tgt = onp.asarray(_pt)
        for _b in (_pt, _w):
            try:
                _b.delete()
            except Exception:
                pass
        del _pt, _w
        onp.save(_ptp, _p_tgt)
    cal.assert_linear_amplitude(_d_host, BOX, hc.QUIJOTE_COSMO_KWARGS["sigma8"],
                                label="truth delta_L", raise_on_fail=False, p_target_grid=_p_tgt)
    cal.report_band_amplitude(_d_host, _p_tgt, BOX, k_max=K_FINAL, label="truth delta_L")
    dL_true = jnp.asarray(_d_host)
    del _d_host

    s2d, d2s, _lp = wfc.build_whitening(RES_G, BOX)
    origins = CO.chunk_origins()
    q_loc, q_gh = CO.q_local_flat(), CO.q_ghost_flat()
    scheds = {s_: bullfrog.resolve(cosmo, A_INI, 1.0, s_, DX, CS)
              for s_ in sorted(set(RUNGS + [N_MAX]))}

    def core_of(o, n_p):
        return lambda p, w, g: _core_np(cosmo, o, q_loc, q_gh, p, w, g, n_p, scheds[n_p])

    # ---- mock at the PRODUCTION step count, same open-BC forward the fit uses
    t0 = time.time()
    P_t, W_t, G_t = CO.global_pieces(dL_true)
    model_clean = onp.zeros((RES_G,) * 3)
    for i, o in enumerate(origins):
        m = onp.asarray(core_of(o, N_MAX)(CO.extract(P_t, o), CO.extract(W_t, o), G_t))
        model_clean[o[0]:o[0] + NC, o[1]:o[1] + NC, o[2]:o[2] + NC] = m
        del m
        print(f"    mock core {i+1}/{len(origins)} ({time.time()-t0:.0f}s)", flush=True)
    del P_t, W_t, G_t
    gc.collect()
    rng = onp.random.default_rng(3)
    sigma = CO.NOISE_FRAC * float(onp.std(model_clean))
    data_j = jnp.asarray(model_clean + sigma * rng.normal(size=(RES_G,) * 3))
    print(f"    mock built in {time.time()-t0:.1f}s  sigma={sigma:.5g}", flush=True)
    cal.assert_evolved_is_nonlinear(model_clean, label="mock at z=0", raise_on_fail=False,
                                    p_target_grid=_p_tgt, boxsize=BOX)

    kmag_g = CO.kmag_of(RES_G, BOX)
    kedges = onp.linspace(kmag_g[kmag_g > 0].min(), K_FINAL, 13)
    kc = 0.5 * (kedges[1:] + kedges[:-1])
    B_true = onp.fft.rfftn(onp.asarray(dL_true) - float(jnp.mean(dL_true)))

    def diagnostics(dL):
        A = onp.fft.rfftn(onp.asarray(dL) - float(jnp.mean(dL)))
        r, pr = [], []
        for i in range(len(kc)):
            m = (kmag_g >= kedges[i]) & (kmag_g < kedges[i + 1])
            pa = float(onp.sum(onp.abs(A[m]) ** 2)); pb = float(onp.sum(onp.abs(B_true[m]) ** 2))
            cx = float(onp.sum((A[m] * onp.conj(B_true[m])).real))
            r.append(float(cx / onp.sqrt(max(pa * pb, 1e-300))))
            pr.append(float(pa / max(pb, 1e-300)))
        return onp.array(r), onp.array(pr)

    def make_evaluator(n_p, k_max):
        F = band_filter(kmag_g, k_max)
        fwds = [jax.jit(core_of(o, n_p)) for o in origins]
        dots = [jax.jit(jax.grad(lambda p, w, g, c, f=core_of(o, n_p):
                                 jnp.sum(f(p, w, g) * c), argnums=(0, 1, 2)))
                for o in origins]

        def assemble(P, W, G):
            M = jnp.zeros((RES_G,) * 3)
            pend = []
            for i, o in enumerate(origins):
                dev = devs[i % len(devs)]
                pend.append((o, fwds[i](jax.device_put(CO.extract(P, o), dev),
                                        jax.device_put(CO.extract(W, o), dev),
                                        jax.device_put(G, dev))))
            for o, out in pend:
                M = jax.lax.dynamic_update_slice(M, jax.device_put(out, devs[0]),
                                                 (o[0], o[1], o[2]))
            return M

        def loss_and_cot(M):
            R = M - data_j
            Rf = jnp.fft.irfftn(F * jnp.fft.rfftn(R), s=(RES_G,) * 3)
            loss = 0.5 * float(jnp.sum(Rf ** 2)) / sigma ** 2
            cot = jnp.fft.irfftn(F * jnp.fft.rfftn(Rf), s=(RES_G,) * 3) / sigma ** 2
            return loss, cot

        def value(s):
            dL = s2d(s)
            lo, _ = loss_and_cot(assemble(*CO.global_pieces(dL)))
            return lo + 0.5 * float(jnp.sum((s - jnp.mean(s)) ** 2))

        def value_grad(s):
            dL = s2d(s)
            (P, W, G), vjp_pieces = jax.vjp(CO.global_pieces, dL)
            lo, cot = loss_and_cot(assemble(P, W, G))
            Pbar = jnp.zeros_like(P); Wbar = jnp.zeros_like(W); Gbar = jnp.zeros_like(G)
            pend = []
            for i, o in enumerate(origins):
                dev = devs[i % len(devs)]
                c = jax.device_put(jax.lax.dynamic_slice(cot, (o[0], o[1], o[2]),
                                                         (NC, NC, NC)), dev)
                pend.append((o, dots[i](jax.device_put(CO.extract(P, o), dev),
                                        jax.device_put(CO.extract(W, o), dev),
                                        jax.device_put(G, dev), c)))
            for o, (gp, gw, gg) in pend:
                ii, jj, kk = CO.patch_index(o)
                I, J, K = onp.meshgrid(ii, jj, kk, indexing="ij")
                I, J, K = jnp.asarray(I), jnp.asarray(J), jnp.asarray(K)
                Pbar = Pbar.at[I, J, K].add(jax.device_put(gp, devs[0]))
                Wbar = Wbar.at[I, J, K].add(jax.device_put(gw, devs[0]))
                Gbar = Gbar + jax.device_put(gg, devs[0])
            del pend
            g_dL = vjp_pieces((Pbar, Wbar, Gbar))[0]
            del Pbar, Wbar, Gbar, vjp_pieces
            _, vjp_s = jax.vjp(s2d, s)
            prior = 0.5 * float(jnp.sum((s - jnp.mean(s)) ** 2))
            return lo + prior, vjp_s(g_dL)[0] + (s - jnp.mean(s))

        return value, value_grad

    s = jnp.zeros((RES_G,) * 3)
    hist, it_global = [], 0
    zc = RES_G // 2
    onp.save(FRAMES / "truth_slice.npy", onp.asarray(dL_true)[:, :, zc])
    f = g = d = None
    for rung, (n_p, n_it) in enumerate(zip(RUNGS, ITERS)):
        k_max = K_FINAL * n_p / N_MAX
        value, value_grad = make_evaluator(n_p, k_max)
        print(f"\n    --- rung {rung}: N_P={n_p}, k_max={k_max:.4f} ({n_it} iterations) ---",
              flush=True)
        f, g = value_grad(s)
        d = -g
        gg = float(jnp.vdot(g, g))
        lr = 0.1 * onp.sqrt(s.size) / (onp.sqrt(gg) + 1e-30)
        for _ in range(n_it):
            t_it = time.time()
            for _try in range(10):
                st = s + lr * d
                ft = value(st)
                if ft < f:
                    _f2, gt = value_grad(st)
                    beta = max(0.0, float(jnp.vdot(gt, gt - g)) / max(gg, 1e-300))
                    gg = float(jnp.vdot(gt, gt))
                    d = -gt + beta * d
                    if float(jnp.vdot(d, -gt)) <= 0:
                        d = -gt
                    s, f, g = st, ft, gt
                    lr *= 1.7
                    break
                lr *= 0.35
            dL_now = s2d(s)
            r, pr = diagnostics(dL_now)
            rW = onp.ones_like(r)
            eta = r / onp.maximum(rW, 1e-12)
            hist.append(dict(it=it_global, rung=rung, n_p=n_p, k_max=float(k_max),
                             loss=float(f), k=kc.tolist(), r=r.tolist(), eta=eta.tolist(),
                             wall=time.time() - t_it))
            onp.save(FRAMES / f"slice_{it_global:03d}.npy", onp.asarray(dL_now)[:, :, zc])
            inb = kc <= k_max
            print(f"    it {it_global:3d} [s={n_p}] loss={f:.6e}  "
                  f"r: min(in band)={r[inb].min():+.4f}  min(k<{K_FINAL})={r.min():+.4f}"
                  f"  ({time.time()-t_it:.0f}s)", flush=True)
            it_global += 1
    onp.save(FRAMES / "dL_final.npy", onp.asarray(s2d(s)).astype(onp.float32))
    onp.save(FRAMES / "dL_true.npy", onp.asarray(dL_true).astype(onp.float32))
    with open(CO.OUT / f"chunk_infer_{TAG}.json", "w") as fh:
        json.dump(dict(tag=TAG, res=RES_G, rungs=RUNGS, iters=ITERS, k_final=K_FINAL,
                       sigma=sigma, history=hist), fh, indent=1)
    print(f"\n    final loss = {f:.6e}   total {time.time()-t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
