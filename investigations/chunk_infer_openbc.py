"""Domain-decomposed MAP with OPEN boundaries and 2LPT ghosts -- `hyppm.chunked.run_chunk`
wired into the inference loop, replacing `chunk_infer_parallel.py`'s buffered-PERIODIC patches.

WHY. `chunk_infer_parallel.py` states its own approximation up front: each chunk is run as a
buffered PERIODIC sub-box, so "the patch is missing the super-box tidal field at its own
fundamental mode." Two independent measurements then found exactly that failure:

  * `chunk_grad_lowk.py`: the chunked gradient's correlation with the monolithic one collapses to
    `r = 0.31-0.70` at super-chunk scales, with amplitude `2-4x` TOO LARGE;
  * the `eta(k)` gate: `eta = 1.0000` everywhere above the lowest shell -- the pipeline is AT the
    Wiener bound -- and `eta = 0.7361` AT the box fundamental, where `r_W = 1.0000` says the data
    contains the mode perfectly, so the shortfall is the pipeline's.

A periodic patch cannot represent a mode longer than the patch: such a mode is a near-linear ramp
inside the patch, and a periodic box has no linear ramp. No buffer width fixes that, because the
patch is still periodic, just bigger. `hyppm.chunked.run_chunk` is the project's own answer --
open (non-periodic) Dirichlet boundaries whose ghost faces are sourced from a 2LPT solve on the
WHOLE box, plus a particle-inflow BC. A linear ramp IS representable there.

THE STRUCTURAL CHANGE, and it is the point. In the periodic version each chunk's forward depends
ONLY on its own patch of the global field, so `d chi2_chunk / d delta_L` is supported on that
patch and is blind to anything longer. Here each chunk's forward depends on the whole box through
the ghost channel, so every chunk contributes a gradient to every global mode. Concretely, three
global quantities are computed once per evaluation and differentiated through:

    psi1_glob = fft_2lpt_psi1(delta_L, BOX)     the TRUE global Zel'dovich displacement; each
                                                chunk's particles get their own slice of it, so
                                                they carry super-chunk displacement (the periodic
                                                version recomputed 2LPT inside each patch, which
                                                is where the super-chunk content was lost)
    W_glob    = sum_c b_c O_c(delta_L)          the HEFT weight, built on the global box so the
                                                operators' own filter is not patch-periodic either
    gp_ghost  = fft_2lpt_psi1(trunc(delta_L))   the ghost channel, on a factor-`GF` decimated mesh
                                                (this project's validated ghost-mesh decoupling)

`jax.vjp` on that triple assembles every chunk's cotangent back onto the global field in one
place, so the ghost path's gradient is summed across chunks rather than dropped.

CONTROLLED COMPARISON. The mock is generated with the SAME open-BC chunked forward, exactly as
`chunk_infer_parallel.py` generates its mock with its own periodic forward. So the truth is a
stationary point of the noiseless loss in both cases and the only thing that differs between the
two experiments is the boundary condition -- which is what isolates the mechanism.

Usage: CO_RES=256 CO_BUF=32 CO_NP=8 CO_ITERS=16 python3 chunk_infer_openbc.py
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
from hyppm import calibration as cal
from hyppm import chunked, forcesplit
from hyppm.paint_gather import scatter_multi_scan
from hyppm.inference.heft_operators_jax import build_operators_jax, OPERATOR_NAMES
from hyppm.ic.local_2lpt import fft_2lpt_psi1
from discodj import DiscoDJ

BOX = float(os.environ.get("CO_BOX", 1000.0))   # 2000 for the 2 Gpc/h tiling; the cache
                                               # key `p_target_{RES}_{BOX}` carries it, but
                                               # `dL_true_{RES}` does NOT -- a truth field
                                               # built for a different box at the same RES
                                               # would be silently reused. Name the 2 Gpc
                                               # fields at a RES no 1 Gpc run uses (768).
RES_G = int(os.environ.get("CO_RES", 256))
N_CHUNK = int(os.environ.get("CO_NCHUNK", 2))   # chunks per axis; 2 -> 8 chunks. Raising it
                                               # shrinks each core but RAISES total work: the
                                               # buffer is a fixed PHYSICAL width, so its
                                               # overhead ((NC+2 BUF)/NC)^3 grows as NC falls.
BUF = int(os.environ.get("CO_BUF", 32))
N_P = int(os.environ.get("CO_NP", 8))
ITERS = int(os.environ.get("CO_ITERS", 16))
GF = int(os.environ.get("CO_GHOST_FACTOR", 2))        # ghost-mesh decimation
SHELL = int(os.environ.get("CO_SHELL", 10))           # particle-inflow BC shell, cells
WS0 = int(os.environ.get("CO_WARMSTART0", 1000))      # step-0 open-BC relaxation
# `chunk_infer_parallel.py` does NOT apply the composite-ratio correction, so the default here
# is OFF too: the controlled comparison needs the boundary condition to be the only difference.
APPLY_CORR = bool(int(os.environ.get("CO_CORRECTION", "0")))
# "cg" (Polak-Ribiere+) is the project default after the optimizer study: line-searched
# steepest descent leaves the lowest shell oscillating for tens of iterations.
OPT = os.environ.get("CO_OPT", "cg")
SIGMA_IC = float(os.environ.get("CO_SIGMA_IC", 0))   # 0 = the field's TRUE amplitude
NOISE_FRAC = 0.10
A_INI = hc.A_INI
CS = 1.0
BIAS = dict(O_1=1.0, O_delta=0.8, O_delta2=0.3, O_s2=0.2, O_lap=0.1)
CACHE = Path(hc.CACHE_DIR) / "chunk_infer"
CACHE.mkdir(parents=True, exist_ok=True)
OUT = Path(os.environ.get("HYPPM_OUT", "../results"))
FRAMES = OUT / "chunk_infer_openbc_frames"
FRAMES.mkdir(parents=True, exist_ok=True)

NC = RES_G // N_CHUNK
NL = NC + 2 * BUF
DX = BOX / RES_G
BOX_L = NL * DX
RES_GH = RES_G // GF
DX_GH = BOX / RES_GH
K_MAX = onp.pi * RES_G / BOX / 4.0


def truth_path():
    """Cache path for the truth field, KEYED ON BOX AS WELL AS RES.

    `dL_true_{RES}.npy` (no box) is ambiguous: `dL_true_512.npy` is Quijote's 1 Gpc field, and a
    2 Gpc run at RES=512 would load it silently and be wrong in a way no ratio-based diagnostic
    could see -- the READ FIRST failure mode in a new costume. 1 Gpc keeps the historical name so
    every existing run and cache stays valid; any other box gets an explicit suffix.
    """
    if int(BOX) == 1000:
        return CACHE / f"dL_true_{RES_G}.npy"
    return CACHE / f"dL_true_{RES_G}_{int(BOX)}.npy"
LAM_FILT = onp.pi / (2 * DX)
# scatter/gather particle batch. MUST exactly divide NL**3 (CLAUDE.md, RES_SUB_CORE=512
# capacity work) -- `NL**3 // 16` happens to at NL=180 but NOT at e.g. NL=462. `NL**2`
# divides by construction at any NL, and a smaller batch lowers the scatter/gather peak
# without changing the result (chunking is a sequential scan into the same mesh).
CHUNK_LOCAL = int(os.environ.get("CO_CHUNK_LOCAL", 0)) or NL ** 2
# resolved ONCE, outside every trace -- `refit_composite_ratio` cannot run under `jax.jit`
CORR = None
DEVS = None


def kmag_of(res, boxsize):
    kf = 2 * onp.pi / boxsize
    kx = onp.fft.fftfreq(res, d=1.0 / res) * kf
    kz = onp.fft.rfftfreq(res, d=1.0 / res) * kf
    return onp.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + kz[None, None, :] ** 2)


def fourier_truncate(f, res_c):
    """Exact frequency-domain decimation `RES_G -> res_c`, differentiable and norm-preserving.

    The same construction `chunk_infer_parallel.py` uses to bring Quijote's own 512^3 field down
    to the working resolution; reused here for the ghost mesh so the ghost channel sees the
    global field's long modes without any real-space averaging kernel of its own.
    """
    fk = jnp.fft.rfftn(f)
    h = res_c // 2
    top = jnp.concatenate([fk[:h, :, :h + 1], fk[-h:, :, :h + 1]], axis=0)
    out = jnp.concatenate([top[:, :h, :], top[:, -h:, :]], axis=1)
    return jnp.fft.irfftn(out * (res_c / f.shape[0]) ** 3, s=(res_c,) * 3)


def chunk_origins():
    return [(a * NC, b * NC, c * NC)
            for a in range(N_CHUNK) for b in range(N_CHUNK) for c in range(N_CHUNK)]


def patch_index(origin):
    i = onp.arange(origin[0] - BUF, origin[0] - BUF + NL) % RES_G
    j = onp.arange(origin[1] - BUF, origin[1] - BUF + NL) % RES_G
    k = onp.arange(origin[2] - BUF, origin[2] - BUF + NL) % RES_G
    return i, j, k


def extract(gfield, origin):
    """One chunk's patch (wraparound-safe). Works on a HOST array too, and stays on the host if
    given one -- at RES=512 the global fields are 1-3 GiB each and keeping them off the device
    that also runs a chunk is what makes the 2 Gpc geometry fit at all."""
    i, j, k = patch_index(origin)
    if isinstance(gfield, onp.ndarray):
        return gfield[i][:, j][:, :, k]
    return gfield[jnp.asarray(i)][:, jnp.asarray(j)][:, :, jnp.asarray(k)]


def q_local_flat():
    c = jnp.arange(NL, dtype=jnp.float64) * DX
    return jnp.stack(jnp.meshgrid(c, c, c, indexing="ij"), axis=-1).reshape(-1, 3)


def q_ghost_flat():
    c = jnp.arange(RES_GH, dtype=jnp.float64) * DX_GH
    return jnp.stack(jnp.meshgrid(c, c, c, indexing="ij"), axis=-1).reshape(-1, 3)


def build_chunk_fn(cosmo, origin, q_loc, q_gh, sigma):
    """`(psi1_patch, W_patch, gp_ghost, data_core) -> chi^2`, differentiable in the first three."""
    lo_x, lo_y, lo_z = (o - BUF for o in origin)
    n = NL ** 3

    def chi2(psi1_patch, W_patch, gp_ghost, data_core):
        x, _a, _b, _c = chunked.run_chunk(
            cosmo, q_loc, psi1_patch.reshape(-1, 3), jnp.zeros((n, 3)),
            q_gh, gp_ghost.reshape(-1, 3), jnp.zeros((RES_GH ** 3, 3)),
            NL, BOX_L, DX, RES_GH, BOX, DX_GH,
            lo_x, lo_x + NL, lo_y, lo_y + NL, lo_z, lo_z + NL,
            A_INI, 1.0, N_P, cs=CS, shell_width=SHELL,
            chunk_size_local=CHUNK_LOCAL, chunk_size_ghost=None, n_chunks_ghost=1,
            apply_correction=APPLY_CORR, correction_coeffs=CORR,
            warmstart_step0=WS0, warmstart_per_step=0, use_checkpoint=True)
        mesh = scatter_multi_scan(x, W_patch.reshape(-1, 1), NL, BOX_L, CHUNK_LOCAL)[0]
        core = (mesh / (n / NL ** 3))[BUF:BUF + NC, BUF:BUF + NC, BUF:BUF + NC]
        return 0.5 * jnp.sum((core - data_core) ** 2) / sigma ** 2

    return chi2


def global_pieces(dL):
    """The three quantities every chunk reads, all differentiable functions of the global field."""
    psi1 = fft_2lpt_psi1(dL, BOX)
    ops = build_operators_jax(dL, BOX, LAM_FILT)
    W = sum(BIAS[nm] * ops[nm] for nm in OPERATOR_NAMES)
    gp_gh = fft_2lpt_psi1(fourier_truncate(dL, RES_GH), BOX)
    return psi1, W, gp_gh


def main():
    global CORR, DEVS
    DEVS = jax.devices()
    if APPLY_CORR:
        from hyppm import kernelsplit
        CORR = tuple(float(v) for v in kernelsplit.refit_composite_ratio(NL, BOX_L))
        print(f"    composite-ratio coeffs (resolved outside the trace): {CORR}", flush=True)
    t_all = time.time()
    ndev = jax.local_device_count()
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOX, cosmo=hc.QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables()).cosmo
    print(f"=== OPEN-BC chunked MAP: {RES_G}^3 / {BOX:.0f} Mpc, {N_CHUNK**3} cores of "
          f"{NC*DX:.0f} Mpc (+{BUF} buf -> {NL}^3), ghost {RES_GH}^3 (GF={GF}), "
          f"{ndev} GPUs ===", flush=True)
    print(f"    N_P={N_P}  shell={SHELL}  warmstart0={WS0}  k_max={K_MAX:.4f}", flush=True)

    _d = onp.load(truth_path())
    _s0 = float(onp.std(_d))
    _scale = (SIGMA_IC / _s0) if SIGMA_IC > 0 else 1.0
    _d_host = _d * _scale
    del _d
    print(f"    IC amplitude: cached std={_s0:.4f}, scale={_scale:.4g} -> "
          f"std={_s0*_scale:.4f}" + ("  (TRUE amplitude)" if SIGMA_IC <= 0 else
          f"  (rescaled DOWN by {1/_scale:.1f}x -- near-linear mock)"), flush=True)
    # This file carried `* (0.05 / std)` -- THE `37.8x` rescale of CLAUDE.md's READ FIRST
    # section -- until it was found still here. The absolute checks below are what makes that
    # impossible to reintroduce silently; they run on the HOST array, before the device
    # transfer, so they add nothing to device residency.
    import whitened_fourier_coords as wfc
    _ptp = CACHE / f"p_target_{RES_G}_{int(BOX)}.npy"
    if _ptp.exists():
        _p_tgt = onp.load(_ptp)
    else:
        _pt_dev, _w_dev = wfc.build_p_target_grid(RES_G, BOX)
        _p_tgt = onp.asarray(_pt_dev)
        for _b in (_pt_dev, _w_dev):
            try:
                _b.delete()
            except Exception:
                pass
        del _pt_dev, _w_dev
        onp.save(_ptp, _p_tgt)
    cal.assert_linear_amplitude(_d_host, BOX, hc.QUIJOTE_COSMO_KWARGS["sigma8"],
                                label="truth delta_L", raise_on_fail=False,
                                p_target_grid=_p_tgt)
    cal.report_band_amplitude(_d_host, _p_tgt, BOX, k_max=K_MAX, label="truth delta_L")
    dL_true = jnp.asarray(_d_host)
    del _d_host

    s2d, d2s, _lp = wfc.build_whitening(RES_G, BOX)

    origins = chunk_origins()
    q_loc, q_gh = q_local_flat(), q_ghost_flat()
    # ---- mock, built with the SAME open-BC chunked forward
    t0 = time.time()
    P_true, W_true, G_true = global_pieces(dL_true)
    model_clean = onp.zeros((RES_G,) * 3)
    for idx, o in enumerate(origins):
        core_fn = lambda p, w, g, oo=o: _core(cosmo, oo, q_loc, q_gh, p, w, g)
        m = onp.asarray(core_fn(extract(P_true, o), extract(W_true, o), G_true))
        model_clean[o[0]:o[0] + NC, o[1]:o[1] + NC, o[2]:o[2] + NC] = m
        del m
        print(f"    mock core {idx+1}/8 ({time.time()-t0:.0f}s)", flush=True)
    rng = onp.random.default_rng(3)
    sigma = NOISE_FRAC * float(onp.std(model_clean))
    noise = sigma * rng.normal(size=(RES_G,) * 3)
    data = model_clean + noise
    data_j = jnp.asarray(data)
    print(f"    mock built in {time.time()-t0:.1f}s  sigma={sigma:.5g}", flush=True)

    # NOT `jax.jit`-wrapped, deliberately, and this is a real limitation of `run_chunk` worth
    # recording: under an active `jax.jit` trace EVERY jnp op yields a tracer even on concrete
    # inputs, and `run_chunk` calls `driver.bullfrog_schedule` (which does `onp.asarray` on a
    # jnp result) and `driver.conformal_time_increments` (whose value is then passed to `int()`)
    # internally. `jax.grad` alone is fine -- it traces only the differentiated arguments, so
    # those schedule quantities stay concrete -- which is why every prior `run_chunk` gradient in
    # this project worked. `apply_correction`'s own fit had the same problem and is now fixed via
    # `correction_coeffs`; making the SCHEDULE injectable the same way is the remaining piece.
    # Eager costs little here because all the heavy inner work is already inside `lax.scan`s.
    chi2_jit = [jax.value_and_grad(build_chunk_fn(cosmo, o, q_loc, q_gh, sigma),
                                   argnums=(0, 1, 2)) for o in origins]
    chi2_val = [build_chunk_fn(cosmo, o, q_loc, q_gh, sigma) for o in origins]

    kmag_g = kmag_of(RES_G, BOX)
    kedges = onp.linspace(kmag_g[kmag_g > 0].min(), K_MAX, 13)
    B_true = onp.fft.rfftn(onp.asarray(dL_true) - float(jnp.mean(dL_true)))
    M_clean = onp.fft.rfftn(model_clean - model_clean.mean())
    N_k = onp.fft.rfftn(noise - noise.mean())
    rW, kc = [], []
    for i in range(12):
        m_ = (kmag_g >= kedges[i]) & (kmag_g < kedges[i + 1])
        if m_.sum() < 8:
            continue
        p_L = float(onp.sum(onp.abs(B_true[m_]) ** 2))
        cx = float(onp.sum((M_clean[m_] * onp.conj(B_true[m_])).real))
        p_n = float(onp.sum(onp.abs(N_k[m_]) ** 2))
        p_sig = cx ** 2 / max(p_L, 1e-300)
        rW.append(float(onp.sqrt(p_sig / max(p_sig + p_n, 1e-300))))
        kc.append(float(0.5 * (kedges[i] + kedges[i + 1])))
    rW = onp.array(rW); kc = onp.array(kc)
    print("    Wiener bound r_W(k): " + " ".join(f"{v:.4f}" for v in rW), flush=True)

    def diagnostics(dL):
        A = onp.fft.rfftn(onp.asarray(dL) - float(jnp.mean(dL)))
        r, pr = [], []
        for i in range(12):
            m = (kmag_g >= kedges[i]) & (kmag_g < kedges[i + 1])
            if m.sum() < 8:
                continue
            pa = float(onp.sum(onp.abs(A[m]) ** 2)); pb = float(onp.sum(onp.abs(B_true[m]) ** 2))
            cx = float(onp.sum((A[m] * onp.conj(B_true[m])).real))
            r.append(float(cx / onp.sqrt(max(pa * pb, 1e-300))))
            pr.append(float(pa / max(pb, 1e-300)))
        return onp.array(r), onp.array(pr)

    def global_value(s):
        """Forward only -- the same loss `global_value_grad` returns, with no backward pass."""
        dL = s2d(s)
        P, W, G = global_pieces(dL)
        pend = []
        for idx, o in enumerate(origins):
            dev = DEVS[idx % len(DEVS)]
            core = jax.device_put(
                jax.lax.dynamic_slice(data_j, (o[0], o[1], o[2]), (NC, NC, NC)), dev)
            pend.append(chi2_val[idx](jax.device_put(extract(P, o), dev),
                                      jax.device_put(extract(W, o), dev),
                                      jax.device_put(G, dev), core))
        tot = sum(float(v) for v in pend)
        return tot + 0.5 * float(jnp.sum((s - jnp.mean(s)) ** 2))

    def global_value_grad(s):
        dL = s2d(s)
        (P, W, G), vjp_pieces = jax.vjp(global_pieces, dL)
        Pbar = jnp.zeros_like(P); Wbar = jnp.zeros_like(W); Gbar = jnp.zeros_like(G)
        tot = 0.0
        # The per-chunk work cannot be `pmap`ped (see the note on `chi2_jit` above: `run_chunk`
        # is not jit-traceable), so the chunks are spread across devices by COMMITTING each
        # chunk's inputs to its own device and deferring every `float()`/host read to the end --
        # JAX dispatches eagerly and asynchronously, so the 8 chunks overlap across the node's
        # GPUs instead of running strictly one after another.
        pend = []
        for idx, o in enumerate(origins):
            dev = DEVS[idx % len(DEVS)]
            core = jax.device_put(
                jax.lax.dynamic_slice(data_j, (o[0], o[1], o[2]), (NC, NC, NC)), dev)
            pend.append((o, chi2_jit[idx](jax.device_put(extract(P, o), dev),
                                          jax.device_put(extract(W, o), dev),
                                          jax.device_put(G, dev), core)))
        for o, (f_i, (gp, gw, gg)) in pend:
            tot += float(f_i)
            i, j, k = patch_index(o)
            I, J, K = onp.meshgrid(i, j, k, indexing="ij")
            I, J, K = jnp.asarray(I), jnp.asarray(J), jnp.asarray(K)
            Pbar = Pbar.at[I, J, K].add(jax.device_put(gp, DEVS[0]))
            Wbar = Wbar.at[I, J, K].add(jax.device_put(gw, DEVS[0]))
            Gbar = Gbar + jax.device_put(gg, DEVS[0])
        del pend
        g_dL = vjp_pieces((Pbar, Wbar, Gbar))[0]
        del Pbar, Wbar, Gbar, vjp_pieces
        _, vjp_s = jax.vjp(s2d, s)
        gs = vjp_s(g_dL)[0]
        prior = 0.5 * float(jnp.sum((s - jnp.mean(s)) ** 2))
        return tot + prior, gs + (s - jnp.mean(s))

    s = jnp.zeros((RES_G,) * 3)
    f, g = global_value_grad(s)
    d = -g
    gg = float(jnp.vdot(g, g))
    lr = 0.1 * onp.sqrt(s.size) / (onp.sqrt(gg) + 1e-30)
    hist = []
    zc = RES_G // 2
    onp.save(FRAMES / "truth_slice.npy", onp.asarray(dL_true)[:, :, zc])
    print(f"    it   0  loss={f:.6e}  (setup {time.time()-t_all:.0f}s)", flush=True)
    for it in range(ITERS):
        t_it = time.time()
        ok = False
        # value-ONLY trials: a rejected step should not cost a backward pass. `run_chunk`'s own
        # gradient is the expensive half here and the line search rejects several steps per
        # iteration early on, so this is the difference between a tractable and an intractable
        # experiment, not a micro-optimisation.
        for _ in range(10):
            st = s + lr * d
            ft = global_value(st)
            if ft < f:
                _f2, gt = global_value_grad(st)
                if OPT == "cg":
                    beta = max(0.0, float(jnp.vdot(gt, gt - g)) / max(gg, 1e-300))
                    gg = float(jnp.vdot(gt, gt))
                    d = -gt + beta * d
                    if float(jnp.vdot(d, -gt)) <= 0:
                        d = -gt
                else:
                    d = -gt
                s, f, g, ok = st, ft, gt, True
                lr *= 1.7
                break
            lr *= 0.35
        dL_now = s2d(s)
        r, pr = diagnostics(dL_now)
        eta = r / onp.maximum(rW, 1e-12)
        hist.append(dict(it=it, loss=float(f), k=kc.tolist(), r=r.tolist(),
                         pratio=pr.tolist(), eta=eta.tolist(), r_W=rW.tolist(),
                         wall=time.time() - t_it))
        onp.save(FRAMES / f"slice_{it:03d}.npy", onp.asarray(dL_now)[:, :, zc])
        print(f"    it {it:3d}  loss={f:.6e}  eta(k_1)={eta[0]:+.4f}  "
              f"min eta(k<0.3)={eta[kc < 0.3].min():+.4f}  ({time.time()-t_it:.0f}s)", flush=True)
        with open(OUT / "chunk_infer_openbc.json", "w") as fh:
            json.dump(dict(res=RES_G, n_chunk=N_CHUNK ** 3, buf=BUF, n_p=N_P, ndev=ndev,
                           ghost_factor=GF, shell=SHELL, warmstart0=WS0,
                           k_max=float(K_MAX), sigma=sigma, history=hist), fh, indent=1)
        if not ok:
            print("    line search failed; stopping", flush=True)
            break
        gc.collect()
    onp.save(FRAMES / "dL_final.npy", onp.asarray(s2d(s)).astype(onp.float32))
    onp.save(FRAMES / "dL_true.npy", onp.asarray(dL_true).astype(onp.float32))
    ef = onp.array(hist[-1]["eta"])
    g1 = ef[kc < 0.3]
    print(f"\n    GATE eta(k) >= 0.90 for k<0.3 : min={g1.min():.4f}  "
          f"{'PASS' if g1.min() >= 0.90 else 'FAIL'}", flush=True)
    print(f"    total {time.time()-t_all:.0f}s", flush=True)


def _core(cosmo, origin, q_loc, q_gh, psi1_patch, W_patch, gp_ghost):
    lo_x, lo_y, lo_z = (o - BUF for o in origin)
    n = NL ** 3
    x, _a, _b, _c = chunked.run_chunk(
        cosmo, q_loc, psi1_patch.reshape(-1, 3), jnp.zeros((n, 3)),
        q_gh, gp_ghost.reshape(-1, 3), jnp.zeros((RES_GH ** 3, 3)),
        NL, BOX_L, DX, RES_GH, BOX, DX_GH,
        lo_x, lo_x + NL, lo_y, lo_y + NL, lo_z, lo_z + NL,
        A_INI, 1.0, N_P, cs=CS, shell_width=SHELL,
        chunk_size_local=CHUNK_LOCAL, chunk_size_ghost=None, n_chunks_ghost=1,
        apply_correction=APPLY_CORR, correction_coeffs=CORR,
        warmstart_step0=WS0, warmstart_per_step=0, use_checkpoint=False)
    mesh = scatter_multi_scan(x, W_patch.reshape(-1, 1), NL, BOX_L, CHUNK_LOCAL)[0]
    return (mesh / (n / NL ** 3))[BUF:BUF + NC, BUF:BUF + NC, BUF:BUF + NC]


if __name__ == "__main__":
    main()
