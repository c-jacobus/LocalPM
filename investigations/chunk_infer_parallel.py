"""Domain-decomposed MAP inference on a whole 1 Gpc/h box: the gradient is computed on 500 Mpc/h
chunks dispatched across the node's GPUs with `jax.pmap`, and summed back onto one global
parameter field.

THE STRUCTURE. The parameter is the WHOLE box's `delta_L`. The likelihood is a real-space chi^2,
so it decomposes exactly into a sum over disjoint cores; the forward model does not decompose
exactly, but this project has spent a lot of sessions establishing that it decomposes well given
a buffer (the buffer-decay argument, Claim A). So:

    dL/d(delta_L)  =  sum_chunks  d(chi2_chunk)/d(delta_L)   restricted to that chunk's patch

Each chunk extracts `core + buffer` from the global field (periodic wrap), runs its own dynamics
on that patch, compares to the data on its CORE ONLY, and scatters its gradient back. 2x2x2 = 8
cores of 500 Mpc/h tile the Gpc box exactly; `pmap` runs `n_device` of them at once.

This is the gradient-assembly experiment CLAUDE.md records as BLOCKED on GPU memory in an earlier
session ("sum of 8 chunk VJPs vs monolithic gradient... needs a >=32GB GPU to finish"). The
per-chunk footprint is now small enough to run several at once, because of the fused/scanned
primitives in secs 16-17.

APPROXIMATION, stated. The chunk patches are run PERIODIC rather than with open boundaries and
2LPT ghosts (`hyppm.chunked.run_chunk`). The buffer still does the protective work -- boundary
error decays into the interior and the core is what the likelihood sees -- but the patch is
missing the super-box tidal field at its own fundamental mode. That is the already-documented
limitation of a buffered periodic sub-box, and it applies identically to every chunk.

Usage: CI_RES=256 CI_BUF=32 CI_ITERS=15 python3 chunk_infer_parallel.py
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
from hyppm import calibration as cal
from discodj import DiscoDJ

BOX = 1000.0
RES_G = int(os.environ.get("CI_RES", 256))         # global mesh
N_CHUNK = 2                                        # 2x2x2 cores of 500 Mpc/h
BUF = int(os.environ.get("CI_BUF", 32))            # buffer cells on each side
N_P = int(os.environ.get("CI_NP", 4))
ITERS = int(os.environ.get("CI_ITERS", 15))
CHUNK = int(os.environ.get("CI_CHUNK", 400_000))
# IC AMPLITUDE. This line used to read `* (0.05 / std)`, which DIVIDES the cached
# Quijote unit-growth `delta_L` (std = 1.888 at RES=512) by 37.8x and produces a mock
# that evolves to `std(delta) = 0.058` at z=0 -- a LINEAR universe with no nonlinear
# structure to recover. Every chunked-MAP result produced before this change used it.
# Default is now 0 = the field's own true amplitude; set `CI_SIGMA_IC=0.05` to reproduce
# the old near-linear behaviour.
SIGMA_IC = float(os.environ.get("CI_SIGMA_IC", 0.0))
NOISE_FRAC = 0.10
A_INI = hc.A_INI
CS = 1.0
DT = jnp.float32
BIAS = dict(O_1=1.0, O_delta=0.8, O_delta2=0.3, O_s2=0.2, O_lap=0.1)
CACHE = Path(hc.CACHE_DIR) / "chunk_infer"
CACHE.mkdir(parents=True, exist_ok=True)
OUT = Path(os.environ.get("HYPPM_OUT", "../results"))
FRAMES = OUT / "chunk_infer_frames"
FRAMES.mkdir(parents=True, exist_ok=True)

NC = RES_G // N_CHUNK              # core cells per side
NL = NC + 2 * BUF                  # local patch cells per side
DX = BOX / RES_G
BOX_L = NL * DX
K_MAX = onp.pi * RES_G / BOX / 4.0   # R_nyq = 4, per sec 20's measurement


def k_arrays(res, boxsize):
    kf = 2 * onp.pi / boxsize
    kx = onp.fft.fftfreq(res, d=1.0 / res) * kf
    kz = onp.fft.rfftfreq(res, d=1.0 / res) * kf
    return onp.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + kz[None, None, :] ** 2)


def make_local_forward(cosmo):
    """The forward model on ONE local patch (core + buffer), periodic."""
    dx = DX
    tau = float(hyperbolic.critical_damping(CS, 2 * 2 * onp.pi / BOX_L))
    lam_filt = onp.pi / (2 * dx)
    _sch = driver.bullfrog_schedule(cosmo, A_INI, 1.0, N_P, dtype_num=64)
    _m, _d = driver.subcycle_counts(cosmo, _sch["all_a"], dx, CS)
    sch = {k: [float(v) for v in _sch[k]] for k in ("alpha", "beta", "ddrift1", "ddrift2")}
    m_n = [int(v) for v in _m]
    deta_n = [float(v) for v in _d]
    n = NL ** 3

    def build_q():
        i = jnp.arange(NL, dtype=jnp.float64) * dx
        return jnp.stack(jnp.meshgrid(i, i, i, indexing="ij"), axis=-1).reshape(-1, 3)

    def fwd(dL_loc):
        ops = build_operators_jax(dL_loc, BOX_L, lam_filt)
        w = sum(BIAS[nm] * ops[nm] for nm in OPERATOR_NAMES).reshape(-1).astype(DT)
        del ops
        psi1 = fft_2lpt_psi1(dL_loc, BOX_L).reshape(-1, 3)
        x, pi = driver.initial_state(cosmo, build_q(), psi1, 0.0, A_INI)
        x, pi = x.astype(DT), pi.astype(DT)
        del psi1
        phi = jnp.zeros((NL,) * 3, dtype=DT)
        phi_prev = phi

        def step(i, x, pi, phi, phi_prev):
            x_mid = x + DT(sch["ddrift1"][i]) * pi
            d = scatter_multi_scan(x_mid, jnp.ones((n, 1), dtype=DT), NL, BOX_L, CHUNK)[0]
            d = d / (n / NL ** 3) - 1.0
            phi, phi_prev = driver.field_subcycle(phi, phi_prev, d, dx, deta_n[i], CS, tau,
                                                  m_n[i])
            acc = jnp.stack([-gradient(phi, dx, axis=a) for a in range(3)], axis=0)
            A = gather_multi(acc, x_mid, NL, BOX_L, CHUNK)
            pi = DT(sch["alpha"][i]) * pi + DT(sch["beta"][i]) * A
            return x_mid + DT(sch["ddrift2"][i]) * pi, pi, phi, phi_prev

        ck = jax.checkpoint(step, static_argnums=0)
        for i in range(N_P):
            x, pi, phi, phi_prev = ck(i, x, pi, phi, phi_prev)
        mesh = scatter_multi_scan(x, w.reshape(-1, 1), NL, BOX_L, CHUNK)[0]
        return mesh.astype(jnp.float64) / (n / NL ** 3)

    return fwd


def chunk_origins():
    """Lower-corner global cell index of each core."""
    o = []
    for a in range(N_CHUNK):
        for b in range(N_CHUNK):
            for c in range(N_CHUNK):
                o.append((a * NC, b * NC, c * NC))
    return o


def extract_patch(gfield, origin):
    """core+buffer patch of a global (RES_G)^3 field, with periodic wrap."""
    i0, j0, k0 = origin
    idx_i = jnp.arange(i0 - BUF, i0 - BUF + NL) % RES_G
    idx_j = jnp.arange(j0 - BUF, j0 - BUF + NL) % RES_G
    idx_k = jnp.arange(k0 - BUF, k0 - BUF + NL) % RES_G
    return gfield[idx_i][:, idx_j][:, :, idx_k]


def main():
    t_all = time.time()
    ndev = jax.local_device_count()
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOX, cosmo=hc.QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables()).cosmo
    print(f"=== chunked MAP: global {RES_G}^3 / {BOX:.0f} Mpc, "
          f"{N_CHUNK**3} cores of {NC*DX:.0f} Mpc (+{BUF} buffer -> {NL}^3 patches), "
          f"{ndev} GPUs ===", flush=True)
    print(f"    dx={DX:.4f}  patch box={BOX_L:.1f}  k_max={K_MAX:.3f}  N_P={N_P}", flush=True)

    # ---- truth from real Quijote phases
    # DIVERGENCE OPERATOR. The default 2-point central difference has Fourier symbol
    # `sinc(k dx)`, not `ik`, so the truth field it produces carries a real high-k power deficit
    # relative to the cosmology's own P(k): `P_field/P_target = 0.89` at `k = 0.52` and `0.81` at
    # `k = 0.6`, while `sigma_8` reads a clean `1.010` and sees none of it. Confirmed by dividing
    # out that symbol's exact 3D shell average, which leaves a ratio flat to `1.09-1.10` across a
    # factor of 5 in k (PHASE_RESULTS.md sec 21.2). Harmless at `k <= 0.3`; a ~10% amplitude
    # prior/truth mismatch at `k = 0.6`.
    # `CI_DIV=spectral` uses `ik . psi` instead and caches under its OWN key, so the two never
    # collide and switching costs no rebuild of the other. Default is `fd` ONLY to keep the
    # existing cache valid -- prefer `spectral` for any new accuracy claim at `k >= 0.6`.
    DIV = os.environ.get("CI_DIV", "fd").lower()
    tp = CACHE / (f"dL_true_{RES_G}.npy" if DIV == "fd" else f"dL_true_{RES_G}_spectral.npy")
    if tp.exists():
        dL_true = onp.load(tp)
    else:
        disp = onp.load(Path(hc.QUIJOTE_DIR) / "disp_IC.npy")
        D_ai = float(forcesplit.growth_D(cosmo, A_INI))
        if DIV == "spectral":
            kf = 2 * onp.pi / BOX
            kx = onp.fft.fftfreq(512, d=1.0 / 512) * kf
            kz = onp.fft.rfftfreq(512, d=1.0 / 512) * kf
            dk = onp.zeros((512, 512, 257), dtype=onp.complex128)
            for a, ka in enumerate((kx[:, None, None], kx[None, :, None], kz[None, None, :])):
                dk += 1j * ka * onp.fft.rfftn(disp[..., a].astype(onp.float64))
            del disp
            # The `ik` symbol is ambiguous at a Nyquist plane for a real field (`fftfreq` returns
            # `-k_Nyq` there, and the mode's derivative is not representable), so zero it rather
            # than leave the convention implicit. Verified on a synthetic Zel'dovich field: with
            # these planes handled, the spectral divergence recovers the input `delta` to
            # `1.000000` in power at EVERY k, vs the FD version's `0.97 -> 0.16` rolloff. Affects
            # `3 * 512^2 / 512^3 = 0.6%` of modes, all at `k_Nyq = 1.61`, far above `k_max <= 0.6`.
            dk[256, :, :] = 0.0
            dk[:, 256, :] = 0.0
            dk[:, :, 256] = 0.0
            d = onp.fft.irfftn(dk, s=(512,) * 3)
            del dk
        else:
            d = onp.zeros((512, 512, 512))
            for a in range(3):
                d += (onp.roll(disp[..., a], -1, axis=a)
                      - onp.roll(disp[..., a], 1, axis=a)) / (2 * (BOX / 512))
            del disp
        d = -d / D_ai
        if RES_G != 512:
            dk = onp.fft.rfftn(d)
            h = RES_G // 2
            out = onp.zeros((RES_G, RES_G, h + 1), dtype=complex)
            for A in (slice(0, h), slice(-h, None)):
                for B in (slice(0, h), slice(-h, None)):
                    out[A, B, :] = dk[A, B, :h + 1]
            d = onp.fft.irfftn(out * (RES_G / 512) ** 3, s=(RES_G,) * 3)
        onp.save(tp, d)
        dL_true = d
    _s0 = float(onp.std(dL_true))
    dL_true = jnp.asarray(dL_true * ((SIGMA_IC / _s0) if SIGMA_IC > 0 else 1.0))
    print(f"    IC amplitude: std={float(jnp.std(dL_true)):.4f}"
          + ("  (TRUE)" if SIGMA_IC <= 0 else f"  (rescaled from {_s0:.4f})"),
          flush=True)
    # ABSOLUTE calibration check -- the class of check the ratio-based diagnostics cannot do.
    # A `37.8x` amplitude rescale once invalidated this whole track while `r(k)`/`eta(k)`/`P_ratio`
    # all reported success, because every one of them is a ratio against a mock built from the same
    # rescaled field. See CLAUDE.md's "READ FIRST" section.
    import whitened_fourier_coords as wfc
    # DISK-CACHED, AND DELIBERATELY SO. `build_p_target_grid` is a pure function of
    # `(res, boxsize, cosmology)` but computes on device: it returns two `res^2 x (res/2+1)`
    # float64 jnp arrays (`1.08 GiB` at RES=512) and the DiscoDJ object it builds internally holds
    # device buffers of its own. Calling it here for the calibration checks was enough to OOM a
    # 2-GPU RES=512 run that otherwise fits, and an explicit `.delete()` on the returned arrays
    # did NOT recover it -- the cost is not only in the return values. Caching to disk removes the
    # device allocation from the production path entirely instead of trying to free it after the
    # fact. Generate once with `JAX_PLATFORMS=cpu` if the GPUs are busy.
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
    # Compare against what THIS grid's own target P(k) predicts, not the cosmology's full
    # sigma_8: a coarse grid genuinely lacks power at R=8 Mpc/h, and flagging that as
    # miscalibration is how a check earns being ignored.
    cal.assert_linear_amplitude(dL_true, BOX, hc.QUIJOTE_COSMO_KWARGS["sigma8"],
                                label="truth delta_L", raise_on_fail=False,
                                p_target_grid=_p_tgt)
    # sigma_8 is dominated by k<~0.2 and cannot see a high-k amplitude error; this can.
    cal.report_band_amplitude(dL_true, _p_tgt, BOX, k_max=K_MAX,
                              label="truth delta_L")

    s2d, d2s, _lp = wfc.build_whitening(RES_G, BOX)

    fwd_loc = make_local_forward(cosmo)
    origins = chunk_origins()

    # ---- mock data, built chunk-wise from the truth so it matches the chunked model exactly
    t0 = time.time()
    data = onp.zeros((RES_G,) * 3)
    for o in origins:
        m = onp.asarray(jax.jit(fwd_loc)(extract_patch(dL_true, o)))
        data[o[0]:o[0] + NC, o[1]:o[1] + NC, o[2]:o[2] + NC] = \
            m[BUF:BUF + NC, BUF:BUF + NC, BUF:BUF + NC]
        del m
    rng = onp.random.default_rng(3)
    model_clean = data.copy()                      # the NOISELESS model at the truth
    sigma = NOISE_FRAC * float(onp.std(data))
    noise = sigma * rng.normal(size=(RES_G,) * 3)
    data = data + noise
    data_j = jnp.asarray(data)
    print(f"    mock built chunk-wise in {time.time()-t0:.1f}s  sigma={sigma:.4g}", flush=True)
    # Floor scaled off the COSMOLOGY's predicted linear rms at this grid, never off the field's
    # own std -- the latter rescales along with the bug and so catches nothing.
    cal.assert_evolved_is_nonlinear(
        model_clean, label="mock at z=0", raise_on_fail=False,
        p_target_grid=_p_tgt, boxsize=BOX)

    # ---- per-chunk loss and gradient, pmapped over devices
    def chunk_loss(dL_patch, data_core):
        model = fwd_loc(dL_patch)
        core = model[BUF:BUF + NC, BUF:BUF + NC, BUF:BUF + NC]
        return 0.5 * jnp.sum((core - data_core) ** 2) / sigma ** 2

    chunk_vg = jax.pmap(jax.value_and_grad(chunk_loss), in_axes=(0, 0))

    kmag_g = k_arrays(RES_G, BOX)
    band = kmag_g <= K_MAX
    kedges = onp.linspace(kmag_g[kmag_g > 0].min(), K_MAX, 13)
    B_true = onp.fft.rfftn(onp.asarray(dL_true) - float(jnp.mean(dL_true)))

    # ---- the Wiener bound r_W(k), and with it eta(k) = r(k)/r_W(k).
    #
    # PHASE_INFERENCE.md sec 1.3 makes this the HEADLINE gate and sec 8 states the rule
    # outright: "Never report a reconstruction without eta(k). Absolute r is uninterpretable."
    # An absolute r cannot separate "the pipeline has a defect" from "the data does not contain
    # that mode"; eta can, because r_W is the best ANY estimator could do on this data.
    #
    #     r_W(k) = sqrt( P_sig / (P_sig + P_n) ),   P_sig = |<m, delta_L>|^2 / P_L
    #
    # `P_sig` is the part of the noiseless model's power that is LINEARLY recoverable from
    # delta_L, not the model's total power. Using total power would credit the bound with
    # nonlinear mode-coupling that no estimator can invert back to delta_L, inflating r_W and
    # so understating eta -- the conservative direction for a gate is the honest one here.
    M_clean = onp.fft.rfftn(model_clean - model_clean.mean())
    N_k = onp.fft.rfftn(noise - noise.mean())
    rW, k_rW = [], []
    for i in range(12):
        m_ = (kmag_g >= kedges[i]) & (kmag_g < kedges[i + 1])
        if m_.sum() < 8:
            continue
        p_L = float(onp.sum(onp.abs(B_true[m_]) ** 2))
        cx = float(onp.sum((M_clean[m_] * onp.conj(B_true[m_])).real))
        p_n = float(onp.sum(onp.abs(N_k[m_]) ** 2))
        p_sig = cx ** 2 / max(p_L, 1e-300)
        rW.append(float(onp.sqrt(p_sig / max(p_sig + p_n, 1e-300))))
        k_rW.append(float(0.5 * (kedges[i] + kedges[i + 1])))
    rW = onp.array(rW)
    print(f"    Wiener bound r_W(k): " + " ".join(f"{v:.4f}" for v in rW), flush=True)

    def diagnostics(dL):
        A = onp.fft.rfftn(onp.asarray(dL) - float(jnp.mean(dL)))
        tbl = []
        for i in range(12):
            m = (kmag_g >= kedges[i]) & (kmag_g < kedges[i + 1])
            if m.sum() < 8:
                continue
            pa = float(onp.sum(onp.abs(A[m]) ** 2)); pb = float(onp.sum(onp.abs(B_true[m]) ** 2))
            cx = float(onp.sum((A[m] * onp.conj(B_true[m])).real))
            tbl.append([float(0.5 * (kedges[i] + kedges[i + 1])),
                        float(cx / onp.sqrt(max(pa * pb, 1e-300))),
                        float(pa / max(pb, 1e-300))])
        return tbl

    def global_value_grad(s):
        dL = s2d(s)
        tot, g = 0.0, jnp.zeros((RES_G,) * 3)
        for b0 in range(0, len(origins), ndev):
            grp = origins[b0:b0 + ndev]
            patches = jnp.stack([extract_patch(dL, o) for o in grp])
            cores = jnp.stack([jax.lax.dynamic_slice(
                data_j, (o[0], o[1], o[2]), (NC, NC, NC)) for o in grp])
            f_i, g_i = chunk_vg(patches, cores)
            tot += float(jnp.sum(f_i))
            for j, o in enumerate(grp):
                ii = jnp.arange(o[0] - BUF, o[0] - BUF + NL) % RES_G
                jj = jnp.arange(o[1] - BUF, o[1] - BUF + NL) % RES_G
                kk = jnp.arange(o[2] - BUF, o[2] - BUF + NL) % RES_G
                I, J, K = jnp.meshgrid(ii, jj, kk, indexing="ij")
                g = g.at[I, J, K].add(g_i[j])
            del patches, cores, f_i, g_i
        # chain through the whitening: d chi2/d s = (d delta/d s)^T (d chi2/d delta)
        _, vjp = jax.vjp(s2d, s)
        gs = vjp(g)[0]
        prior = 0.5 * float(jnp.sum((s - jnp.mean(s)) ** 2))
        return tot + prior, gs + (s - jnp.mean(s))

    # ---- MAP loop
    s = jnp.zeros((RES_G,) * 3)
    f, g = global_value_grad(s)
    lr = 0.1 * onp.sqrt(s.size) / (float(jnp.linalg.norm(g)) + 1e-30)
    hist = []
    zc = RES_G // 2
    onp.save(FRAMES / "truth_slice.npy", onp.asarray(dL_true)[:, :, zc])
    for it in range(ITERS):
        ok = False
        for _ in range(10):
            st = s - lr * g
            ft, gt = global_value_grad(st)
            if ft < f:
                s, f, g, ok = st, ft, gt, True
                lr *= 1.7
                break
            lr *= 0.35
        dL_now = s2d(s)
        tbl = diagnostics(dL_now)
        r_arr = onp.array([t[1] for t in tbl])
        eta = r_arr / onp.maximum(rW[:len(r_arr)], 1e-12)
        hist.append(dict(it=it, loss=float(f), r=[t[1] for t in tbl],
                         pratio=[t[2] for t in tbl], k=[t[0] for t in tbl],
                         eta=[float(v) for v in eta], r_W=[float(v) for v in rW[:len(r_arr)]],
                         wall=time.time() - t_all))
        onp.save(FRAMES / f"slice_{it:03d}.npy", onp.asarray(dL_now)[:, :, zc])
        inb = onp.array([t[0] for t in tbl]) < 0.3
        eta_min = float(onp.min(eta[inb])) if inb.any() else float("nan")
        print(f"    it {it:3d}  loss {float(f):.5e}  r(mid)={tbl[len(tbl)//2][1]:+.4f}  "
              f"eta: min(k<0.3)={eta_min:.4f} mid={eta[len(eta)//2]:.4f} "
              f"max_k={eta[-1]:.4f}  {time.time()-t_all:.0f}s", flush=True)
        with open(OUT / "chunk_infer_parallel.json", "w") as fh:
            json.dump(dict(res=RES_G, n_chunk=N_CHUNK ** 3, buf=BUF, n_p=N_P, ndev=ndev,
                           k_max=float(K_MAX), sigma=sigma, history=hist), fh, indent=1)
        if not ok:
            print("    line search failed; stopping", flush=True)
            break
        gc.collect()
    onp.save(FRAMES / "dL_final.npy", onp.asarray(s2d(s)).astype(onp.float32))
    onp.save(FRAMES / "dL_true.npy", onp.asarray(dL_true).astype(onp.float32))
    ef = onp.array(hist[-1]["eta"]); kf = onp.array(hist[-1]["k"])
    g1 = ef[kf < 0.3]; g2 = ef[kf < 0.6]
    print(f"\n    GATE eta(k) >= 0.90 for k<0.3 : min={g1.min():.4f}  "
          f"{'PASS' if g1.min() >= 0.90 else 'FAIL'}", flush=True)
    if len(g2) and (kf < 0.6).sum() > (kf < 0.3).sum():
        print(f"    GATE eta(k) >= 0.80 for k<0.6 : min={g2.min():.4f}  "
              f"{'PASS' if g2.min() >= 0.80 else 'FAIL'}", flush=True)
    print(f"    total {time.time()-t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
