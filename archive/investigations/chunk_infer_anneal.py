"""The established step-count / `k_max` anneal, applied to the chunked MAP.

`LADDER_RESULTS.md` sec 9 already settled how to do this, and its conclusion is a rule rather
than a result:

> **slave `k_max` to whatever makes the current model differ from the production one -- mesh, step
> count, or both -- and verify it by measuring `T(k)` rather than assuming a sufficiency factor.**

There, annealing the BullFrog step count `s` from 1 to 8 against a FIXED production band was
catastrophically worse than not annealing at all (`cos(dphi)` `0.41/0.34/0.13` against the fixed-`s`
control's `0.91/0.88/0.64`, `-lnP` `8.7x` worse) -- because a coarse-`s` model under-transfers
(`T(s=1) = 0.51` at `k ~ 0.7`) and this project's standing `T(k)` prior-arbitrage rule then says
the MAP will inflate `delta_L` by `~1/T` there, pay the finite quadratic prior penalty and pocket
the likelihood gain. Slaving the band, `k_max(s) = k_final * s / N_max`, fixed it and produced the
first arm in that whole investigation to BEAT a direct solve: `+0.9882/+0.9431/+0.7373/+0.2760`
against the control's `+0.9118/+0.8759/+0.6433/+0.0914`, at a lower `-lnP` (`7493` vs `8774`).

WHY IT BELONGS HERE. The chunked MAP's failure mode is the same shape as the one the ladder work
diagnosed: the low-`k` directions are badly conditioned, the optimizer oscillates on them, and the
amplitude runs away (`T((2,0,0)) = 2.33` in the 16-iteration RES=512 run). The barrier scan showed
the cold arm STALLS rather than sitting in a second basin -- a conditioning failure. An anneal
attacks conditioning directly: at low `s` the problem is cheap and the band is narrow, so the
long-wavelength directions are solved while they are the dominant part of the objective, before
any high-`k` structure exists to fight them.

WHAT IS DIFFERENT FROM `ladder_map_500.py`. That script annealed the MESH (`R_nyq = 4` band
slaving, `256 -> 320 -> 384 -> 512`) and its result was RETRACTED and then re-run: with the
transfer nuisance properly clamped, the direct solve won. This one anneals the STEP axis, which
is the axis sec 9 found actually pays, and it does it on the chunked/domain-decomposed model
rather than a single periodic box.

THE BAND-LIMITED LIKELIHOOD. The chunked chi^2 is a real-space sum over disjoint cores, so there
is nowhere to put a `k` cut inside one core. Instead the band is applied to the ASSEMBLED global
residual,

    -2 lnL  =  || F_kmax ( M(delta_L) - d ) ||^2 / sigma^2 ,     M = assembled core models

which keeps the cores' forward models completely independent and only couples them through one
global filter. The gradient is then `F^2 (M - d)/sigma^2` sliced back onto each core, so the
chunk decomposition is untouched. Two `pmap` sweeps per evaluation -- forward to build `M`, then
`grad(sum(model * cotangent))` per chunk, which IS the VJP -- instead of one, because holding
eight chunks' backward tapes live at once does not fit; recomputing the forward is the cheaper
side of that trade.

Usage:
  CA_RES=256 CA_ITERS=10,10,10,30 CA_RUNGS=1,2,4,8 python3 chunk_infer_anneal.py   # annealed
  CA_RES=256 CA_ITERS=60 CA_RUNGS=8 python3 chunk_infer_anneal.py                  # control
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
from hyppm import driver, hyperbolic
from hyppm.operators import gradient
from hyppm.paint_gather import gather_multi, scatter_multi_scan
from hyppm.inference.heft_operators_jax import build_operators_jax, OPERATOR_NAMES
from hyppm.ic.local_2lpt import fft_2lpt_psi1
from hyppm import calibration as cal
from discodj import DiscoDJ

BOX = 1000.0
RES_G = int(os.environ.get("CA_RES", 256))
# cores per axis. The decomposition geometry is a real cost knob: total cells processed is
# `RES^3 (1 + 2 b / L_core)^3` for a fixed PHYSICAL buffer `b`, so more, smaller chunks pay a
# rapidly growing buffer overhead -- while per-chunk memory falls as `L_core^3`, which is what
# sets the minimum chunk count a given box can use at all.
N_CHUNK = int(os.environ.get("CA_NCHUNK", 2))
BUF = int(os.environ.get("CA_BUF", 32))
N_MAX = int(os.environ.get("CA_NMAX", 8))                 # the production step count
RUNGS = [int(v) for v in os.environ.get("CA_RUNGS", "1,2,4,8").split(",")]
ITERS = [int(v) for v in os.environ.get("CA_ITERS", "10,10,10,30").split(",")]
OPT = os.environ.get("CA_OPT", "lbfgs")                   # lbfgs | cg | sd
LBFGS_M = int(os.environ.get("CA_LBFGS_M", 10))
TAPER = float(os.environ.get("CA_TAPER", 0.30))           # fractional width of the band edge
# The three global fields (`psi1`, the HEFT weight, and the operator meshes the VJP retains) are
# the largest always-resident allocation, and at RES>=384 they sit on the same device as a
# chunk backward tape. The dynamics is float32 already (`DT`), so carrying them in float64 buys
# nothing downstream; `CA_F32=1` halves them. The prior and the whitening stay float64.
PDT = jnp.float32 if int(os.environ.get("CA_F32", "0")) else jnp.float64
# How the BullFrog step loop is built. A compile-only probe (`chunk_grad_memory_probe.py`) found
# the per-chunk gradient's temp memory growing ~2 GiB PER STEP at RES=512/304^3 (11.62 -> 13.61 ->
# 18.84 -> 26.90 GiB for N_P = 1,2,4,8) even though every step is `jax.checkpoint`-wrapped -- the
# unrolled Python `for` lets XLA hold all eight steps' residuals live at once. `SUMMARY.md` sec 16
# recorded exactly this mechanism once before and sec 17 recorded the fix.
#   "loop"    -- the inherited unrolled Python for (default, reproduces every prior result)
#   "barrier" -- same loop with `lax.optimization_barrier` between steps: free, but only helps if
#                the growth is XLA scheduling rather than genuine liveness
#   "scan"    -- `lax.scan` over the steps. Needs one substep count for all steps, so it uses the
#                established uniform-m substitution (`deta' = m_n deta_n / m_max`, elapsed time per
#                step preserved), which costs 2.30x in substeps at N_P=8.
STEP_LOOP = os.environ.get("CA_STEP_LOOP", "loop")
CHUNK = int(os.environ.get("CA_CHUNK", 400_000))
# IC AMPLITUDE. Every chunked-MAP script in this project inherited `dL_true * (0.05/std(dL_true))`
# from `chunk_infer_parallel.py`. The cached Quijote unit-growth `delta_L` has `std = 1.89` at
# RES=512, so that rescale DIVIDES THE REAL UNIVERSE BY 37.8x -- the resulting mock evolves to
# `std(delta) = 0.058` at z=0, i.e. it is essentially LINEAR, and no amount of zooming will show
# nonlinear structure in it because there is none. `CA_SIGMA_IC=0` keeps the field at its true
# amplitude; any positive value reproduces the old (near-linear) behaviour.
SIGMA_IC = float(os.environ.get("CA_SIGMA_IC", 0.0))   # 0 = TRUE amplitude (default)
NOISE_FRAC = 0.10
A_INI = hc.A_INI
CS = 1.0
DT = jnp.float32
BIAS = dict(O_1=1.0, O_delta=0.8, O_delta2=0.3, O_s2=0.2, O_lap=0.1)
CACHE = Path(hc.CACHE_DIR) / "chunk_infer"
OUT = Path(os.environ.get("HYPPM_OUT", "../results"))
TAG = os.environ.get("CA_TAG", "anneal" if len(RUNGS) > 1 else "control")
FRAMES = OUT / f"chunk_infer_{TAG}_frames"
FRAMES.mkdir(parents=True, exist_ok=True)

NC = RES_G // N_CHUNK
NL = NC + 2 * BUF
DX = BOX / RES_G
BOX_L = NL * DX
# `R_nyq = 4` is the validated production band (1% phase agreement holds to 0.24-0.27 k_Nyq).
# `CA_KMAX` overrides it deliberately -- pushing past it is how NONLINEAR structure enters the
# reconstruction at all, at the cost of fitting modes where the forward model's transfer is not 1.
# The transfer check below measures exactly that, so the cost is reported rather than assumed.
K_FINAL = float(os.environ.get("CA_KMAX", onp.pi * RES_G / BOX / 4.0))
LAM_FILT = onp.pi / (2 * DX)
assert len(RUNGS) == len(ITERS), "one iteration budget per rung"


def kmag_of(res, boxsize):
    kf = 2 * onp.pi / boxsize
    kx = onp.fft.fftfreq(res, d=1.0 / res) * kf
    kz = onp.fft.rfftfreq(res, d=1.0 / res) * kf
    return onp.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + kz[None, None, :] ** 2)


def band_filter(kmag, k_max):
    """Smoothstep taper, 1 below `k_max` and 0 above `k_max (1 + TAPER)`.

    A hard cut would ring in real space; `LADDER_RESULTS.md` sec 3 measured that directly and
    sec 9's own arm used a tapered band for the same reason.
    """
    lo, hi = k_max, k_max * (1.0 + TAPER)
    t = onp.clip((kmag - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
    return jnp.asarray(1.0 - t * t * (3.0 - 2.0 * t))


def chunk_origins():
    return [(a * NC, b * NC, c * NC)
            for a in range(N_CHUNK) for b in range(N_CHUNK) for c in range(N_CHUNK)]


def patch_idx(origin):
    return tuple(onp.arange(o - BUF, o - BUF + NL) % RES_G for o in origin)


def extract(gfield, origin):
    i, j, k = (jnp.asarray(a) for a in patch_idx(origin))
    return gfield[i][:, j][:, :, k]


def global_pieces(dL):
    """Both elliptic solves on the WHOLE box -- the configuration the A/B selected."""
    psi1 = fft_2lpt_psi1(dL, BOX).astype(PDT)
    ops = build_operators_jax(dL, BOX, LAM_FILT, dtype=PDT)
    W = sum(BIAS[nm] * ops[nm] for nm in OPERATOR_NAMES)
    return psi1, W


def make_patch_dynamics(cosmo, n_p, return_state=False):
    """The buffered-periodic patch forward at a GIVEN step count. One trace per rung.

    `return_state=True` returns the final `(x, pi)` instead of the core density -- the particle
    positions and momenta the RSD/galaxy renderer needs. Purely additive: every existing caller
    omits the flag and gets byte-identical behaviour, and the dynamics above is untouched.
    """
    dx = DX
    tau = float(hyperbolic.critical_damping(CS, 2 * 2 * onp.pi / BOX_L))
    _s = driver.bullfrog_schedule(cosmo, A_INI, 1.0, n_p, dtype_num=64)
    _m, _d = driver.subcycle_counts(cosmo, _s["all_a"], dx, CS)
    sch = {k: [float(v) for v in _s[k]] for k in ("alpha", "beta", "ddrift1", "ddrift2")}
    m_n, deta_n = [int(v) for v in _m], [float(v) for v in _d]
    n = NL ** 3

    def build_q():
        i = jnp.arange(NL, dtype=jnp.float64) * dx
        return jnp.stack(jnp.meshgrid(i, i, i, indexing="ij"), axis=-1).reshape(-1, 3)

    def fwd(psi1_patch, W_patch):
        x, pi = driver.initial_state(cosmo, build_q(), psi1_patch.reshape(-1, 3), 0.0, A_INI)
        x, pi = x.astype(DT), pi.astype(DT)
        phi = jnp.zeros((NL,) * 3, dtype=DT)
        phi_prev = phi

        def step(i, x, pi, phi, phi_prev):
            x_mid = x + DT(sch["ddrift1"][i]) * pi
            d = scatter_multi_scan(x_mid, jnp.ones((n, 1), dtype=DT), NL, BOX_L, CHUNK)[0]
            d = d / (n / NL ** 3) - 1.0
            phi, phi_prev = driver.field_subcycle(phi, phi_prev, d, dx, deta_n[i], CS, tau, m_n[i])
            acc = jnp.stack([-gradient(phi, dx, axis=a) for a in range(3)], axis=0)
            A = gather_multi(acc, x_mid, NL, BOX_L, CHUNK)
            pi = DT(sch["alpha"][i]) * pi + DT(sch["beta"][i]) * A
            return x_mid + DT(sch["ddrift2"][i]) * pi, pi, phi, phi_prev

        if STEP_LOOP == "scan":
            # uniform substep count so the inner `field_subcycle` scan has ONE static length
            m_max = max(m_n)
            consts = jnp.stack([jnp.array(
                [sch["ddrift1"][i], sch["ddrift2"][i], sch["alpha"][i], sch["beta"][i],
                 m_n[i] * deta_n[i] / m_max], dtype=DT) for i in range(n_p)])

            def body(carry, c):
                x_, pi_, phi_, phip_ = carry
                x_mid = x_ + c[0].astype(DT) * pi_
                d = scatter_multi_scan(x_mid, jnp.ones((n, 1), dtype=DT), NL, BOX_L, CHUNK)[0]
                d = d / (n / NL ** 3) - 1.0
                phi_, phip_ = driver.field_subcycle(phi_, phip_, d, dx, c[4], CS, tau, m_max)
                acc = jnp.stack([-gradient(phi_, dx, axis=a) for a in range(3)], axis=0)
                A = gather_multi(acc, x_mid, NL, BOX_L, CHUNK)
                pi_ = c[2].astype(DT) * pi_ + c[3].astype(DT) * A
                return (x_mid + c[1].astype(DT) * pi_, pi_, phi_, phip_), None

            (x, pi, phi, phi_prev), _ = jax.lax.scan(
                jax.checkpoint(body), (x, pi, phi, phi_prev), consts)
        else:
            ck = jax.checkpoint(step, static_argnums=0)
            for i in range(n_p):
                x, pi, phi, phi_prev = ck(i, x, pi, phi, phi_prev)
                if STEP_LOOP == "barrier":
                    x, pi, phi, phi_prev = jax.lax.optimization_barrier(
                        (x, pi, phi, phi_prev))
        if return_state:
            return x, pi
        mesh = scatter_multi_scan(x, W_patch.reshape(-1, 1).astype(DT), NL, BOX_L, CHUNK)[0]
        core = (mesh.astype(jnp.float64) / (n / NL ** 3))
        return core[BUF:BUF + NC, BUF:BUF + NC, BUF:BUF + NC]

    return fwd


LAST_M = [None]      # central slice of the assembled model at the last gradient evaluation


def main():
    t_all = time.time()
    ndev = jax.local_device_count()
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOX, cosmo=hc.QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables()).cosmo
    print(f"=== chunked MAP [{TAG}]: {RES_G}^3 / {BOX:.0f} Mpc, {N_CHUNK**3} cores of "
          f"{NC*DX:.0f} Mpc (+{BUF} buf = {BUF*DX:.0f} Mpc -> {NL}^3), {ndev} GPUs, "
          f"opt={OPT}, step_loop={STEP_LOOP} ===", flush=True)
    print(f"    buffer overhead (1+2b/L_core)^3 = "
          f"{(1 + 2*BUF*DX/(NC*DX))**3:.3f}x", flush=True)
    print(f"    rungs N_P={RUNGS}  iters={ITERS}  k_final={K_FINAL:.4f} "
          f"(= {K_FINAL/(onp.pi*RES_G/BOX):.3f} k_Nyq)  k_max(s)=k_final*s/{N_MAX}",
          flush=True)

    _d = onp.load(CACHE / f"dL_true_{RES_G}.npy")
    _s0 = float(onp.std(_d))
    scale = (SIGMA_IC / _s0) if SIGMA_IC > 0 else 1.0
    _d_host = _d * scale
    del _d
    print(f"    IC amplitude: cached std={_s0:.4f}, scale={scale:.4g} -> "
          f"std={_s0*scale:.4f}" + ("  (TRUE amplitude)" if SIGMA_IC <= 0 else
          f"  (rescaled DOWN by {1/scale:.1f}x -- near-linear mock)"), flush=True)
    # ABSOLUTE calibration check -- the class of check the ratio-based diagnostics cannot do.
    # A `37.8x` amplitude rescale once invalidated this whole track while `r(k)`/`eta(k)`/`P_ratio`
    # all reported success, because every one of them is a ratio against a mock built from the same
    # rescaled field. See CLAUDE.md's "READ FIRST" section.
    import whitened_fourier_coords as wfc

    def _dev_bytes(tag):
        try:
            import jax as _j
            tot = {}
            for a in _j.live_arrays():
                d = str(getattr(a, "device", "?"))
                tot[d] = tot.get(d, 0) + a.nbytes
            print(f"    [mem {tag}] " + "  ".join(f"{k}={v/2**30:.2f}GiB"
                                                 for k, v in sorted(tot.items())), flush=True)
        except Exception as e:
            print(f"    [mem {tag}] unavailable: {e}", flush=True)

    # DISK-CACHED, AND DELIBERATELY SO. `build_p_target_grid` is a pure function of
    # `(res, boxsize, cosmology)` but computes on device: it returns two `res^2 x (res/2+1)`
    # float64 jnp arrays (`1.08 GiB` at RES=512) and the DiscoDJ object it builds internally holds
    # device buffers of its own. Calling it here for the calibration checks was enough to OOM a
    # 2-GPU RES=512 run that otherwise fits, and an explicit `.delete()` on the returned arrays
    # did NOT recover it -- the cost is not only in the return values. Caching to disk removes the
    # device allocation from the production path entirely instead of trying to free it after the
    # fact. Generate once with `JAX_PLATFORMS=cpu` if the GPUs are busy.
    CALIB = os.environ.get("CA_CALIB", "1") != "0"
    _p_tgt = None
    _ptp = CACHE / f"p_target_{RES_G}_{int(BOX)}.npy"
    if not CALIB:
        pass
    elif _ptp.exists():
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
    # THE HOST ARRAY, NOT THE DEVICE ONE. Handing a `jnp` array to these numpy diagnostics leaves
    # a SECOND 1.00 GiB copy resident on `cuda:0` -- measured directly, live device bytes go
    # `1.00 -> 2.00 GiB` across these two calls -- which is exactly the 1.00 GiB the allocator
    # then fails to find at the first gradient evaluation. It OOM'd this arm three times before
    # the probe pinned it. Checking `_d_host` before the transfer touches no device memory at all.
    if CALIB:
        cal.assert_linear_amplitude(_d_host, BOX, hc.QUIJOTE_COSMO_KWARGS["sigma8"],
                                    label="truth delta_L", raise_on_fail=False,
                                    p_target_grid=_p_tgt)
        # sigma_8 is dominated by k<~0.2 and cannot see a high-k amplitude error; this can.
        cal.report_band_amplitude(_d_host, _p_tgt, BOX, k_max=K_FINAL,
                                  label="truth delta_L")
    dL_true = jnp.asarray(_d_host)
    del _d_host
    _dev_bytes("after calibration checks")

    s2d, d2s, _lp = wfc.build_whitening(RES_G, BOX)
    origins = chunk_origins()
    fwd_by_np = {s: make_patch_dynamics(cosmo, s) for s in sorted(set(RUNGS + [N_MAX]))}

    # ---- mock at the PRODUCTION step count. The rungs are surrogates; the data is not.
    P_t, W_t = global_pieces(dL_true)
    f_prod = jax.jit(fwd_by_np[N_MAX])
    data = onp.zeros((RES_G,) * 3)
    for o in origins:
        data[o[0]:o[0] + NC, o[1]:o[1] + NC, o[2]:o[2] + NC] = \
            onp.asarray(f_prod(extract(P_t, o), extract(W_t, o)))
    rng = onp.random.default_rng(3)
    model_clean = data.copy()
    sigma = NOISE_FRAC * float(onp.std(data))
    noise = sigma * rng.normal(size=(RES_G,) * 3)
    data = data + noise
    data_j = jnp.asarray(data)
    print(f"    mock built in {time.time()-t_all:.1f}s  sigma={sigma:.5g}", flush=True)
    # Floor scaled off the COSMOLOGY's predicted linear rms at this grid, never off the field's
    # own std -- the latter rescales along with the bug and so catches nothing.
    if CALIB:
        cal.assert_evolved_is_nonlinear(
            onp.asarray(model_clean), label="mock at z=0", raise_on_fail=False,
            p_target_grid=_p_tgt, boxsize=BOX)
    _dev_bytes("after evolved check")

    kmag_g = kmag_of(RES_G, BOX)
    kedges = onp.linspace(kmag_g[kmag_g > 0].min(), K_FINAL, 13)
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
    rW, kc = onp.array(rW), onp.array(kc)

    # ---- VERIFY the slaving rather than assume it: measure T(k;s) = sqrt(P_s / P_Nmax) at the
    # truth, exactly as sec 9's rule requires. The band for rung `s` should stop where T ~ 1.
    print("    transfer check T(k;s) = sqrt(P_s/P_Nmax) at the truth field:", flush=True)
    Tks = {}
    for s_ in sorted(set(RUNGS)):
        if s_ == N_MAX:
            Tks[s_] = onp.ones(len(kc))
            continue
        f_s = jax.jit(fwd_by_np[s_])
        m_s = onp.zeros((RES_G,) * 3)
        for o in origins:
            m_s[o[0]:o[0] + NC, o[1]:o[1] + NC, o[2]:o[2] + NC] = \
                onp.asarray(f_s(extract(P_t, o), extract(W_t, o)))
        A_s = onp.fft.rfftn(m_s - m_s.mean())
        t_row = []
        for i in range(len(kc)):
            m_ = (kmag_g >= kedges[i]) & (kmag_g < kedges[i + 1])
            t_row.append(float(onp.sqrt(onp.sum(onp.abs(A_s[m_]) ** 2)
                                        / max(onp.sum(onp.abs(M_clean[m_]) ** 2), 1e-300))))
        Tks[s_] = onp.array(t_row)
        km = K_FINAL * s_ / N_MAX
        inb = onp.array(kc) <= km
        print(f"      s={s_}: T in band (k<={km:.4f}) = "
              f"{Tks[s_][inb].min():.4f}-{Tks[s_][inb].max():.4f}   "
              f"T at k_final = {Tks[s_][-1]:.4f}", flush=True)
        del m_s, A_s
    del P_t, W_t
    gc.collect()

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

    # ---- band-limited loss and its gradient, two pmap sweeps
    def make_evaluator(n_p, k_max):
        fwd = fwd_by_np[n_p]
        F = band_filter(kmag_g, k_max)
        pm_fwd = jax.pmap(fwd, in_axes=(0, 0))

        def core_dot(psi1_patch, W_patch, cot_core):
            return jnp.sum(fwd(psi1_patch, W_patch) * cot_core)

        pm_vjp = jax.pmap(jax.grad(core_dot, argnums=(0, 1)), in_axes=(0, 0, 0))

        def assemble(P, W):
            M = jnp.zeros((RES_G,) * 3)
            for b0 in range(0, len(origins), ndev):
                grp = origins[b0:b0 + ndev]
                pp = jnp.stack([extract(P, o) for o in grp])
                ww = jnp.stack([extract(W, o) for o in grp])
                out = pm_fwd(pp, ww)
                for j, o in enumerate(grp):
                    M = jax.lax.dynamic_update_slice(M, out[j], (o[0], o[1], o[2]))
                del pp, ww, out
            return M

        def loss_and_cot(M):
            R = M - data_j
            Rf = jnp.fft.irfftn(F * jnp.fft.rfftn(R), s=(RES_G,) * 3)
            loss = 0.5 * float(jnp.sum(Rf ** 2)) / sigma ** 2
            cot = jnp.fft.irfftn(F * jnp.fft.rfftn(Rf), s=(RES_G,) * 3) / sigma ** 2
            return loss, cot

        def value(s):
            dL = s2d(s)
            P, W = global_pieces(dL)
            lo, _ = loss_and_cot(assemble(P, W))
            return lo + 0.5 * float(jnp.sum((s - jnp.mean(s)) ** 2))

        def value_grad(s):
            dL = s2d(s)
            (P, W), vjp_pieces = jax.vjp(global_pieces, dL)
            M = assemble(P, W)
            LAST_M[0] = onp.asarray(M[:, :, RES_G // 2])
            lo, cot = loss_and_cot(M)
            del M
            Pbar = jnp.zeros_like(P); Wbar = jnp.zeros_like(W)
            for b0 in range(0, len(origins), ndev):
                grp = origins[b0:b0 + ndev]
                pp = jnp.stack([extract(P, o) for o in grp])
                ww = jnp.stack([extract(W, o) for o in grp])
                cc = jnp.stack([jax.lax.dynamic_slice(cot, (o[0], o[1], o[2]), (NC, NC, NC))
                                for o in grp])
                gp, gw = pm_vjp(pp, ww, cc)
                for j, o in enumerate(grp):
                    i_, j_, k_ = (jnp.asarray(a) for a in patch_idx(o))
                    I, J, K = jnp.meshgrid(i_, j_, k_, indexing="ij")
                    Pbar = Pbar.at[I, J, K].add(gp[j])
                    Wbar = Wbar.at[I, J, K].add(gw[j])
                del pp, ww, cc, gp, gw
            g_dL = vjp_pieces((Pbar, Wbar))[0]
            del Pbar, Wbar, vjp_pieces
            _, vjp_s = jax.vjp(s2d, s)
            prior = 0.5 * float(jnp.sum((s - jnp.mean(s)) ** 2))
            return lo + prior, vjp_s(g_dL)[0] + (s - jnp.mean(s))

        return value, value_grad

    def lbfgs_direction(g_, mem_):
        q = g_
        alphas = []
        for sk, yk, rho in reversed(mem_):
            a = rho * float(jnp.vdot(sk, q))
            alphas.append(a)
            q = q - a * yk
        if mem_:
            sk, yk, _r = mem_[-1]
            q = q * (float(jnp.vdot(sk, yk)) / max(float(jnp.vdot(yk, yk)), 1e-300))
        for (sk, yk, rho), a in zip(mem_, reversed(alphas)):
            b = rho * float(jnp.vdot(yk, q))
            q = q + (a - b) * sk
        return -q

    s = jnp.zeros((RES_G,) * 3)
    hist = []
    zc = RES_G // 2
    onp.save(FRAMES / "truth_slice.npy", onp.asarray(dL_true)[:, :, zc])
    onp.save(FRAMES / "data_slice.npy", data[:, :, zc])
    onp.save(FRAMES / "model_truth_slice.npy", model_clean[:, :, zc])
    it_global = 0
    for rung, (n_p, n_it) in enumerate(zip(RUNGS, ITERS)):
        k_max = K_FINAL * n_p / N_MAX
        value, value_grad = make_evaluator(n_p, k_max)
        print(f"\n    --- rung {rung}: N_P={n_p}, k_max={k_max:.4f} "
              f"({n_it} iterations) ---", flush=True)
        # a rung change moves the objective, so curvature history and step scale are stale
        mem = []
        f, g = value_grad(s)
        d = -g
        gg = float(jnp.vdot(g, g))
        lr = 0.1 * onp.sqrt(s.size) / (onp.sqrt(gg) + 1e-30)
        for it in range(n_it):
            t_it = time.time()
            ok = False
            if OPT == "lbfgs":
                d = lbfgs_direction(g, mem)
                if float(jnp.vdot(d, -g)) <= 0:
                    d = -g
            for _ in range(10):
                st = s + lr * d
                ft = value(st)
                if ft < f:
                    _f2, gt = value_grad(st)
                    if OPT == "cg":
                        beta = max(0.0, float(jnp.vdot(gt, gt - g)) / max(gg, 1e-300))
                        gg = float(jnp.vdot(gt, gt))
                        d = -gt + beta * d
                        if float(jnp.vdot(d, -gt)) <= 0:
                            d = -gt
                    elif OPT == "lbfgs":
                        sk, yk = st - s, gt - g
                        sy = float(jnp.vdot(sk, yk))
                        if sy > 1e-12 * float(jnp.linalg.norm(sk) * jnp.linalg.norm(yk)):
                            mem.append((sk, yk, 1.0 / sy))
                            if len(mem) > LBFGS_M:
                                mem.pop(0)
                        lr = 1.0
                    else:
                        d = -gt
                    s, f, g, ok = st, ft, gt, True
                    if OPT != "lbfgs":
                        lr *= 1.7
                    break
                lr *= 0.35
            dL_now = s2d(s)
            r, pr = diagnostics(dL_now)
            eta = r / onp.maximum(rW, 1e-12)
            hist.append(dict(it=it_global, rung=rung, n_p=n_p, k_max=float(k_max),
                             loss=float(f), k=kc.tolist(), r=r.tolist(), pratio=pr.tolist(),
                             eta=eta.tolist(), r_W=rW.tolist(), wall=time.time() - t_it))
            onp.save(FRAMES / f"slice_{it_global:03d}.npy", onp.asarray(dL_now)[:, :, zc])
            if LAST_M[0] is not None:
                onp.save(FRAMES / f"model_{it_global:03d}.npy", LAST_M[0])
            inb = kc <= k_max
            print(f"    it {it_global:3d} [s={n_p}] loss={f:.6e}  "
                  f"eta: min(in band)={eta[inb].min():+.4f}  min(k<0.3)={eta[kc<0.3].min():+.4f}"
                  f"  ({time.time()-t_it:.0f}s)", flush=True)
            it_global += 1
            with open(OUT / f"chunk_infer_{TAG}.json", "w") as fh:
                json.dump(dict(res=RES_G, tag=TAG, rungs=RUNGS, iters=ITERS, opt=OPT,
                               n_max=N_MAX, k_final=float(K_FINAL), sigma=sigma,
                               transfer={str(k): v.tolist() for k, v in Tks.items()},
                               history=hist), fh, indent=1)
            if not ok:
                print("    line search failed; advancing rung", flush=True)
                break
            gc.collect()
    onp.save(FRAMES / "dL_final.npy", onp.asarray(s2d(s)).astype(onp.float32))
    onp.save(FRAMES / "dL_true.npy", onp.asarray(dL_true).astype(onp.float32))
    ef = onp.array(hist[-1]["eta"])
    print(f"\n    GATE eta(k) >= 0.90 for k<0.3 : min={ef[kc < 0.3].min():.4f}  "
          f"{'PASS' if ef[kc < 0.3].min() >= 0.90 else 'FAIL'}", flush=True)
    print(f"    final loss = {hist[-1]['loss']:.6e}   total {time.time()-t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
