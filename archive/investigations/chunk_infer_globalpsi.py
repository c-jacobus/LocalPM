"""Move the chunked MAP's two ELLIPTIC solves off the patch and onto the whole box.

`chunk_infer_parallel.py` performs two elliptic solves INSIDE each patch, on the patch treated as
its own periodic box:

    psi1 = fft_2lpt_psi1(dL_patch, BOX_L)              inverse Laplacian on the patch
    ops  = build_operators_jax(dL_patch, BOX_L, lam)   sharp-k filter + tidal/Laplacian operators

`CLAUDE.md`'s own standing rule says a buffer cannot protect either of them: "Poisson is not
hyperbolic... a STATIC Poisson solve has no [finite domain of dependence] (Green's function
decays as `1/r`, not exponentially), so the dynamics' own locality argument does NOT transfer to
any static-elliptic sub-problem (2LPT's `phi1`/`phi2`)." A global mode restricted to a patch is
not patch-periodic, so the patch's periodic Green's function returns a wrong displacement, and
unlike a boundary error in the hyperbolic channel that error does not decay inward.

THIS SCRIPT CHANGES EXACTLY THAT AND NOTHING ELSE. Both elliptic solves move to the WHOLE box and
each chunk is handed its own slice:

    psi1_glob = fft_2lpt_psi1(delta_L, BOX)             ->  patch slice
    W_glob    = sum_c b_c O_c(delta_L, BOX)             ->  patch slice

The dynamics stay buffered-PERIODIC: bit-for-bit the same stepper, schedule, substep counts,
buffer, `pmap` decomposition, mock protocol and optimizer. So this is a controlled A/B against
`chunk_infer_parallel.py` in which the elliptic domain is the only variable.

WHAT IT MEASURED (RES=256, 8 cores of 500 Mpc/h, `N_P=8`, 30 iterations, same `sigma`):
both variants PASS the `eta` gate, and both have a violently oscillating lowest shell that never
settles -- so the catastrophic `r((2,0,0)) = -0.2946` recorded for the 16-iteration RES=512 run is
an UNDER-ITERATION artifact of that oscillation, not a structural blindness. What the whole-box
elliptic solves do buy, measured: better low-`k` PHASE (`r(2,0,0)` `0.9990` vs `0.9947`,
`r(3,0,0)` `0.9995` vs `0.9726`), a shallower late oscillation (min `eta` over the last 10
iterations `0.78` vs `0.54`), at the SAME wall cost (`734 s` vs `745 s` for 30 iterations --
building the operators once on an `8x` larger volume is a wash against eight patch-sized builds).
What they cost, also
measured: a low-`k` amplitude overshoot (`T` up to `1.63` at `(2,1,1)` against the patch-local
run's `0.99`), the signature of having descended further along an over-amplified low-`k`
direction. Set `CG_OPT=cg` for Polak-Ribiere+ nonlinear CG instead of the inherited line-searched
steepest descent, which is the lever the oscillation actually points at.

Usage: CG_RES=256 CG_BUF=32 CG_NP=8 CG_ITERS=30 CG_OPT=cg python3 chunk_infer_globalpsi.py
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
RES_G = int(os.environ.get("CG_RES", 256))
N_CHUNK = 2
BUF = int(os.environ.get("CG_BUF", 32))
N_P = int(os.environ.get("CG_NP", 8))
ITERS = int(os.environ.get("CG_ITERS", 16))
# "sd" = the line-searched steepest descent `chunk_infer_parallel.py` uses; "cg" = Polak-
# Ribiere+ nonlinear CG. The lowest shell oscillates violently under "sd" in BOTH the
# patch-local and whole-box variants (eta swinging over [-0.97, +1.00] for 30 iterations and
# never settling), which makes the eta gate a stopping-point lottery there; "cg" tests whether
# that is the OPTIMIZER rather than the decomposition.
OPT = os.environ.get("CG_OPT", "sd")     # sd | cg | lbfgs | adam
# "global" = both elliptic solves on the whole box (the change this script exists to test);
# "patch"  = recompute them inside each patch, i.e. `chunk_infer_parallel.py`'s convention.
# Having both here makes the 2x2 (optimizer x elliptic domain) a single-script comparison with
# literally everything else -- mock, schedule, buffer, diagnostics -- held fixed.
ELLIPTIC = os.environ.get("CG_ELLIPTIC", "global")
LBFGS_M = int(os.environ.get("CG_LBFGS_M", 10))
ADAM_LR = float(os.environ.get("CG_ADAM_LR", 0.02))
CHUNK = int(os.environ.get("CG_CHUNK", 400_000))
# IC AMPLITUDE. This line used to read `* (0.05 / std)`, which DIVIDES the cached
# Quijote unit-growth `delta_L` (std = 1.888 at RES=512) by 37.8x and produces a mock
# that evolves to `std(delta) = 0.058` at z=0 -- a LINEAR universe with no nonlinear
# structure to recover. Every chunked-MAP result produced before this change used it.
# Default is now 0 = the field's own true amplitude; set `CG_SIGMA_IC=0.05` to reproduce
# the old near-linear behaviour.
SIGMA_IC = float(os.environ.get("CG_SIGMA_IC", 0.0))
NOISE_FRAC = 0.10
A_INI = hc.A_INI
CS = 1.0
DT = jnp.float32
BIAS = dict(O_1=1.0, O_delta=0.8, O_delta2=0.3, O_s2=0.2, O_lap=0.1)
CACHE = Path(hc.CACHE_DIR) / "chunk_infer"
OUT = Path(os.environ.get("HYPPM_OUT", "../results"))
FRAMES = OUT / f"chunk_infer_{ELLIPTIC}_{OPT}_frames"
FRAMES.mkdir(parents=True, exist_ok=True)

NC = RES_G // N_CHUNK
NL = NC + 2 * BUF
DX = BOX / RES_G
BOX_L = NL * DX
K_MAX = onp.pi * RES_G / BOX / 4.0
LAM_FILT = onp.pi / (2 * DX)


def kmag_of(res, boxsize):
    kf = 2 * onp.pi / boxsize
    kx = onp.fft.fftfreq(res, d=1.0 / res) * kf
    kz = onp.fft.rfftfreq(res, d=1.0 / res) * kf
    return onp.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + kz[None, None, :] ** 2)


def chunk_origins():
    return [(a * NC, b * NC, c * NC)
            for a in range(N_CHUNK) for b in range(N_CHUNK) for c in range(N_CHUNK)]


def patch_idx(origin):
    return tuple(onp.arange(o - BUF, o - BUF + NL) % RES_G for o in origin)


def extract(gfield, origin):
    i, j, k = (jnp.asarray(a) for a in patch_idx(origin))
    return gfield[i][:, j][:, :, k]


def global_pieces(dL):
    """Both elliptic solves, on the WHOLE box. This is the change under test."""
    psi1 = fft_2lpt_psi1(dL, BOX)
    ops = build_operators_jax(dL, BOX, LAM_FILT)
    W = sum(BIAS[nm] * ops[nm] for nm in OPERATOR_NAMES)
    return psi1, W


def patch_pieces(dL_patch):
    """The same two solves done INSIDE the patch, on the patch's own periodic box -- exactly what
    `chunk_infer_parallel.py` does. Note the box size and the filter scale change with it."""
    psi1 = fft_2lpt_psi1(dL_patch, BOX_L)
    ops = build_operators_jax(dL_patch, BOX_L, LAM_FILT)
    W = sum(BIAS[nm] * ops[nm] for nm in OPERATOR_NAMES)
    return psi1, W


def identity_pieces(dL):
    """`ELLIPTIC="patch"`: nothing global to precompute; each chunk gets the raw field slice."""
    return dL, dL


def make_patch_dynamics(cosmo):
    """`chunk_infer_parallel.make_local_forward`'s dynamics verbatim -- buffered PERIODIC, same
    stepper, same schedule, same substep counts -- but taking `psi1` and the HEFT weight as
    INPUTS instead of recomputing them from the patch."""
    dx = DX
    tau = float(hyperbolic.critical_damping(CS, 2 * 2 * onp.pi / BOX_L))
    _s = driver.bullfrog_schedule(cosmo, A_INI, 1.0, N_P, dtype_num=64)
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

        ck = jax.checkpoint(step, static_argnums=0)
        for i in range(N_P):
            x, pi, phi, phi_prev = ck(i, x, pi, phi, phi_prev)
        mesh = scatter_multi_scan(x, W_patch.reshape(-1, 1).astype(DT), NL, BOX_L, CHUNK)[0]
        return mesh.astype(jnp.float64) / (n / NL ** 3)

    return fwd


def main():
    t_all = time.time()
    ndev = jax.local_device_count()
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOX, cosmo=hc.QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables()).cosmo
    print(f"=== chunked MAP [elliptic={ELLIPTIC}, opt={OPT}]: {RES_G}^3 / {BOX:.0f} Mpc, {N_CHUNK**3} cores of "
          f"{NC*DX:.0f} Mpc (+{BUF} buf -> {NL}^3), N_P={N_P}, {ndev} GPUs ===", flush=True)

    _d = onp.load(CACHE / f"dL_true_{RES_G}.npy")
    _s0 = float(onp.std(_d))
    dL_true = jnp.asarray(_d * ((SIGMA_IC / _s0) if SIGMA_IC > 0 else 1.0))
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
    del _d

    s2d, d2s, _lp = wfc.build_whitening(RES_G, BOX)
    fwd = make_patch_dynamics(cosmo)
    origins = chunk_origins()

    pieces = global_pieces if ELLIPTIC == "global" else identity_pieces
    P_t, W_t = pieces(dL_true)
    data = onp.zeros((RES_G,) * 3)
    # in "patch" mode the elliptic solves belong INSIDE the per-chunk model, so the mock has to
    # be generated the same way -- otherwise the truth would not be a stationary point of the
    # noiseless loss and the comparison would be measuring model mismatch, not the decomposition
    f_jit = jax.jit(fwd if ELLIPTIC == "global"
                    else (lambda dLp: fwd(*patch_pieces(dLp))))
    for o in origins:
        m = onp.asarray(f_jit(extract(P_t, o), extract(W_t, o)) if ELLIPTIC == "global"
                        else f_jit(extract(P_t, o)))
        data[o[0]:o[0] + NC, o[1]:o[1] + NC, o[2]:o[2] + NC] = \
            m[BUF:BUF + NC, BUF:BUF + NC, BUF:BUF + NC]
        del m
    rng = onp.random.default_rng(3)
    model_clean = data.copy()
    sigma = NOISE_FRAC * float(onp.std(data))
    noise = sigma * rng.normal(size=(RES_G,) * 3)
    data = data + noise
    data_j = jnp.asarray(data)
    del P_t, W_t
    print(f"    mock built in {time.time()-t_all:.1f}s  sigma={sigma:.5g}", flush=True)
    # Floor scaled off the COSMOLOGY's predicted linear rms at this grid, never off the field's
    # own std -- the latter rescales along with the bug and so catches nothing.
    cal.assert_evolved_is_nonlinear(
        model_clean, label="mock at z=0", raise_on_fail=False,
        p_target_grid=_p_tgt, boxsize=BOX)

    def chunk_loss(psi1_patch, W_patch, data_core):
        if ELLIPTIC == "patch":
            psi1_patch, W_patch = patch_pieces(psi1_patch)
        core = fwd(psi1_patch, W_patch)[BUF:BUF + NC, BUF:BUF + NC, BUF:BUF + NC]
        return 0.5 * jnp.sum((core - data_core) ** 2) / sigma ** 2

    vg = jax.pmap(jax.value_and_grad(chunk_loss, argnums=(0, 1)), in_axes=(0, 0, 0))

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
    rW, kc = onp.array(rW), onp.array(kc)
    print("    Wiener bound r_W(k): " + " ".join(f"{v:.4f}" for v in rW), flush=True)

    # the decisive per-wavevector diagnostic: (2,0,0) is the mode under test
    kf = 2 * onp.pi / BOX
    n1 = onp.fft.fftfreq(RES_G, d=1.0 / RES_G).astype(int)
    n3 = onp.fft.rfftfreq(RES_G, d=1.0 / RES_G).astype(int)
    SIGS = [(1, 0, 0), (1, 1, 0), (2, 0, 0), (2, 1, 0), (2, 2, 0), (3, 0, 0)]
    sig_mask = {}
    NX = n1[:, None, None]; NY = n1[None, :, None]; NZ = n3[None, None, :]
    absmax = onp.maximum(onp.maximum(abs(NX), abs(NY)), abs(NZ))
    ssum = NX ** 2 + NY ** 2 + NZ ** 2
    for sg in SIGS:
        tgt = sum(v * v for v in sg)
        sig_mask[sg] = (ssum == tgt) & (absmax == max(sg))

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
        sig = {}
        for sg, m in sig_mask.items():
            pa = float(onp.sum(onp.abs(A[m]) ** 2)); pb = float(onp.sum(onp.abs(B_true[m]) ** 2))
            cx = float(onp.sum((A[m] * onp.conj(B_true[m])).real))
            sig["".join(map(str, sg))] = [float(cx / onp.sqrt(max(pa * pb, 1e-300))),
                                          float(onp.sqrt(pa / max(pb, 1e-300)))]
        return onp.array(r), onp.array(pr), sig

    def value_grad(s):
        dL = s2d(s)
        (P, W), vjp_pieces = jax.vjp(pieces, dL)
        Pbar = jnp.zeros_like(P); Wbar = jnp.zeros_like(W)
        tot = 0.0
        for b0 in range(0, len(origins), ndev):
            grp = origins[b0:b0 + ndev]
            pp = jnp.stack([extract(P, o) for o in grp])
            ww = jnp.stack([extract(W, o) for o in grp])
            cc = jnp.stack([jax.lax.dynamic_slice(data_j, (o[0], o[1], o[2]), (NC, NC, NC))
                            for o in grp])
            f_i, (gp, gw) = vg(pp, ww, cc)
            tot += float(jnp.sum(f_i))
            for j, o in enumerate(grp):
                i_, j_, k_ = (jnp.asarray(a) for a in patch_idx(o))
                I, J, K = jnp.meshgrid(i_, j_, k_, indexing="ij")
                Pbar = Pbar.at[I, J, K].add(gp[j])
                Wbar = Wbar.at[I, J, K].add(gw[j])
            del pp, ww, cc, f_i, gp, gw
        g_dL = vjp_pieces((Pbar, Wbar))[0]
        del Pbar, Wbar, vjp_pieces
        _, vjp_s = jax.vjp(s2d, s)
        prior = 0.5 * float(jnp.sum((s - jnp.mean(s)) ** 2))
        return tot + prior, vjp_s(g_dL)[0] + (s - jnp.mean(s))

    # ---- optimizers. The inherited "sd" is the one every chunked-MAP result to date used, and
    # its lowest-shell `eta` oscillates over [-0.97, +1.00] for 30 iterations without settling.
    # The three alternatives below all attack that with curvature information the whitening does
    # not supply: whitening preconditions the PRIOR, and the oscillation is in the LIKELIHOOD's
    # own badly-scaled low-k directions -- exactly where `chunk_grad_lowk.py` measured the chunked
    # gradient to be 2.5x over-amplified.
    s = jnp.zeros((RES_G,) * 3)
    f, g = value_grad(s)
    d = -g
    gg = float(jnp.vdot(g, g))
    lr = 0.1 * onp.sqrt(s.size) / (onp.sqrt(gg) + 1e-30)
    mem = []                                   # L-BFGS (s_k, y_k, rho_k) pairs
    m_adam = jnp.zeros_like(s); v_adam = jnp.zeros_like(s)
    hist = []
    zc = RES_G // 2
    onp.save(FRAMES / "truth_slice.npy", onp.asarray(dL_true)[:, :, zc])

    def lbfgs_direction(g_, mem_):
        """Two-loop recursion. `H0` is scaled by the latest `y^T s / y^T y`, the standard choice."""
        q = g_
        alphas = []
        for sk, yk, rho in reversed(mem_):
            a = rho * float(jnp.vdot(sk, q))
            alphas.append(a)
            q = q - a * yk
        if mem_:
            sk, yk, _rho = mem_[-1]
            q = q * (float(jnp.vdot(sk, yk)) / max(float(jnp.vdot(yk, yk)), 1e-300))
        for (sk, yk, rho), a in zip(mem_, reversed(alphas)):
            b = rho * float(jnp.vdot(yk, q))
            q = q + (a - b) * sk
        return -q

    for it in range(ITERS):
        t_it = time.time()
        ok = False
        if OPT == "adam":
            # no line search: Adam's own per-coordinate rescaling IS the step control, and the
            # point of including it is to see whether a method that never tries to be monotone
            # behaves better than a monotone one on an oscillating direction.
            m_adam = 0.9 * m_adam + 0.1 * g
            v_adam = 0.999 * v_adam + 0.001 * g ** 2
            mh = m_adam / (1 - 0.9 ** (it + 1))
            vh = v_adam / (1 - 0.999 ** (it + 1))
            s = s - ADAM_LR * mh / (jnp.sqrt(vh) + 1e-12)
            f, g = value_grad(s)
            ok = True
        else:
            if OPT == "lbfgs":
                d = lbfgs_direction(g, mem)
                if float(jnp.vdot(d, -g)) <= 0:
                    d = -g
                lr = min(lr, 1.0) if mem else lr
            for _ in range(10):
                st = s + lr * d
                ft, gt = value_grad(st)
                if ft < f:
                    if OPT == "cg":
                        beta = max(0.0, float(jnp.vdot(gt, gt - g)) / max(gg, 1e-300))
                        if (it + 1) % 50 == 0:
                            beta = 0.0
                        gg = float(jnp.vdot(gt, gt))
                        d = -gt + beta * d
                        if float(jnp.vdot(d, -gt)) <= 0:
                            d = -gt
                    elif OPT == "lbfgs":
                        sk = st - s
                        yk = gt - g
                        sy = float(jnp.vdot(sk, yk))
                        if sy > 1e-12 * float(jnp.linalg.norm(sk) * jnp.linalg.norm(yk)):
                            mem.append((sk, yk, 1.0 / sy))
                            if len(mem) > LBFGS_M:
                                mem.pop(0)
                        lr = 1.0                  # a quasi-Newton step should be unit-scaled
                    else:
                        d = -gt
                    s, f, g, ok = st, ft, gt, True
                    if OPT != "lbfgs":
                        lr *= 1.7
                    break
                lr *= 0.35
        dL_now = s2d(s)
        r, pr, sig = diagnostics(dL_now)
        eta = r / onp.maximum(rW, 1e-12)
        hist.append(dict(it=it, loss=float(f), k=kc.tolist(), r=r.tolist(), pratio=pr.tolist(),
                         eta=eta.tolist(), r_W=rW.tolist(), sig=sig, wall=time.time() - t_it))
        onp.save(FRAMES / f"slice_{it:03d}.npy", onp.asarray(dL_now)[:, :, zc])
        print(f"    it {it:3d}  loss={f:.6e}  min eta(k<0.3)={eta[kc < 0.3].min():+.4f}  "
              f"r(200)={sig['200'][0]:+.4f} T(200)={sig['200'][1]:.4f}  "
              f"r(100)={sig['100'][0]:+.4f}  ({time.time()-t_it:.0f}s)", flush=True)
        with open(OUT / f"chunk_infer_{ELLIPTIC}_{OPT}.json", "w") as fh:
            json.dump(dict(res=RES_G, n_chunk=N_CHUNK ** 3, buf=BUF, n_p=N_P, ndev=ndev,
                           opt=OPT, elliptic=ELLIPTIC, k_max=float(K_MAX), sigma=sigma,
                           history=hist), fh, indent=1)
        if not ok:
            print("    line search failed; stopping", flush=True)
            break
        gc.collect()
    onp.save(FRAMES / "dL_final.npy", onp.asarray(s2d(s)).astype(onp.float32))
    onp.save(FRAMES / "dL_true.npy", onp.asarray(dL_true).astype(onp.float32))
    ef = onp.array(hist[-1]["eta"])
    print(f"\n    GATE eta(k) >= 0.90 for k<0.3 : min={ef[kc < 0.3].min():.4f}  "
          f"{'PASS' if ef[kc < 0.3].min() >= 0.90 else 'FAIL'}", flush=True)
    print("    per-wavevector r / T at the final iterate:", flush=True)
    for sg, v in hist[-1]["sig"].items():
        print(f"      ({sg[0]},{sg[1]},{sg[2]})  r={v[0]:+.4f}  T={v[1]:.4f}", flush=True)
    print(f"    total {time.time()-t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
