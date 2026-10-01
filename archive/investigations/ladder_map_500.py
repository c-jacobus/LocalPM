"""A resolution ladder 256 -> 320 -> 384 -> 512 with k_max AND step count slaved to the rung,
run as a MAP chain on a 500 Mpc/h sub-box of the 1 Gpc/h Quijote super-box.

WHY RETRY. `LADDER_RESULTS.md` retired the resolution ladder: it cost 0.235x a direct solve but
LOST to it in every shell, and Gate L3-physical failed with a 16-27% AMPLITUDE deficit inside
`k_Nyq/4`, apparently needing `R_nyq ~ 18-20` to be clean. Two things have changed since:

  1. **sec 20 measured the band slaving and it is right.** Against real Quijote N-body, 1% phase
     agreement (`1-r`) holds to `0.24-0.27 k_Nyq` at every resolution from 256 to 512. That is
     `R_nyq = 4`, exactly what `ladder_schedule.kmax_for_ngrid` assumes. So the coarse rungs DO
     carry usable phase information out to their nominal band edge.
  2. **The failure was amplitude, and amplitude is what T(k) absorbs.** sec 20 also measured
     that: a degree-3 `T(k)` moves the 5% P-ratio reach from `k = 0.056` to `0.256` at RES=256,
     and after T the 5% reach is nearly FLAT across resolution (0.23-0.26). A coarse rung's
     amplitude deficit is not evidence that the rung is uninformative -- it is a smooth
     systematic with a known, cheap, already-validated nuisance.

So the retry is specifically: keep `R_nyq = 4` band slaving, and give every rung its own `T(k)`,
profiled at rung entry the way sec 3.4's bias refit is. The question is whether the ladder now
beats a direct solve at EQUAL COST, which is the thing it failed before.

SCOPE, stated. The 500 Mpc/h core is cut from the Gpc super-box's real Quijote IC phases and run
PERIODIC -- it does not use the open-boundary/buffer machinery, so it is missing the super-box
tidal field that `hyppm.chunked` exists to supply. That is a real approximation and it is
identical in both arms, so it cannot favour either; it would matter for an absolute accuracy
claim, which this is not. The forward model is HEFT-bias-weighted matter (no RSD/FoG layer) --
the ladder question is about the dynamics and the band, and the RSD layer is resolution-agnostic
on top of it.

Usage: LM_BUDGET=6 python3 ladder_map_500.py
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
from ladder_prolong import prolong_whitened
from discodj import DiscoDJ

BOX = float(os.environ.get("LM_BOX", 500.0))          # the sub-box
BOX_SUPER = 1000.0
RUNGS = [int(v) for v in os.environ.get("LM_RUNGS", "256,320,384,512").split(",")]
NP_RUNGS = [int(v) for v in os.environ.get("LM_NP", "4,5,6,8").split(",")]
R_NYQ = float(os.environ.get("LM_RNYQ", 4.0))
BUDGET = float(os.environ.get("LM_BUDGET", 6.0))      # in final-rung gradient equivalents
CHUNK = int(os.environ.get("LM_CHUNK", 500_000))
NOISE_FRAC = 0.10
T_MIN, T_MAX = 0.2, 5.0   # bounds on the profiled transfer nuisance
A_INI = hc.A_INI
CS = 1.0
DT = jnp.float32
BIAS = dict(O_1=1.0, O_delta=0.8, O_delta2=0.3, O_s2=0.2, O_lap=0.1)
CACHE = Path(hc.CACHE_DIR) / "ladder500"
CACHE.mkdir(parents=True, exist_ok=True)
OUT = Path(os.environ.get("HYPPM_OUT", "../results"))


def k_arrays(res, boxsize):
    kf = 2 * onp.pi / boxsize
    kx = onp.fft.fftfreq(res, d=1.0 / res) * kf
    kz = onp.fft.rfftfreq(res, d=1.0 / res) * kf
    kmag = onp.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + kz[None, None, :] ** 2)
    dx = boxsize / res
    lam = 2.0 * (3.0 - onp.cos(kx[:, None, None] * dx) - onp.cos(kx[None, :, None] * dx)
                 - onp.cos(kz[None, None, :] * dx)) / dx ** 2
    return kmag, lam


def fourier_restrict(dk_fine, nf, nc):
    """rfft(nf) -> rfft(nc) by truncation; the exact adjoint of zero-padding."""
    if nf == nc:
        return dk_fine
    h = nc // 2
    out = onp.zeros((nc, nc, h + 1), dtype=complex)
    out[:h, :h, :] = dk_fine[:h, :h, :h + 1]
    out[:h, -h:, :] = dk_fine[:h, -h:, :h + 1]
    out[-h:, :h, :] = dk_fine[-h:, :h, :h + 1]
    out[-h:, -h:, :] = dk_fine[-h:, -h:, :h + 1]
    return out * (nc / nf) ** 3


# ---------------------------------------------------------------- the model at one rung
def make_rung(res, n_p, cosmo):
    dx = BOX / res
    tau = float(hyperbolic.critical_damping(CS, 2 * 2 * onp.pi / BOX))
    lam_filt = onp.pi / (2 * dx)
    _sch = driver.bullfrog_schedule(cosmo, A_INI, 1.0, n_p, dtype_num=64)
    _m, _d = driver.subcycle_counts(cosmo, _sch["all_a"], dx, CS)
    sch = {k: [float(v) for v in _sch[k]] for k in ("alpha", "beta", "ddrift1", "ddrift2")}
    m_n = [int(v) for v in _m]
    deta_n = [float(v) for v in _d]
    n = res ** 3
    kmag, lam_d = k_arrays(res, BOX)
    kmag_j = jnp.asarray(kmag)

    def build_q():
        i = jnp.arange(res, dtype=jnp.float64) * dx
        return jnp.stack(jnp.meshgrid(i, i, i, indexing="ij"), axis=-1).reshape(-1, 3)

    def forward(dL):
        ops = build_operators_jax(dL, BOX, lam_filt)
        w = sum(BIAS[nm] * ops[nm] for nm in OPERATOR_NAMES).reshape(-1).astype(DT)
        del ops
        psi1 = fft_2lpt_psi1(dL, BOX).reshape(-1, 3)
        x, pi = driver.initial_state(cosmo, build_q(), psi1, 0.0, A_INI)
        x, pi = x.astype(DT), pi.astype(DT)
        del psi1
        phi = jnp.zeros((res,) * 3, dtype=DT)
        phi_prev = phi

        # One checkpointed BullFrog step. Without this the backward stores every step's
        # intermediates and the gradient OOMs well before the final rung -- sec 16/17.
        def step(i, x, pi, phi, phi_prev):
            x_mid = x + DT(sch["ddrift1"][i]) * pi
            d = scatter_multi_scan(x_mid, jnp.ones((n, 1), dtype=DT), res, BOX, CHUNK)[0]
            d = d / (n / res ** 3) - 1.0
            phi, phi_prev = driver.field_subcycle(phi, phi_prev, d, dx, deta_n[i], CS, tau,
                                                  m_n[i])
            acc = jnp.stack([-gradient(phi, dx, axis=a) for a in range(3)], axis=0)
            A = gather_multi(acc, x_mid, res, BOX, CHUNK)
            pi = DT(sch["alpha"][i]) * pi + DT(sch["beta"][i]) * A
            return x_mid + DT(sch["ddrift2"][i]) * pi, pi, phi, phi_prev

        ck = jax.checkpoint(step, static_argnums=0)
        for i in range(n_p):
            x, pi, phi, phi_prev = ck(i, x, pi, phi, phi_prev)
        mesh = scatter_multi_scan(x, w.reshape(-1, 1), res, BOX, CHUNK)[0]
        return mesh.astype(jnp.float64) / (n / res ** 3)

    return dict(res=res, n_p=n_p, dx=dx, forward=forward, kmag=kmag, kmag_j=kmag_j,
                lam_d=lam_d, substeps=int(sum(m_n)),
                k_max=float(onp.pi * res / BOX / R_NYQ))


def fit_T(model_k, data_k, kmag, lam_d, k_max, deg=3, w_band=10.0):
    """Profile a degree-3 T(k) in `lambda_disc` at rung entry, c0 pinned, in-band weight
    normalised, tapered to 1 above `k_max` -- the three rules sec 20 had to rediscover."""
    nb = 24
    edges = onp.linspace(kmag[kmag > 0].min(), k_max, nb + 1)
    tgt = onp.ones(kmag.shape)
    acc = onp.ones(nb)
    for i in range(nb):
        m = (kmag >= edges[i]) & (kmag < edges[i + 1])
        if m.sum() < 8:
            continue
        pm = float(onp.sum(onp.abs(model_k[m]) ** 2))
        pd = float(onp.sum(onp.abs(data_k[m]) ** 2))
        acc[i] = onp.sqrt(max(pd, 1e-30) / max(pm, 1e-30))
        tgt[m] = acc[i]
    tgt[kmag > k_max] = 1.0
    inb = (kmag <= k_max).ravel()
    n_in, n_out = max(int(inb.sum()), 1), max(int((~inb).sum()), 1)
    w = onp.where(inb, w_band * n_out / n_in, 1.0)
    # CLAMP the per-shell target before fitting. `sqrt(P_data/P_model)` DIVERGES when the model
    # has little power -- which is exactly the state at rung entry if the previous rung ran few
    # iterations, since the parameter is still near zero. Measured: a rung entered after a single
    # iteration profiled a T large enough to send the loss to 1.6e16 and the chain never
    # recovered. This is also just the project's standing rule that a fitted operator must be
    # BOUNDED everywhere it will be evaluated, applied to the profiling target rather than to the
    # polynomial.
    tgt = onp.clip(tgt, T_MIN, T_MAX)
    V = onp.stack([lam_d.ravel() ** p for p in range(1, deg + 1)], axis=1)
    c, *_ = onp.linalg.lstsq(V * onp.sqrt(w)[:, None], (tgt.ravel() - 1.0) * onp.sqrt(w),
                             rcond=None)
    T = 1.0 + V @ c
    return jnp.asarray(onp.clip(T, T_MIN, T_MAX).reshape(lam_d.shape))


def main():
    t_all = time.time()
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOX, cosmo=hc.QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables()).cosmo
    res_f, np_f = RUNGS[-1], NP_RUNGS[-1]

    # ---- whitening per rung. `build_whitening` returns (s_to_delta, delta_to_s, logprior)
    # and works on a REAL-SPACE whitened field s with std ~ 1; `prolong_whitened` works on rfft
    # arrays, so the bridge is rfftn -> prolong -> irfftn, with the irfftn normalisation folded
    # out so that a prolonged s keeps the coarse field's variance on the shared modes.
    import whitened_fourier_coords as wfc
    whit = {r: wfc.build_whitening(r, BOX) for r in RUNGS}

    def prolong_s(s_c, nf):
        nc = s_c.shape[0]
        if nc == nf:
            return s_c
        s_hat = prolong_whitened(jnp.fft.rfftn(s_c), nf)
        return jnp.fft.irfftn(s_hat, s=(nf,) * 3) * (nf / nc) ** 3

    # ---- truth: real Quijote phases, cut to the 500 Mpc sub-box, at the FINAL rung
    tp = CACHE / f"dL_true_{res_f}_{int(BOX)}.npy"
    if tp.exists():
        dL_true = jnp.asarray(onp.load(tp))
    else:
        disp = onp.load(Path(hc.QUIJOTE_DIR) / "disp_IC.npy")
        D_ai = float(forcesplit.growth_D(cosmo, A_INI))
        # delta_L from the super-box Zel'dovich displacement: delta = -div(Psi)/D
        d = onp.zeros((512, 512, 512))
        for a in range(3):
            d += (onp.roll(disp[..., a], -1, axis=a) - onp.roll(disp[..., a], 1, axis=a)) / (
                2 * (BOX_SUPER / 512))
        del disp
        d = -d / D_ai
        half = 512 * int(BOX) // int(BOX_SUPER)
        sub = d[:half, :half, :half]
        del d
        gc.collect()
        # bring the cut sub-box to the final rung's mesh by exact Fourier resampling
        if res_f <= half:
            dk = onp.fft.rfftn(sub)
            dL_true = jnp.asarray(onp.fft.irfftn(
                fourier_restrict(dk, half, res_f) if res_f < half else dk, s=(res_f,) * 3))
        else:
            # A REAL constraint, not a workaround. A 500 Mpc/h sub-box of the 512^3 Quijote
            # super-box inherits dx = 1.9531 Mpc/h, i.e. exactly 256 cells: the super-box IC
            # simply does not contain modes above k_Nyq(256, 500 Mpc) = 1.608 h/Mpc. A ladder
            # whose final rung is finer than 256 on this sub-box is asking for information
            # Quijote never had. Above that rung the truth is DRAWN FROM THE PRIOR at the final
            # resolution, with the Quijote-derived modes kept where they exist -- so the
            # low-k phases are still real and the ladder question is still well posed, but the
            # small scales are synthetic and are labelled as such.
            import whitened_fourier_coords as _w
            s2d_f = _w.build_whitening(res_f, BOX)[0]
            rng0 = onp.random.default_rng(11)
            base = onp.asarray(s2d_f(jnp.asarray(rng0.normal(size=(res_f,) * 3))))
            dk_f = onp.fft.rfftn(base)
            dk_c = onp.fft.rfftn(sub)
            h = half // 2                      # splice the REAL low-k modes back in
            for a in (slice(0, h), slice(-h, None)):
                for b in (slice(0, h), slice(-h, None)):
                    dk_f[a, b, :h] = dk_c[a, b, :h] * (res_f / half) ** 3
            dL_true = jnp.asarray(onp.fft.irfftn(dk_f, s=(res_f,) * 3))
        onp.save(tp, onp.asarray(dL_true))
    dL_true = dL_true * (0.05 / float(jnp.std(dL_true)))
    print(f"=== ladder MAP, {BOX:.0f} Mpc/h sub-box of the {BOX_SUPER:.0f} super-box ===")
    print(f"    rungs {RUNGS}  N_P {NP_RUNGS}  R_nyq={R_NYQ}  budget={BUDGET} x final-grad",
          flush=True)

    rungs = {r: make_rung(r, p, cosmo) for r, p in zip(RUNGS, NP_RUNGS)}
    for r in RUNGS:
        print(f"    rung {r}: dx={rungs[r]['dx']:.4f} k_Nyq={onp.pi*r/BOX:.3f} "
              f"k_max={rungs[r]['k_max']:.3f} N_P={rungs[r]['n_p']} "
              f"substeps={rungs[r]['substeps']}", flush=True)

    # ---- mock data at the final rung
    t0 = time.time()
    d_model_true = jax.jit(rungs[res_f]["forward"])(dL_true)
    jax.block_until_ready(d_model_true)
    print(f"    mock forward at {res_f}: {time.time()-t0:.1f}s", flush=True)
    rng = onp.random.default_rng(7)
    sigma = NOISE_FRAC * float(jnp.std(d_model_true))
    data_f = onp.asarray(d_model_true) + sigma * rng.normal(size=(res_f,) * 3)
    data_k_f = onp.fft.rfftn(data_f)
    del d_model_true
    gc.collect()

    # cost model, measured: gradient cost ~ res^3 x substeps
    def cost(r):
        return (r / res_f) ** 3 * rungs[r]["substeps"] / rungs[res_f]["substeps"]

    results = dict(box=BOX, rungs=RUNGS, n_p=NP_RUNGS, r_nyq=R_NYQ, budget=BUDGET,
                   cost={str(r): cost(r) for r in RUNGS}, arms={})
    print(f"    relative gradient cost: "
          f"{ {r: round(cost(r), 4) for r in RUNGS} }", flush=True)
    with open(OUT / "ladder_map_500.json", "w") as fh:
        json.dump(results, fh, indent=1)
    print(f"    setup {time.time()-t_all:.1f}s", flush=True)

    # ---- likelihood pieces per rung: restricted data, restricted noise level, band window
    noise_f = sigma * rng.normal(size=(res_f,) * 3)
    data_f2 = onp.asarray(data_f)
    per_rung = {}
    for r in RUNGS:
        dk = fourier_restrict(data_k_f, res_f, r)
        d_r = onp.fft.irfftn(dk, s=(r,) * 3)
        n_r = onp.fft.irfftn(fourier_restrict(onp.fft.rfftn(noise_f), res_f, r), s=(r,) * 3)
        sig_r = float(onp.std(n_r))
        km = rungs[r]["kmag"]
        kmx = rungs[r]["k_max"]
        # smooth band window: 1 inside k_max, rolling to 0 by 1.15 k_max
        t = onp.clip((km - kmx) / (0.15 * kmx), 0.0, 1.0)
        W = jnp.asarray(1.0 - t * t * (3 - 2 * t))
        per_rung[r] = dict(data=jnp.asarray(d_r), data_k=jnp.asarray(dk), sigma=sig_r, W=W)
        print(f"    rung {r}: sigma_r={sig_r:.5g}  in-band modes={int((km<=kmx).sum())}",
              flush=True)

    def make_loss(r, T):
        rg = rungs[r]
        pr = per_rung[r]
        s2d = whit[r][0]
        inv2 = 1.0 / (pr["sigma"] ** 2 * r ** 3)

        def loss(s):
            dL = s2d(s)
            mk = jnp.fft.rfftn(rg["forward"](dL)) * T
            resid = (mk - pr["data_k"]) * pr["W"]
            chi2 = 0.5 * inv2 * jnp.sum(jnp.abs(resid) ** 2) * 2.0
            pri = 0.5 * jnp.sum((s - jnp.mean(s)) ** 2)
            return chi2 + pri

        return loss

    def profile_T(r, s):
        """Fit this rung's T(k) once, at rung entry -- the same place sec 3.4 refits the bias."""
        rg = rungs[r]
        mk = onp.asarray(jnp.fft.rfftn(rg["forward"](whit[r][0](s))))
        return fit_T(mk, onp.asarray(per_rung[r]["data_k"]), rg["kmag"], rg["lam_d"],
                     rg["k_max"])

    # ---- shared MAP driver: normalised steepest descent with a backtracking line search
    def run_map(schedule, label):
        """`schedule` is [(res, n_p, budget_in_final_grad_equivalents), ...]."""
        spent, hist = 0.0, []
        s = jnp.zeros((schedule[0][0],) * 3)
        t0 = time.time()
        for (r, _np_, bud) in schedule:
            s = prolong_s(s, r)
            T = profile_T(r, s)
            loss = make_loss(r, T)
            vg = jax.jit(jax.value_and_grad(loss))
            f, g = vg(s)
            spent += cost(r)
            # Calibrate the first step from a single probe rather than a guessed prefactor: a
            # bad initial `lr` spends the whole rung budget on rejected line-search evaluations,
            # which is what made a first version of this give the direct arm one iteration.
            gn = float(jnp.linalg.norm(g)) + 1e-30
            scale = float(jnp.std(s)) if float(jnp.std(s)) > 0 else 1.0
            lr = 0.1 * scale * jnp.sqrt(s.size) / gn
            it = 0
            while spent < bud:
                ok = False
                for _ in range(12):
                    st = s - lr * g
                    ft, gt = vg(st)
                    spent += cost(r)
                    if float(ft) < float(f):
                        s, f, g, ok = st, ft, gt, True
                        lr *= 1.7
                        break
                    lr *= 0.35
                    if spent >= bud:
                        break
                it += 1
                if not ok:
                    break
            hist.append(dict(res=r, iters=it, loss=float(f), spent=spent,
                             wall=time.time() - t0))
            print(f"    [{label}] rung {r}: {it} iters, loss {float(f):.5e}, "
                  f"spent {spent:.2f}, {time.time()-t0:.0f}s", flush=True)
        return s, hist, time.time() - t0

    # ---- the two arms, matched on cost
    shares = onp.array([cost(r) ** -0.5 for r in RUNGS])
    shares = shares / shares.sum()
    cum = onp.cumsum(shares) * BUDGET
    ladder_sched = [(r, p, float(c)) for r, p, c in zip(RUNGS, NP_RUNGS, cum)]
    direct_sched = [(res_f, np_f, BUDGET)]

    arms = {}
    for label, sched in (("ladder", ladder_sched), ("direct", direct_sched)):
        s_end, hist, wall = run_map(sched, label)
        dL_end = whit[res_f][0](prolong_s(s_end, res_f))
        A = onp.asarray(jnp.fft.rfftn(dL_end - jnp.mean(dL_end)))
        B = onp.asarray(jnp.fft.rfftn(dL_true - jnp.mean(dL_true)))
        km = rungs[res_f]["kmag"]
        edges = onp.linspace(km[km > 0].min(), rungs[res_f]["k_max"], 13)
        tbl = []
        for i in range(12):
            m = (km >= edges[i]) & (km < edges[i + 1])
            if m.sum() < 8:
                continue
            pa = float(onp.sum(onp.abs(A[m]) ** 2)); pb = float(onp.sum(onp.abs(B[m]) ** 2))
            cx = float(onp.sum((A[m] * onp.conj(B[m])).real))
            tbl.append([float(0.5 * (edges[i] + edges[i + 1])),
                        float(cx / onp.sqrt(max(pa * pb, 1e-300))), float(pa / max(pb, 1e-300))])
        arms[label] = dict(history=hist, wall_s=wall, r_table=tbl)
        print(f"    [{label}] wall {wall:.0f}s   r(k): "
              + " ".join(f"{t[1]:+.3f}" for t in tbl), flush=True)
        del s_end, dL_end
        gc.collect()

    results["arms"] = arms
    with open(OUT / "ladder_map_500.json", "w") as fh:
        json.dump(results, fh, indent=1)
    print(f"\n    total {time.time()-t_all:.0f}s", flush=True)



if __name__ == "__main__":
    main()
