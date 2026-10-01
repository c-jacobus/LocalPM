"""A full differentiable forward model on one A100-40GB at 512^3 / 1 Gpc/h, float32:

    white noise s -> FFT 2LPT ICs (fft_reference.fft_ic) -> BullFrog N_P steps with the SPLIT force
    (L0 multigrid long range + Gaussian-sum short range, S-G0 eps = 0) and the REVERSIBLE adjoint
    (hyppm/gravity/split/adjoint.py) -> collapse-tracer galaxies, plane-parallel RSD, per-level FoG
    (the production painting of fftfree_ic_production_bench.py) -> scalar loss;  jax.vjp w.r.t. s.

Deposits and gathers: the custom-VJP TSC primitives `paint_gather.scatter_multi_scan` /
`gather_multi` (DISCO-DJ's scatter/gather VJP materialises f64[n, 27, 3] = 87 GiB at 512^3).
Checkpoints: the IC stage and each painting level; the dynamics needs none (reversible).

    CUDA_VISIBLE_DEVICES=0 GG_RES=64  python investigations/gravity_split_gpc_grad.py check
    CUDA_VISIBLE_DEVICES=0 GG_RES=512 python investigations/gravity_split_gpc_grad.py run
"""
import json
import os
import sys
import time

import numpy as onp
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from hyppm import driver  # noqa: E402
from hyppm.ic import gauss_fit as gf, sepconv as sc, fft_reference  # noqa: E402
from hyppm.paint_gather import scatter_multi_scan, gather_multi  # noqa: E402
from hyppm.gravity.split import long_range as lr, short_range_gsum as sg, adjoint as adj  # noqa: E402
from hyppm.inference import heft_common as hc  # noqa: E402
from hyppm.tracer import halo_surrogate as hs  # noqa: E402
from hyppm.tracer import hs_collapse_anneal as A  # noqa: E402

REPO = os.path.join(os.path.dirname(__file__), "..")
RES = int(os.environ.get("GG_RES", 64))
DX = 1000.0 / 512
BOX = RES * DX
N_P = int(os.environ.get("GG_NP", 8))
A_INI, A_END = 0.01, 1.0
LEVELS = list(range(4, 14))
DT = jnp.float32
CHUNK = int(os.environ.get("GG_CHUNK", 2 ** 21))


def build():
    pk = gf.load_pk()
    cosmo = hc.build_cosmo()
    Bb, tau_l, masses, bvec, sig_los, gamma = A.load_collapse_config()
    lad = hs.build_ladder(DX, RES)
    sched = driver.bullfrog_schedule(cosmo, A_INI, A_END, N_P)
    consts = [(sched["ddrift1"][n], sched["ddrift2"][n], sched["alpha"][n], sched["beta"][n]) for n in range(N_P)]
    spec, info = sg.fit_kernel_potential(1.8, DX)     # 3 passes/term + 1 derivative: 4.9 vs 9.3 GiB temp at 512^3
    n = RES ** 3
    ch = min(CHUNK, n)

    def acc(x):
        m = scatter_multi_scan(x, jnp.ones((n, 1), DT), RES, BOX, ch)[0].reshape((RES,) * 3)
        d = m * (RES ** 3 / n) - 1.0
        F = lr.long_range_force_periodic(d, DX, F=4, alpha=1.8, order=5, n_v=2, n_dc=2) + sg.force_periodic_potential(d, spec)
        return gather_multi(F.astype(DT).reshape(3, RES, RES, RES), x, RES, BOX, ch).astype(DT)

    run, forward, recon = adj.make_run(consts, acc)
    ax = onp.arange(RES) * DX
    q = jnp.asarray(onp.stack(onp.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3), DT)
    growth = float(A_END * cosmo.Dplusda(A_END))
    fog = {l: tuple(gf.gauss_stencil(sig_los[l], DX, 4.0)[1].tolist()) for l in LEVELS}

    @jax.checkpoint
    def ics(s):
        dL, p1, p2 = fft_reference.fft_ic(s, DX, pk, dealias=False)
        x0, pi0 = driver.initial_state(cosmo, q, jnp.moveaxis(p1, 0, -1).reshape(-1, 3),
                                       jnp.moveaxis(p2, 0, -1).reshape(-1, 3), A_INI)
        return dL, x0.astype(DT), pi0.astype(DT)

    def smear_z(f, taps):
        J = (len(taps) - 1) // 2
        return sc.conv1d_valid(jnp.pad(f, ((0, 0), (0, 0), (J, J)), mode="wrap"), taps, 2)

    from jax.scipy.special import log_ndtr

    def paint(x, pi, dL):
        """The collapse-ladder RSD painting, reorganised for a lean reverse pass (same arithmetic as
        hs.survival_totals + hs.first_crossing_iter + the production deposit loop):
          * the smoothing chain is computed ONCE and every level's smoothed field kept (linear chain:
            its adjoint needs nothing else);
          * log-survival fields are recomputed in the second pass, never held as a list;
          * each level's weight, deposit and FoG smear form ONE checkpoint over (smoothed field,
            survival-above term, RSD positions): no level's weight field outlives the level, and the
            scatter's own weight residual never exists outside it.
        Holding every level's p_l/d_l, then every level's log-survival and weight field, OOMed the
        512^3 gradient (prefix-replay VJPs needed 23-26 GiB of temporaries)."""
        pos_s = x + (pi[:, 2:3] * growth) * jnp.asarray([0.0, 0.0, 1.0], DT)
        outs, out = [], dL
        for lv in lad.levels:
            out = hs.smooth_passes(out, lv.a, lv.n_pass)
            outs.append(out)
            if lv.decimate_after:
                out = hs.decimate(out)
        # checkpointed: linearising log_ndtr at 16 levels x 2 passes otherwise stores its own
        # intermediates as fresh 0.5 GiB residuals each; with the checkpoint the residual is o itself
        _ls = {lv.index: jax.checkpoint(lambda o, _b=float(Bb[lv.index]), _t=float(tau_l[lv.index]):
                                         log_ndtr(-(o - _b) / _t)) for lv in lad.levels}
        ls = lambda o, lv: _ls[lv.index](o)
        T = {}
        for lv, o in zip(lad.levels, outs):
            T[lv.n_dec] = T.get(lv.n_dec, 0.0) + ls(o, lv)
        for n_dec in (sorted(T, reverse=True)[:-1] if len(T) > 1 else []):
            T[n_dec - 1] = T.get(n_dec - 1, 0.0) + hs.prolong(T[n_dec])
        running = {}
        d_s = jnp.zeros((RES,) * 3, DT)
        for lv, o in zip(lad.levels, outs):
            running[lv.n_dec] = running.get(lv.n_dec, 0.0) + ls(o, lv)
            if lv.index not in LEVELS:
                continue

            @jax.checkpoint
            def level(o, surv_above, pos_s, _lv=lv):
                z = (o - Bb[_lv.index]) / tau_l[_lv.index]
                w = jnp.exp(log_ndtr(z) + surv_above) * hs.peak_weight(o, lad.dx_at(_lv.n_dec), mode="hessian", sharp=1.0)
                if _lv.n_dec:
                    w = hs.prolong(w, _lv.n_dec) / (8.0 ** _lv.n_dec)
                dep = scatter_multi_scan(pos_s, (bvec[f"C{_lv.index}"] * w).reshape(-1, 1).astype(DT), RES, BOX, ch)
                return smear_z(dep[0].reshape((RES,) * 3), fog[_lv.index])
            d_s = d_s + level(o, T[lv.n_dec] - running[lv.n_dec], pos_s)
        return d_s

    def paint_reference(x, pi, dL):
        """The production painting, unmodified structure (for the RES=64 equivalence check)."""
        pos_s = x + (pi[:, 2:3] * growth) * jnp.asarray([0.0, 0.0, 1.0], DT)
        tot = hs.survival_totals(dL, lad, Bb, tau_l)
        d_s = jnp.zeros((RES,) * 3, DT)
        for L, p_l, d_l in hs.first_crossing_iter(dL, lad, Bb, tau_l, tot):
            if L.index not in LEVELS:
                continue
            w = p_l * hs.peak_weight(d_l, lad.dx_at(L.n_dec), mode="hessian", sharp=1.0)
            if L.n_dec:
                w = hs.prolong(w, L.n_dec) / (8.0 ** L.n_dec)
            dep = scatter_multi_scan(pos_s, (bvec[f"C{L.index}"] * w).reshape(-1, 1).astype(DT), RES, BOX, ch)
            d_s = d_s + smear_z(dep[0].reshape((RES,) * 3), fog[L.index])
        return d_s

    target = jax.random.normal(jax.random.PRNGKey(11), (RES,) * 3, DT)

    paint_loss = lambda x, pi, d: jnp.sum(paint(x, pi, d) * target) / RES ** 3
    paint_vg = jax.jit(jax.value_and_grad(paint_loss, argnums=(0, 1, 2)))

    def level_out(dL, pos_s, want):
        """Level `want`'s smeared RSD deposit from (dL, pos_s), recomputing the whole ladder prefix
        (the survival total needs every level on its grid)."""
        outs, out = [], dL
        for lv in lad.levels:
            out = hs.smooth_passes(out, lv.a, lv.n_pass)
            outs.append(out)
            if lv.decimate_after:
                out = hs.decimate(out)
        ls = lambda o, lv: jax.checkpoint(lambda o: log_ndtr(-(o - float(Bb[lv.index])) / float(tau_l[lv.index])))(o)
        T = {}
        for lv, o in zip(lad.levels, outs):
            T[lv.n_dec] = T.get(lv.n_dec, 0.0) + ls(o, lv)
        for n_dec in (sorted(T, reverse=True)[:-1] if len(T) > 1 else []):
            T[n_dec - 1] = T.get(n_dec - 1, 0.0) + hs.prolong(T[n_dec])
        running = {}
        for lv, o in zip(lad.levels, outs):
            running[lv.n_dec] = running.get(lv.n_dec, 0.0) + ls(o, lv)
            if lv.index != want:
                continue
            z = (o - Bb[lv.index]) / tau_l[lv.index]
            w = jnp.exp(log_ndtr(z) + T[lv.n_dec] - running[lv.n_dec]) * \
                hs.peak_weight(o, lad.dx_at(lv.n_dec), mode="hessian", sharp=1.0)
            if lv.n_dec:
                w = hs.prolong(w, lv.n_dec) / (8.0 ** lv.n_dec)
            dep = scatter_multi_scan(pos_s, (bvec[f"C{lv.index}"] * w).reshape(-1, 1).astype(DT), RES, BOX, ch)
            return smear_z(dep[0].reshape((RES,) * 3), fog[lv.index])
        raise KeyError(want)

    # the loss is LINEAR in the painted field, so its gradient is the sum over levels of each level's
    # own VJP applied to the same cotangent: one small compiled function per level, called in turn
    # (one jit over all ten levels asked XLA for 64.9 GiB of temporaries -- unrolled, overlapping)
    level_vjp = {l: jax.jit(lambda dL, pos_s, ct, _l=l: (lambda o, f: (o, f(ct)))(
        *jax.vjp(lambda d, p: level_out(d, p, _l), dL, pos_s))) for l in LEVELS}

    def paint_value_and_grad(pos_s, dL):
        """Returns (L, (g_pos_s, g_dL)); the caller maps g_pos_s back to (x, pi)."""
        ct = target / RES ** 3
        L = 0.0
        g_dL = jnp.zeros_like(dL)
        g_pos = jnp.zeros_like(pos_s)
        for l in LEVELS:
            o, (a, b) = level_vjp[l](dL, pos_s, ct)
            L = L + jnp.sum(o * ct)
            g_dL, g_pos = g_dL + a, g_pos + b
            del o, a, b
        return L, (g_pos, g_dL)

    def staged_grad(s, log=print):
        """d loss / d s in explicit phases, freeing each phase's inputs and pullbacks as soon as they
        are consumed (a single value_and_grad keeps them all resident; at 512^3 it missed by 512 MiB)."""
        def mem(tag):
            st = jax.devices()[0].memory_stats() or {}
            log(f"  [{tag}] in use {st.get('bytes_in_use', 0) / 2 ** 30:.2f} GiB, peak {st.get('peak_bytes_in_use', 0) / 2 ** 30:.2f}")
        (dL, x0, pi0), vjp_ics = jax.vjp(ics, s)
        mem("ics")
        xN, piN = run.forward(x0, pi0)
        del x0, pi0
        # the reversible backward needs only (x_N, pi_N); park them on the host while the painting's
        # own backward runs (its residual is the RSD positions, not x_N / pi_N): 3.2 GiB at 512^3
        xN_h, piN_h = onp.asarray(xN), onp.asarray(piN)
        mem("dynamics forward")
        # ONE compiled function for the painting's value and gradient: run eagerly, the VJP is
        # interpreted primitive by primitive, with no fusion or buffer planning (it OOMed with 27 GiB
        # free, while one level's compiled VJP needs 8.5 GiB of temporaries)
        pos_s = xN + (piN[:, 2:3] * growth) * jnp.asarray([0.0, 0.0, 1.0], DT)
        del xN, piN                        # host copies are parked; the painting needs pos_s only
        L, (gx, gdL) = paint_value_and_grad(pos_s, dL)
        del pos_s, dL
        gpi = jnp.zeros_like(gx).at[:, 2].set(growth * gx[:, 2])     # pos_s = x + growth pi_z e_z
        mem("paint value+grad")
        gx0, gpi0 = run.backward(jnp.asarray(xN_h), jnp.asarray(piN_h), gx, gpi)
        del gx, gpi, xN_h, piN_h
        mem("dynamics backward")
        (gs,) = vjp_ics((gdL, gx0, gpi0))
        del vjp_ics
        mem("ics backward")
        return L, gs

    def model(s, reversible=True):
        dL, x0, pi0 = ics(s)
        x, pi = (run if reversible else forward)(x0, pi0)
        g = paint(x, pi, dL)
        return jnp.sum(g * target) / RES ** 3

    return model, dict(info=info, consts=consts, recon=recon, ics=ics, staged_grad=staged_grad, paint_vg=paint_vg,
                       paint=paint, paint_reference=paint_reference)


def peak_gib():
    st = jax.devices()[0].memory_stats() or {}
    return st.get("peak_bytes_in_use", 0) / 2 ** 30


def check():
    model, extra = build()
    target_ = jax.random.normal(jax.random.PRNGKey(12), (RES,) * 3, DT)
    s = jax.random.normal(jax.random.PRNGKey(0), (RES,) * 3, DT)
    model, extra = model, extra
    L1, g_rev = jax.value_and_grad(lambda v: model(v, True))(s)
    L2, g_ad = jax.value_and_grad(lambda v: model(v, False))(s)
    dL_, x0_, pi0_ = extra["ics"](s)
    pl, pr = extra["paint"](x0_, pi0_, dL_), extra["paint_reference"](x0_, pi0_, dL_)
    print("lean ladder vs production painting: rel", float(jnp.linalg.norm(pl - pr) / jnp.linalg.norm(pr)), flush=True)
    gl = jax.grad(lambda d: jnp.sum(extra["paint"](x0_, pi0_, d) * target_))(dL_)
    gr = jax.grad(lambda d: jnp.sum(extra["paint_reference"](x0_, pi0_, d) * target_))(dL_)
    print("lean ladder gradient vs production: rel", float(jnp.linalg.norm(gl - gr) / jnp.linalg.norm(gr)), flush=True)
    _, g_st = extra["staged_grad"](s)
    out_staged = float(jnp.linalg.norm(g_st - g_rev) / jnp.linalg.norm(g_rev))
    print("staged vs value_and_grad rel", out_staged, flush=True)
    cos = float(jnp.vdot(g_rev, g_ad) / (jnp.linalg.norm(g_rev) * jnp.linalg.norm(g_ad)))
    rel = float(jnp.linalg.norm(g_rev - g_ad) / jnp.linalg.norm(g_ad))
    v = jax.random.normal(jax.random.PRNGKey(5), s.shape, DT)
    e = 1e-2
    fd = float((model(s + e * v) - model(s - e * v)) / (2 * e))
    an = float(jnp.vdot(g_rev, v))
    dL, x0, pi0 = extra["ics"](s)
    rx, rp = extra["recon"](x0, pi0)
    out = dict(res=RES, loss=[float(L1), float(L2)], cos_rev_vs_autodiff=cos, rel_rev_vs_autodiff=rel,
               directional_fd=fd, directional_adjoint=an, fd_rel=abs(fd - an) / abs(fd),
               reconstruction_max_dx=rx, reconstruction_max_dpi=rp)
    print(json.dumps(out, indent=1), flush=True)
    os.makedirs(f"{REPO}/results", exist_ok=True)
    json.dump(out, open(f"{REPO}/results/gpc_grad_check_res{RES}.json", "w"), indent=1)


def run():
    model, extra = build()
    s = jax.random.normal(jax.random.PRNGKey(0), (RES,) * 3, DT)
    out = dict(res=RES, box=BOX, n_p=N_P)
    t0 = time.time()
    out["loss"] = float(model(s))
    out["forward_first_s"] = time.time() - t0
    t0 = time.time()
    out["loss"] = float(model(s))
    out["forward_s"] = time.time() - t0
    out["peak_gib_after_forward"] = peak_gib()
    print(json.dumps(out), flush=True)
    t0 = time.time()
    L, g = extra["staged_grad"](s)
    g = jax.block_until_ready(g)
    out.update(grad_first_s=time.time() - t0, peak_gib_after_grad=peak_gib(),
               grad_finite=bool(jnp.all(jnp.isfinite(g))), grad_norm=float(jnp.linalg.norm(g)))
    print(json.dumps(out), flush=True)
    onp.save(f"/pscratch/sd/c/cjacobus/hyppm_runs/gravity_split_quijote/grad_res{RES}.npy", onp.asarray(g))
    del g, L
    try:
        t0 = time.time()
        L, g = extra["staged_grad"](s)
        jax.block_until_ready(g)
        out["grad_s"] = time.time() - t0
        del g, L
    except Exception as ex:  # noqa: BLE001
        out["grad_warm_error"] = str(ex)[:160]
    dL, x0, pi0 = extra["ics"](s)
    rx, rp = extra["recon"](x0, pi0)
    out.update(reconstruction_max_dx_mpc=rx, reconstruction_max_dpi=rp, peak_gib=peak_gib())
    print(json.dumps(out, indent=1), flush=True)
    json.dump(out, open(f"{REPO}/results/gpc_grad_run_res{RES}.json", "w"), indent=1)


if __name__ == "__main__":
    {"check": check, "run": run}[sys.argv[1]]()
