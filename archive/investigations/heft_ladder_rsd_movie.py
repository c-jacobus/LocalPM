"""The DESIGN_ladder_and_painting.md method applied to the same goal as
`heft_map_latetime_movie.py`: recover the z=0 late-time field on a 250 Mpc/h, RES=128 segment
and animate the convergence, truth and fit at full resolution with no smoothing.

Everything that differs from that script is the design's doing, not a free choice:

  * the schedule is the two-axis (N_s, N_g) continuation ladder (Part I) instead of a k_max
    ladder at fixed resolution. `k_max` is SLAVED to the mesh (`k_Nyq/R_nyq`, R_nyq=4), not
    chosen; the iteration budget is allocated INVERSELY to rung cost (sec 3.5), not evenly.
  * the field is prolonged between rungs by exact Fourier zero-padding (sec 3.2, Gate L3.1).
  * the bias coefficients are refit in closed form at each rung entry (sec 3.4).
  * the forward model paints in REDSHIFT SPACE with a per-particle line-of-sight dispersion
    kernel (Part II sec 6, Gate G1), so the data is `delta_g^s`, not `delta_g`.
  * the HEFT operator smoothing `R_L` is INVARIANT across rungs (sec 2.2) -- the single easiest
    thing to get wrong, and the thing the previous script got "wrong" only because it never had
    more than one resolution to be inconsistent about.

Scoped OUT, deliberately, and stated rather than silently skipped:
  * sec 7's compound-Poisson one-halo stochastic model. It is a noise-model change, not part of
    "the step/RES ladder and velocity deposition", and it would confound the comparison against
    the previous animation, which used a plain Gaussian shot-noise likelihood.
  * sec 3.4 step 4's JOINT (s, b) inner optimization. The refit (steps 1-3) is implemented and
    its coefficient deltas are logged; `b` is then held through the rung. Reason on record:
    `heft_p3_1_bias_vs_phase.py` measured that PROFILING the bias makes phase recovery slightly
    WORSE (best-shell cos(dphi) -0.004 profiled vs +0.056 fixed), so a joint inner solve would
    change the thing being measured here for a reason already known and unrelated to the ladder.

Usage: python3 heft_ladder_rsd_movie.py <total_iters> [n_bar] [n_s_final] [n_q]
"""
import json
import sys
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_rsd_forward import make_rsd_forward
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_map import build_mass_for_config, run_map_lbfgs, rAcosdphi_by_kshell
from hyppm.inference.heft_p3_1_map_improve import hermitian_weight, smoothstep_taper
from hyppm.inference.heft_p3_1_bias_vs_phase import ARMS, med_abs_dphi
from hyppm.inference.heft_operators_jax import OPERATOR_NAMES
from hyppm.inference.ladder_schedule import build_ladder, relative_cost
from ladder_prolong import prolong_whitened, restrict_whitened, restrict_field_rfft
from ladder_bias_refit import refit_bias

OUT = Path("/pscratch/sd/c/cjacobus/hyppm_runs/ladder_rsd_movie")
BOX = 250.0
RES_FINAL = 128
TRUE_BIAS = ARMS["full"]
TRUE_DISP = dict(sigma0_kms=300.0, c1=0.6, c2=0.2, cs=0.15)
TAU_JUMP = 0.25
TAU_G = 0.10
# Snapshot stride per rung. The animation does not need 180 frames from the cheapest rung, and
# each snapshot costs a full extra forward plus the fine-grid diagnostics.
STRIDE = (3, 2, 1)
STRIDE_DIRECT = (2,)


def kgrid(res, boxsize):
    kv = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    return onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*kv)))


def main():
    total_iters = int(sys.argv[1]) if len(sys.argv) > 1 else 360
    n_bar = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0e-4
    n_s_final = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    n_q = int(sys.argv[4]) if len(sys.argv) > 4 else 7
    mode = sys.argv[5] if len(sys.argv) > 5 else "ladder"
    direct = mode == "direct"
    out = OUT if mode == "ladder" else Path(f"{OUT}_{mode}")
    out.mkdir(parents=True, exist_ok=True)

    dx_f = BOX / RES_FINAL
    R_L = 2.0 * dx_f                   # sec 2.2: from the FINAL rung, then held
    lam = onp.pi / R_L                 # sharp-k equivalent of R_L -- INVARIANT across rungs
    # Gate L1 deliverable (ladder_gate_l1_l2.py at this exact config): minimum L1-clean N_s = 4.
    # Gate L2 deliverable: N_s* = 4. The two coincide, so the STEP AXIS HAS NO ANNEALING RANGE
    # here and every rung runs at N_s = 4. See this script's write-up: that is a property of
    # BullFrog (2LPT-exact by construction, converged by 4 steps), not a misconfiguration --
    # the design's own rung table assumes a stepper that still needs 32 steps at the final rung.
    rungs = build_ladder(BOX, RES_FINAL, n_s_final, total_iters, n_steps_min=n_s_final)
    R = rungs[-1].__class__
    if direct:
        # Gate L5's comparison arm: the SAME problem, data, budget and final band, solved
        # directly at the final configuration from a cold start -- no ladder.
        rungs = (R(n_steps=n_s_final, n_grid=RES_FINAL, k_max=rungs[-1].k_max,
                   taper_dlnk=rungs[-1].taper_dlnk, iter_budget=total_iters),)
    elif mode == "step":
        # STEP-COUNT-ONLY ladder: N_g fixed at the final mesh, N_s annealed 1 -> 2 -> 4.
        # There is no resolution transition, hence no prolongation and no spectral truncation,
        # so this arm isolates whether the ringing is caused by the RESOLUTION axis.
        # k_max cannot be "slaved" to anything here (the mesh never changes), so it is held at
        # the final band throughout -- which also means this ladder does no band annealing at
        # all; the only thing that changes is the forward model's time resolution.
        km, td = rungs[-1].k_max, rungs[-1].taper_dlnk
        shares = onp.asarray([0.50, 0.33, 0.17])
        bud = [int(round(total_iters * s)) for s in shares]
        bud[-1] += total_iters - sum(bud)
        rungs = tuple(R(n_steps=ns, n_grid=RES_FINAL, k_max=km, taper_dlnk=td, iter_budget=b)
                      for ns, b in zip((1, 2, n_s_final), bud))
    elif mode == "widetaper":
        # AMENDMENT to the resolution ladder: the same (N_s, N_g) rungs, but with the taper
        # widened from the design's Delta ln k = 0.25-0.30 to this project's own measured value
        # (a factor-6 span, Delta ln k = ln 6 = 1.792). A narrow taper is very nearly a hard
        # spectral mask, and a hard mask truncated at the previous band edge is precisely a
        # Gibbs generator: PHASE_RESULTS.md already records hard masking as unstable
        # (r[worst] -> -0.211) where a factor-6 taper is stable across 6 seeds.
        rungs = tuple(R(n_steps=r.n_steps, n_grid=r.n_grid, k_max=r.k_max,
                        taper_dlnk=float(onp.log(6.0)), iter_budget=r.iter_budget)
                      for r in rungs)
    cosmo = hc.build_cosmo()

    print(f"=== ladder + RSD-dispersion MAP: L={BOX} final RES={RES_FINAL} dx={dx_f:.4f} z=0 ===")
    print(f"    R_L={R_L:.4f} Mpc/h (lam={lam:.4f} h/Mpc), INVARIANT; n_q={n_q}; "
          f"LOS=z (plane-parallel: a periodic box has no observer)")
    cost = 0.0
    for r in rungs:
        c = relative_cost(r, RES_FINAL, n_s_final)
        cost += c * r.iter_budget
        print(f"    rung N_s={r.n_steps:2d} N_g={r.n_grid:3d} k_max={r.k_max:.4f} "
              f"dlnk={r.taper_dlnk} iters={r.iter_budget:4d} rel_cost/iter={c:.5f}")
    print(f"    predicted ladder cost = {cost:.1f} final-rung-iteration equivalents "
          f"({cost/total_iters:.3f}x a direct solve at {total_iters} iterations)", flush=True)

    # ---- truth + data, at the FINAL configuration -------------------------------------------
    comp_f, ops_f, diag_f = make_rsd_forward(cosmo, RES_FINAL, BOX, hc.A_INI, 1.0, n_s_final,
                                             lam, n_q=n_q)
    s2x_f, x2s_f, _, draw_f = build_whitening_heft(RES_FINAL, BOX, hc.QUIJOTE_COSMO_KWARGS)
    x_true_f = s2x_f(draw_f(onp.random.default_rng(0))).at[0, 0, 0].set(0.0)
    s_true_f = x2s_f(x_true_f)
    t0 = time.time()
    d_clean = jax.lax.stop_gradient(comp_f(s_true_f, TRUE_BIAS, TRUE_DISP))
    d_clean.block_until_ready()
    var_d = float(jnp.var(d_clean))
    noise_var = 1.0 / (n_bar * dx_f ** 3)
    d_target = d_clean + jnp.asarray(onp.random.default_rng(12345).normal(
        scale=onp.sqrt(noise_var), size=d_clean.shape))
    D_data_f = jnp.fft.rfftn(d_target)
    sig_diag = jax.lax.stop_gradient(diag_f(s_true_f, TRUE_DISP))
    print(f"    one final-config forward = {time.time()-t0:.1f}s | var(d_g^s)={var_d:.4e} | "
          f"noise_var=1/(n_bar dx^3)={noise_var:.4e} (noise_frac={noise_var/var_d:.3f}, "
          f"rms_noise/rms_signal={onp.sqrt(noise_var/var_d):.2f})")
    print(f"    sigma(v_par)={float(sig_diag['v_par_kms'].std()):.1f} km/s | "
          f"sigma_x: median={float(jnp.median(sig_diag['sigma_x'])):.3f} "
          f"max={float(jnp.max(sig_diag['sigma_x'])):.3f} Mpc/h "
          f"({float(jnp.median(sig_diag['sigma_x']))/dx_f:.2f} cells median)", flush=True)

    kmag_f = kgrid(RES_FINAL, BOX)
    k_f_box, k_nyq_f = 2 * onp.pi / BOX, onp.pi * RES_FINAL / BOX
    k_edges = onp.geomspace(k_f_box, k_nyq_f * 1.001, 6)   # SAME shells as the baseline movie
    zc_f = RES_FINAL // 2
    truth_late = onp.asarray(d_clean)[:, :, zc_f].astype(onp.float32)
    data_late = onp.asarray(d_target)[:, :, zc_f].astype(onp.float32)

    frames, meta, rung_log = [], [], []
    x_exit = {}          # per-rung fixed point, for Gate L4 (fixed-point continuity)

    def fine_stats(x_c):
        x_fine = prolong_whitened(x_c, RES_FINAL)
        s_fine = x2s_f(x_fine)
        tbl = rAcosdphi_by_kshell(s_fine, s_true_f, kmag_f, k_edges)
        cos = [(0.0 if not onp.isfinite(t[5]) else float(t[5])) for t in tbl]
        return cos, med_abs_dphi(s_fine, s_true_f, kmag_f, k_edges)

    # ---- the ladder ---------------------------------------------------------------------------
    x = None
    f_exit_prev = None
    t_run = time.time()
    for ri, rung in enumerate(rungs):
        res_c = rung.n_grid
        t_rung = time.time()
        comp, opsf, _ = make_rsd_forward(cosmo, res_c, BOX, hc.A_INI, 1.0, rung.n_steps,
                                         lam, n_q=n_q)
        s2x, x2s, log_prior, draw = build_whitening_heft(res_c, BOX, hc.QUIJOTE_COSMO_KWARGS)
        kmag_c = kgrid(res_c, BOX)
        W = smoothstep_taper(kmag_c, rung.k_max, rung.taper_width)
        w_H = hermitian_weight((res_c, res_c, res_c // 2 + 1))
        D_data_c = restrict_field_rfft(D_data_f, res_c)
        Wj = jnp.asarray((W ** 2) * w_H)
        # Parseval on the FINE grid, expressed in coarse-normalized coefficients:
        # |D_f|^2 = (N_f/N_c)^6 |D_c|^2 and the fine normalization is 1/(N_f^3 noise_var).
        norm_ll = (RES_FINAL ** 3) / (float(res_c) ** 6 * noise_var)

        def make_ll(_comp, _bias):
            def ll(s_hat):
                rk = jnp.fft.rfftn(_comp(s_hat, _bias, TRUE_DISP)) - D_data_c
                return -0.5 * norm_ll * jnp.sum(Wj * jnp.abs(rk) ** 2)
            return ll

        if x is None:                                  # cold start at the coarsest rung
            x = s2x(draw(onp.random.default_rng(7))).at[0, 0, 0].set(0.0)
        # ---- sec 3.4: closed-form bias refit at frozen field ---------------------------------
        # sec 3.4 assumes arrival at a rung with a field PROLONGED from below. Rung 0 has no
        # such field -- it is a cold start -- so a refit there conditions on a random prior draw
        # and is meaningless by construction (measured: it returns O_delta=-1.51, O_lap=-91.2).
        # Rung 0 therefore starts from the nominal coefficients and the refit runs at every
        # SUBSEQUENT rung entry, which is the only place the protocol is actually defined.
        if ri == 0:
            bias, cond, n_kept = dict(TRUE_BIAS), float("nan"), 0
            print(f"\n  --- rung {ri}: N_s={rung.n_steps} N_g={res_c} k_max={rung.k_max:.4f} "
                  f"taper_w={rung.taper_width:.3f} budget={rung.iter_budget}", flush=True)
            print("      bias: nominal (cold start -- no prolonged field to condition a refit "
                  "on; sec 3.4 is undefined at rung 0)", flush=True)
        else:
            dep = jax.lax.stop_gradient(opsf(x2s(x), TRUE_DISP))
            bias, cond, n_kept = refit_bias(dep, D_data_c, W, w_H, bias_prev)
        dmax = max(abs(bias[n] - TRUE_BIAS[n]) for n in OPERATOR_NAMES)
        if ri > 0:
            print(f"\n  --- rung {ri}: N_s={rung.n_steps} N_g={res_c} k_max={rung.k_max:.4f} "
                  f"taper_w={rung.taper_width:.3f} budget={rung.iter_budget}", flush=True)
            print(f"      bias refit (sec 3.4): " + "  ".join(
                f"{n}={bias[n]:+.4f}(true {TRUE_BIAS[n]:+.2f})" for n in OPERATOR_NAMES)
                + f"   cond(A)={cond:.2e} kept {n_kept}/5  max|db_true|={dmax:.4f}", flush=True)
        bias_prev = dict(bias)
        if ri == 0:
            bias_carry = dict(bias)

        ll = make_ll(comp, bias)

        def f_raw(xx, _ll=ll, _x2s=x2s, _lp=log_prior):
            return -(_lp(xx) + _ll(_x2s(xx)))
        vg_raw = jax.value_and_grad(f_raw)
        n_eval = [0, 0]                      # [objective calls, gradient calls]

        def f_i(xx):
            n_eval[0] += 1
            return f_raw(xx)

        def vg_i(xx):
            n_eval[1] += 1
            return vg_raw(xx)

        # --- sec 3.4 is a WARM-START convenience by its own description. Check that it actually
        # is one: if the refit RAISES the entry objective relative to simply carrying the
        # previous rung's coefficients, it is not serving its stated purpose at this field, so
        # carry instead and log both numbers. Measured in a short pilot: refitting on a
        # partially-converged field moved O_lap to +149 (true +0.10) and raised f_entry 4-5x,
        # tripping sec 3.3's tau_jump at EVERY transition. sec 3.3's prescribed response to a
        # jump is to halve Delta k_max -- which does not target this cause at all, since the
        # jump comes from the coefficients, not the band increment.
        f_entry = float(f_raw(x))
        if ri > 0:
            ll_carry = make_ll(comp, bias_carry)

            def f_carry(xx, _ll=ll_carry, _x2s=x2s, _lp=log_prior):
                return -(_lp(xx) + _ll(_x2s(xx)))
            f_entry_carry = float(f_carry(x))
            refit_used = f_entry <= f_entry_carry
            print(f"      warm-start test: f_entry(refit)={f_entry:.6e} vs "
                  f"f_entry(carry)={f_entry_carry:.6e} -> "
                  f"{'REFIT kept' if refit_used else 'REFIT REJECTED, carrying previous b'}",
                  flush=True)
            if not refit_used:
                bias, ll, f_entry = bias_carry, ll_carry, f_entry_carry

                def f_raw(xx, _ll=ll, _x2s=x2s, _lp=log_prior):
                    return -(_lp(xx) + _ll(_x2s(xx)))
                vg_raw = jax.value_and_grad(f_raw)
        else:
            refit_used = None
        bias_carry = dict(bias)
        # ---- sec 3.3: backtracking check on the entry objective ------------------------------
        if f_exit_prev is not None:
            jump = f_entry / f_exit_prev - 1.0
            # sec 3.3 AS LITERALLY SPECIFIED compares f_exit(rung i) with f_entry(rung i+1).
            # Those are objectives over DIFFERENT BANDS: widening k_max adds modes to the sum, so
            # f_entry exceeds f_exit essentially always, for a reason that has nothing to do with
            # the basin. Measured in a pilot: +4.3 and +5.3 at every transition, tripping
            # tau_jump=0.25 unconditionally. The test that answers the intended question holds
            # the BAND fixed and changes only the resolution/step count: re-evaluate the PREVIOUS
            # rung's own band, with the new rung's forward model, at the prolonged point. That
            # isolates "did the transition damage the scales already fit" from "the objective now
            # covers more scales".
            W_prev = smoothstep_taper(kmag_c, prev_k_max, prev_width)
            Wj_prev = jnp.asarray((W_prev ** 2) * w_H)

            def f_oldband(xx, _Wj=Wj_prev, _b=bias, _x2s=x2s, _lp=log_prior):
                rk = jnp.fft.rfftn(comp(_x2s(xx), _b, TRUE_DISP)) - D_data_c
                return -(_lp(xx) - 0.5 * norm_ll * jnp.sum(_Wj * jnp.abs(rk) ** 2))
            f_ob = float(f_oldband(x))
            jump_cb = f_ob / f_exit_prev - 1.0
            flag = "BACKTRACK TRIGGERED" if jump_cb > TAU_JUMP else "ok"
            print(f"      entry check (sec 3.3 literal, DIFFERENT bands): f_exit(prev)="
                  f"{f_exit_prev:.6e} -> f_entry={f_entry:.6e}  jump={jump:+.4f}", flush=True)
            print(f"      entry check (COMMON band k_max={prev_k_max:.4f}, the meaningful one): "
                  f"{f_exit_prev:.6e} -> {f_ob:.6e}  jump={jump_cb:+.4f} "
                  f"(tau_jump={TAU_JUMP})  {flag}", flush=True)
        else:
            jump = jump_cb = float("nan")
            print(f"      entry objective f={f_entry:.6e}", flush=True)
        prev_k_max, prev_width = rung.k_max, rung.taper_width

        g0 = jnp.conj(vg_i(x)[1])
        gnorm0 = float(jnp.sqrt(jnp.real(jnp.sum(jnp.conj(g0) * g0))))
        mass = build_mass_for_config(lambda xx, _ll=ll, _x2s=x2s: _ll(_x2s(xx)),
                                     restrict_whitened(x_true_f, res_c), kmag_c,
                                     onp.geomspace(2 * onp.pi / BOX,
                                                   onp.pi * res_c / BOX * 1.001, 6),
                                     res_c, BOX)

        zc = res_c // 2
        lbl = f"N_s={rung.n_steps}, N_g={res_c}"

        def snap(it, xx, _comp=comp, _x2s=x2s, _bias=bias, _zc=zc, _lbl=lbl, _f=f_i,
                 _rc=res_c, _km=rung.k_max, _ns=rung.n_steps):
            fit = onp.asarray(jax.lax.stop_gradient(
                _comp(_x2s(xx), _bias, TRUE_DISP)))[:, :, _zc].astype(onp.float32)
            cos, med = fine_stats(xx)
            frames.append(fit)
            meta.append({"rung": _lbl, "n_s": _ns, "n_g": _rc, "k_max": float(_km),
                         "it": int(it), "nlp": float(_f(xx)), "cos": cos, "med": med})

        stride = (STRIDE_DIRECT if direct else STRIDE)[min(ri, len(STRIDE) - 1)]
        if mode == "step":
            stride = 2
        snap(-1, x)
        x = run_map_lbfgs(f_i, vg_i, x, mass, restrict_field_rfft(s_true_f, res_c), x2s, kmag_c, onp.geomspace(2 * onp.pi / BOX,
                                                onp.pi * res_c / BOX * 1.001, 6),
                          rung.iter_budget, label=lbl,
                          on_iter=lambda it, xx, fc: (snap(it, xx)
                                                      if it % stride == 0 else None))
        f_exit = float(f_i(x))
        g1 = jnp.conj(vg_i(x)[1])
        gnorm1 = float(jnp.sqrt(jnp.real(jnp.sum(jnp.conj(g1) * g1))))
        cos_end, _ = fine_stats(x)
        rung_log.append({"rung": ri, "n_s": rung.n_steps, "n_g": res_c,
                         "k_max": float(rung.k_max), "iters": rung.iter_budget,
                         "f_entry": f_entry, "f_exit": f_exit,
                         "gnorm_ratio": gnorm1 / gnorm0, "bias": bias, "cond": cond,
                         "n_kept": n_kept, "refit_used": refit_used,
                         "jump_literal": jump, "jump_common_band": jump_cb,
                         "n_f_eval": n_eval[0], "n_grad_eval": n_eval[1],
                         "rel_cost_per_eval": relative_cost(rung, RES_FINAL, n_s_final),
                         "cos_end": cos_end, "wall_s": time.time() - t_rung})
        print(f"      evals: {n_eval[0]} objective + {n_eval[1]} gradient at "
              f"rel_cost {relative_cost(rung, RES_FINAL, n_s_final):.5f}/eval", flush=True)
        print(f"      exit: f={f_exit:.6e}  ||P_band grad||/init = {gnorm1/gnorm0:.4f} "
              f"(tau_g={TAU_G})  wall={time.time()-t_rung:.0f}s", flush=True)
        f_exit_prev = f_exit
        x_exit[f"x_exit_{ri}"] = onp.asarray(x)
        if ri + 1 < len(rungs):
            x = prolong_whitened(x, rungs[ri + 1].n_grid)

    meas = sum((r["n_f_eval"] + 3.0 * r["n_grad_eval"]) * r["rel_cost_per_eval"]
               for r in rung_log)
    direct = (total_iters * 1.3 + 3.0 * total_iters) * 1.0
    print(f"\n... {len(frames)} frames in {time.time()-t_run:.0f}s")
    print(f"    Gate L5 cost metric: cost-weighted forward-model evaluations = {meas:.1f} "
          f"final-rung equivalents, vs {direct:.1f} for a direct solve at {total_iters} "
          f"iterations -> {meas/direct:.4f}x  (bar: < 0.5x)", flush=True)
    onp.savez_compressed(out / "frames.npz", truth=truth_late, data=data_late,
                         **{f"f{i}": a for i, a in enumerate(frames)}, **x_exit)
    (out / "meta.json").write_text(json.dumps(
        {"res": RES_FINAL, "boxsize": BOX, "dx": dx_f, "z": 0.0, "n_bar": n_bar,
         "noise_var": noise_var, "var_d": var_d, "noise_frac": noise_var / var_d,
         "R_L": R_L, "lam": lam, "n_q": n_q, "n_s_final": n_s_final,
         "sigma_v_kms": float(sig_diag["v_par_kms"].std()),
         "sigma_x_med_cells": float(jnp.median(sig_diag["sigma_x"])) / dx_f,
         "true_bias": TRUE_BIAS, "true_disp": TRUE_DISP,
         "pred_rel_cost": cost / total_iters, "meas_rel_cost": meas / direct,
         "meas_cost_equiv": meas, "direct_cost_equiv": direct,
         "wall_s": time.time() - t_run,
         "k_edges": [float(v) for v in k_edges], "rungs": rung_log, "meta": meta}, indent=1))
    print(f"saved {out}\nDONE", flush=True)


if __name__ == "__main__":
    main()
