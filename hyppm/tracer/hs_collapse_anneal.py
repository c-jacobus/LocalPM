"""The continuous anneal, with the COLLAPSE-ONLY galaxy field as the forward model.

A replication, not a new method. The reference is LADDER_RESULTS secs 9-11 / PHASE_RESULTS 27.1:
`heft_smooth_ns_movie.py` mode `tslavedfull`, single periodic box `L = 250`, `RES = 128`
(`dx = 1.95`, the production `dx`), z = 0, shot-noise likelihood at `n_bar = 3e-4`, and the
likelihood band-limited in Fourier space by the factor-6 smoothstep taper. That taper multiplies
both data and model residual by a smooth low-pass filter -- a convolutional BLUR of the galaxy
field -- and the anneal is the blur's width shrinking: phase 1 grows the BullFrog step count
`s: 1 -> 8` over the first 60% of the budget in 25 stops with `k_max = k_cap s / N_max` slaved to
it, phase 2 holds `s = 8` and keeps opening the band to the axis Nyquist in 24 stops.
Shell-Fisher-preconditioned L-BFGS, Armijo from `lr0 = 1`, history carried across stops,
prior-draw cold start. All of that is copied verbatim from the reference, and a `fixed` control
arm (`s = 8`, full band throughout, same mock/noise/mass/start) is the comparison.

THE ONE CHANGE is the tracer model inside the forward. The reference paints HEFT Lagrangian
weights `sum_n b_n O_n(q)`; this paints the collapse surrogate's own, which has the SAME shape --
Lagrangian weights carried to the evolved particle positions and deposited:

    delta_g^s = sum_l b_l  S_l * deposit(x_s(q), p_l(q) peak_l(q))

`p_l` the SC-barrier first-crossing probability and `peak_l` the Hessian peak weight
(`sharp = 1`), exactly `collapse_site_iter`'s production weight with `raw` positions; `x_s` the
redshift-space particle position (the reference's own `x_real + v_par LOS`); and `S_l` the
per-level Fingers-of-God smear, a constant-width LOS Gaussian (exact as a Fourier multiply, sec
20) at the measured `sigma_add(M_l)` scaled by `sqrt(f_sat)` -- the parameter-free width sec 45
found beats every fitted value. Coefficients `b_l` are the sec 46 redshift-space collapse-only
fit on the galaxy target, and are held at truth as the reference holds its bias.

Gates before iterating, per sec 27.2's standing rule: the READ FIRST absolute calibration (linear
`sigma_8` against this grid's own band-limited prediction; evolved matter skewness against the
cosmology-derived floor), the directional-derivative gradient check, and mock stationarity
(`|grad_lik(x_true)|` on the NOISELESS data must be ~0).

Usage: python hs_collapse_anneal.py <total_iters> [n_bar] [n_s_final] [n_stops] [mode] [check_only]
       mode in {tslavedfull, fixed}
"""
from hyppm._optional import optional as _optional  # DISCO-DJ is optional: legacy paths only (hyppm/_optional.py)
from hyppm.settings import ENV  # the engine's settings layer (explicit Config settings -> environment -> default)
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

get_fourier_grid = _optional('discodj.core.grids', 'get_fourier_grid')

from hyppm.inference import heft_common as hc
from hyppm.tracer import halo_surrogate as hs
from hyppm import hyperbolic, calibration
from hyppm.inference.heft_rsd_forward import build_q_grid, LOS, CS, WORDER
from hyppm.inference.heft_prior import build_whitening_heft, build_p_lin_grid
from hyppm.inference.heft_p3_1_map import build_mass_for_config, rAcosdphi_by_kshell, summarize_r, _ip, \
    backtracking_step
from hyppm.inference.heft_p3_1_map_improve import hermitian_weight, smoothstep_taper
from hyppm.inference.heft_p3_1_bias_vs_phase import med_abs_dphi
from hyppm.ic.local_2lpt import fft_2lpt_psi1
from hyppm.inference.heft_common import wrap_pm_diff
from hyppm.paint import deposit_plain
from hyppm.run_no_split_smooth import run_no_split_at_s
from hyppm.inference.ladder_schedule import kmax_for_ngrid

OUT = Path("/pscratch/sd/c/cjacobus/hyppm_runs/hs_collapse_anneal")
from hyppm import _data  # noqa: E402
RES_DIR = _data.out_dir()
BOX = float(ENV.get("SMOOTH_BOXSIZE", "250.0"))
RES = int(ENV.get("SMOOTH_RES", "128"))
RAMP_FRAC = 0.60
STRIDE = 4
LEVELS = tuple(range(4, 14))
BARRIER_KIND = None          # set by load_collapse_config from the coefficient file (sec 60.3)


def load_collapse_config():
    """Ladder, barrier (the one the coefficients were fitted with), gate widths, the sec 46
    coefficients and the per-level FoG widths."""
    s0 = json.load(open(_data.find("HS_S0_GATES_res128.json")))
    c2 = s0["C2b level variances (statistical)"]["rows"]
    S_l = {int(r["level"]): float(r["S"]) for r in c2}
    S_un = {int(r["level"]): float(r["S_unres"]) for r in c2}
    masses = {int(r["level"]): float(r["M"]) for r in c2}
    pooled = float(json.load(open(_data.find("HS_C1_S1_res512_model_exact.json")))["C1"]["sigma_B"])
    tau = {l: float(onp.sqrt(pooled ** 2 + S_un[l])) for l in S_l}
    g = json.load(open(_data.find("HS_GALRSD_real2_raw_pwhessian_sc_gfsat.json")))
    # THE BARRIER COMES FROM THE FILE WHOSE COEFFICIENTS WE LOAD, NEVER FROM THE SHELL (sec 60.3).
    # `hs.barrier_config` falls back to `HS_BARRIER` (default "smt"); the sec 46 coefficients were
    # fitted with the SC barrier and the file records it. A launch that forgot `HS_BARRIER=sc`
    # silently painted with SMT + SC-fitted biases -- a 10-19% different galaxy field under a
    # header that printed "SC barrier" -- and invalidated a whole round of runs before it was
    # caught by comparing mock slices across runs. A conflicting HS_BARRIER now fails loudly;
    # HS_BARRIER_OVERRIDE=1 is the explicit, deliberate way to paint with another barrier.
    global BARRIER_KIND
    kind = str(g["meta"]["barrier"]).lower()
    env = ENV.get("HS_BARRIER", "").lower()
    if env and env != kind:
        if ENV.get("HS_BARRIER_OVERRIDE") != "1":
            raise ValueError(f"HS_BARRIER={env!r} conflicts with the barrier the tracer's "
                             f"coefficients were fitted with ({kind!r}); set "
                             f"HS_BARRIER_OVERRIDE=1 to paint with {env!r} deliberately")
        kind = env
    BARRIER_KIND = kind
    B = {l: float(v) for l, v in zip(sorted(S_l), hs.barrier_config([S_l[l] for l in sorted(S_l)],
                                                                    kind=kind))}
    bvec = {k: float(v) for k, v in g["results"]["rsd"]["b_C"].items()}
    gamma = float(g["meta"]["gamma_head"])
    sig_add = {int(k): float(v) for k, v in g["meta"]["sigma_add"].items()}
    sig_los = {l: gamma * sig_add[l] for l in LEVELS}
    return B, tau, masses, bvec, sig_los, gamma


# ---- the collapse ladder at ANY grid spacing (2026-11-16, user: "rederive its ladder at this spacing, make general to handle any grid
# size, resolution"). The ladder's scales are PHYSICAL (sigma_l = 0.863 x 1.1696^(l + 2) Mpc/h, masses M_l, barriers B_l, FoG widths: all
# functions of the cosmology), but three things were tied to dx = 1000 / 512, where the level table and the coefficients were made:
#   1. WHICH levels the grid resolves: the core set 4 .. 13 starts at sigma_4 = 1.131 cells of that grid. At another spacing the same
#      criterion (sigma_l >= KAPPA_RES dx) gives the set: 9 .. 13 at 1000 / 256, 13 alone at 1000 / 128, 4 .. 13 at any finer grid (levels
#      below 4 have no coefficients).
#   2. The per-level NORMALISATION: a level computed on a grid decimated n times deposits its weight / 8^n (halo_surrogate.prolong), and n
#      depends on sigma_l / dx. The physical (spacing-independent) weight is C_l x 8^n x w, so C_l(dx) = C_l(ref) x 8^(n(dx) - n_ref):
#      levels 9 .. 13 sit on a once-decimated grid at the reference and on the native grid at twice the spacing -- a factor 8 (measured:
#      8.1 on the top hat, tracer_tier_transfer.py).
#   3. The UNRESOLVED variance in the gate width tau_l^2 = sigma_B^2 + S_unres,l(dx): recomputed for the grid's Nyquist cube.
DX_REF = 1000.0 / 512
REF_LEVELS = tuple(range(4, 14))
KAPPA_RES = hs.SIGMA_START * hs.SIGMA_RATIO ** (REF_LEVELS[0] - hs.L_MIN) / DX_REF          # 1.131 cells
_NDEC_REF = None
_CFG_CACHE = {}


def level_sigma(l):
    return hs.SIGMA_START * hs.SIGMA_RATIO ** (l - hs.L_MIN)


def resolved_levels(dx):
    """the collapse levels a grid of spacing dx resolves, among those with coefficients (REF_LEVELS). At DX_REF: all of them."""
    return tuple(l for l in REF_LEVELS if level_sigma(l) >= KAPPA_RES * dx * (1.0 - 1e-9))


def collapse_config(dx, lad):
    """load_collapse_config() for a model at spacing dx whose ladder is `lad` (hs.build_ladder(dx, L)): the coefficients C_l rescaled to
    the ladder's own decimation counts and the gate widths with the grid's own unresolved variance. At DX_REF with the reference
    decimations it returns load_collapse_config() unchanged (bit-identical)."""
    global _NDEC_REF
    B, tau, masses, bvec, sig_los, gamma = load_collapse_config()
    if _NDEC_REF is None:
        _NDEC_REF = {lv.index: lv.n_dec for lv in hs.build_ladder(DX_REF, 512).levels}
    nd = {lv.index: lv.n_dec for lv in lad.levels}
    same_dx = abs(dx - DX_REF) < 1e-9
    if same_dx and all(nd[l] == _NDEC_REF[l] for l in REF_LEVELS):
        return B, tau, masses, bvec, sig_los, gamma
    bvec = dict(bvec)
    for l in REF_LEVELS:
        bvec[f"C{l}"] = bvec[f"C{l}"] * 8.0 ** (nd[l] - _NDEC_REF[l])
    if not same_dx:
        key = round(dx, 9)
        if key not in _CFG_CACHE:
            from hyppm.ic import gauss_fit as _gf
            pk = _gf.load_pk()
            pooled = float(json.load(open(_data.find("HS_C1_S1_res512_model_exact.json")))["C1"]["sigma_B"])
            _CFG_CACHE[key] = {l: float(onp.sqrt(pooled ** 2 + hs.unresolved_variance(level_sigma(l), pk, onp.pi / dx)))
                               for l in resolved_levels(dx)}
        tau = {**tau, **_CFG_CACHE[key]}
    return B, tau, masses, bvec, sig_los, gamma


def make_collapse_forward_at_s(cosmo, res, boxsize, a_ini, a_end, n_max, B, tau, sig_los):
    """Same signature as `heft_smooth_ns_movie.make_forward_at_s`'s `composite`."""
    q_flat = build_q_grid(res, boxsize).reshape(-1, 3)
    tau_pm = float(hyperbolic.critical_damping(CS, 2 * 2 * onp.pi / boxsize))
    growth = float(a_end * cosmo.Dplusda(a_end))
    dx = boxsize / res
    lad = hs.build_ladder(dx, res)
    kz = onp.abs(2 * onp.pi * onp.fft.rfftfreq(res, d=dx)).reshape(1, 1, -1)
    smear = {l: jnp.asarray(onp.broadcast_to(onp.exp(-0.5 * (kz * sig_los[l]) ** 2),
                                             (res, res, res // 2 + 1)))
             for l in LEVELS}

    def composite(s_hat, bvec, disp, s, with_real=False, with_matter=False):
        delta_L = jnp.fft.irfftn(s_hat, s=(res, res, res))
        psi_1 = fft_2lpt_psi1(delta_L, boxsize)
        out = run_no_split_at_s(cosmo, q_flat, psi_1.reshape(-1, 3), 0.0, boxsize, res,
                                a_ini, a_end, s, cs=CS, tau=tau_pm, dtype_num=64, worder=WORDER,
                                n_max=n_max)
        psi_tot = wrap_pm_diff(out["pos"] - q_flat, boxsize)
        x_real = q_flat + psi_tot
        v_par = jnp.sum(out["pi"] * LOS, axis=-1, keepdims=True) * growth
        pos_s = x_real + v_par * LOS
        tot = hs.survival_totals(delta_L, lad, B, tau)
        D_s = jnp.zeros((res, res, res // 2 + 1), dtype=jnp.complex128)
        d_r = jnp.zeros((res,) * 3, dtype=jnp.float64)
        for L, p_l, d_l in hs.first_crossing_iter(delta_L, lad, B, tau, tot):
            if L.index not in LEVELS:
                continue
            w = p_l * hs.peak_weight(d_l, lad.dx_at(L.n_dec), mode="hessian", sharp=1.0)
            if L.n_dec:
                w = hs.prolong(w, L.n_dec) / (8.0 ** L.n_dec)
            w = w.reshape(-1, 1).astype(jnp.float64)
            b = bvec[f"C{L.index}"]
            D_s = D_s + b * jnp.fft.rfftn(deposit_plain(pos_s, w, res, boxsize, worder=WORDER)) \
                * smear[L.index]
            if with_real:
                d_r = d_r + b * deposit_plain(x_real, w, res, boxsize, worder=WORDER)
        d_s = jnp.fft.irfftn(D_s, s=(res, res, res))
        outs = [d_s]
        if with_real:
            outs.append(d_r)
        if with_matter:
            outs.append(deposit_plain(x_real, jnp.ones((q_flat.shape[0], 1)), res, boxsize,
                                      worder=WORDER))
        return outs[0] if len(outs) == 1 else tuple(outs)
    return composite


def main():
    total = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    n_bar = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0e-4
    n_s_final = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    n_stops = int(sys.argv[4]) if len(sys.argv) > 4 else 25
    mode = sys.argv[5] if len(sys.argv) > 5 else "tslavedfull"
    check_only = len(sys.argv) > 6 and sys.argv[6] == "check"
    _kpin = float(ENV.get("HS_KPIN", "0"))
    _ratio = float(ENV.get("HS_KPIN_RATIO", "0"))
    _rs = ENV.get("HS_FREEZE_RESAMPLE", "") == "stop"
    out = Path(f"{OUT}_{mode}" + ("" if ENV.get("HS_PARAM", "x") == "x"
                                   else f"_{ENV['HS_PARAM']}"
                                   + (f"slide{_ratio:g}" if _ratio > 0 else
                                      (f"k{_kpin:g}" if _kpin > 0 else ""))
                                   + ("rs" if _rs else "")
                                   + (f"{float(ENV.get('HS_DAMP_RATIO', '1')):g}"
                                      if ENV.get("HS_PARAM") == "damp" else "")
                                   + ("z" if ENV.get("HS_DAMP_ZERO_START") == "1" else "")
                                   + ("rn" if ENV.get("HS_DAMP_RENORM") == "1" else "")
                                   + (f"wf{float(ENV.get('HS_PCN_RHO', '0')):g}"
                                      if ENV.get("HS_WF") == "1" else "")
                                   + (f"M{ENV['HS_NDRAW']}" if int(ENV.get("HS_NDRAW", "1")) > 1 else "")
                                   + (f"cap{float(ENV['HS_KPIN_CAP']):g}" if ENV.get("HS_KPIN_CAP") else "")
                                   + ("or" if ENV.get("HS_ORACLE") == "1" else ""))
               + (f"_kf{float(ENV['HS_KFINAL']):g}" if ENV.get("HS_KFINAL") else ""))
    if ENV.get("SMOOTH_SUFFIX"):
        out = Path(f"{out}_{ENV['SMOOTH_SUFFIX']}")
    out.mkdir(parents=True, exist_ok=True)

    dx = BOX / RES
    k_max = float(kmax_for_ngrid(RES, BOX))
    taper_w = 6.0
    cosmo = hc.build_cosmo()
    B, tau, masses, TRUE_BIAS, sig_los, gamma = load_collapse_config()
    fwd = make_collapse_forward_at_s(cosmo, RES, BOX, hc.A_INI, 1.0, n_s_final, B, tau, sig_los)

    s2x, x2s, log_prior, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    # ---- parametrisation of the initial field ----
    # "x"      : the whitened field itself (the reference's MAP; unconstrained modes shrink to 0)
    # "fixamp" : FIXED AMPLITUDE, phases free. Every mode keeps exactly its prior-expected modulus
    #            |x_k| = sqrt(weight_k)  (E|x_k|^2 = weight_k, heft_prior.draw_prior_s_hat), so the
    #            IC power spectrum is held at the prior's at every k by construction; the optimizer
    #            moves phases only. Modes the data constrain get fitted phases, modes they do not
    #            keep their starting (prior-draw) phases at full amplitude. `y` is projected onto a
    #            real field's rfft first, so the Hermitian pairs on the kz = 0 / Nyquist planes stay
    #            consistent, then normalised mode by mode.
    # HS_KPIN = k_pin > 0 : HYBRID. Amplitudes free (Gaussian prior, as "x") at |k| <= k_pin,
    #            pinned at |k| > k_pin. The prior term is left in the objective unchanged: on a
    #            pinned mode |x_k|^2 = weight_k is a constant, so it only acts on the free modes.
    PARAM = ENV.get("HS_PARAM", "x")
    KPIN = float(ENV.get("HS_KPIN", "0"))
    _, _w_prior, _ = build_p_lin_grid(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    SQRT_W = jnp.sqrt(jnp.asarray(_w_prior, dtype=jnp.float64))
    _kv0 = get_fourier_grid((RES,) * 3, boxsize=BOX, sparse_k_vecs=True, full=False,
                            relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    # SLIDING freeze (HS_KPIN_RATIO = c > 0): k_pin is tied to the likelihood/blur scale,
    #   k_pin(it) = c * k_max(it), so a mode is held until the anneal's band reaches it and only
    #   then released to the optimiser. HS_FREEZE_RESAMPLE=stop: the held modes are REDRAWN from
    #   the prior at every schedule stop (sampled, not frozen) -- see the loop.
    KPIN_RATIO = float(ENV.get("HS_KPIN_RATIO", "0"))
    RESAMPLE = ENV.get("HS_FREEZE_RESAMPLE", "") == "stop"
    assert PARAM != "freeze" or KPIN > 0 or KPIN_RATIO > 0, \
        "HS_PARAM=freeze needs HS_KPIN > 0 or HS_KPIN_RATIO > 0"
    assert not (KPIN > 0 and KPIN_RATIO > 0), "HS_KPIN and HS_KPIN_RATIO are exclusive"
    assert not RESAMPLE or (PARAM == "freeze" and KPIN_RATIO > 0), "resampling needs sliding freeze"
    KMAG0 = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*_kv0)))
    PIN = jnp.asarray(KMAG0 > KPIN)

    # "freeze" (+ HS_KPIN = k_pin) : modes at |k| > k_pin are HELD at the run's starting prior draw
    #            and never optimised -- the literal "present, just unconstrained". Sec 54 found that
    #            free high-k phases (fixamp, hybrid) are used by the optimiser to PLANT proto-halo
    #            peaks (excess kurtosis in bands the data barely constrain); a Gaussian prior depends
    #            on amplitudes only, so nothing in the objective resists it. Below k_pin: as "x".
    # HS_FREEZE_SEED: which prior draw the frozen modes come from (default 7 == the start draw, so
    # the start point is unchanged; any other seed tests how much the answer depends on the draw)
    FREEZE_SEED = int(ENV.get("HS_FREEZE_SEED", "7"))
    X_FROZEN = s2x(draw(onp.random.default_rng(FREEZE_SEED))).at[0, 0, 0].set(0.0)
    # the freeze state is mutable (sliding pin, resampled draw); phys reads it at call time and
    # the loop changes it only at a schedule stop, where the objective is rebuilt anyway
    FZ = {"pin": PIN, "x": X_FROZEN}

    # HS_KPIN_CAP (sec 58): the freeze scale stops at this k while the likelihood band keeps
    # opening -- the data above k_pin then constrain the fitted modes through mode coupling,
    # averaged over draws of what they cannot constrain.
    KPIN_CAP = float(ENV.get("HS_KPIN_CAP", "inf"))
    # HS_NDRAW = M (sec 58): the objective is the AVERAGE over M independent draws of the held
    # modes (Monte Carlo marginalisation inside each gradient, not along the trajectory); the M
    # draws are fixed within a stop and all redrawn at each stop. Per-draw gradients are
    # accumulated sequentially, so memory does not grow with M.
    NDRAW = int(ENV.get("HS_NDRAW", "1"))
    # HS_ORACLE=1 (sec 58): start at the TRUTH and release every mode at its TRUE value (not a
    # draw): does the schedule erode the truth down to the Fisher ceiling, or below it?
    ORACLE = ENV.get("HS_ORACLE") == "1"

    def pin_at(km):
        return jnp.asarray(KMAG0 > KPIN_RATIO * min(km, KPIN_CAP)) if KPIN_RATIO > 0 else PIN
    FZ["xs"] = [X_FROZEN] + [s2x(draw(onp.random.default_rng(5000 + FREEZE_SEED + i))).at[0, 0, 0].set(0.0)
                             for i in range(1, NDRAW)]

    # "damp" (+ HS_DAMP_RATIO = c, default 1): ANNEALED IC POWER. The forward model sees
    #   D(k) x,   D = smoothstep_taper(k, c k_max, 6)   (the likelihood's own blur kernel, centred
    #   at c k_max: c = 1 -> D = 1/2 at k_max, zero above sqrt(6) k_max; c = 1/sqrt(6) -> zero
    #   above k_max). The Gaussian prior stays on the UNDAMPED parameter x, so the effective prior
    #   on the physical field has power D(k)^2 P(k): modes above the band have ~zero prior
    #   variance (one preconditioned step sends them to 0) and each mode's prior variance grows
    #   from 0 to its full value as k_max passes it -- the field only ever contains features the
    #   current likelihood can constrain, and nothing random is injected (sec 56).
    DAMP_RATIO = float(ENV.get("HS_DAMP_RATIO", "1"))
    DMP = {"D": jnp.ones_like(jnp.asarray(KMAG0))}

    def damp_at(km):
        return jnp.asarray(smoothstep_taper(KMAG0, DAMP_RATIO * km, 6.0))

    # HS_DAMP_RENORM=1: the BARRIER knows the field is damped. The collapse gate
    # Phi((delta_l - B_l)/tau_l) is calibrated for the full variance sigma_l^2 at each level; a
    # field damped by D carries sigma_{l,D}^2 and crosses far too rarely. B_l -> r_l B_l,
    # tau_l -> r_l tau_l with r_l = sigma_{l,D}/sigma_l is exactly a rescale of delta_l to unit
    # relative variance (the Hessian peak weight is scale-invariant already). r_l is a pure
    # function of P(k), D(k) and the cascade's analytic response. The mock and the gates keep the
    # TRUE barrier; only the model being fitted is renormalised, rebuilt at every stop.
    DAMP_RENORM = ENV.get("HS_DAMP_RENORM") == "1"
    _lad = hs.build_ladder(BOX / RES, RES)
    _kvb = onp.broadcast_arrays(*_kv0)
    _wH0 = onp.asarray(hermitian_weight((RES, RES, RES // 2 + 1)))
    _plin0 = onp.asarray(build_p_lin_grid(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)[0])
    _plin0 = onp.where(onp.isfinite(_plin0), _plin0, 0.0)
    _R2 = {lv.index: onp.abs(hs.level_response(_lad, lv.index, _kvb)) ** 2 for lv in _lad.levels}

    def renorm_fwd(km):
        D2 = onp.asarray(damp_at(km)) ** 2
        r = {l: float(onp.sqrt(onp.sum(_wH0 * R2 * D2 * _plin0) / onp.sum(_wH0 * R2 * _plin0)))
             for l, R2 in _R2.items()}
        Bn = {l: B[l] * r[l] for l in B}
        tn = {l: tau[l] * r[l] for l in tau}
        return make_collapse_forward_at_s(cosmo, RES, BOX, hc.A_INI, 1.0, n_s_final, Bn, tn,
                                          sig_los), r

    def prior_arg(yy):
        """What the Gaussian prior is evaluated on: the parameter itself under "damp", the
        physical field otherwise (where the two differ only by constants or not at all)."""
        return yy if PARAM == "damp" else phys(yy)

    def phys(yy):
        if PARAM == "x":
            return yy
        if PARAM == "freeze":
            return jnp.where(FZ["pin"], FZ["x"], yy).at[0, 0, 0].set(0.0)
        if PARAM == "damp":
            return (DMP["D"] * yy).at[0, 0, 0].set(0.0)
        z = jnp.fft.rfftn(jnp.fft.irfftn(yy, s=(RES, RES, RES)))
        xx = jnp.where(PIN, SQRT_W * z / jnp.sqrt(jnp.abs(z) ** 2 + 1e-30), z)
        return xx.at[0, 0, 0].set(0.0)

    TRUTH_SEED = int(ENV.get("HS_TRUTH_SEED", "0"))
    x_true = s2x(draw(onp.random.default_rng(TRUTH_SEED))).at[0, 0, 0].set(0.0)
    s_true = x2s(x_true)

    print(f"=== collapse-only anneal [{mode}]: L={BOX} RES={RES} dx={dx:.4f} z=0, "
          f"truth seed {TRUTH_SEED} ===")
    print(f"    tracer: {len(LEVELS)} collapse levels, {BARRIER_KIND.upper()} barrier, peak sharp 1, raw positions; "
          f"FoG widths sigma_add x sqrt(f_sat)={gamma:.4f} -> "
          + " ".join(f"{l}:{sig_los[l]:.2f}" for l in LEVELS) + " Mpc/h")

    # ---- READ FIRST: absolute, dimensional calibration before anything else ----
    p_lin, _, _ = build_p_lin_grid(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    p_lin = onp.asarray(p_lin)
    dL_true = onp.asarray(jnp.fft.irfftn(s_true, s=(RES,) * 3))
    calibration.assert_linear_amplitude(dL_true, BOX, p_target_grid=p_lin,
                                        label="truth delta_L (unit growth)")
    t0 = time.time()
    # MODEL MISSPECIFICATION (sec 59): generate the MOCK from a tracer whose parameters differ
    # from the ones the model fits. Everything in secs 52-58 used the SAME forward model for both,
    # which is the self-consistent-mock trap this project's own READ FIRST section is about: with
    # the mock built by the model being fitted, the truth is a stationary point of the noiseless
    # loss BY CONSTRUCTION, and no amount of chi^2 can see a wrong tracer. On real galaxies the
    # collapse ladder is an approximation, so what matters is how the answer degrades when it is
    # wrong. The FIT still uses the nominal fwd/TRUE_BIAS; only the data-generating one moves.
    mis_B = float(ENV.get("HS_MIS_B", "0"))        # barrier height, fractional shift
    mis_tau = float(ENV.get("HS_MIS_TAU", "0"))    # gate width
    mis_fog = float(ENV.get("HS_MIS_FOG", "0"))    # FoG (velocity dispersion) width
    mis_tilt = float(ENV.get("HS_MIS_TILT", "0"))  # bias vector, tilted across levels
    fwd_data, bias_data = fwd, TRUE_BIAS
    if any((mis_B, mis_tau, mis_fog, mis_tilt)):
        B_d = {l: v * (1.0 + mis_B) for l, v in B.items()}
        tau_d = {l: v * (1.0 + mis_tau) for l, v in tau.items()}
        sig_d = {l: v * (1.0 + mis_fog) for l, v in sig_los.items()}
        fwd_data = make_collapse_forward_at_s(cosmo, RES, BOX, hc.A_INI, 1.0, n_s_final,
                                              B_d, tau_d, sig_d)
        if mis_tilt:
            ks = sorted(TRUE_BIAS)
            bias_data = {k: TRUE_BIAS[k] * (1.0 + mis_tilt * (2.0 * i / max(len(ks) - 1, 1) - 1.0))
                         for i, k in enumerate(ks)}
        print(f"    [misspec] MOCK built with B x{1+mis_B:.3f}, tau x{1+mis_tau:.3f}, "
              f"FoG x{1+mis_fog:.3f}, bias tilt {mis_tilt:+.3f}; the FIT uses the nominal tracer",
              flush=True)
    d_clean, d_clean_real, rho_m = jax.lax.stop_gradient(
        fwd_data(s_true, bias_data, None, float(n_s_final), with_real=True, with_matter=True))
    d_clean.block_until_ready()
    calibration.report_evolved_stats(onp.asarray(rho_m), label="evolved matter (z=0)")
    calibration.assert_evolved_is_nonlinear(onp.asarray(rho_m), p_target_grid=p_lin, boxsize=BOX,
                                            label="evolved matter (z=0)")
    calibration.report_evolved_stats(onp.asarray(d_clean_real), label="collapse galaxy, real")
    var_d = float(jnp.var(d_clean))
    noise_var = 1.0 / (n_bar * dx ** 3)
    d_target = d_clean + jnp.asarray(onp.random.default_rng(12345).normal(
        scale=onp.sqrt(noise_var), size=d_clean.shape))
    D_data = jnp.fft.rfftn(d_target)
    D_clean = jnp.fft.rfftn(d_clean)

    kv = get_fourier_grid((RES,) * 3, boxsize=BOX, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*kv)))
    k_edges = onp.geomspace(2 * onp.pi / BOX, onp.pi * RES / BOX * 1.001, 6)
    w_H = hermitian_weight((RES, RES, RES // 2 + 1))
    norm_ll = 1.0 / (RES ** 3 * noise_var)
    k_corner = onp.pi * RES / BOX
    # HS_KFINAL: where tslavedfull's phase-2 band opening ENDS (reference: the axis Nyquist)
    K_FINAL = float(ENV.get("HS_KFINAL", k_corner))
    N_BAND_STOPS = 24

    def sched_of_iter(it):
        """`tblur` (sec 56): the SAME k_max sequence as tslavedfull, with the forward model at its
        full step count s = n_s_final throughout -- the anneal is in the smoothing scale only."""
        if mode == "tblur":
            return float(n_s_final), _sched(it, "tslavedfull")[1]
        return _sched(it, mode)

    def _sched(it, mode):
        """Verbatim from `heft_smooth_ns_movie.sched_of_iter` (modes tslavedfull / fixed)."""
        u = it / max(total - 1.0, 1.0)
        if mode == "fixed":
            return float(n_s_final), k_max
        if mode == "flat":
            # sec 27.4's control: production model AND the full band from iteration 0
            return float(n_s_final), float(k_corner)
        ramp = RAMP_FRAC
        if mode == "tslaved" and u > ramp:
            # the reference's `tslaved`: phase 1 identical, then s AND the band HELD at the cap.
            # Sec 52 found the band opening buys nothing on the target phases. (It does NOT cause
            # the k ~ 0.1 amplitude excess: this arm reaches the same A ~ 1.3 without opening --
            # sec 53.4.)
            return float(n_s_final), k_max
        if u <= ramp:
            v = min(it / max(ramp * total, 1.0), 1.0)
            raw = 1.0 + (n_s_final - 1.0) * v
            q = onp.round((raw - 1.0) / (n_s_final - 1.0) * (n_stops - 1)) / (n_stops - 1)
            s = 1.0 + (n_s_final - 1.0) * float(q)
            return s, k_max * (s / n_s_final)
        v = (u - ramp) / (1.0 - ramp)
        j = int(onp.round(v * (N_BAND_STOPS - 1)))
        return float(n_s_final), k_max + (K_FINAL - k_max) * (j / (N_BAND_STOPS - 1.0))

    def band_for(km):
        Wl = smoothstep_taper(kmag, km, taper_w)
        return jnp.asarray((Wl ** 2) * w_H)

    if mode == "tblur":
        print(f"    BLUR-ONLY anneal: s = {n_s_final} throughout; k_max {k_max/n_s_final:.4f} -> "
              f"{k_max:.4f} over {RAMP_FRAC:.0%} of {total} its, then -> {K_FINAL:.4f} in "
              f"{N_BAND_STOPS} stops (tslavedfull's k_max sequence)", flush=True)
    else:
      print(f"    s: 1 -> {n_s_final} over {RAMP_FRAC:.0%} of {total} its in {n_stops} stops, "
          f"k_max slaved {k_max/n_s_final:.4f} -> {k_max:.4f}, then "
          + (f"band -> {K_FINAL:.4f} in {N_BAND_STOPS} stops" if mode == "tslavedfull"
             else f"s and band HELD at the cap") if mode not in ("fixed", "flat") else
          f"    CONTROL [{mode}]: s = {n_s_final}, k_max = "
          f"{(k_max if mode == 'fixed' else k_corner):.4f} for all {total} iterations")
    print(f"    taper width {taper_w} | one forward {time.time()-t0:.1f}s | var={var_d:.4e} "
          f"noise_var={noise_var:.4e} (rms noise/signal {onp.sqrt(noise_var/var_d):.2f})",
          flush=True)

    def make_f(s, km, data=None, param=True):
        Wl = band_for(km)
        Dd = D_data if data is None else data
        P = phys if param else (lambda v: v)

        def f(yy):
            xx = P(yy)
            rk = jnp.fft.rfftn(fwd(x2s(xx), TRUE_BIAS, None, s)) - Dd
            pa = prior_arg(yy) if param else yy
            return -(log_prior(pa) - 0.5 * norm_ll * jnp.sum(Wl * jnp.abs(rk) ** 2))
        if not (param and PARAM == "freeze" and NDRAW > 1):
            return f, jax.value_and_grad(f)

        def f_one(yy, xh):
            xx = jnp.where(FZ["pin"], xh, yy).at[0, 0, 0].set(0.0)
            rk = jnp.fft.rfftn(fwd(x2s(xx), TRUE_BIAS, None, s)) - Dd
            return -(log_prior(xx) - 0.5 * norm_ll * jnp.sum(Wl * jnp.abs(rk) ** 2))
        vg_one = jax.value_and_grad(f_one)

        def f_avg(yy):
            return sum(f_one(yy, xh) for xh in FZ["xs"]) / len(FZ["xs"])

        def vg_avg(yy):
            v_acc, g_acc = 0.0, None
            for xh in FZ["xs"]:
                v, g = vg_one(yy, xh)
                v_acc, g_acc = v_acc + v, (g if g_acc is None else g_acc + g)
            return v_acc / len(FZ["xs"]), g_acc / len(FZ["xs"])
        return f_avg, vg_avg

    # ---- gates (sec 27.2 rule 4) at the FINAL model and band ----
    if KPIN_RATIO > 0:
        # gates, oracle and the Fisher mass are measured with the FINAL free set, so modes the
        # sliding pin releases late are preconditioned by their own curvature
        FZ["pin"] = pin_at(sched_of_iter(total - 1)[1])
        print(f"    [param] sliding freeze: k_pin = {KPIN_RATIO:g} x k_max, final k_pin = "
              f"{KPIN_RATIO * sched_of_iter(total - 1)[1]:.4f}; held modes "
              + ("RESAMPLED at every stop" if RESAMPLE else "FIXED at the start draw"), flush=True)
    if PARAM == "damp":
        DMP["D"] = damp_at(sched_of_iter(total - 1)[1])
        print(f"    [param] damped IC power: D = smoothstep(k; {DAMP_RATIO:g} k_max, 6), prior on "
              f"the undamped field; final damping centre {DAMP_RATIO * sched_of_iter(total-1)[1]:.4f}"
              f" (D = 0 above {DAMP_RATIO * sched_of_iter(total-1)[1] * onp.sqrt(6):.4f})",
              flush=True)
    tg = time.time()
    f_fin, vg_fin = make_f(float(n_s_final), k_max)
    _, g0 = vg_fin(x_true)
    print(f"    [timing] one value+grad at s={n_s_final}: {time.time()-tg:.1f}s", flush=True)
    rng = onp.random.default_rng(3)
    v = s2x(draw(rng)).at[0, 0, 0].set(0.0)
    v = v / jnp.sqrt(_ip(v, v))
    eps = 1e-4
    fd = (float(f_fin(x_true + eps * v)) - float(f_fin(x_true - eps * v))) / (2 * eps)
    an = float(_ip(jnp.conj(g0), v))
    print(f"    [gate] directional derivative: analytic {an:.6e}  FD {fd:.6e}  "
          f"rel {abs(an-fd)/max(abs(fd),1e-300):.2e}", flush=True)
    f_clean, vg_clean = make_f(float(n_s_final), k_max, data=D_clean, param=False)
    _, gc = vg_clean(x_true)
    gp = jax.grad(lambda xx: -log_prior(xx))(x_true)
    glik = jnp.conj(gc) - jnp.conj(gp)
    print(f"    [gate] mock stationarity: |grad_lik(x_true)| on noiseless data = "
          f"{float(jnp.sqrt(_ip(glik, glik))):.3e}  (|grad_prior| = "
          f"{float(jnp.sqrt(_ip(gp, gp))):.3e})", flush=True)
    print(f"    [param] {PARAM}" + (f"  (hybrid: amplitudes free at k <= {KPIN:g}, pinned above;"
          f" {100*float(jnp.mean(PIN)):.2f}% of rfft modes pinned)" if PARAM != "x" and KPIN > 0
          else ""), flush=True)
    if PARAM != "x":
        f_x, _ = make_f(float(n_s_final), k_max, param=False)
        # likelihood part only: the Gaussian prior is a constant under fixed amplitudes, and its
        # value at x_true differs from that constant by an O(sqrt(N)) accident of the draw
        lik_t = float(f_x(x_true)) + float(log_prior(x_true))
        lik_o = float(f_fin(x_true)) + float(log_prior(prior_arg(x_true)))
        n_eff = float(jnp.sum(band_for(k_max)))
        print(f"    [oracle] truth with its k > k_pin modes "
              + ("replaced by the FROZEN draw" if PARAM == "freeze" else
                 "DAMPED by the final D(k)" if PARAM == "damp" else "given FIXED amplitudes")
              + f": -lnL {lik_o:.6e} vs the truth "
              f"itself {lik_t:.6e} -> cost {lik_o-lik_t:+.1f} nats "
              f"(in-band effective modes {n_eff:.0f}; noise alone contributes ~{n_eff/2:.0f})",
              flush=True)
    if check_only:
        print("check-only: stopping after gates", flush=True)
        return

    mass = build_mass_for_config(lambda xx: -(f_fin(xx) - log_prior(prior_arg(xx))), x_true, kmag,
                                 k_edges,
                                 RES, BOX)

    # ---- everything below is the reference's diagnostics, frames and loop, verbatim ----
    k_corner_max = onp.sqrt(3.0) * k_corner
    kb_edges = onp.geomspace(2 * onp.pi / BOX * 0.999, k_corner_max * 1.001, 23)
    kb_idx = onp.digitize(kmag.ravel(), kb_edges) - 1
    kb_ok = (kb_idx >= 0) & (kb_idx < len(kb_edges) - 1)
    kb_w = (w_H.ravel())[kb_ok]
    kb_i = kb_idx[kb_ok]
    kb_n = onp.bincount(kb_i, weights=kb_w, minlength=len(kb_edges) - 1)
    kb_cen = onp.sqrt(kb_edges[:-1] * kb_edges[1:])
    D_truth = onp.fft.rfftn(onp.asarray(d_clean)).ravel()[kb_ok]
    S_truth = onp.asarray(s_true).ravel()[kb_ok]

    def _ratios(a_hat, b_hat):
        pa = onp.bincount(kb_i, weights=kb_w * onp.abs(a_hat) ** 2, minlength=len(kb_edges) - 1)
        pb = onp.bincount(kb_i, weights=kb_w * onp.abs(b_hat) ** 2, minlength=len(kb_edges) - 1)
        xr = onp.bincount(kb_i, weights=kb_w * onp.real(a_hat * onp.conj(b_hat)),
                          minlength=len(kb_edges) - 1)
        good = (kb_n > 0) & (pa > 0) & (pb > 0)
        pr = onp.where(good, pa / onp.where(pb > 0, pb, 1.0), onp.nan)
        rr = onp.where(good, xr / onp.sqrt(onp.where(good, pa * pb, 1.0)), onp.nan)
        return pr, rr

    zc, yc = RES // 2, RES // 2
    frames, frames_real, frames_los, frames_real_los, meta = [], [], [], [], []
    # 6-panel movie slices: a 10 Mpc/h slab across y, so the plane (x, z) CONTAINS the line of
    # sight and redshift-space distortion is visible in it
    Y0, Y1 = yc - 2, yc + 3
    six = {"ic": [], "dm": [], "gsm": [], "dsm": [], "tsm": [], "graw": []}

    def slabxz(a):
        return onp.asarray(a)[:, Y0:Y1, :].mean(axis=1).astype(onp.float32)

    def smooth_by_kernel(field_hat, km):
        """What the likelihood compares: the field filtered by the taper W(k) at the CURRENT band
        (the likelihood weights the residual by W^2, i.e. compares W*model with W*data)."""
        Wa = jnp.asarray(smoothstep_taper(kmag, km, taper_w))
        return jnp.fft.irfftn(field_hat * Wa, s=(RES, RES, RES))
    x = s2x(draw(onp.random.default_rng(7))).at[0, 0, 0].set(0.0)
    RESUME = ENV.get("HS_RESUME", "")
    if RESUME:
        # CONTINUE an earlier run from its final iterate. The L-BFGS history is not saved, so it
        # restarts empty -- which costs a few iterations of curvature, never an uphill step.
        x = jnp.asarray(onp.load(RESUME)["x_final"])
        print(f"    RESUMED from {RESUME}", flush=True)

    # HS_WF=1 (sec 57): start from the WIENER FILTER of the data, and hold the not-yet-fitted modes
    # at a CONSTRAINED REALISATION of it: x_held = x_WF + sqrt(g) xi, g = N/(T^2 S + N) the WF's own
    # posterior-to-prior variance ratio, so <|x_held|^2> = |x_WF|^2 + g w ~ w (Wiener identity:
    # the prior power, calibrated). T(k), N_eff(k) are calibrated on an INDEPENDENT prior draw
    # (heft_p3_1_wf_warmstart.calibrate_response, never the truth); N adds the data's shot noise.
    # With HS_FREEZE_RESAMPLE=stop the noise is refreshed at every stop by a variance-preserving
    # (pCN) step xi <- rho xi + sqrt(1 - rho^2) xi' (HS_PCN_RHO = rho; 0 = fresh noise each stop
    # around the fixed WF mean) instead of redrawing the whole mode from the prior.
    WF = ENV.get("HS_WF") == "1"
    PCN_RHO = float(ENV.get("HS_PCN_RHO", "0"))
    if WF:
        from hyppm.inference.heft_p3_1_wf_warmstart import calibrate_response, shell_to_grid
        t_wf = time.time()
        k_edges_wf = onp.geomspace(2 * onp.pi / BOX * 0.999, onp.sqrt(3) * onp.pi * RES / BOX * 1.001, 31)
        T_sh, N_sh = calibrate_response(lambda sh: fwd(sh, TRUE_BIAS, None, float(n_s_final)),
                                        draw, onp.random.default_rng(4242), kmag, k_edges_wf)
        T_g = shell_to_grid(T_sh, kmag, k_edges_wf)
        N_g = shell_to_grid(N_sh, kmag, k_edges_wf) + RES ** 3 * noise_var
        S_g = onp.where(onp.isfinite(p_lin), p_lin, 0.0) * (RES ** 6 / BOX ** 3)
        filt = onp.where(S_g > 0, T_g * S_g / (T_g ** 2 * S_g + N_g), 0.0)
        s_wf = jnp.asarray(filt) * D_data
        x_wf = s2x(s_wf).at[0, 0, 0].set(0.0)
        g_wf = jnp.asarray(onp.where(S_g > 0, N_g / (T_g ** 2 * S_g + N_g), 1.0))
        wf_rng = onp.random.default_rng(3000 + FREEZE_SEED)
        WF_XI = {"xi": s2x(draw(wf_rng)).at[0, 0, 0].set(0.0)}

        def wf_held():
            return (x_wf + jnp.sqrt(g_wf) * WF_XI["xi"]).at[0, 0, 0].set(0.0)
        tbl_wf = rAcosdphi_by_kshell(x2s(x_wf), s_true, kmag, k_edges)
        print(f"    [WF] Wiener filter start ({time.time()-t_wf:.0f}s): T(k) at shells "
              + " ".join(f"{t:.3g}" for t in T_sh[::6]) + f" | WF cos(dphi) "
              + " ".join(f"{t[5]:+.3f}" for t in tbl_wf) + f" | A "
              + " ".join(f"{t[4]:.2f}" for t in tbl_wf), flush=True)
        print(f"    [WF] held modes = WF + calibrated noise (posterior/prior variance g = "
              f"{float(jnp.min(g_wf)):.3f}..{float(jnp.max(g_wf)):.3f}); noise refreshed each stop "
              f"with pCN rho = {PCN_RHO:g}", flush=True)
        x = x_wf
        FZ["x"] = wf_held()
        if ENV.get("HS_MASS") == "atwf":
            # the SAME Hutchinson shell Fisher of the final objective, measured at the Wiener start
            # instead of at the truth: the honest version of the default preconditioner
            _m_truth = mass
            mass = build_mass_for_config(lambda xx: -(f_fin(xx) - log_prior(prior_arg(xx))),
                                         x_wf, kmag, k_edges, RES, BOX)
            _sh = [(kmag >= lo) & (kmag < hi) for lo, hi in zip(onp.asarray(k_edges)[:-1],
                                                                  onp.asarray(k_edges)[1:])]
            print("    [mass] HS_MASS=atwf: shell-mean 1+F, at truth -> at WF start "
                  + " ".join(f"{float(jnp.mean(_m_truth[m])):.3g}->{float(jnp.mean(mass[m])):.3g}"
                             for m in _sh if m.any()), flush=True)
        if ENV.get("HS_MASS") == "wf":
            # sec 60: the preconditioner above was measured AT THE TRUTH -- harmless to the optimum
            # but a truth leak no production loop can have. The Wiener filter's own posterior
            # precision, 1/g = 1 + T^2 S/N (calibrated on independent draws), is the honest one and
            # is what the lightcone port uses.
            _m_truth = mass
            mass = jnp.asarray(1.0 / onp.asarray(g_wf))
            _sh = [(kmag >= lo) & (kmag < hi) for lo, hi in zip(onp.asarray(k_edges)[:-1],
                                                                  onp.asarray(k_edges)[1:])]
            print("    [mass] HS_MASS=wf: shell-mean 1+F, truth-measured -> WF "
                  + " ".join(f"{float(jnp.mean(_m_truth[m])):.3g}->{float(jnp.mean(mass[m])):.3g}"
                             for m in _sh if m.any()), flush=True)

    if ORACLE:
        x = x_true
        print("    [oracle] start AT THE TRUTH; released modes enter at their TRUE value", flush=True)

    # Narrow-shell r / A per snapshot (sec 60): the wide 0.305-0.701 shell STRADDLES the final
    # k_pin = 0.6, so its r mixes fitted modes with held-draw modes and cannot say where the loop
    # stands. These are the fisher_narrow.json shells the posterior-mean ceiling is measured on
    # (sec 58.8), aggregated with the hermitian weight exactly as hs_posterior_ceiling.py does,
    # plus the wide-shell r of the RAO-BLACKWELLISED estimate: held modes replaced by their
    # conditional mean (the WF mean under HS_WF=1, else 0), which is the point estimate to report.
    _NE = onp.array([0.0251076, 0.0348655, 0.0484158, 0.0672322, 0.0933615, 0.1296459, 0.1800318,
                     0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.90, 1.10])
    _kmn = onp.asarray(kmag)
    _wHn = onp.asarray(hermitian_weight((RES, RES, RES // 2 + 1)))
    _stn = onp.asarray(s_true)
    _NM = [(_kmn >= lo) & (_kmn < hi) for lo, hi in zip(_NE[:-1], _NE[1:])]
    _WM = [(_kmn >= lo) & (_kmn < hi) for lo, hi in zip(onp.asarray(k_edges)[:-1],
                                                           onp.asarray(k_edges)[1:])]

    def _rA(a, m):
        pa = float(onp.sum(_wHn[m] * onp.abs(a[m]) ** 2))
        pb = float(onp.sum(_wHn[m] * onp.abs(_stn[m]) ** 2))
        c = float(onp.sum(_wHn[m] * onp.real(a[m] * onp.conj(_stn[m]))))
        return (c / onp.sqrt(pa * pb) if pa > 0 and pb > 0 else 0.0,
                onp.sqrt(pa / pb) if pb > 0 else 0.0)

    def narrow_stats(xx):
        sa = onp.asarray(x2s(xx))
        held = onp.asarray(FZ["pin"]) if PARAM == "freeze" else onp.zeros(sa.shape, bool)
        cm = onp.asarray(x2s(x_wf)) if WF else 0.0
        s_rb = onp.where(held, cm, sa)
        return ([_rA(sa, m) for m in _NM], [_rA(s_rb, m)[0] for m in _WM])

    def snap(it, yy, s, km, nlp):
        xx = phys(yy)
        f3s, f3r, rho_s = jax.lax.stop_gradient(
            fwd(x2s(xx), TRUE_BIAS, None, s, with_real=True, with_matter=True))
        six["ic"].append(slabxz(jnp.fft.irfftn(x2s(xx), s=(RES, RES, RES))))
        six["dm"].append(slabxz(rho_s))
        six["graw"].append(slabxz(f3s))
        six["gsm"].append(slabxz(smooth_by_kernel(jnp.fft.rfftn(f3s), km)))
        six["dsm"].append(slabxz(smooth_by_kernel(D_data, km)))
        six["tsm"].append(slabxz(smooth_by_kernel(D_clean, km)))
        fit3 = onp.asarray(f3s)
        tbl = rAcosdphi_by_kshell(x2s(xx), s_true, kmag, k_edges)
        pr_l, r_l = _ratios(onp.fft.rfftn(fit3).ravel()[kb_ok], D_truth)
        pr_i, r_i = _ratios(onp.asarray(x2s(xx)).ravel()[kb_ok], S_truth)
        f3r_np = onp.asarray(f3r)
        frames.append(fit3[:, :, zc].astype(onp.float32))
        frames_real.append(f3r_np[:, :, zc].astype(onp.float32))
        frames_los.append(fit3[:, yc, :].astype(onp.float32))
        frames_real_los.append(f3r_np[:, yc, :].astype(onp.float32))
        meta.append({"it": int(it), "s": float(s), "n_g": RES, "k_max": float(km),
                     "n_s": float(s), "nlp": float(nlp),
                     "cos": [(0.0 if not onp.isfinite(t[5]) else float(t[5])) for t in tbl],
                     "med": med_abs_dphi(x2s(xx), s_true, kmag, k_edges),
                     "pk_late": [None if not onp.isfinite(v) else float(v) for v in pr_l],
                     "r_late": [None if not onp.isfinite(v) else float(v) for v in r_l],
                     "pk_ini": [None if not onp.isfinite(v) else float(v) for v in pr_i],
                     "r_ini": [None if not onp.isfinite(v) else float(v) for v in r_i]})
        _nr, _rb = narrow_stats(xx)
        meta[-1].update({"narrow_r": [float(v[0]) for v in _nr],
                         "narrow_A": [float(v[1]) for v in _nr], "wide_r_rb": _rb,
                         "n_held": int(onp.sum(onp.asarray(FZ["pin"]))) if PARAM == "freeze" else 0})

    s_cur, km_cur = sched_of_iter(0)
    FZ["pin"] = pin_at(km_cur)
    if PARAM == "damp":
        DMP["D"] = damp_at(km_cur)
        if DAMP_RENORM:
            fwd, _r = renorm_fwd(km_cur)
            print(f"    damp renorm: barrier scale r_l at k_max={km_cur:.4f}: "
                  + " ".join(f"{l}:{_r[l]:.3f}" for l in (4, 8, 13)), flush=True)
        if ENV.get("HS_DAMP_ZERO_START") == "1":
            # "grow from zero": modes the initial damping hides (D = 0) start at ZERO instead of at
            # the prior draw, so the optimiser never spends steps collapsing ~1e6 invisible draw
            # modes (their prior gradient would otherwise dominate the loss and the L-BFGS pairs)
            x = jnp.where(DMP["D"] > 0, x, 0.0).at[0, 0, 0].set(0.0)
            print(f"    damp zero start: {100*float(jnp.mean(DMP['D'] > 0)):.3f}% of modes start at "
                  f"the prior draw, the rest at zero", flush=True)
    rs_rng = onp.random.default_rng(1000 + FREEZE_SEED)
    n_resample = 0

    def advance_freeze(km_new):
        """Slide the pin to the new band; optionally redraw the held modes. Every mode that was
        held at the previous stop -- including those released now -- takes the (new) held value,
        so a released mode starts from its current draw. The jump happens outside the L-BFGS
        pairs (they are formed inside a step), so no curvature pair sees it."""
        nonlocal x, n_resample
        old_pin = FZ["pin"]
        if RESAMPLE and WF:
            xi_new = s2x(draw(rs_rng)).at[0, 0, 0].set(0.0)
            WF_XI["xi"] = PCN_RHO * WF_XI["xi"] + onp.sqrt(1.0 - PCN_RHO ** 2) * xi_new
            FZ["x"] = wf_held()
            n_resample += 1
        elif RESAMPLE:
            FZ["xs"] = [s2x(draw(rs_rng)).at[0, 0, 0].set(0.0) for _ in range(NDRAW)]
            FZ["x"] = FZ["xs"][0]
            n_resample += 1
        FZ["pin"] = pin_at(km_new)
        x = jnp.where(old_pin, x_true if ORACLE else FZ["x"], x).at[0, 0, 0].set(0.0)

    f_i, vg_i = make_f(s_cur, km_cur)
    f_cur = float(f_i(x))
    G = jnp.conj(vg_i(x)[1])
    s_hist, y_hist, rho_hist = [], [], []
    lr0, t_run, n_compiles = 1.0, time.time(), 1
    snap(-1, x, s_cur, km_cur, f_cur)
    print(f"  start: s={s_cur:.4f} k_max={km_cur:.4f} loss={f_cur:.6e}", flush=True)
    for it in range(total):
        s_new, km_new = sched_of_iter(it)
        if (s_new != s_cur) or (km_new != km_cur):
            s_cur, km_cur, n_compiles = s_new, km_new, n_compiles + 1
            if PARAM == "freeze" and KPIN_RATIO > 0:
                advance_freeze(km_cur)
            if PARAM == "damp":
                DMP["D"] = damp_at(km_cur)
                if DAMP_RENORM:
                    fwd, _r = renorm_fwd(km_cur)
            f_i, vg_i = make_f(s_cur, km_cur)
            f_cur = float(f_i(x))
            G = jnp.conj(vg_i(x)[1])
        q = G
        alphas = []
        for s_v, y_v, r_v in zip(reversed(s_hist), reversed(y_hist), reversed(rho_hist)):
            a_i = r_v * _ip(s_v, q); q = q - a_i * y_v; alphas.append(a_i)
        z = q / mass
        if y_hist:
            den = _ip(y_hist[-1], y_hist[-1] / mass)
            g = _ip(s_hist[-1], y_hist[-1]) / den if den > 0 else 1.0
            if g > 0:
                z = z * g
        for (s_v, y_v, r_v), a_i in zip(zip(s_hist, y_hist, rho_hist), reversed(alphas)):
            b_i = r_v * _ip(y_v, z); z = z + s_v * (a_i - b_i)
        slope = -_ip(G, z)
        if slope >= 0:
            s_hist, y_hist, rho_hist = [], [], []
            z = G / mass; slope = -_ip(G, z)
        x_new, f_new, lr_used = backtracking_step(f_i, x, f_cur, z, slope, lr0)
        if lr_used == 0.0:
            print(f"  it={it:4d}  line search failed at s={s_cur:.4f}; stopping", flush=True)
            break
        G_new = jnp.conj(vg_i(x_new)[1])
        sv, yv = x_new - x, G_new - G
        sy = _ip(sv, yv)
        if sy > 1e-12 * onp.sqrt(max(_ip(sv, sv) * _ip(yv, yv), 1e-300)):
            s_hist.append(sv); y_hist.append(yv); rho_hist.append(1.0 / sy)
            if len(s_hist) > 10:
                s_hist.pop(0); y_hist.pop(0); rho_hist.pop(0)
        x, f_cur, G, lr0 = x_new, f_new, G_new, 1.0
        if it % STRIDE == 0:
            snap(it, x, s_cur, km_cur, f_cur)
        if it % 10 == 0 or it == total - 1:
            tbl = rAcosdphi_by_kshell(x2s(phys(x)), s_true, kmag, k_edges)
            rm, rw, rmin = summarize_r(tbl)
            cs = " ".join(f"{t[5]:+.3f}" for t in tbl)
            print(f"  it={it:4d}  s={s_cur:6.4f}  k_max={km_cur:.4f}  loss={f_cur:12.6e}  "
                  f"cos(dphi)=[{cs}]  lr={lr_used:.2e}  ({time.time()-t_run:.0f}s)", flush=True)

    if (total - 1) % STRIDE != 0:
        snap(total - 1, x, s_cur, km_cur, f_cur)
    print(f"\n... {len(frames)} frames, {n_compiles} schedule stops, "
          f"{time.time()-t_run:.0f}s", flush=True)
    onp.savez_compressed(out / "frames.npz", truth=onp.asarray(d_clean)[:, :, zc].astype(
        onp.float32), data=onp.asarray(d_target)[:, :, zc].astype(onp.float32),
        x_final=onp.asarray(phys(x)), y_final=onp.asarray(x),
        truth_real=onp.asarray(d_clean_real)[:, :, zc].astype(onp.float32),
        truth_los=onp.asarray(d_clean)[:, yc, :].astype(onp.float32),
        truth_real_los=onp.asarray(d_clean_real)[:, yc, :].astype(onp.float32),
        **{f"f{i}": a for i, a in enumerate(frames)},
        **{f"g{i}": a for i, a in enumerate(frames_real)},
        **{f"h{i}": a for i, a in enumerate(frames_los)},
        **{f"j{i}": a for i, a in enumerate(frames_real_los)},
        six_truth_ic=slabxz(dL_true), six_truth_dm=slabxz(rho_m),
        six_truth_graw=slabxz(d_clean), six_y0=Y0, six_y1=Y1,
        **{f"six_{k}{i}": a for k, v in six.items() for i, a in enumerate(v)})
    (out / "meta.json").write_text(json.dumps(
        {"res": RES, "boxsize": BOX, "dx": dx, "z": 0.0, "n_bar": n_bar, "noise_var": noise_var,
         "truth_seed": TRUTH_SEED, "resumed_from": RESUME, "param": PARAM, "k_pin": KPIN, "freeze_seed": FREEZE_SEED, "k_pin_ratio": KPIN_RATIO,
         "freeze_resample": RESAMPLE, "n_resample": n_resample, "k_final": K_FINAL,
         "damp_ratio": DAMP_RATIO if PARAM == "damp" else None,
         "damp_zero_start": ENV.get("HS_DAMP_ZERO_START") == "1",
         "damp_renorm": ENV.get("HS_DAMP_RENORM") == "1",
         "wf_start": WF, "pcn_rho": PCN_RHO if WF else None,
         "n_draw": NDRAW, "k_pin_cap": None if KPIN_CAP == float("inf") else KPIN_CAP, "oracle": ORACLE,
         "var_d": var_d, "noise_frac": noise_var / var_d, "R_L": 2.0 * dx, "lam": 0.0,
         "n_q": 0, "n_s_final": n_s_final, "n_stops": n_stops, "ramp_frac": RAMP_FRAC,
         "taper_width": taper_w, "k_max": k_max, "n_compiles": n_compiles, "mode": mode,
         "tracer": "collapse-only", "gamma_fog": gamma,
         "sigma_los": {str(k): v for k, v in sig_los.items()},
         "bias": TRUE_BIAS, "wall_s": time.time() - t_run,
         "k_edges": [float(v) for v in k_edges], "kb_cen": [float(v) for v in kb_cen],
         "k_corner": float(k_corner),
         "rungs": [{"n_s": n_s_final, "n_g": RES, "k_max": k_max, "iters": total,
                    "taper_width": taper_w}], "meta": meta}, indent=1))
    print(f"saved {out}\nDONE", flush=True)


if __name__ == "__main__":
    main()
