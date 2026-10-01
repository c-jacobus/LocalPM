"""The production OPTIMISATION LOOP in the lightcone geometry, from the Wiener start (sec 60).

Sec 59's lightcone pipeline went Wiener start -> bare HMC with a unit mass, and the chain could not
move (sec 59.3: `L eps = 1.8e-3` against the `~1.6` a unit-scale mode wants). The periodic box
never did that: its pipeline is Wiener start -> the ANNEAL (secs 55-57) -> HMC warm-started from the
anneal's endpoint (sec 58.9). This is that anneal, ported onto the aperiodic lightcone forward model
of `lightcone_hmc_collapse.build_problem` (the SAME forward, mock and Wiener start the chains used).

What is carried over, and what sec 60 changed:

* **Schedule = `tblur`, not `tslavedfull`.** Sec 60 measured that with the sliding freeze in place
  the step-count homotopy (`s: 1 -> 8`) changes the endpoint by `<= 0.001` per shell on both truths
  -- the freeze already does the job the homotopy existed for. So the forward runs at its fixed
  `N_P` throughout and only the smoothing scale anneals, which is what a fixed-schedule chunked
  forward can afford. `k_max`: `k_cap/8 -> k_cap` (`k_cap = k_Nyq/4 = 0.402`) in 25 stops over 60%
  of the budget, then `-> LA_KFINAL` in 24 stops -- the periodic runner's sequence verbatim.
* **Sliding, resampled freeze with a CAP** (`HS_PARAM=freeze HS_KPIN_RATIO=1
  HS_FREEZE_RESAMPLE=stop HS_KPIN_CAP=0.6 HS_KFINAL=1.2` in the periodic runner): modes above
  `k_pin = min(k_max, cap)` are held at a constrained realisation of the Wiener filter,
  `x_WF + sqrt(g) xi`, with FRESH `xi` at every stop (sec 57: `rho = 0` is best); the band keeps
  opening past the cap so late-released modes converge (sec 60: 96-98% of the posterior-mean
  ceiling in 0.305-0.701, against 78-80% for the uncapped `c = 1` loop).
* **Report the Rao-Blackwellised estimate**: held modes replaced by their conditional mean (the WF
  mean). Sec 60: reporting the held draw instead is what made the `c = 1` loop look like it left
  half the 0.3-0.7 information on the table.
* **The band filter in a NON-periodic cube.** The periodic runner multiplies the Fourier residual by
  the factor-6 smoothstep taper `W(k)`. Here the data live on a cube that is not a period of
  anything, so the residual is ZERO-PADDED to `2 NC` before the transform: `W` then acts as a linear
  (not circular) blur and never mixes opposite faces. With the hermitian weight, `W = 1` reproduces
  the untapered real-space chi^2 exactly (Parseval; asserted at start-up).
* **Preconditioner from the Wiener filter, NEVER the truth.** The periodic runner measures its shell
  Fisher at `x_true` (`build_mass_for_config(..., x_true, ...)`) -- harmless to the optimum, but a
  truth leak a production loop cannot have. Here `mass = 1/g = 1 + T^2 S/N`, the filter's own
  posterior precision, calibrated on independent draws. Diagonal in k, so wrong in detail under a
  window (sec 31) -- L-BFGS corrects curvature it gets wrong; a sampler could not.
* The band filter, the freeze mask and the held field are ARGUMENTS of one jitted
  value-and-gradient, so the 49 stops cost ONE compile (PHASE_RESULTS sec 27 rule 3), where the
  periodic runner recompiles at every stop.

Diagnostics (every `STRIDE` its), with the window in mind -- whole-box shells average an observed
region with an unobserved one (sec 31), so the headline is the OBSERVED CUBE's own initial field,
Tukey-apodised before the transform (a cropped cube is not periodic; the same window is applied to
every field compared, so leakage is common-mode):
  cube narrow-shell r / A of the RB estimate; whole-super-box shells for reference; and, less often
  (they cost a forward), the forwarded galaxy field's r on the cube and the untapered -lnL against
  the truth's.

usage: LH_BOX=500 LH_RES_SUPER=256 LH_NC=128 LH_BUF=26 LH_RES_GH=64 LH_NP=8 \
       python lightcone_anneal_collapse.py [TOTAL_ITERS]
env:   LA_KFINAL (1.2), LA_KPIN_CAP (0.6), LA_TAG, LA_STRIDE (4), LA_MASS (wf | measured),
       LA_MASS_REFRESH (fractions of the run at which to re-measure, e.g. 0.3,0.6),
       LA_MASS_ROBUST (1: a non-positive shell estimate never sets the mass)
"""
import json
import os
import sys
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import lightcone_hmc_collapse as LC
from hyppm.inference.heft_p3_1_map import _ip, backtracking_step, rAcosdphi_by_kshell
from hyppm.inference.heft_p3_1_map_improve import smoothstep_taper, hermitian_weight
from hyppm.inference.ladder_schedule import kmax_for_ngrid

RAMP_FRAC, N_STOPS, N_BAND_STOPS, TAPER_W = 0.60, 25, 24, 6.0
CUBE_EDGES = onp.array([0.0251, 0.0578, 0.0933, 0.1327, 0.18, 0.25, 0.3049, 0.40, 0.50, 0.60,
                        0.7014])


def tukey3(n, alpha=0.2):
    """Separable 3D Tukey window: flat interior, cosine taper over `alpha/2` of each face."""
    x = onp.arange(n) / (n - 1)
    w = onp.ones(n)
    a = alpha / 2
    lo, hi = x < a, x > 1 - a
    w[lo] = 0.5 * (1 - onp.cos(onp.pi * x[lo] / a))
    w[hi] = 0.5 * (1 - onp.cos(onp.pi * (1 - x[hi]) / a))
    return w[:, None, None] * w[None, :, None] * w[None, None, :]


def main():
    total = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    K_FINAL = float(os.environ.get("LA_KFINAL", 1.2))
    K_CAP = float(os.environ.get("LA_KPIN_CAP", 0.6))
    STRIDE = int(os.environ.get("LA_STRIDE", 4))
    TAG = os.environ.get("LA_TAG", "")
    os.environ.setdefault("LH_START", "wf")
    assert os.environ["LH_START"] == "wf", "the anneal starts from the Wiener filter (user rule)"
    NC, RES, BOX, DX, SEED, OUT = LC.NC, LC.RES, LC.BOX, LC.DX, LC.SEED, LC.OUT

    P = LC.build_problem()
    forward, D_obs, d_clean = P["forward"], P["D_obs"], P["d_clean"]
    norm_ll, log_prior = P["norm_ll"], P["log_prior"]
    x2s, s2x, draw, x_true = P["x2s"], P["s2x"], P["draw"], P["x_true"]
    x_wf, g_wf = P["x_wf"], P["g_wf"]
    kmag = onp.asarray(P["kmag"])
    t0 = P["t0"]

    # ---- tapered likelihood on the zero-padded cube (linear, not circular, blur)
    NPD = 2 * NC
    kp = onp.fft.fftfreq(NPD, d=DX) * 2 * onp.pi
    kpr = onp.fft.rfftfreq(NPD, d=DX) * 2 * onp.pi
    kmag_pad = onp.sqrt(kp[:, None, None] ** 2 + kp[None, :, None] ** 2 + kpr[None, None, :] ** 2)
    wH_pad = onp.asarray(hermitian_weight((NPD, NPD, NPD // 2 + 1)))

    def w2h_for(km):
        return jnp.asarray((smoothstep_taper(kmag_pad, km, TAPER_W) ** 2) * wH_pad)

    def chi2_tapered(model, W2h, iw=None):
        """`iw` (LA_LIK=het): 1/sqrt(v(x)) on the cube, v the local expected density in units of
        the mean -- the residual is WHITENED by the local shot noise, then band-tapered. For
        noise covariance N = V^1/2 A V^1/2 (A the taper's per-mode inflation) this is the exact
        Gaussian quadratic form at every taper; iw = 1 is the homoscedastic objective."""
        res = model - D_obs if iw is None else (model - D_obs) * iw
        r = jnp.zeros((NPD,) * 3, dtype=model.dtype).at[:NC, :NC, :NC].set(res)
        rk = jnp.fft.rfftn(r)
        return 0.5 * norm_ll * jnp.sum(W2h * jnp.abs(rk) ** 2) / NPD ** 3

    # Parseval gate: W = 1 must reproduce the real-space chi^2 of `lightcone_hmc_collapse.U`
    _r = onp.random.default_rng(0).normal(size=(NC,) * 3)
    _a = float(chi2_tapered(jnp.asarray(_r) + D_obs, jnp.asarray(wH_pad)))
    _b = 0.5 * norm_ll * float(onp.sum(_r ** 2))
    assert abs(_a / _b - 1) < 1e-10, f"padded-taper Parseval gate failed: {_a} vs {_b}"
    print(f"  [gate] padded taper, W = 1 vs real-space chi^2: rel {abs(_a/_b-1):.1e}", flush=True)

    def f(y, W2h, pin, held, iw):
        x = jnp.where(pin, held, y).at[0, 0, 0].set(0.0)
        return -log_prior(x) + chi2_tapered(forward(x), W2h, iw)

    # ---- LA_LIK=het: heteroscedastic (Poisson-variance) likelihood, IRLS. The weights come from
    # the CURRENT model's expected density, smoothed at LA_HET_R (the cell-level Gaussian
    # approximation to Poisson fails at ~0.002 galaxies per cell; the band-limited residual averages
    # many cells), floored at LA_HET_FLOOR, frozen within a stop and refreshed at every stop --
    # iteratively reweighted least squares, whose fixed point is the Poisson maximum likelihood.
    # Frozen weights carry no log-det term (a model-dependent log-det would act at full strength
    # even where the taper leaves the data uninformative).
    LIK = os.environ.get("LA_LIK", "homo")
    assert LIK in ("homo", "het"), f"LA_LIK={LIK}"
    HET_R = float(os.environ.get("LA_HET_R", 4.0))
    HET_FLOOR = float(os.environ.get("LA_HET_FLOOR", 0.1))
    _g_het = jnp.asarray(onp.exp(-0.5 * (kmag_pad * HET_R) ** 2))

    def _smooth_cube(a):
        fp = jnp.zeros((NPD,) * 3).at[:NC, :NC, :NC].set(jnp.asarray(a))
        return jnp.fft.irfftn(jnp.fft.rfftn(fp) * _g_het, s=(NPD,) * 3)[:NC, :NC, :NC]
    _sm_norm = _smooth_cube(jnp.ones((NC,) * 3))      # edge correction: the cube is zero-padded
    IW_ONE = jnp.ones((NC,) * 3)

    def het_weights(x_eval, label):
        if LIK != "het":
            return IW_ONE
        # the tracer field is already a density in units of the mean (non-negative, mean ~1)
        v = jnp.maximum(_smooth_cube(forward(x_eval)) / _sm_norm, HET_FLOOR)
        vn = onp.asarray(v)
        print(f"    [het] weights at {label}: v = local density/mean (R {HET_R:g} Mpc/h) "
              f"min {vn.min():.3f} median {onp.median(vn):.3f} 99.9% {onp.percentile(vn, 99.9):.1f} "
              f"max {vn.max():.1f}; at floor {onp.mean(vn <= HET_FLOOR):.3f}", flush=True)
        return 1.0 / jnp.sqrt(v)

    fv = jax.jit(f)
    vg = jax.jit(jax.value_and_grad(f))

    # ---- schedule: tblur's k_max sequence (sec 60), band past the freeze cap
    k_cap = float(kmax_for_ngrid(RES, BOX))

    def kmax_of_iter(it):
        u = it / max(total - 1.0, 1.0)
        if u <= RAMP_FRAC:
            v = min(it / max(RAMP_FRAC * total, 1.0), 1.0)
            q = onp.round(v * (N_STOPS - 1)) / (N_STOPS - 1)
            return k_cap * (1.0 + 7.0 * float(q)) / 8.0
        v = (u - RAMP_FRAC) / (1.0 - RAMP_FRAC)
        j = int(onp.round(v * (N_BAND_STOPS - 1)))
        return k_cap + (K_FINAL - k_cap) * (j / (N_BAND_STOPS - 1.0))

    def pin_at(km):
        return jnp.asarray(kmag > min(km, K_CAP))

    rs_rng = onp.random.default_rng(1000 + SEED)

    # ---- preconditioner. LA_MASS=wf: 1/g = 1 + T^2 S/N, the filter's LINEAR-response information.
    # LA_MASS=measured: the Hutchinson shell Fisher of the final objective (final band, final free
    # set), measured AT THE WIENER START -- not the truth, which is where the periodic runner
    # measures it. The first lightcone run (wf mass) left every mode above k ~ 0.25 at its released
    # draw; the galaxy field's LINEAR response to a k ~ 0.3 mode is ~0 (T ~ 0.04) while its actual
    # curvature in the periodic box is F ~ 8 (sec 58.2), so a linear-response mass under-scales
    # exactly the band that failed. Both are printed per shell whichever one drives the loop.
    MASS_MODE = os.environ.get("LA_MASS", "wf")
    mass_wf = jnp.asarray(1.0 / onp.asarray(g_wf))
    f_edges = onp.geomspace(2 * onp.pi / BOX * 1.001, 0.7, 13)

    def lik(y, W2h, pin, held, iw):
        return chi2_tapered(forward(jnp.where(pin, held, y).at[0, 0, 0].set(0.0)), W2h, iw)

    glik = jax.jit(jax.grad(lik))

    # ---- LA_HELD_WINDOW=1 (sec 61.5): window-aware held-mode noise. g_wf = N/(T^2 S + N) is
    # calibrated over the 500 Mpc/h super-box, of which only the cube (f_obs = 1/8) carries data:
    # T_meas = f T, N_meas = f(1-f) T^2 S + f N_true, so the Fourier-diagonal g is the super-box
    # AVERAGE (measured 0.93-1.00 even at k = 0.06-0.2, where the periodic box's is ~0.05) --
    # right outside the cube, and inside it it replaces every held mode, the constrained ones
    # included, by a near-fresh prior draw at every stop. The fitted low-k modes then build each
    # cluster alone, as a giant peak. Undo the dilution for the inside, keep g = 1 outside, and
    # blend the two noise fields in real space (same xi, so the loop's random stream is unchanged).
    HELD_WIN = os.environ.get("LA_HELD_WINDOW", "") == "1"
    if HELD_WIN:
        f_obs = (NC / RES) ** 3
        T_true = onp.asarray(P["T_g"]) / f_obs
        S_g = onp.asarray(P["S_g"])
        N_tot = onp.maximum((onp.asarray(P["N_g"]) - f_obs * (1 - f_obs) * T_true ** 2 * S_g) / f_obs,
                            RES ** 3 * float(P["noise_var"]))
        g_in = onp.where(S_g > 0, N_tot / (T_true ** 2 * S_g + N_tot), 1.0)
        _ax = onp.arange(RES)
        _d = onp.where(_ax < NC, 0, onp.minimum(_ax - NC + 1, RES - _ax))   # cells outside the cube
        _m1 = onp.where(_d <= 0, 1.0, onp.where(_d < 4, onp.cos(0.5 * onp.pi * _d / 4) ** 2, 0.0))
        _M = jnp.asarray(_m1[:, None, None] * _m1[None, :, None] * _m1[None, None, :])
        _sg_in = jnp.asarray(onp.sqrt(g_in))
        for lo, hi in ((0.025, 0.058), (0.058, 0.1), (0.1, 0.133), (0.133, 0.2), (0.2, 0.305),
                       (0.305, 0.4), (0.4, 0.5), (0.5, 0.7)):
            mm = (kmag >= lo) & (kmag < hi)
            print(f"    [held] k [{lo:.3f},{hi:.3f}): g super-box {float(onp.mean(onp.asarray(g_wf)[mm])):.3f}"
                  f" -> inside the cube {float(onp.mean(g_in[mm])):.3f}", flush=True)

        def held_noise(xi):
            a = jnp.fft.irfftn(x2s(_sg_in * xi), s=(RES,) * 3)
            b = jnp.fft.irfftn(x2s(xi), s=(RES,) * 3)
            return s2x(jnp.fft.rfftn(_M * a + (1.0 - _M) * b))
    else:
        def held_noise(xi):
            return jnp.sqrt(g_wf) * xi

    _pin_f, _W2h_f = pin_at(K_FINAL), w2h_for(K_FINAL)
    _xi = s2x(draw(onp.random.default_rng(777))).at[0, 0, 0].set(0.0)   # own stream: the loop's
    _held_f = (x_wf + held_noise(_xi)).at[0, 0, 0].set(0.0)              # held sequence is unchanged
    from hyppm.inference.fisher_mass_matrix_lib import build_mass_hat

    # LA_MASS_ROBUST=1 (sec 60.5): a Hutchinson shell estimate <= 0 means the iterate is locally
    # non-convex in that shell (or the probe is noisy); clipping it to 0 sets mass ~1 exactly where
    # the curvature is often 10-100, which is what degraded the start-measured loop at n_bar = 3e-4
    # and the 30%-refreshed one at 3e-3. Robust rule: such a shell KEEPS its previous positive value,
    # or, with none yet, is DROPPED so build_mass_hat interpolates it from its positive neighbours.
    ROBUST = os.environ.get("LA_MASS_ROBUST", "") == "1"
    PREV = {}

    def measure_mass(y_at, label):
        """Hutchinson shell Fisher of the FINAL objective at `y_at` (never the truth)."""
        prng = onp.random.default_rng(int(os.environ.get("LA_PROBE_SEED", 42)))
        cen, fvals = [], []
        tf = time.time()
        for lo, hi in zip(f_edges[:-1], f_edges[1:]):
            m = (kmag >= lo) & (kmag < hi) & (kmag <= K_CAP)
            n = int(m.sum())
            if n == 0:
                continue
            v_np = onp.zeros(kmag.shape)
            v_np[m] = prng.choice([-1.0, 1.0], size=n) / onp.sqrt(n)
            v = jnp.asarray(v_np)
            e = 1e-2
            gp = glik(y_at + e * v, _W2h_f, _pin_f, _held_f, IW["cur"])
            gm = glik(y_at - e * v, _W2h_f, _pin_f, _held_f, IW["cur"])
            F = float(jnp.sum(v * jnp.real(gp - gm))) / (2 * e)
            kc_ = float(onp.sqrt(lo * hi))
            if ROBUST:
                if F > 0:
                    PREV[kc_] = F
                    cen.append(kc_); fvals.append(F)
                elif kc_ in PREV:
                    cen.append(kc_); fvals.append(PREV[kc_])
            else:
                cen.append(kc_); fvals.append(max(F, 0.0))
            print(f"    [mass] shell k=[{lo:.4f},{hi:.4f}) n={n:7d}  F measured at {label} = "
                  f"{F:10.4g}   F_WF = T^2 S/N = "
                  f"{float(jnp.mean(mass_wf[jnp.asarray(m)]) - 1):10.4g}", flush=True)
        print(f"    [mass] measured at {label} in {time.time()-tf:.0f}s", flush=True)
        m_hat = build_mass_hat(onp.asarray(cen), onp.asarray(fvals), RES, BOX)
        # LA_MASS_WINDOW (sec 61.5): the shell Fisher is an average over the SUPER-BOX, of which
        # only the observed cube (1/8 here) carries data, so a perturbation localised in the cube
        # sees ~1/f_obs times the average curvature while its step is sized by the average. The
        # periodic loops observe their whole volume and never have this. Scaling F by 1/f_obs
        # sizes the steps for the cube (and over-masses the unobserved region, which only the
        # prior constrains).
        wsc = float(os.environ.get("LA_MASS_WINDOW", 1.0))
        if wsc != 1.0:
            print(f"    [mass] LA_MASS_WINDOW: F scaled by {wsc:g}", flush=True)
        return 1.0 + wsc * (m_hat - 1.0)

    IW = {"cur": het_weights(jnp.where(_pin_f, _held_f, x_wf).at[0, 0, 0].set(0.0), "WF start")}
    mass_meas = measure_mass(x_wf, "WF start")
    print(f"    [mass] driving the loop with: {MASS_MODE}", flush=True)
    # LA_MASS_REFRESH (e.g. "0.3,0.6"): RE-measure at the current iterate at these fractions of the
    # run (sec 60.5). At low density the Wiener start sits in a NON-CONVEX region -- the
    # amplitude-suppressed field makes few halos, the measured curvature is <= 0 in most shells, so
    # the start-measured mass is ~1 where the real curvature is 10-100 -- and the loop, well
    # started, degrades once the band opens past ~0.35.
    REFRESH = sorted(float(v) for v in os.environ.get("LA_MASS_REFRESH", "").split(",") if v)
    REFRESH_ASKED = bool(REFRESH)
    mass = mass_meas if MASS_MODE == "measured" else mass_wf

    def fresh_held():
        xi = s2x(draw(rs_rng)).at[0, 0, 0].set(0.0)
        return (x_wf + held_noise(xi)).at[0, 0, 0].set(0.0)

    # ---- diagnostics on the observed cube (the IC's Lagrangian cube = super-box [0:NC]^3)
    TW = tukey3(NC)
    kc = onp.fft.fftfreq(NC, d=DX) * 2 * onp.pi
    kcr = onp.fft.rfftfreq(NC, d=DX) * 2 * onp.pi
    kmag_c = onp.sqrt(kc[:, None, None] ** 2 + kc[None, :, None] ** 2 + kcr[None, None, :] ** 2)
    wH_c = onp.asarray(hermitian_weight((NC, NC, NC // 2 + 1)))
    CM = [(kmag_c >= lo) & (kmag_c < hi) for lo, hi in zip(CUBE_EDGES[:-1], CUBE_EDGES[1:])]

    def ic_cube(x):
        dL = onp.asarray(jnp.fft.irfftn(x2s(x.at[0, 0, 0].set(0.0)), s=(RES,) * 3))
        return dL[:NC, :NC, :NC]

    def cube_rA(a_real, b_hat):
        a = onp.fft.rfftn(a_real * TW)
        out = []
        for m in CM:
            pa = float(onp.sum(wH_c[m] * onp.abs(a[m]) ** 2))
            pb = float(onp.sum(wH_c[m] * onp.abs(b_hat[m]) ** 2))
            c = float(onp.sum(wH_c[m] * onp.real(a[m] * onp.conj(b_hat[m]))))
            out.append((c / onp.sqrt(pa * pb), onp.sqrt(pa / pb)))
        return out

    ic_true_hat = onp.fft.rfftn(ic_cube(x_true) * TW)
    gal_true_hat = onp.fft.rfftn(onp.asarray(d_clean) * TW)
    s_true_phys = P["s_true_phys"]
    nll_true = float(chi2_tapered(d_clean, jnp.asarray(wH_pad)))   # noise-only chi^2 of the truth
    # the truth's own chi^2 on the NOISY data, at full band (the zero point every -lnL is against)
    nll_truth_full = float(chi2_tapered(forward(x_true), jnp.asarray(wH_pad)))

    # peak height of the estimate (sec 61.5): the largest nu = delta_8 / sigma_8 in the observed
    # cube, Gaussian R = 8 Mpc/h. sigma_8 from independent prior draws (the cosmology, never the
    # field); a Gaussian field of this cube peaks at nu ~ 3.7 +- 0.2.
    _g8 = jnp.asarray(onp.exp(-0.5 * (kmag * 8.0) ** 2))

    def _f8(xx):
        return onp.asarray(jnp.fft.irfftn(x2s(xx.at[0, 0, 0].set(0.0)) * _g8, s=(RES,) * 3))[:NC, :NC, :NC]
    _sig8 = float(onp.sqrt(onp.mean([
        onp.asarray(jnp.fft.irfftn(x2s(s2x(draw(onp.random.default_rng(900 + i))).at[0, 0, 0].set(0.0))
                                   * _g8, s=(RES,) * 3)).var() for i in range(2)])))
    _f8_true = _f8(x_true)
    print(f"  [peaks] sigma_8 (R=8 Gaussian, prior draws) {_sig8:.4f}; truth's max nu in the cube "
          f"{_f8_true.max() / _sig8:.2f}", flush=True)

    zc = NC // 2
    meta, frames_ic, frames_gal = [], [], []
    # LA_MOVIE=1: the anneal movies' six-panel set at every report (the renderer
    # `anneal_six_panel_render.py` reads it), plus whole-parent-volume slices for
    # `lightcone_fullbox_movie.py`. Galaxy panels are blurred by the CURRENT band, as in the
    # periodic anneal movies, so the fit is seen sharpening as the band opens.
    MOVIE = os.environ.get("LA_MOVIE", "") == "1"
    MOVIE_EDGES = onp.array([0.0251, 0.0578, 0.1327, 0.3049, 0.7014])    # the periodic movies' shells
    MM = [(kmag_c >= lo) & (kmag_c < hi) for lo, hi in zip(MOVIE_EDGES[:-1], MOVIE_EDGES[1:])]
    six = {"ic": [], "dm": [], "gsm": [], "dsm": [], "tsm": [], "fb": [], "cos": []}

    def blur(field, km):
        wpad = jnp.asarray(smoothstep_taper(kmag_pad, km, TAPER_W))
        fp = jnp.zeros((NPD,) * 3).at[:NC, :NC, :NC].set(jnp.asarray(field))
        return onp.asarray(jnp.fft.irfftn(jnp.fft.rfftn(fp) * wpad, s=(NPD,) * 3))[:NC, :NC, :NC]

    def cube_cos(a_real, b_hat):
        a = onp.fft.rfftn(a_real * TW)
        out = []
        for m in MM:
            num = onp.sum(onp.abs(a[m]) * onp.abs(b_hat[m]) * onp.cos(onp.angle(a[m]) - onp.angle(b_hat[m])))
            den = onp.sum(onp.abs(a[m]) * onp.abs(b_hat[m]))
            out.append(float(num / den) if den > 0 else 0.0)
        return out

    def report(it, y, pin, held, km, loss, full=False):
        x_now = jnp.where(pin, held, y).at[0, 0, 0].set(0.0)
        x_rb = jnp.where(pin, x_wf, y).at[0, 0, 0].set(0.0)     # held -> conditional mean
        icr = ic_cube(x_rb)
        cub = cube_rA(icr, ic_true_hat)
        box = rAcosdphi_by_kshell(x2s(x_rb), s_true_phys, kmag, P["K_EDGES"])
        rec = {"it": int(it), "k_max": float(km), "k_pin": float(min(km, K_CAP)), "loss": loss,
               "n_free": int(onp.sum(~onp.asarray(pin))),
               "cube_r": [float(v[0]) for v in cub], "cube_A": [float(v[1]) for v in cub],
               "box_r": [float(t[3]) for t in box], "box_A": [float(t[4]) for t in box],
               "t": time.time() - t0}
        _f = _f8(x_rb)
        _c = onp.unravel_index(onp.argmax(_f), _f.shape)
        rec.update(nu8_max=float(_f[_c] / _sig8), nu8_cell=[int(v) for v in _c],
                   nu8_truth_there=float(_f8_true[_c] / _sig8))
        frames_ic.append(icr[:, :, zc].astype(onp.float32))
        if MOVIE:
            g_m, dm_m, _ = forward(x_now, collect=True)
            six["ic"].append(icr[:, :, zc].astype(onp.float32))
            six["dm"].append(onp.asarray(dm_m)[:, :, zc].astype(onp.float32))
            six["gsm"].append(blur(g_m, km)[:, :, zc].astype(onp.float32))
            six["dsm"].append(blur(D_obs, km)[:, :, zc].astype(onp.float32))
            six["tsm"].append(blur(d_clean, km)[:, :, zc].astype(onp.float32))
            six["fb"].append(onp.asarray(jnp.fft.irfftn(x2s(x_rb), s=(RES,) * 3))[:, :, zc]
                             .astype(onp.float32))
            six["cos"].append(cube_cos(icr, ic_true_hat))
        if full:
            g = onp.asarray(forward(x_now))
            gc = cube_rA(g, gal_true_hat)
            rec["gal_r"] = [float(v[0]) for v in gc]
            rec["nll_full_minus_truth"] = float(chi2_tapered(jnp.asarray(g), jnp.asarray(wH_pad))) \
                - nll_truth_full
            frames_gal.append(g[:, :, zc].astype(onp.float32))
        meta.append(rec)
        print(f"  it={it:4d} k_max={km:.3f} k_pin={min(km, K_CAP):.3f} loss={loss:.6e} | cube r "
              + " ".join(f"{v[0]:+.3f}" for v in cub) + " | A "
              + " ".join(f"{v[1]:.2f}" for v in cub)
              # the super-box's own lowest shells: large-scale modes are the cheap ones in prior
              # units, so a window lets them inflate to repair the faces (sec 32's MAP trap; the
              # 3-iteration smoke reached A = 20 in the cube's lowest shell). Watch these.
              + " | boxA " + " ".join(f"{t[4]:.2f}" for t in box[:2])
              + f" | nu8 {rec['nu8_max']:.2f}@{tuple(rec['nu8_cell'])} (truth {rec['nu8_truth_there']:.2f})"
              + (f" | gal r {rec['gal_r'][2]:+.3f}/{rec['gal_r'][5]:+.3f}"
                 f" dnll {rec['nll_full_minus_truth']:+.0f}" if full else "")
              + f"  ({time.time()-t0:.0f}s)", flush=True)

    # ---- the loop (L-BFGS two-loop, Armijo from lr0 = 1, history carried across stops:
    # hs_collapse_anneal verbatim, with the stop data passed as arguments)
    km = kmax_of_iter(0)
    pin, held = pin_at(km), fresh_held()
    W2h = w2h_for(km)
    y = x_wf
    tg = time.time()
    IW["cur"] = het_weights(jnp.where(pin, held, y).at[0, 0, 0].set(0.0), "stop 0")
    f_cur, g = vg(y, W2h, pin, held, IW["cur"])
    f_cur = float(f_cur); G = jnp.conj(g)
    print(f"  compiled value+grad: {time.time()-tg:.0f}s; start loss {f_cur:.6e}; "
          f"{int(onp.sum(~onp.asarray(pin)))} free modes at k_max={km:.4f}; truth -lnL(noisy, "
          f"full band) {nll_truth_full:.1f}, noise-only {nll_true:.1f}", flush=True)
    # directional-derivative gate at the start
    v = s2x(draw(onp.random.default_rng(3))).at[0, 0, 0].set(0.0)
    v = jnp.where(pin, 0.0, v); v = v / jnp.sqrt(_ip(v, v))
    e = 1e-4
    fd = (float(fv(y + e * v, W2h, pin, held, IW["cur"]))
          - float(fv(y - e * v, W2h, pin, held, IW["cur"]))) / (2 * e)
    an = float(_ip(G, v))
    print(f"  [gate] directional derivative: analytic {an:.6e} FD {fd:.6e} "
          f"rel {abs(an-fd)/max(abs(fd), 1e-300):.2e}", flush=True)
    report(-1, y, pin, held, km, f_cur, full=True)

    s_hist, y_hist, rho_hist = [], [], []
    lr0, n_stop = 1.0, 0
    for it in range(total):
        km_new = kmax_of_iter(it)
        if km_new != km:
            km, n_stop = km_new, n_stop + 1
            old_pin, held = pin, fresh_held()
            pin, W2h = pin_at(km), w2h_for(km)
            y = jnp.where(old_pin, held, y).at[0, 0, 0].set(0.0)   # released modes start at their draw
            if LIK == "het":
                IW["cur"] = het_weights(jnp.where(pin, held, y).at[0, 0, 0].set(0.0),
                                        f"stop {n_stop} (it {it})")
            f_cur, g = vg(y, W2h, pin, held, IW["cur"])
            f_cur = float(f_cur); G = jnp.conj(g)
        if REFRESH and MASS_MODE == "measured" and it / max(total - 1.0, 1.0) >= REFRESH[0]:
            REFRESH.pop(0)
            mass = measure_mass(y, f"it {it}")
            # LA_REFRESH_KEEP_HIST=1 (sec 61.5): the secant pairs (s, y) are the OBJECTIVE's, not the
            # preconditioner's -- the mass enters the two-loop only as H0 -- so they stay valid. The
            # reset leaves the first post-refresh step preconditioned by the shell-MEAN diagonal
            # alone, which at a cluster (curvature far above its shell's mean) overshoots locally.
            if os.environ.get("LA_REFRESH_KEEP_HIST", "") != "1":
                s_hist, y_hist, rho_hist = [], [], []
        q = G
        alphas = []
        for s_v, y_v, r_v in zip(reversed(s_hist), reversed(y_hist), reversed(rho_hist)):
            a_i = r_v * _ip(s_v, q); q = q - a_i * y_v; alphas.append(a_i)
        z = q / mass
        if y_hist:
            den = _ip(y_hist[-1], y_hist[-1] / mass)
            gm = _ip(s_hist[-1], y_hist[-1]) / den if den > 0 else 1.0
            if gm > 0:
                z = z * gm
        for (s_v, y_v, r_v), a_i in zip(zip(s_hist, y_hist, rho_hist), reversed(alphas)):
            b_i = r_v * _ip(y_v, z); z = z + s_v * (a_i - b_i)
        z = jnp.where(pin, 0.0, z)
        slope = -_ip(G, z)
        if slope >= 0:
            s_hist, y_hist, rho_hist = [], [], []
            z = jnp.where(pin, 0.0, G / mass); slope = -_ip(G, z)
        y_new, f_new, lr_used = backtracking_step(lambda yy: fv(yy, W2h, pin, held, IW["cur"]), y,
                                                  f_cur, z, slope, lr0)
        if lr_used == 0.0:
            print(f"  it={it} line search failed; stopping", flush=True)
            break
        _, g = vg(y_new, W2h, pin, held, IW["cur"])
        G_new = jnp.conj(g)
        sv, yv = y_new - y, G_new - G
        sy = _ip(sv, yv)
        if sy > 1e-12 * onp.sqrt(max(_ip(sv, sv) * _ip(yv, yv), 1e-300)):
            s_hist.append(sv); y_hist.append(yv); rho_hist.append(1.0 / sy)
            if len(s_hist) > 10:
                s_hist.pop(0); y_hist.pop(0); rho_hist.pop(0)
        y, f_cur, G = y_new, float(f_new), G_new
        if it % STRIDE == 0 or it == total - 1:
            report(it, y, pin, held, km, f_cur, full=(it % (5 * STRIDE) == 0 or it == total - 1))

    x_rb = jnp.where(pin, x_wf, y).at[0, 0, 0].set(0.0)
    out = f"{OUT}/anneal_{SEED}{TAG}"
    onp.savez_compressed(out + ".npz", x_final=onp.asarray(jnp.where(pin, held, y)),
                         x_rb=onp.asarray(x_rb), x_wf=onp.asarray(x_wf),
                         ic_true=ic_cube(x_true)[:, :, zc].astype(onp.float32),
                         gal_true=onp.asarray(d_clean)[:, :, zc].astype(onp.float32),
                         gal_obs=onp.asarray(D_obs)[:, :, zc].astype(onp.float32),
                         **{f"ic{i}": a for i, a in enumerate(frames_ic)},
                         **{f"gal{i}": a for i, a in enumerate(frames_gal)})
    json.dump({"total": total, "k_final": K_FINAL, "k_pin_cap": K_CAP, "k_cap": k_cap,
               "n_stops": n_stop, "box": BOX, "res": RES, "nc": NC, "dx": DX, "seed": SEED,
               "cube_edges": CUBE_EDGES.tolist(), "box_edges": [float(v) for v in P["K_EDGES"]],
               "lik": LIK, "het_r": HET_R, "het_floor": HET_FLOOR,
               "noise": os.environ.get("LH_NOISE", "gauss"),
               "wall_s": time.time() - t0, "meta": meta}, open(out + ".json", "w"), indent=1)
    if MOVIE:
        # the six-panel renderer's run directory (same contract as the sec 59 lightcone movies)
        mdir = f"{OUT}/../lc_anneal_movie_s{SEED}{TAG}"
        os.makedirs(mdir, exist_ok=True)
        g_t, dm_t, _ = forward(x_true, collect=True)
        onp.savez_compressed(
            f"{mdir}/frames.npz", six_truth_ic=ic_cube(x_true)[:, :, zc].astype(onp.float32),
            six_truth_dm=onp.asarray(dm_t)[:, :, zc].astype(onp.float32),
            six_truth_gal=onp.asarray(g_t)[:, :, zc].astype(onp.float32),
            **{f"six_{k}{i}": a for k in ("ic", "dm", "gsm", "dsm", "tsm")
               for i, a in enumerate(six[k])})
        json.dump({"boxsize": float(NC * DX), "dx": DX, "k_edges": MOVIE_EDGES.tolist(),
                   "param": "freeze", "k_pin_ratio": 1.0, "freeze_resample": True,
                   "wf_start": True, "pcn_rho": 0.0,
                   "run_label": "lightcone loop" + (", refreshed mass" if REFRESH_ASKED else "")
                                + (", Poisson mock" if os.environ.get("LH_NOISE") == "poisson" else "")
                                + (", Poisson-variance likelihood" if LIK == "het" else "")
                                + (f", seed {SEED}" if SEED != 0 else ""),
                   "meta": [{"it": r["it"], "s": float(LC.N_P), "k_max": r["k_max"], "cos": c}
                            for r, c in zip(meta, six["cos"])]},
                  open(f"{mdir}/meta.json", "w"), indent=1)
        onp.savez_compressed(f"{OUT}/fullbox_{SEED}{TAG}.npz", frames=onp.stack(six["fb"]),
                             truth=onp.asarray(jnp.fft.irfftn(x2s(x_true.at[0, 0, 0].set(0.0)),
                                                              s=(RES,) * 3))[:, :, zc]
                             .astype(onp.float32), nc=NC, dx=DX, box=BOX)
        print(f"movie frames: {mdir} ({len(six['ic'])} frames), {OUT}/fullbox_{SEED}{TAG}.npz",
              flush=True)
    print(f"saved {out}.npz/.json  ({time.time()-t0:.0f}s)\nDONE", flush=True)


if __name__ == "__main__":
    main()
