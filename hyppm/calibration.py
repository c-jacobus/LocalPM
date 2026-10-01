"""Absolute, dimensional calibration checks -- the class of check the ratio-based suite cannot do.

WHY THIS MODULE EXISTS. A `37.8x` error in the initial-condition amplitude survived many sessions
of chunked field-level-inference work and invalidated every accuracy claim in it, while an
extensive diagnostic suite reported success throughout. The mechanism is worth stating once,
because it generalises far past this one bug: **every acceptance statistic in that suite was a
RATIO** -- `r(k)`, `eta(k)`, `P_ratio`, `T(k)` -- and a ratio between a model and a mock generated
by that same model is invariant under rescaling the input field. The noise was set as a fraction
of the data's own standard deviation, so the signal-to-noise was invariant too; that is why the
Wiener bound `r_W` -- the one statistic whose job is to say whether the data contains the
information -- read `1.0000` in every run at every amplitude. A suite built entirely out of
self-consistent ratios validates a mock against itself and is structurally blind to its scale.

The cure is one absolute number compared against a known physical value. `sigma_8` of the linear
input field is the natural one: it is dimensionless but NOT a self-ratio -- it is measured against
the cosmology the run claims to be using. On the field that produced the bug it reads `0.0217`
against Quijote's `0.8340` (ratio `0.026`), i.e. it would have flagged the factor of 38 on the
first line of the first run.

The second check is on the EVOLVED field, and catches the same class of error from the other end:
a z=0 density at `dx ~ 2 Mpc/h` is strongly non-Gaussian by construction of gravity. The
weakened mock had `skewness = +0.21` and `max delta = +0.30`; the real one has `+69.3` and
`+1594`. A z=0 field with the skewness of a Gaussian is not a z=0 field, whatever its power
spectrum ratio says.

Use `assert_linear_amplitude` before running anything, and `report_evolved_stats` on the first
mock you build.
"""
from __future__ import annotations

import numpy as onp

__all__ = ["sigma_R", "linear_sigma8", "expected_sigma_R", "linear_sigma_cell",
           "band_amplitude_table", "report_band_amplitude",
           "assert_linear_amplitude", "evolved_stats", "report_evolved_stats",
           "assert_evolved_is_nonlinear", "floor_from_target", "S3_TREE"]

S3_TREE = 34.0 / 7.0    # tree-level PT skewness amplitude, <d^3> = S3 * sigma_lin^4


def _host(a, label="field"):
    """Convert to a host numpy array, WARNING if the caller handed us a device array.

    Every function in this module is numpy, but that does not make a call host-side: passing a
    `jnp` array leaves the caller's device copy resident AND materialises a host copy, so the
    field's residency doubles for the rest of the run. At RES=512 float64 that is `1.00 GiB`, and
    it OOM'd a 2-GPU production arm three times before a `jax.live_arrays()` probe pinned it
    (device bytes `1.00 -> 2.00 GiB` across two calibration calls). The module cannot free the
    caller's array, so the fix belongs at the call site -- run these checks on the host array
    BEFORE `jnp.asarray` transfers it. This warning exists so the mistake is never silent again.
    """
    if type(a).__module__.startswith("jax"):
        print(f"    NOTE: {label} was passed to a calibration check as a DEVICE array; its "
              f"residency is now doubled. Check the host array before transferring it "
              f"(see hyppm/calibration._host).", flush=True)
    return onp.asarray(a)


def _mode_weights(shape_full, n):
    """rfft double-counting weights: the `kz = 0` and Nyquist planes are stored once, not twice."""
    w = onp.full(shape_full, 2.0)
    w[..., 0] = 1.0
    if n % 2 == 0:
        w[..., -1] = 1.0
    return w


def sigma_R(delta, boxsize, R=8.0):
    """RMS of `delta` smoothed with a real-space top-hat of radius `R`, computed exactly.

    This is an ABSOLUTE quantity: it carries the field's own units and is meant to be compared
    against a cosmology, not against another field from the same pipeline.
    """
    delta = _host(delta, "delta")
    n = delta.shape[0]
    kf = 2 * onp.pi / boxsize
    kx = onp.fft.fftfreq(n, d=1.0 / n) * kf
    kz = onp.fft.rfftfreq(n, d=1.0 / n) * kf
    k = onp.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + kz[None, None, :] ** 2)
    x = onp.maximum(k * R, 1e-12)
    W = 3.0 * (onp.sin(x) - x * onp.cos(x)) / x ** 3      # top-hat window
    dk = onp.fft.rfftn(delta) / n ** 3
    return float(onp.sqrt(onp.sum(_mode_weights(k.shape, n) * (onp.abs(dk) * W) ** 2)))


def linear_sigma8(delta_L, boxsize):
    """`sigma_8` of a UNIT-GROWTH linear field (this project's `delta_ini` convention, `D(1)=1`)."""
    return sigma_R(delta_L, boxsize, R=8.0)


def expected_sigma_R(p_target_grid, boxsize, R=8.0):
    """`sigma_R` that the target P(k) predicts FOR THIS GRID -- i.e. band-limited at its Nyquist.

    This is what makes the check resolution-independent, and it matters: `sigma_8` is defined at
    `R = 8 Mpc/h`, so a coarse grid genuinely lacks power that contributes to it. A correctly
    calibrated RES=512 field reads `ratio = 0.982` against the full `sigma_8`, but a correctly
    calibrated RES=64 field reads `0.848` -- comparing either against the cosmology's own number
    would flag the coarse one as miscalibrated when it is not. A check that cries wolf at low
    resolution gets ignored, which defeats its purpose. Comparing against the SAME grid's own
    band-limited prediction removes the confound exactly rather than by loosening a tolerance.
    """
    p = onp.asarray(p_target_grid)
    n = p.shape[0]
    kf = 2 * onp.pi / boxsize
    kx = onp.fft.fftfreq(n, d=1.0 / n) * kf
    kz = onp.fft.rfftfreq(n, d=1.0 / n) * kf
    k = onp.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + kz[None, None, :] ** 2)
    if R <= 0.0:
        W = onp.ones_like(k)                       # no smoothing: the cell-scale rms
    else:
        x = onp.maximum(k * R, 1e-12)
        W = 3.0 * (onp.sin(x) - x * onp.cos(x)) / x ** 3
    pf = onp.where(onp.isfinite(p) & (k > 0), p, 0.0)
    return float(onp.sqrt(onp.sum(_mode_weights(k.shape, n) * pf * W ** 2) / boxsize ** 3))


def linear_sigma_cell(p_target_grid, boxsize):
    """Unit-growth linear rms at THIS grid's own cell scale, predicted by the cosmology.

    Load-bearing property: this is a pure function of `(res, boxsize, cosmology)` via
    `build_p_target_grid` -- it never touches the field under test, so it is immune to exactly
    the amplitude bug it is used to catch. Scaling a threshold off the FIELD's own `std` instead
    (the obvious-looking choice) silently rescales the threshold along with the bug and catches
    nothing; that mistake is what the evolved-field check below originally made.
    """
    return expected_sigma_R(p_target_grid, boxsize, R=0.0)


def band_amplitude_table(delta_L, p_target_grid, boxsize, nbins=8):
    """`(k, P_field/P_target, n_modes)` per k-band -- the band-resolved amplitude check.

    `sigma_8` is a single number dominated by `k <~ 0.2`, so it passes a field whose HIGH-k
    amplitude is wrong. This catches that: it found a real `sinc(k dx)` deficit in this project's
    own truth field (a 2-point central-difference divergence of Quijote's `disp_IC` standing in
    for a spectral one), `0.81` in power at `k = 0.6` where `sigma_8` read `1.01`.
    """
    d = _host(delta_L, "delta_L").astype(onp.float64, copy=False)
    n = d.shape[0]
    kf = 2 * onp.pi / boxsize
    kx = onp.fft.fftfreq(n, d=1.0 / n) * kf
    kz = onp.fft.rfftfreq(n, d=1.0 / n) * kf
    k = onp.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + kz[None, None, :] ** 2).ravel()
    pm = (onp.abs(onp.fft.rfftn(d) * (boxsize ** 3 / n ** 3)) ** 2 / boxsize ** 3).ravel()
    pt = onp.asarray(p_target_grid).ravel()
    edges = onp.linspace(0.0, kf * n / 2, nbins + 1)
    idx = onp.digitize(k, edges)
    out = []
    for b in range(1, nbins + 1):
        m = (idx == b) & (k > 0) & onp.isfinite(pt) & (pt > 0)
        if m.sum() < 20:
            continue
        out.append((float(k[m].mean()), float(pm[m].mean() / pt[m].mean()), int(m.sum())))
    return out


def report_band_amplitude(delta_L, p_target_grid, boxsize, k_max=None, tol=0.10,
                          label="delta_L", nbins=8, raise_on_fail=False, n_sigma=3.0):
    """Print the band table and flag any band inside `k_max` whose power ratio is off by `tol`.

    The tolerance is widened to `n_sigma * sqrt(2/N_modes)` in bins with few modes. Without that
    the lowest bin flags on ordinary cosmic variance -- `147` modes at `RES=64` gives an expected
    `8-12%` scatter, so a `1.19` ratio there is a `~1.6 sigma` fluctuation, not a defect. This is
    the same cry-wolf failure the band-limited `sigma_8` reference above exists to avoid: a check
    that fires on good data is a check that gets ignored.
    """
    rows = band_amplitude_table(delta_L, p_target_grid, boxsize, nbins)
    bad = []
    for kk, ratio, nm in rows:
        inband = (k_max is None) or (kk <= k_max)
        lim = max(tol, n_sigma * onp.sqrt(2.0 / max(nm, 1)))
        flag = inband and abs(ratio - 1.0) > lim
        bad.append((kk, ratio)) if flag else None
        print(f"      k={kk:6.3f}  P_field/P_target={ratio:6.4f}  ({nm} modes)"
              + ("   <-- OFF BAND" if flag else ""), flush=True)
    if bad:
        full = (f"{label}: band amplitude off by >{100*tol:.0f}% at "
                + ", ".join(f"k={kk:.3f} (ratio {r:.3f})" for kk, r in bad)
                + ". sigma_8 alone cannot see this -- see CLAUDE.md's 'READ FIRST' section.")
        if raise_on_fail:
            raise ValueError(full)
        print("    WARNING: " + full, flush=True)
    return rows


def assert_linear_amplitude(delta_L, boxsize, sigma8_expected=None, tol=0.10, label="delta_L",
                            raise_on_fail=True, p_target_grid=None):
    """Check the linear field's own `sigma_8` against the cosmology's. Returns `(sigma8, ratio)`.

    `tol` defaults to `10%`, loose enough for the few-per-cent deficit a finite grid produces by
    truncating power above its own Nyquist (the Quijote `512^3` field reads `0.8187` against
    `0.8340`, ratio `0.982`) and far tighter than any real miscalibration. The bug this module
    exists for would have registered as `ratio = 0.026`.
    """
    s8 = linear_sigma8(delta_L, boxsize)
    if p_target_grid is not None:
        # exact, resolution-independent: compare against what THIS grid's target P(k) predicts
        ref = expected_sigma_R(p_target_grid, boxsize, R=8.0)
        ref_name = "grid-band-limited P(k) prediction"
    else:
        ref = sigma8_expected
        ref_name = "cosmology sigma_8 (NOT band-limited: expect a real deficit on a coarse grid)"
    ratio = s8 / ref
    msg = (f"{label}: sigma_8 = {s8:.4f} vs {ref:.4f} [{ref_name}] "
           f"(ratio {ratio:.4f}, std = {float(onp.std(delta_L)):.4f})")
    if abs(ratio - 1.0) > tol:
        full = (f"AMPLITUDE MISCALIBRATION -- {msg}. The field is off by a factor of "
                f"{1/ratio:.3g}. See CLAUDE.md's 'READ FIRST' section: a rescale of exactly this "
                f"kind invalidated an entire inference track while every ratio-based diagnostic "
                f"reported success.")
        if raise_on_fail:
            raise ValueError(full)
        print("    WARNING: " + full, flush=True)
    else:
        print(f"    calibration OK -- {msg}", flush=True)
    return s8, ratio


def evolved_stats(delta):
    """`(sigma, skewness, max, fraction above delta=10)` of an evolved density CONTRAST.

    Accepts either a contrast (mean ~0) or a density (mean ~1) and normalises to the contrast.
    """
    d = _host(delta, "evolved field").astype(onp.float64, copy=False)
    m = float(onp.mean(d))
    if m > 0.5:                                   # a density, not a contrast
        d = d / m - 1.0
    sd = float(onp.std(d))
    skew = float(onp.mean((d - onp.mean(d)) ** 3) / max(sd, 1e-30) ** 3)
    return sd, skew, float(onp.max(d)), float(onp.mean(d > 10.0))


def report_evolved_stats(delta, label="z=0 field"):
    sd, skew, mx, f10 = evolved_stats(delta)
    print(f"    {label}: sigma(delta)={sd:.4f}  skewness={skew:+.2f}  max(delta)={mx:.1f}  "
          f"cells with delta>10: {100*f10:.3f}%", flush=True)
    return sd, skew, mx, f10


def floor_from_target(p_target_grid, boxsize, floor_frac=0.2):
    """The skewness floor this grid's cosmology implies. A pure function of the grid, by design."""
    return floor_frac * S3_TREE * linear_sigma_cell(p_target_grid, boxsize)


def assert_evolved_is_nonlinear(delta, min_skew=None, label="z=0 field", raise_on_fail=True,
                                p_target_grid=None, boxsize=None, floor_frac=0.2):
    """A z=0 density must be far more non-Gaussian than the LINEAR field the cosmology predicts
    for this grid. Catches the same miscalibration from the output end.

    THE THRESHOLD MUST BE RESOLUTION-AWARE, and a fixed one is wrong in both directions. Raw
    skewness scales roughly linearly with the linear amplitude at the smoothing scale (tree-level
    PT: `<d^3> = S3 sigma_lin^4`, so `skew ~ S3 sigma_lin`), and `sigma_lin` at the CELL scale
    varies by more than 2x across this project's resolutions. A fixed `min_skew = 2` flagged a
    perfectly good `RES=64` field (`skew = +1.52` at `dx = 15.6 Mpc/h`) while a correct `RES=512`
    field scores `+69.3` -- and a check that cries wolf on good data gets ignored, which is how
    the original bug survived a suite that was nominally watching for it.

    So the floor is `floor_frac * S3_TREE * sigma_lin_cell`, with `sigma_lin_cell` taken from the
    COSMOLOGY's own `p_target_grid`, never from the field under test. That distinction is the
    whole trick: the predicted floor is unmoved by a rescale of the input, so the bug falls below
    it while a correct field at any resolution clears it. Measured on the four points available:

        RES=512 correct  skew +69.3  floor 1.83   -> passes, 38x margin
        RES=512 bugged   skew +0.21  floor 1.83   -> FAILS, as it must
        RES=64  correct  skew +1.52  floor 0.81   -> passes, 1.9x margin (the tight end)
        RES=64  rescaled skew +0.10  floor 0.81   -> FAILS

    `floor_frac = 0.2` sits well under tree-level PT's own prediction because CIC deposition
    suppresses cell-scale power (the `RES=64` field measures `sigma = 0.496` against a predicted
    linear `0.836`), and tree level badly UNDER-predicts at production resolution, where the field
    is genuinely nonlinear. Pass `min_skew` explicitly to override; with no `p_target_grid` the
    old fixed `2.0` is used, which is only safe at `dx <~ 2 Mpc/h`.
    """
    if min_skew is None:
        if p_target_grid is None:
            min_skew = 2.0
        else:
            min_skew = floor_from_target(p_target_grid, boxsize, floor_frac)
    sd, skew, mx, f10 = report_evolved_stats(delta, label)
    if skew < min_skew:
        full = (f"{label} has skewness {skew:+.2f} < {min_skew:.2f}: this is a LINEAR field, not a "
                f"z=0 density (sigma={sd:.4f}, max delta={mx:.2f}). Check the IC amplitude -- see "
                f"CLAUDE.md's 'READ FIRST' section.")
        if raise_on_fail:
            raise ValueError(full)
        print("    WARNING: " + full, flush=True)
    return sd, skew, mx, f10
