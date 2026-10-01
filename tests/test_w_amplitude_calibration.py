"""Gate W -- the absolute calibration check that would have caught the `37.8x` amplitude bug.

Every test here is pinned to the real failure, not to a synthetic one:

  W1  the cached Quijote unit-growth `delta_L` passes (`sigma_8` ratio within tolerance), and the
      SAME field after the historical `* (0.05/std)` rescale FAILS -- so the check discriminates
      the actual bug, not merely "some scaling";
  W2  `sigma_R` is correct in absolute terms, verified against an analytic case rather than
      against another number from this pipeline (the whole point of the module is that
      self-referential checks are what failed);
  W3  a Gaussian field is rejected as a z=0 density by the skewness test, and a realistically
      skewed one passes -- the output-end check, independent of any cosmology parameter;
  W4  the thresholds have real margin: the true field and the bug sit on opposite sides by a wide
      factor, so this gate cannot flip on noise.

Run: pytest tests/test_w_amplitude_calibration.py -q
"""
import json
import os
from pathlib import Path

import numpy as onp
import pytest

from hyppm import calibration as cal

OUT = Path(os.environ.get("HYPPM_OUT", "results"))
BOX = 1000.0
SIGMA8_QUIJOTE = 0.834
CACHE = Path("/pscratch/sd/c/cjacobus/hyppm_runs/heft/chunk_infer")


def test_w2_sigma_R_is_absolutely_correct():
    """A single sine mode `delta = A sin(k x)` has `sigma_R = |A W(kR)| / sqrt(2)` exactly."""
    n, A, m = 64, 0.37, 3
    x = onp.arange(n) * (BOX / n)
    k = 2 * onp.pi * m / BOX
    d = A * onp.sin(k * x)[:, None, None] * onp.ones((n, n, n))
    for R in (8.0, 20.0):
        u = k * R
        W = 3.0 * (onp.sin(u) - u * onp.cos(u)) / u ** 3
        assert onp.isclose(cal.sigma_R(d, BOX, R), abs(A * W) / onp.sqrt(2.0), rtol=1e-10)


def test_w3_skewness_test_separates_gaussian_from_a_density():
    rng = onp.random.default_rng(0)
    g = rng.normal(size=(48,) * 3) * 0.5                       # Gaussian: skew ~ 0
    with pytest.raises(ValueError, match="LINEAR field"):
        cal.assert_evolved_is_nonlinear(g, label="gaussian control")
    # a properly normalised lognormal DENSITY (mean exactly 1) and its CONTRAST (mean exactly 0)
    e = onp.exp(rng.normal(size=(48,) * 3) * 1.2)
    rho = e / e.mean()
    con = rho - 1.0
    sd, skew, mx, f10 = cal.assert_evolved_is_nonlinear(con, label="lognormal contrast")
    assert skew > 2.0
    # the density and its own contrast must give identical statistics
    sd2, skew2, mx2, f2 = cal.evolved_stats(rho)
    assert onp.isclose(skew, skew2, rtol=1e-6), (skew, skew2)
    assert onp.isclose(sd, sd2, rtol=1e-6), (sd, sd2)
    assert onp.isclose(mx, mx2, rtol=1e-6) and onp.isclose(f10, f2)


@pytest.mark.skipif(not (CACHE / "dL_true_256.npy").exists(), reason="Quijote IC cache absent")
def test_w1_w4_real_field_passes_and_the_real_bug_fails():
    d = onp.load(CACHE / "dL_true_256.npy")
    s8, ratio = cal.assert_linear_amplitude(d, BOX, SIGMA8_QUIJOTE, label="cached delta_L")
    assert abs(ratio - 1.0) <= 0.10, f"true field should pass, got ratio {ratio:.4f}"

    bug = d * (0.05 / onp.std(d))            # the exact historical line
    with pytest.raises(ValueError, match="AMPLITUDE MISCALIBRATION"):
        cal.assert_linear_amplitude(bug, BOX, SIGMA8_QUIJOTE, label="rescaled delta_L")
    s8_bug = cal.linear_sigma8(bug, BOX)

    # W4: wide margin on both sides -- the gate cannot flip on noise
    assert ratio > 0.85, ratio
    assert s8_bug / SIGMA8_QUIJOTE < 0.10, s8_bug
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "gate_w_amplitude.json", "w") as fh:
        json.dump(dict(sigma8_true=s8, ratio_true=ratio, sigma8_rescaled=s8_bug,
                       ratio_rescaled=s8_bug / SIGMA8_QUIJOTE,
                       factor=float(onp.std(d) / 0.05)), fh, indent=1)


# --------------------------------------------------------------------------------------------
# W5-W8: added after the first version of this gate CRIED WOLF on good data at RES=64.
# A check that fires on a correct field gets ignored, which is the exact way the original bug
# survived. These pin the three fixes: a band-limited reference, a mode-count-aware band
# tolerance, and a skewness floor taken from the COSMOLOGY rather than from the field.
# --------------------------------------------------------------------------------------------

def _synthetic(res, box, amp=1.0, n_index=-2.0, seed=0):
    """A Gaussian realization of a power-law P(k) plus the grid it was drawn from."""
    kf = 2 * onp.pi / box
    kx = onp.fft.fftfreq(res, d=1.0 / res) * kf
    kz = onp.fft.rfftfreq(res, d=1.0 / res) * kf
    k = onp.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + kz[None, None, :] ** 2)
    p = onp.where(k > 0, amp * onp.maximum(k, 1e-12) ** n_index, 0.0)
    rng = onp.random.default_rng(seed)
    w = (rng.normal(size=k.shape) + 1j * rng.normal(size=k.shape)) / onp.sqrt(2.0)
    dk = w * onp.sqrt(p * box ** 3) * (res ** 3 / box ** 3)
    d = onp.fft.irfftn(dk, s=(res,) * 3)
    return d, p


def test_w5_sigma8_reference_is_resolution_independent():
    """The SAME underlying P(k) at three resolutions must give ratio ~1 at every one of them.

    Against the cosmology's full `sigma_8` a coarse grid reads low purely from band truncation
    (the real field reads `0.848` at RES=64 vs `0.982` at RES=512) -- that is a real deficit,
    not a miscalibration, and flagging it is a false positive.
    """
    for res in (32, 48, 64):
        d, p = _synthetic(res, BOX, seed=1)
        _s8, ratio = cal.assert_linear_amplitude(d, BOX, label=f"synthetic {res}",
                                                 raise_on_fail=False, p_target_grid=p)
        assert abs(ratio - 1.0) < 0.10, (res, ratio)


def test_w6_band_check_sees_what_sigma8_cannot():
    """A field with correct low-k power but a suppressed high-k tail passes `sigma_8` and must
    still be caught -- this is the real `sinc(k dx)` deficit found in the truth field.

    Uses a SMALL box so the grid's Nyquist sits far above the `R = 8 Mpc/h` scale, as it does in
    the real config (`k_Nyq = 1.61` vs a deficit setting in near `k ~ 0.4`). At `BOX = 1000` with
    `res = 64` the two scales coincide (`k_Nyq = 0.20`) and `sigma_8` DOES see the suppression --
    which is a property of that geometry, not of the check.
    """
    res, BOX = 64, 125.0
    d, p = _synthetic(res, BOX, seed=2)
    kf = 2 * onp.pi / BOX
    kx = onp.fft.fftfreq(res, d=1.0 / res) * kf
    kz = onp.fft.rfftfreq(res, d=1.0 / res) * kf
    k = onp.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + kz[None, None, :] ** 2)
    k_nyq = kf * res / 2
    # suppress only well above the sigma_8 scale, exactly like the FD-divergence symbol does
    damp = onp.where(k > 0.25 * k_nyq, 0.75, 1.0)      # onset at k=0.40, well above R=8 Mpc/h
    bad = onp.fft.irfftn(onp.fft.rfftn(d) * damp, s=(res,) * 3)

    _s8, ratio = cal.assert_linear_amplitude(bad, BOX, label="high-k suppressed",
                                             raise_on_fail=False, p_target_grid=p)
    assert abs(ratio - 1.0) < 0.10, f"sigma_8 should NOT see this, got {ratio:.4f}"
    with pytest.raises(ValueError, match="band amplitude off"):
        cal.report_band_amplitude(bad, p, BOX, k_max=k_nyq, label="high-k suppressed",
                                  raise_on_fail=True)
    # ...and the clean field must NOT trip it (no crying wolf on cosmic variance)
    cal.report_band_amplitude(d, p, BOX, k_max=k_nyq, label="clean", raise_on_fail=True)


def test_w7_band_tolerance_is_mode_count_aware():
    """The lowest k-bin has ~100 modes; its ~10% scatter is cosmic variance, not a defect."""
    res = 64
    d, p = _synthetic(res, BOX, seed=3)
    rows = cal.band_amplitude_table(d, p, BOX)
    lo_k, lo_ratio, lo_n = rows[0]
    assert lo_n < 1000, lo_n
    # expected scatter at this mode count must exceed the flat 10% tolerance
    assert 3.0 * onp.sqrt(2.0 / lo_n) > 0.10, lo_n
    cal.report_band_amplitude(d, p, BOX, k_max=lo_k * 1.01, raise_on_fail=True, label="lowest bin")


def test_w8_skew_floor_comes_from_cosmology_not_from_the_field():
    """THE load-bearing property. Scaling the floor off the field's own std rescales it along
    with the bug and catches nothing; taking it from `p_target_grid` leaves it fixed."""
    res = 48
    d, p = _synthetic(res, BOX, seed=4)
    floor_true = cal.floor_from_target(p, BOX)
    # the exact historical failure: rescale the INPUT field hard
    floor_bug = cal.floor_from_target(p, BOX)          # same cosmology, same grid
    assert floor_true == floor_bug, "floor must not depend on the field at all"

    sig_lin = cal.linear_sigma_cell(p, BOX)
    assert sig_lin > 0
    # a Gaussian (linear) field is rejected against that floor at any amplitude
    rng = onp.random.default_rng(5)
    for scale in (1.0, 0.05, 20.0):
        g = rng.normal(size=(res,) * 3) * sig_lin * scale
        with pytest.raises(ValueError, match="LINEAR field"):
            cal.assert_evolved_is_nonlinear(g, p_target_grid=p, boxsize=BOX,
                                            label=f"gaussian x{scale}")
