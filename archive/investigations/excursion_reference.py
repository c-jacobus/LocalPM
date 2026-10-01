"""A5 -- excursion-set collapse field, per DIFFERENTIABLE_HALO_COLLAPSE.md section 4: "the
multi-scale sigmoid((delta_R - delta_c)/sigma_R) construction. It is cosmology- and resolution-
dependent by design, so it is NOT a deliverable. Build it anyway, cheaply... for one purpose:
measure whether it beats s3(q) on HC2's ROC."

Reference/diagnostic ONLY -- not part of the differentiable forward model, no JAX/gradient
requirement (`scipy.ndimage.gaussian_filter`, not a hand-rolled separable stencil -- simpler and
exact for an isotropic Gaussian; the "~0.04s, separable ladder" cost estimate in the brief is not
load-bearing for a non-deliverable diagnostic arm).

delta_c = 1.686 (the standard, cosmology-generic Press-Schechter spherical-collapse threshold --
deliberately NOT tuned to this specific cosmology, since the whole point of A5 is to show what a
cosmology-DEPENDENT construction looks like, in contrast to section 1's scale-free `F`).
sigma(R) computed from the REALIZED field's own smoothed RMS at each R (a defensible simplification
for a non-deliverable reference arm -- textbook excursion-set uses the theoretical linear-P(k)
integral, but this realization-based version is directly comparable to the ACTUAL field being
scored and needs no separate power-spectrum integral).
"""
import numpy as onp
from scipy.ndimage import gaussian_filter
from scipy.special import expit as sigmoid

DELTA_C = 1.686
R_LADDER_MPC = [1.0, 2.0, 4.0, 8.0, 16.0]  # Mpc/h, spans the M_min~1e13-1e14 mass range roughly


def excursion_score(delta_lin, dx, r_ladder=R_LADDER_MPC, delta_c=DELTA_C):
    """delta_lin: (res,res,res) linear density contrast (any consistent normalization/epoch).
    Returns s5(q) = max over R of sigmoid((delta_R(q)-delta_c)/sigma(R)), i.e. the excursion-set
    first-crossing-probability proxy (max over the smoothing ladder, not a literal first-crossing
    walk -- a standard, simpler proxy for this diagnostic purpose)."""
    s5 = onp.zeros_like(delta_lin)
    for R in r_ladder:
        sigma_pix = R / dx  # gaussian_filter's own `sigma` is in PIXEL units
        delta_R = gaussian_filter(delta_lin, sigma=sigma_pix, mode="wrap")
        sigma_R = float(delta_R.std())
        s_R = sigmoid((delta_R - delta_c) / max(sigma_R, 1e-8))
        s5 = onp.maximum(s5, s_R)
    return s5


if __name__ == "__main__":
    # cheap smoke test: a random field, check the score is in [0,1] and responds to a real peak
    rng = onp.random.default_rng(0)
    delta_test = rng.normal(size=(32, 32, 32)).astype(onp.float32)
    delta_test[16, 16, 16] += 20.0  # a strong, isolated overdensity
    s5 = excursion_score(delta_test, dx=2.0)
    print(f"s5 range: [{s5.min():.4f}, {s5.max():.4f}]")
    print(f"s5 at the injected peak: {s5[16,16,16]:.4f} (expect close to 1)")
    assert s5.min() >= 0.0 and s5.max() <= 1.0
    assert s5[16, 16, 16] > 0.9
    print("DONE")
