"""Gate L3.1 (DESIGN_ladder_and_painting.md sec 4): prolongation correctness, unit level.

Four assertions, all from sec 3.2's own text:
  1. round-trip `restrict(prolong(x)) == x` bit-level on the retained modes;
  2. `|x|^2` preserved (whitened variable: exactly, no scale factor);
  3. the coarse Nyquist planes are DROPPED, not embedded;
  4. the prolonged whitened field is a valid rfft of a REAL field, and decodes to the SAME
     physical `delta_L` band-limited onto the finer grid -- the claim that actually matters, and
     the one that catches a normalization error between the whitened and physical conventions.
"""
import sys

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from ladder_prolong import (prolong_whitened, restrict_whitened, prolong_field_rfft,
                            restrict_field_rfft)
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference import heft_common as hc

BOX = 250.0


def main():
    nc, nf = 32, 128
    rng = onp.random.default_rng(3)
    ok = True

    g = rng.normal(size=(nc, nc, nc))
    x_c = jnp.fft.rfftn(jnp.asarray(g))

    x_f = prolong_whitened(x_c, nf)
    x_rt = restrict_whitened(x_f, nc)

    # (3) the coarse Nyquist planes must be gone -- so the round trip CANNOT be the identity on
    # them, and the honest statement is: identity on retained modes, zero on dropped ones.
    h = nc // 2
    keep = onp.ones((nc, nc, nc // 2 + 1), dtype=bool)
    keep[h, :, :] = False
    keep[:, h, :] = False
    keep[:, :, h] = False
    d_keep = float(jnp.max(jnp.abs(x_rt - x_c)[jnp.asarray(keep)]))
    d_drop = float(jnp.max(jnp.abs(x_rt)[jnp.asarray(~keep)]))
    n_drop_nonzero = int(jnp.sum(jnp.abs(x_c)[jnp.asarray(~keep)] > 0))
    print(f"  [1] round-trip on retained modes : max|diff| = {d_keep:.3e}   (need 0.0)")
    print(f"  [3] dropped Nyquist planes       : max|x_rt| = {d_drop:.3e} over {int((~keep).sum())}"
          f" entries, of which {n_drop_nonzero} were nonzero in the coarse field")
    ok &= (d_keep == 0.0) and (d_drop == 0.0) and (n_drop_nonzero > 0)

    p_c = float(jnp.sum(jnp.abs(x_c)[jnp.asarray(keep)] ** 2))
    p_f = float(jnp.sum(jnp.abs(x_f) ** 2))
    print(f"  [2] |x|^2 preserved              : coarse(retained) {p_c:.10e} vs fine {p_f:.10e}"
          f"  rel {abs(p_f/p_c-1):.3e}")
    ok &= abs(p_f / p_c - 1) < 1e-14

    # (4) the physical statement. Decode both through their OWN whitening and compare the
    # fields. The claim is NOT that the fine field reproduces the coarse field -- it cannot, and
    # must not: sec 3.2 instructs the coarse Nyquist planes to be DROPPED, and they carry real
    # power. The correct claim is that it reproduces the coarse field's RETAINED content exactly,
    # and the cost of the instruction is the dropped fraction, which is reported, not hidden.
    s2x_c, x2s_c, _, draw_c = build_whitening_heft(nc, BOX, hc.QUIJOTE_COSMO_KWARGS)
    s2x_f, x2s_f, _, _ = build_whitening_heft(nf, BOX, hc.QUIJOTE_COSMO_KWARGS)
    xw_c = s2x_c(draw_c(onp.random.default_rng(11)))
    # k=0 is EXCLUDED from the prior (`p_lin[0]=inf`), so `x_hat_to_s_hat` routes it through as an
    # identity at BOTH resolutions -- which means it alone does not pick up the `(N_f/N_c)^3`
    # physical scaling every other mode does. delta_L's mean is zero by construction and the mode
    # carries no information, so the ladder PINS it to zero rather than letting an unconstrained
    # nuisance drift and break prolongation exactness. Measured: leaving it free costs 2.1e-6
    # relative in this very test -- small, but it is a silent convention mismatch, not noise.
    xw_c = xw_c.at[0, 0, 0].set(0.0)
    xw_f = prolong_whitened(xw_c, nf)
    s_c = x2s_c(xw_c)
    s_c_keep = s_c * jnp.asarray(keep)
    dL_c_keep = onp.asarray(jnp.fft.irfftn(s_c_keep, s=(nc,) * 3))
    dL_c_full = onp.asarray(jnp.fft.irfftn(s_c, s=(nc,) * 3))
    dL_f = onp.asarray(jnp.fft.irfftn(x2s_f(xw_f), s=(nf,) * 3))
    dL_f_restricted = onp.asarray(jnp.fft.irfftn(
        restrict_field_rfft(jnp.fft.rfftn(jnp.asarray(dL_f)), nc), s=(nc,) * 3))
    herm = float(jnp.max(jnp.abs(jnp.fft.rfftn(jnp.fft.irfftn(x2s_f(xw_f), s=(nf,) * 3))
                                 - x2s_f(xw_f))) / jnp.max(jnp.abs(x2s_f(xw_f))))
    rel = float(onp.max(onp.abs(dL_f_restricted - dL_c_keep)) / onp.max(onp.abs(dL_c_keep)))
    w_all = onp.asarray(jnp.abs(s_c) ** 2 * onp.where(onp.arange(nc // 2 + 1) == 0, 1.0, 2.0))
    p_drop = float(w_all[~keep].sum() / w_all.sum())
    print(f"  [4] real-field validity          : max|rfft(irfft(x))-x|/max|x| = {herm:.3e}")
    print(f"  [4] retained content reproduced  : max|restrict(prolong(dL))-dL_keep|/max|dL_keep|"
          f" = {rel:.3e}")
    print(f"  [4] cost of dropping Nyquist     : {p_drop*100:.2f}% of the coarse field's power, "
          f"sigma {dL_c_full.std():.5f} -> {dL_c_keep.std():.5f}")
    ok &= herm < 1e-12 and rel < 1e-12

    print(f"\nGATE L3.1 {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
