"""Gate L3, physical arm (DESIGN_ladder_and_painting.md sec 4).

The unit arm (`ladder_gate_l3_unit.py`) shows prolongation is exact. This arm asks the question
that actually licenses the ladder: run the SAME physical initial field at a coarse rung and at
the final rung, and check they agree inside the coarse rung's own active band.

  |P_coarse/P_fine - 1|, k < k_Nyq(coarse)/R_nyq   < 0.01
  1 - r(coarse, fine),   same band                 < 1e-3

This matters MORE in this architecture than the design assumes. sec 2.2 requires `eps_soft` held
fixed in Mpc/h across rungs; a mesh PM force has no eps_soft knob -- softening is implicit in
`dx` -- so the small-scale force law genuinely does change between rungs and there is nothing to
hold fixed. `R_nyq = 4` is the only thing containing that, and this gate is the measurement of
whether the containment works. If it fails, `R_nyq` must be raised and sec 2.1's schedule
re-derived.
"""
import sys
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_rsd_forward import make_rsd_forward
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_bias_vs_phase import ARMS
from ladder_prolong import prolong_whitened, restrict_field_rfft, restrict_whitened
from hyppm.inference.ladder_schedule import kmax_for_ngrid

BOX, RES_FINAL, N_S, N_Q = 250.0, 128, 4, 7
DISP = dict(sigma0_kms=300.0, c1=0.6, c2=0.2, cs=0.15)
BANDS = onp.asarray([0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64])


def tsc_window(res, boxsize, worder=3):
    """Mass-assignment window `prod_i sinc(k_i dx/2)^worder` on the rfft grid.

    This is the part of any coarse-vs-fine disagreement that is exactly known and analytic, so
    separating it out says how much of an L3 failure is a FIXABLE convention issue and how much
    is genuine force-resolution physics."""
    dx = boxsize / res
    k1 = 2 * onp.pi * onp.fft.fftfreq(res, d=dx)
    kz = 2 * onp.pi * onp.fft.rfftfreq(res, d=dx)
    def sinc(k):
        u = k * dx / 2.0
        return onp.where(onp.abs(u) < 1e-12, 1.0, onp.sin(onp.maximum(onp.abs(u), 1e-30))
                         / onp.maximum(onp.abs(u), 1e-30) * onp.sign(1.0))
    return (sinc(k1)[:, None, None] * sinc(k1)[None, :, None]
            * sinc(kz)[None, None, :]) ** worder


def kgrid(res, boxsize):
    from discodj.core.grids import get_fourier_grid
    kv = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    return onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*kv)))


def main():
    cosmo = hc.build_cosmo()
    lam = onp.pi / (2 * (BOX / RES_FINAL))
    s2x_c = {}
    ok = True
    print(f"=== Gate L3 physical: L={BOX}, N_s={N_S}, n_q={N_Q}, lam={lam:.4f} "
          f"(R_L={onp.pi/lam:.4f}) ===")

    # one coarse realization, prolonged upward -- the SAME physical field at every resolution
    s2x32, x2s32, _, draw32 = build_whitening_heft(32, BOX, hc.QUIJOTE_COSMO_KWARGS)
    x32 = s2x32(draw32(onp.random.default_rng(4))).at[0, 0, 0].set(0.0)

    fields = {}
    for ng in (32, 64, RES_FINAL):
        _, x2s, _, _ = build_whitening_heft(ng, BOX, hc.QUIJOTE_COSMO_KWARGS)
        comp, _o, _d = make_rsd_forward(cosmo, ng, BOX, hc.A_INI, 1.0, N_S, lam, n_q=N_Q)
        t = time.time()
        d = jax.lax.stop_gradient(comp(x2s(prolong_whitened(x32, ng)), ARMS["full"], DISP))
        d.block_until_ready()
        fields[ng] = d
        print(f"  N_g={ng:3d}: forward {time.time()-t:6.1f}s  var={float(jnp.var(d)):.5e}",
              flush=True)

    Df = onp.asarray(jnp.fft.rfftn(fields[RES_FINAL]))
    for ng in (32, 64):
        k_act = kmax_for_ngrid(ng, BOX)
        kmag = kgrid(ng, BOX)
        A = onp.asarray(jnp.fft.rfftn(fields[ng]))
        B = onp.asarray(restrict_field_rfft(jnp.asarray(Df), ng))
        # window-deconvolved versions: each field divided by ITS OWN mesh's TSC window
        Wc = tsc_window(ng, BOX)
        Wf = restrict_whitened(jnp.asarray(tsc_window(RES_FINAL, BOX) + 0j),
                               ng).real if ng != RES_FINAL else tsc_window(ng, BOX)
        Wf = onp.asarray(Wf)
        Ad, Bd = A / Wc, B / onp.where(onp.abs(Wf) > 1e-8, Wf, 1.0)
        print(f"\n  N_g={ng} vs {RES_FINAL}, active band k < k_Nyq/4 = {k_act:.4f}")
        print(f"    {'band':>14} {'n':>7} {'1-r':>12} {'P_ratio-1':>12} "
              f"{'dP (window-deconv)':>20} {'window alone':>14}")
        w_r, w_p, w_pd = 0.0, 0.0, 0.0
        for i in range(len(BANDS) - 1):
            lo, hi = BANDS[i], min(BANDS[i + 1], k_act)
            if lo >= k_act:
                break
            m = (kmag >= lo) & (kmag < hi)
            if m.sum() < 4:
                continue
            pa, pb = (onp.abs(A[m]) ** 2).sum(), (onp.abs(B[m]) ** 2).sum()
            x = onp.real(A[m] * onp.conj(B[m])).sum()
            omr, pr = 1 - x / onp.sqrt(pa * pb), pa / pb - 1
            pad, pbd = (onp.abs(Ad[m]) ** 2).sum(), (onp.abs(Bd[m]) ** 2).sum()
            prd = pad / pbd - 1
            wonly = ((onp.abs(Wc[m]) ** 2).sum() / (onp.abs(Wf[m]) ** 2).sum()) - 1
            w_r, w_p = max(w_r, omr), max(w_p, abs(pr))
            w_pd = max(w_pd, abs(prd))
            print(f"    {lo:5.3f}-{hi:5.3f} {int(m.sum()):7d} {omr:12.3e} {pr:+12.3e} "
                  f"{prd:+20.3e} {wonly:+14.3e}")
        good = (w_r < 1e-3) and (w_p < 1e-2)
        ok &= good
        print(f"    worst: 1-r={w_r:.3e} (bar 1e-3), |P_ratio-1|={w_p:.3e} (bar 1e-2), "
              f"window-deconvolved {w_pd:.3e}  {'PASS' if good else 'FAIL'}")
        print(f"    -> of the {w_p*100:.1f}% amplitude deficit, the analytic TSC window "
              f"accounts for {(w_p-w_pd)/w_p*100:.0f}%; the remaining {w_pd*100:.1f}% is force "
              f"resolution / nonlinear growth, which no convention fix removes.")
    print(f"\nGATE L3 (physical) {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
