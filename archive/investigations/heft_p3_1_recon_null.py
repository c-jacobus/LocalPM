"""Is the reconstruction's phase gain REAL, or is the statistic being gamed? Two null controls.

`heft_p3_1_lpt_recon.py` finds that displacing the observed field by `-alpha*Psi[delta_obs]` and
re-depositing raises `cos(dphi)` well above both the raw field and the Wiener filter, in every
shell (shell 3: `0.699 -> 0.884`, shell 4: `0.244 -> 0.646`). Two reasons to distrust that before
building anything on it:

  1. `cos(dphi)` as measured here is AMPLITUDE-WEIGHTED (`sum a_m a_t cos(phi) / sum a_m a_t`), so
     an operation that merely boosts the amplitude of modes whose phases already happen to agree
     raises it with no new information. This track has already been bitten once by trusting a
     shell-aggregated statistic (`r` misused as a phase statistic, caught by an arm-C null), so the
     unweighted `med|dphi|` is reported alongside -- it cannot be gamed that way.
  2. The displacement is a nonlinear resampling. Depositing ANY displacement field of comparable
     RMS re-shuffles mass, and it is not obvious a priori that this cannot raise the statistic on
     its own.

So: run the identical pipeline with a displacement carrying NO information about `delta_obs` --
(a) a Gaussian random field with the SAME power spectrum as `Psi[delta_obs]`, several seeds, and
(b) `Psi[delta_obs]` with its Fourier PHASES randomized (identical per-mode amplitudes, so the
displacement's power spectrum and RMS match to machine precision, and only the spatial arrangement
is destroyed). If either null reproduces the gain, the result is an artifact of the operation, not
information recovery.
"""
import sys

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_diff_forward import RES, BOXSIZE, WORDER, build_q_grid, make_forward
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_map import TRUE_BIAS
from heft_p3_1_r_decomposition import decompose
from heft_p3_1_lpt_recon import (WF_COSDPHI, _kgrid, zeldovich_displacement, deposit_undisplaced,
                                 true_displacement)


def phase_randomize(psi, res, seed):
    """Randomize each component's Fourier phases, keeping every per-mode AMPLITUDE exactly.

    Hermitian symmetry is restored by `irfftn(rfftn(.))` on the phase-randomized array rather than
    by hand-zeroing any plane -- the same projection this track already established as the correct
    one (an earlier hand-rolled version zeroed the `weight=1` planes' imaginary parts, treating
    Hermitian PAIRS as self-conjugate, and was caught because -lnP rose)."""
    rng = onp.random.default_rng(seed)
    out = onp.empty_like(onp.asarray(psi).reshape(res, res, res, 3))
    p = onp.asarray(psi).reshape(res, res, res, 3)
    for c in range(3):
        h = onp.fft.rfftn(p[..., c])
        ph = rng.uniform(0, 2 * onp.pi, size=h.shape)
        hr = onp.abs(h) * onp.exp(1j * ph)
        f = onp.fft.irfftn(hr, s=(res,) * 3, axes=(0, 1, 2))
        # project back so the field is a genuine real-field spectrum, then rescale to hold RMS
        f *= onp.sqrt((p[..., c] ** 2).mean() / max((f ** 2).mean(), 1e-300))
        out[..., c] = f
    return out.reshape(-1, 3)


def matched_gaussian(psi, res, boxsize, seed):
    """A fresh Gaussian random field per component with the same isotropic power as `psi`."""
    rng = onp.random.default_rng(seed)
    p = onp.asarray(psi).reshape(res, res, res, 3)
    out = onp.empty_like(p)
    for c in range(3):
        h = onp.fft.rfftn(p[..., c])
        g = onp.fft.rfftn(rng.normal(size=(res,) * 3))
        gn = onp.abs(g)
        amp = onp.abs(h) / onp.where(gn > 0, gn, 1.0)
        hr = g * amp
        f = onp.fft.irfftn(hr, s=(res,) * 3, axes=(0, 1, 2))
        f *= onp.sqrt((p[..., c] ** 2).mean() / max((f ** 2).mean(), 1e-300))
        out[..., c] = f
    return out.reshape(-1, 3)


def main():
    R = float(sys.argv[1]) if len(sys.argv) > 1 else 6.25
    alpha = float(sys.argv[2]) if len(sys.argv) > 2 else 0.4
    n_seed = int(sys.argv[3]) if len(sys.argv) > 3 else 3

    print(f"=== recon NULL controls, RES={RES}, BOXSIZE={BOXSIZE}, R={R}, alpha={alpha} ===",
          flush=True)
    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)
    forward = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, TRUE_BIAS)
    s2x, x2s, lpw, draw = build_whitening_heft(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    s_true = draw(onp.random.default_rng(0))
    d_target = onp.asarray(jax.lax.stop_gradient(forward(s_true)))

    kmag = onp.sqrt(_kgrid(RES, BOXSIZE)[1])
    k_f, k_nyq = 2 * onp.pi / BOXSIZE, onp.pi / (BOXSIZE / RES)
    k_edges = onp.geomspace(k_f, k_nyq * 1.001, 6)

    psi_hat = zeldovich_displacement(d_target, BOXSIZE, RES, R)
    rms0 = float(onp.sqrt((psi_hat ** 2).sum(axis=1).mean()))

    def show(field, tag):
        rows = decompose(jnp.fft.rfftn(jnp.asarray(field)), s_true, kmag, k_edges)
        cd = " ".join(f"{r[5]:7.4f}" for r in rows)
        md = " ".join(f"{r[8]:7.4f}" for r in rows)
        print(f"{tag:>28} | cos(dphi) {cd} | med|dphi| {md}", flush=True)
        return [r[5] for r in rows], [r[8] for r in rows]

    print(f"\n  |alpha*Psi_hat| RMS = {alpha*rms0:.4f} Mpc/h "
          f"({alpha*rms0/(BOXSIZE/RES):.3f} cells)\n", flush=True)
    raw_cd, raw_md = show(d_target, "RAW data")
    print(f"{'Wiener filter':>28} | cos(dphi) " +
          " ".join(f"{v:7.4f}" for v in WF_COSDPHI) + " | med|dphi|      --", flush=True)
    rec_cd, rec_md = show(deposit_undisplaced(alpha * psi_hat, d_target, BOXSIZE, RES, WORDER),
                          "RECON (real Psi)")

    print("", flush=True)
    null_cd, null_md = [], []
    for s in range(n_seed):
        p = phase_randomize(psi_hat, RES, 100 + s)
        c, m = show(deposit_undisplaced(alpha * p, d_target, BOXSIZE, RES, WORDER),
                    f"NULL phase-rand seed{s}")
        null_cd.append(c); null_md.append(m)
    for s in range(n_seed):
        p = matched_gaussian(psi_hat, RES, BOXSIZE, 200 + s)
        c, m = show(deposit_undisplaced(alpha * p, d_target, BOXSIZE, RES, WORDER),
                    f"NULL matched-Gauss seed{s}")
        null_cd.append(c); null_md.append(m)

    nc = onp.array(null_cd); nm = onp.array(null_md)
    print(f"\n{'NULL mean':>28} | cos(dphi) " + " ".join(f"{v:7.4f}" for v in nc.mean(axis=0)) +
          " | med|dphi| " + " ".join(f"{v:7.4f}" for v in nm.mean(axis=0)), flush=True)
    print(f"{'NULL sd':>28} | cos(dphi) " + " ".join(f"{v:7.4f}" for v in nc.std(axis=0)) +
          " | med|dphi| " + " ".join(f"{v:7.4f}" for v in nm.std(axis=0)), flush=True)

    print("\n--- verdict, per shell ---", flush=True)
    print(f"{'shell':>6} {'raw':>9} {'null mean':>10} {'RECON':>9} {'(RECON-null)/sd':>17} "
          f"{'med|dphi| raw':>14} {'null':>9} {'RECON':>9}", flush=True)
    for i in range(len(raw_cd)):
        sd = max(nc[:, i].std(), 1e-12)
        z = (rec_cd[i] - nc[:, i].mean()) / sd
        print(f"{i+1:>6} {raw_cd[i]:9.4f} {nc[:, i].mean():10.4f} {rec_cd[i]:9.4f} {z:17.2f} "
              f"{raw_md[i]:14.4f} {nm[:, i].mean():9.4f} {rec_md[i]:9.4f}", flush=True)
    print("\nIf NULL mean ~ RECON, the gain is an artifact of displacing/re-depositing at all.\n"
          "If NULL mean ~ raw and RECON >> both, the gain is genuine information recovery.\n"
          "med|dphi| is UNWEIGHTED: it must move the same way, or the weighted statistic is being\n"
          "gamed by an amplitude-phase correlation.", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
