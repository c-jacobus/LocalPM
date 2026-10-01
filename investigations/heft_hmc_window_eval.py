"""Energy evaluation for windowed-HMC states: is a chain's unobserved-side large-scale content in the
posterior's bulk, or stuck? Rebuilds the runner's forward, prior, mock and windowed likelihood
(`heft_hmc_phases.py`, HH_WIN=1) and evaluates `nll`, `-log_prior` and `U` for:

    * each given state (a `dL3d_*.npy` or `dL_*.npy` file in a run directory),
    * that state with its UNOBSERVED-side content below `k_swap` replaced by the MAP's (and, as a
      control, by the truth's) -- the observed side and everything above `k_swap` untouched,
    * the run's MAP and the truth.

Also prints, for the state, the gradient's projection onto the unobserved-side low-k subspace
and the regional mass in that direction (from the run's saved `mass_hat*.npy`), i.e. the force
and the inertia the leapfrog sees there.

Usage: HH_WIN=1 [HW_FRAC=..] python3 heft_hmc_window_eval.py <run_dir> <state.npy> [<state.npy>...]
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("HH_TAG", "eval")
os.environ.setdefault("HH_CHECK", "0")
import numpy as onp
import jax
import jax.numpy as jnp

import heft_hmc_phases as HP
from heft_hmc_phases import (make_forward, window_profile, window_3d, RES, BOX, DX, SHAPE, N_DOF,
                             N_BAR, K_CORNER, TAPER_W, HW_FRAC)
from hyppm.inference import heft_common as hc
from hyppm.inference.heft_prior import build_whitening_heft, build_p_lin_grid
from hyppm.inference.heft_p3_1_map_improve import smoothstep_taper

RUN = Path(sys.argv[1])
STATES = [Path(a) for a in sys.argv[2:]]
K_SWAPS = (0.058, 0.133)


def main():
    cosmo = hc.build_cosmo()
    fwd, _ = make_forward(cosmo)
    p_lin, weight, kmag = build_p_lin_grid(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    kmag = onp.asarray(kmag)
    kpos = jnp.asarray(kmag > 0)
    sqrt_var = jnp.where(kpos, jnp.sqrt(jnp.where(kpos, p_lin, 1.0) / DX ** 3), 0.0)
    inv_sqrt_var = jnp.where(kpos, 1.0 / jnp.where(kpos, sqrt_var, 1.0), 0.0)
    s_to_dhat = lambda s: jnp.fft.rfftn(s) * sqrt_var
    dhat_to_s = lambda dhat: jnp.fft.irfftn(dhat * inv_sqrt_var, s=SHAPE)
    log_prior = lambda s: -0.5 * jnp.sum((s - jnp.mean(s)) ** 2)
    s2x, x2s, _, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    x_true = s2x(draw(onp.random.default_rng(0))).at[0, 0, 0].set(0.0)
    dhat_true = x2s(x_true)
    dL_true = onp.asarray(jnp.fft.irfftn(dhat_true, s=SHAPE))
    d_clean = jax.lax.stop_gradient(fwd(dhat_true))
    noise_var = 1.0 / (N_BAR * DX ** 3)
    d_target = d_clean + jnp.asarray(onp.random.default_rng(12345).normal(scale=onp.sqrt(noise_var),
                                                                          size=d_clean.shape))
    w1 = window_profile(0.0)
    W_np = window_3d(w1)
    W_j = jnp.asarray(W_np)
    Ninv = W_j * (N_BAR * DX ** 3)
    taper_hat = jnp.asarray(smoothstep_taper(kmag, K_CORNER, TAPER_W))
    lowpass = lambda a: jnp.fft.irfftn(jnp.fft.rfftn(a) * taper_hat, s=SHAPE)
    d_lp = lowpass(d_target)

    def U_aux(s):
        M = fwd(s_to_dhat(s))
        r = lowpass(M) - d_lp
        nll = 0.5 * jnp.sum(Ninv * r * r)
        return nll - log_prior(s), nll

    U_val = jax.jit(U_aux)
    U_grad = jax.jit(jax.grad(lambda s: U_aux(s)[0]))
    # masses (regional) if present
    masses = {}
    for key in ("mass_hat", "mass_hat_un"):
        f = RUN / f"{key}.npy"
        if f.exists():
            masses[key] = onp.load(f).astype(onp.float64)

    def energies(dL):
        s = dhat_to_s(jnp.fft.rfftn(jnp.asarray(dL, dtype=onp.float64)))
        s = s - jnp.mean(s)
        U, nll = U_val(s)
        return float(U), float(nll), float(-log_prior(s)), s

    def swap_un_lowk(dL, donor, kmax):
        """dL with its unobserved-side content below kmax replaced by the donor's."""
        Wm = W_np
        lo_a = onp.fft.irfftn(onp.where(kmag < kmax, onp.fft.rfftn(dL), 0), s=SHAPE)
        lo_d = onp.fft.irfftn(onp.where(kmag < kmax, onp.fft.rfftn(donor), 0), s=SHAPE)
        return dL + (1.0 - Wm) * (lo_d - lo_a)

    dL_map = onp.load(RUN / "dL_map.npy").astype(onp.float64)
    print(f"window: observed x < {HW_FRAC*BOX:.1f}; f_obs={W_np.mean():.3f}")
    for name, dL in (("truth", dL_true), ("MAP", dL_map)):
        U, nll, pr, _ = energies(dL)
        print(f"{name:34s} U={U:14.1f}  nll={nll:12.1f}  -logprior={pr:12.1f}")
    for sf in STATES:
        dL = onp.load(sf).astype(onp.float64)
        U0, nll0, pr0, s0 = energies(dL)
        print(f"--- {sf.parent.parent.name}/{sf.name}")
        print(f"{'state':34s} U={U0:14.1f}  nll={nll0:12.1f}  -logprior={pr0:12.1f}")
        for kmax in K_SWAPS:
            for dn, donor in (("MAP", dL_map), ("truth", dL_true)):
                U, nll, pr, _ = energies(swap_un_lowk(dL, donor, kmax))
                print(f"{'  un-side k<%.3f <- %s' % (kmax, dn):34s} U={U:14.1f}  nll={nll:12.1f}  "
                      f"-logprior={pr:12.1f}   dU={U-U0:+10.1f} (dnll {nll-nll0:+10.1f}, dprior {pr-pr0:+8.1f})")
        # force and inertia in the unobserved-side low-k subspace at this state
        g = onp.asarray(U_grad(s0))
        for kmax in K_SWAPS:
            gl = onp.fft.irfftn(onp.where(kmag < kmax, onp.fft.rfftn(g), 0), s=SHAPE) * (1.0 - W_np)
            v = gl / onp.linalg.norm(gl)
            line = f"  |grad| total {onp.linalg.norm(g):.3e}; un-side k<{kmax}: |g_proj|={onp.linalg.norm(gl):.3e}"
            if "mass_hat_un" in masses:
                Fo = onp.maximum(masses["mass_hat"] - 1, 0); Fu = onp.maximum(masses["mass_hat_un"] - 1, 0)
                Bo, Bu = onp.sqrt(W_np), onp.sqrt(1 - W_np)
                km = lambda a, h: onp.fft.irfftn(onp.fft.rfftn(a) * h, s=SHAPE)
                Mv = v + Bo * km(Bo * v, Fo) + Bu * km(Bu * v, Fu)
                line += f"; regional <v,Mv>={float((v*Mv).sum()):.1f}"
            if "mass_hat" in masses:
                Fo = onp.maximum(masses["mass_hat"] - 1, 0); T = onp.sqrt(Fo)
                km = lambda a, h: onp.fft.irfftn(onp.fft.rfftn(a) * h, s=SHAPE)
                Mv = v + km(W_np * km(v, T), T)
                line += f"; sandwich <v,Mv>={float((v*Mv).sum()):.1f}"
            print(line)


if __name__ == "__main__":
    main()
