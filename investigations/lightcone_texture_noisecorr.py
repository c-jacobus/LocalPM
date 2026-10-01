"""Does the lightcone loop's endpoint galaxy field absorb the NOISE? (companion to lightcone_texture_diag)

The mock's noise realisation `n = D_obs - d_clean` is known. A model that has absorbed noise moves
toward it: `corr(g_fit - g_true, n) > 0`, per k-shell (Tukey-windowed cube, aggregated before
ratioing). Limit: 0 for any field independent of the noise (checked on a fresh prior draw's model).
Also the fraction of the model's excess power that is noise-aligned: `<(g_fit - g_true) n> / <n^2>`.

usage: (lightcone env, LH_START=truth) python lightcone_texture_noisecorr.py RUN_TAG [RUN_TAG ...]
"""
import sys

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import lightcone_hmc_collapse as LC
from lightcone_anneal_collapse import tukey3

EDGES = onp.array([0.03, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.2, 1.6])


def main():
    P = LC.build_problem()
    forward, D_obs, d_clean, x_true = P["forward"], P["D_obs"], P["d_clean"], P["x_true"]
    s2x, draw = P["s2x"], P["draw"]
    NC, DX, SEED = LC.NC, LC.DX, LC.SEED
    TW = tukey3(NC)
    kc = onp.fft.fftfreq(NC, d=DX) * 2 * onp.pi
    kcr = onp.fft.rfftfreq(NC, d=DX) * 2 * onp.pi
    kmc = onp.sqrt(kc[:, None, None] ** 2 + kc[None, :, None] ** 2 + kcr[None, None, :] ** 2)
    SH = [(kmc >= lo) & (kmc < hi) for lo, hi in zip(EDGES[:-1], EDGES[1:])]
    n = onp.asarray(D_obs) - onp.asarray(d_clean)
    nh = onp.fft.rfftn(n * TW)
    gt = onp.asarray(d_clean)

    def row(label, x):
        e = onp.asarray(forward(x)) - gt
        eh = onp.fft.rfftn(e * TW)
        c = [onp.sum(onp.real(eh[m] * onp.conj(nh[m]))) /
             onp.sqrt(onp.sum(onp.abs(eh[m]) ** 2) * onp.sum(onp.abs(nh[m]) ** 2)) for m in SH]
        f = [onp.sum(onp.real(eh[m] * onp.conj(nh[m]))) / onp.sum(onp.abs(nh[m]) ** 2) for m in SH]
        print(f"  {label:42s} corr(g-g_true, noise) " + " ".join(f"{v:+.3f}" for v in c)
              + "\n  " + " " * 42 + " noise fraction absorbed " + " ".join(f"{v:+.3f}" for v in f),
              flush=True)

    print(f"  shells {EDGES.tolist()}", flush=True)
    row("CONTROL: a prior draw (limit 0)", s2x(draw(onp.random.default_rng(5))).at[0, 0, 0].set(0.0))
    for tag in sys.argv[1:]:
        z = onp.load(f"{LC.OUT}/anneal_{SEED}{tag}.npz")
        row(f"{tag}", jnp.asarray(z["x_final"]))


if __name__ == "__main__":
    main()
