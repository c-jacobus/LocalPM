"""Re-minimize with the ABOVE-BAND PARAMETERS HELD FIXED, and re-rank the two basins.

The Laplace basin comparison showed the `+666`-nat preference for the worse-phase basin is a WIDTH
effect generated almost entirely by modes at or above the `F(k)=1` ceiling, and that restricting the
INFERRED PARAMETERS (not the likelihood data -- those need opposite treatment) shrinks the width
term by `~18x`. But that calculation reused the DEPTH term `dU = -48.67` from the FULL
minimizations, and at the band where the sign flips the two terms are comparable (`39.2` vs `48.67`
nats). So the crossover was not established. This closes that gap the only honest way: actually
re-minimize in the restricted subspace.

Construction. The likelihood keeps ALL the data (full `k`) -- that is the whole point of the
data/parameter distinction. Only the PARAMETERS are restricted: modes with `k > k_max` are held at
zero by projecting them out of the iterate and out of the gradient at every step, so they are not
free and contribute no volume. The in-band block is minimized with the same L-BFGS used everywhere
else.

Reported per band: the restricted depth of each basin, the restricted depth DIFFERENCE (the term
the earlier table got from an unrestricted run), and the phase of each restricted solution. With
the width term already measured per band, the two combine into a basin ranking that is internally
consistent for the first time.

Caveat that does not go away: holding the above-band modes at ZERO is not the same as marginalizing
them, and it misspecifies the forward model (absent small-scale power changes the prediction at all
`k` through the same coupling that makes high-`k` data informative). So this measures the ranking
under a "profile at the prior mean" treatment, which is the treatment the volume argument implies
-- not the ranking under marginalization, which nothing here measures.
"""
import os
import sys
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_diff_forward import RES, BOXSIZE, build_q_grid, make_forward, make_loglik
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_map import build_mass_for_config, run_map_lbfgs, TRUE_BIAS, _ip
from heft_p3_1_r_decomposition import decompose

LOGD = os.environ.get("FLATDIR_OUT", "/pscratch/sd/c/cjacobus/hyppm_runs/heft_p3_1_logs")


def main():
    nbar = float(os.environ.get("RM_NBAR", "3e-4"))
    noise_seed = int(os.environ.get("RM_NOISE_SEED", "0"))
    n_iters = int(sys.argv[1]) if len(sys.argv) > 1 else 80
    bands = [float(x) for x in (sys.argv[2].split(",") if len(sys.argv) > 2
                                else ["0.1257", "0.2515", "0.5031"])]
    dx = BOXSIZE / RES
    print(f"=== restricted-parameter re-minimization: RES={RES}, n_bar={nbar:.1e}, "
          f"{n_iters} iters, bands={bands} ===", flush=True)
    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)
    forward = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, TRUE_BIAS)
    s2x, x2s, lpw, draw = build_whitening_heft(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    s_true = draw(onp.random.default_rng(int(os.environ.get("HEFT_TRUTH_SEED", "0"))))
    d_clean = jax.lax.stop_gradient(forward(s_true))
    nv = 1.0 / (nbar * dx ** 3)
    d_target = d_clean + jnp.asarray(
        onp.random.default_rng(1000 + noise_seed).normal(scale=onp.sqrt(nv), size=(RES,) * 3))
    ll = make_loglik(forward, d_target, nv)     # FULL-k likelihood, deliberately

    def loglik_x(x):
        return ll(x2s(x))

    def U(x):
        return -(lpw(x) + loglik_x(x))

    x_true = s2x(s_true)
    kv = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*kv)))
    k_edges = onp.geomspace(2 * onp.pi / BOXSIZE, (onp.pi / dx) * 1.001, 6)

    print("\n--- Fisher mass (full-k likelihood, as used for the width terms) ---", flush=True)
    mass = build_mass_for_config(loglik_x, x_true, kmag, k_edges, RES, BOXSIZE)

    basins = {}
    for nm in ("TRUTH", "RECON"):
        p = os.path.join(LOGD, f"flatdir_x_{nm}_s{noise_seed}.npy")
        if not os.path.exists(p):
            print(f"  missing {p}", flush=True)
            return
        basins[nm] = jnp.asarray(onp.load(p))
    print(f"\nunrestricted depths: TRUTH {float(U(basins['TRUTH'])):.6e}  "
          f"RECON {float(U(basins['RECON'])):.6e}  dU={float(U(basins['RECON']))-float(U(basins['TRUTH'])):+.3f}",
          flush=True)

    # width terms already measured (mean of 5 paired probe seeds), cumulative by shell
    dlogdet_shell = [1.51, 15.03, 61.95, 562.88, 788.44]
    shell_hi = [k_edges[i + 1] for i in range(5)]

    print(f"\n{'band k<':>9} {'in-band modes':>14} {'depth TRUTH':>14} {'depth RECON':>14} "
          f"{'dU_restr':>10} {'0.5*dlogdet':>12} {'dlogZ':>10} {'favours':>9}", flush=True)
    for kb in bands:
        m = jnp.asarray((kmag <= kb).astype(float))

        def proj(z, _m=m):
            return jnp.fft.rfftn(jnp.fft.irfftn(z * _m, s=(RES,) * 3)) * _m

        def Ur(x, _m=m):
            return U(proj(x))

        vgr = jax.value_and_grad(Ur)
        depth, sols = {}, {}
        for nm in ("TRUTH", "RECON"):
            x0 = proj(basins[nm])
            x = run_map_lbfgs(Ur, vgr, x0, mass, s_true, x2s, kmag, k_edges, n_iters,
                              label=f"{nm}|k<{kb:g}")
            x = proj(x)
            depth[nm] = float(U(x))
            sols[nm] = x
        dU_r = depth["RECON"] - depth["TRUTH"]
        w = 0.5 * sum(d for d, h in zip(dlogdet_shell, shell_hi) if h <= kb * 1.001)
        dlogZ = -dU_r + w
        n_in = int((kmag <= kb).sum())
        print(f"  {kb:9.4f} {n_in:14d} {depth['TRUTH']:14.6e} {depth['RECON']:14.6e} "
              f"{dU_r:+10.2f} {w:12.2f} {dlogZ:+10.2f} {'RECON' if dlogZ>0 else 'TRUTH':>9}",
              flush=True)
        for nm in ("TRUTH", "RECON"):
            rows = decompose(x2s(sols[nm]), s_true, kmag, k_edges)
            print(f"      {nm:>6} phase: " + " ".join(f"{r[5]:7.4f}" for r in rows), flush=True)
    print(f"\n  (width terms are the previously-measured paired-probe values summed over shells\n"
          f"   fully inside each band, so a band that straddles a shell edge omits that shell --\n"
          f"   the bands above are chosen to land on shell edges for exactly that reason.)",
          flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
