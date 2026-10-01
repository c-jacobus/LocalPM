"""Does the `lax.scan` step loop reproduce the unrolled one's forward and GRADIENT?

The scan variant makes two substitutions the unrolled loop does not:

  1. **uniform substep count.** `lax.scan` needs ONE static length for the inner `field_subcycle`
     scan, so every BullFrog step uses `m_max = max(m_n)` with `deta' = m_n deta_n / m_max` --
     elapsed conformal time per step preserved, discretization refined. `SUMMARY.md` sec 17
     recorded this substitution as giving an identical gradient norm in a different harness; this
     re-verifies it here rather than inheriting the claim.
  2. **float32 `deta`.** In the unrolled loop `deta_n[i]` is a PYTHON float, which is weakly typed
     and does not promote the float32 field. As a scan input it must be a real array, and a
     float64 one promotes the carry and makes the scan reject `carry-in != carry-out`. So it is
     carried in float32 like the field itself.

Neither is free, so both are measured: forward agreement, gradient agreement, and the cost the
uniform-`m` substitution actually charges.

Usage: VS_RES=128 VS_BUF=16 VS_NP=8 python3 verify_step_scan.py
"""
import os
import time

import numpy as onp

RES_G = int(os.environ.get("VS_RES", 128))
os.environ.setdefault("CA_RES", str(RES_G))
os.environ.setdefault("CA_BUF", os.environ.get("VS_BUF", "16"))
os.environ.setdefault("CA_F32", "1")
os.environ.setdefault("CA_CHUNK", os.environ.get("VS_CHUNK", "100000"))

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.inference import heft_common as hc
import chunk_infer_anneal as CA
from discodj import DiscoDJ

N_P = int(os.environ.get("VS_NP", 8))


def main():
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=CA.BOX, cosmo=hc.QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables()).cosmo
    _d = onp.load(CA.CACHE / f"dL_true_{RES_G}.npy")
    dL = jnp.asarray(_d * (0.05 / onp.std(_d)))
    del _d
    o = CA.chunk_origins()[0]
    P, W = CA.global_pieces(dL)
    p_patch, w_patch = CA.extract(P, o), CA.extract(W, o)
    rng = onp.random.default_rng(11)
    cot = jnp.asarray(rng.normal(size=(CA.NC,) * 3))

    out = {}
    for mode in ("loop", "scan"):
        CA.STEP_LOOP = mode
        fwd = CA.make_patch_dynamics(cosmo, N_P)

        def core_dot(p, w):
            return jnp.sum(fwd(p, w) * cot)

        f_j = jax.jit(fwd)
        g_j = jax.jit(jax.grad(core_dot, argnums=(0, 1)))
        m = onp.asarray(f_j(p_patch, w_patch))
        jax.block_until_ready(m)
        t0 = time.time()
        m = onp.asarray(f_j(p_patch, w_patch))
        t_fwd = time.time() - t0
        gp, gw = g_j(p_patch, w_patch)
        jax.block_until_ready(gp)
        t0 = time.time()
        gp, gw = g_j(p_patch, w_patch)
        jax.block_until_ready(gp)
        t_grad = time.time() - t0
        out[mode] = (m, onp.asarray(gp), onp.asarray(gw), t_fwd, t_grad)
        print(f"    {mode:5s}  forward {t_fwd:6.2f} s   gradient {t_grad:6.2f} s", flush=True)

    ml, gpl, gwl, tf_l, tg_l = out["loop"]
    ms, gps, gws, tf_s, tg_s = out["scan"]

    def rel(a, b):
        return float(onp.max(onp.abs(a - b)) / max(onp.max(onp.abs(b)), 1e-30))

    def corr(a, b):
        a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
        return float(a @ b / onp.sqrt((a @ a) * (b @ b)))

    print(f"\n=== scan vs unrolled loop, RES={RES_G}, {CA.NL}^3 patch, N_P={N_P} ===", flush=True)
    print(f"    forward   max rel diff = {rel(ms, ml):.3e}   corr = {corr(ms, ml):.8f}", flush=True)
    print(f"    grad psi1 max rel diff = {rel(gps, gpl):.3e}   corr = {corr(gps, gpl):.8f}",
          flush=True)
    print(f"    grad W    max rel diff = {rel(gws, gwl):.3e}   corr = {corr(gws, gwl):.8f}",
          flush=True)
    print(f"    |grad psi1|  loop {onp.linalg.norm(gpl):.6e}   scan {onp.linalg.norm(gps):.6e}"
          f"   ratio {onp.linalg.norm(gps)/max(onp.linalg.norm(gpl),1e-30):.6f}", flush=True)
    print(f"    cost: forward {tf_s/max(tf_l,1e-9):.2f}x   gradient {tg_s/max(tg_l,1e-9):.2f}x",
          flush=True)


if __name__ == "__main__":
    main()
