"""DIFFPM_DESIGN.md 14.2: the nesting gate with a COARSER outer tier (the real case). File-based, one process per step.

  XT=noise   : the noise of the experiment. eps_c: white noise of the coarse (256-per-Gpc/h) tier on the outer box (n^3). d: detail
               coefficients (7, n^3). eps_f = wavelet.synthesize(eps_c, [d]) on (2 n)^3: the 512-tier noise of the SAME universe (its
               restriction is eps_c exactly). Saved as .npy files.
  XT=root    : the ROOT for the 512 tier from COARSE-tier inputs only: e_ir = restrict(eps_c, 3 levels) (31.25 Mpc/h); the 2LPT source
               from the coarse tier's own run (its coarse-grid g2 on 15.6 Mpc/h, saved by gate_nested_ic.py NEST_G2) restricted one more
               level x 2^(3/2); irlevel.from_ir_lattice -> (ird, irp, ir2) on the 512 tier's coarse grid of the outer box. Compared with
               the all-fine reference's fields when XT_REF is given.
"""
import os
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp

D = Path(os.environ.get("NEST_DIR", "/pscratch/sd/c/cjacobus/hyppm_runs/nested_ic"))
D.mkdir(parents=True, exist_ok=True)
mode = os.environ["XT"]
n = int(os.environ.get("XT_N", 512))
if mode == "noise":
    from hyppm.ic import wavelet as wv
    k = jax.random.split(jax.random.PRNGKey(11), 2)
    eps_c = jax.random.normal(k[0], (n,) * 3, jnp.float32)
    d = jax.random.normal(k[1], (7, n, n, n), jnp.float32)
    eps_f = jax.jit(lambda c_, d_: wv.synthesize(c_, [d_]))(eps_c, d)
    back = jax.jit(lambda e_: wv.analyze(e_, 1)[0])(eps_f)
    onp.save(D / f"xt_eps_c_n{n}.npy", onp.asarray(eps_c))
    onp.save(D / f"xt_eps_f_n{2 * n}.npy", onp.asarray(eps_f))
    print(f"[xt] noise: coarse {n}^3 std {float(eps_c.std()):.4f}, fine {2 * n}^3 std {float(eps_f.std()):.4f}; restrict(fine) vs coarse "
          f"{float(jnp.max(jnp.abs(back - eps_c))):.1e}", flush=True)
else:
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    from hyppm.ic import fftfree_ic_chunked as FIC, irlevel as IL, restriction as RS
    ir = FIC.load_fits(1000.0 / 512)["ir"]                                   # the FINE tier's recipe (HYPPM_IC_IR / _KS as the inner run)
    eps_c = onp.load(D / f"xt_eps_c_n{n}.npy")
    g2c = onp.load(os.environ["XT_G2"])                                      # the coarse tier's g2: S2 restricted to ITS coarse grid (15.6 Mpc/h)
    e_ir = onp.asarray(RS.restrict(jnp.asarray(eps_c), "coif3", 3))          # 3.9 -> 31.25 Mpc/h
    e2_ir = 2.0 ** 1.5 * onp.asarray(RS.restrict(jnp.asarray(g2c), "coif3", 1))   # 15.6 -> 31.25, x 2^(3/2): a field one tier coarser
    cshape = tuple(2 * n // 4 for _ in range(3))                             # the 512 tier's coarse grid of the outer box
    ird, irp, ir2 = IL.from_ir_lattice(e_ir, e2_ir, cshape, ir)
    onp.savez(D / f"xt_root_n{n}.npz", ird=ird, irp=irp, ir2=ir2)
    msg = f"[xt] root from the coarse tier: IR lattice {e_ir.shape}, fields on {cshape}: std {ird.std():.4e} / {irp.std():.4e} / {ir2.std():.4e}"
    if os.environ.get("XT_REF"):
        q = onp.load(D / os.environ["XT_REF"])
        rr = lambda a, b: float(onp.sqrt(((a.astype(onp.float64) - b) ** 2).mean() / (b.astype(onp.float64) ** 2).mean()))
        msg += f"; vs the all-fine reference's own: rel rms delta {rr(ird, q['ird']):.2e}, phi {rr(irp, q['irp']):.2e}, phi_2 {rr(ir2, q['ir2']):.2e}"
    print(msg, flush=True)
