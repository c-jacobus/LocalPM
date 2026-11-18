"""REALISTIC_HALO_MODEL.md 7.27: bisect the omega_hmc_open forward's gradient error -- adjoint vs central FD per stage."""
import os, sys, time
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import omega_hmc_open as O
from hyppm import chunked
from hyppm.ic.local_2lpt import fft_2lpt_psi1
from hyppm.tracer import heft_local as HL
from hyppm.paint import deposit_plain

p = O.pack(O.OM_TRUE)
CO = O.CO
s0 = jnp.asarray(onp.random.default_rng(0).standard_normal(O.SHAPE))
v = jnp.asarray(onp.random.default_rng(7).standard_normal(O.SHAPE))
org = (O.ORIGIN,) * 3
NL, n = O.NL, O.NL ** 3
q_loc, q_gh = CO.q_local_flat(), CO.q_ghost_flat()
lo = O.ORIGIN - O.BUF
gidx = chunked.build_ghost_idx(lo, lo + NL, lo, lo + NL, lo, lo + NL, 1, O.RES)


def dL_of(s):
    return jnp.fft.irfftn(jnp.fft.rfftn(s) * p["sqrt_var"], s=O.SHAPE)


def dyn(s):
    dL = dL_of(s); psi1 = fft_2lpt_psi1(dL, O.BOX)
    x, _n, _b, _r, pi = chunked.run_chunk(
        p["cosmo"], q_loc, CO.extract(psi1, org).reshape(-1, 3), jnp.zeros((n, 3)), q_gh, psi1.reshape(-1, 3),
        jnp.zeros((O.RES ** 3, 3)), NL, O.BOX_L, O.DX, O.RES, O.BOX, O.DX, 0, NL, 0, NL, 0, NL,
        O.hc.A_INI, 1.0, p["sched"].n_steps, cs=1.0, shell_width=CO.SHELL, chunk_size_local=CO.CHUNK_LOCAL,
        chunk_size_ghost=None, n_chunks_ghost=1, apply_correction=False, warmstart_step0=CO.WS0, warmstart_per_step=0,
        use_checkpoint=True, schedule=p["sched"], tau=O.TAU, return_momentum=True, ghost_idx=gidx, cosmo_scalars=p["tab"])
    return x, pi


stages = {
    "1 whiten + extract (linear)": lambda s: CO.extract(dL_of(s), org),
    "2 local operators": lambda s: HL.operators(CO.extract(dL_of(s), org), CO.extract(fft_2lpt_psi1(dL_of(s), O.BOX), org), O.DX),
    "3a dynamics: x": lambda s: dyn(s)[0],
    "3b dynamics: pi": lambda s: dyn(s)[1],
    "4 deposit of fixed weights at the evolved z-space positions": lambda s: deposit_plain(
        dyn(s)[0].at[:, 2].add(p["vfac"] * dyn(s)[1][:, 2]), jnp.ones((n, 1)), NL, O.BOX_L, worder=2),
}
for nm, f in [(k, v_) for k, v_ in stages.items() if os.environ.get("GC_ONLY", "") in k]:
    t0 = time.time()
    y0, vjp = jax.vjp(f, s0)
    r = jnp.asarray(onp.random.default_rng(11).standard_normal(y0.shape))
    an = float(jnp.vdot(vjp(r)[0], v))
    out = []
    for h in tuple(float(x) for x in os.environ.get("GC_H", "1e-3,1e-4").split(",")):
        fd = float(jnp.vdot(r, (f(s0 + h * v) - f(s0 - h * v)) / (2 * h)))
        out.append(f"h={h:.0e} FD {fd:+.6e} rel {abs(fd - an) / abs(fd):.2e}")
    print(f"[gc] RES {O.RES} {nm:58s} adjoint {an:+.6e} | " + " | ".join(out) + f" ({time.time() - t0:.0f}s)", flush=True)
