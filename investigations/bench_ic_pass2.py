"""Stage timing of the FFT-free IC's pass 2 (fftfree_ic_chunked.make.s_pass2), forward and VJP, at one chunk size.
Rebuilt from the module's own pieces and constants (same fits, halos, slabs).  python bench_ic_pass2.py C B"""
import sys
import time

import numpy as onp
import jax
import jax.numpy as jnp

from hyppm.ic import fftfree_ic_chunked as FIC
from hyppm.ic import restriction as rs, synthesis as sy, lpt2

C, B = int(sys.argv[1]), int(sys.argv[2])
DT, FC, RH, HC, E1, HF, HP = FIC.DT, FIC.FC, FIC.RH, FIC.HC, FIC.E1, FIC.HF, FIC.HP
F = FIC.load_fits(1000.0 / 512)
L, Cc, nR = C + 2 * B, C // FC, C + 2 * E1
ncw, off = nR // FC + 2 * HC + 4, 8 + FC * HC
nslab = max(1, (nR + 2 * HF) // 352)
fine = FIC.fine_linear(F["spec"], HF)
_fine2 = FIC.fine_linear(F["pspec"], HP, fields=("psi",))
fine2 = lambda s: _fine2(s)["psi"]
P = lambda c: rs.prolong_dual(c, "coif3", 2, tuple(FC * s for s in c.shape))
D = lambda phi: jnp.stack([sy.periodic_deriv(phi, F["dtaps"], a) for a in range(3)])
S2f = jax.checkpoint(lambda psi: lpt2.s2_from_tidal(lpt2.tidal_from_psi(psi, F["ttaps"])))
print(f"C {C} L {L} nR {nR} eps window {nR + 2 * HF} coarse window {ncw} nslab {nslab}", flush=True)


def bench(name, f, *a, rep=3):
    jf = jax.jit(f)
    o = jf(*a); jax.block_until_ready(o); del o
    best = 1e30
    for _ in range(rep):
        t = time.time(); o = jf(*a); jax.block_until_ready(o); best = min(best, time.time() - t); del o
    print(f"  {name:52s} {1e3 * best:9.1f} ms", flush=True)
    return best


k = jax.random.split(jax.random.PRNGKey(0), 3)
e2 = jax.random.normal(k[0], (nR + 2 * HF,) * 3, DT)
cdw = jax.random.normal(k[1], (ncw,) * 3, DT) * 1e-2
cpw = jax.random.normal(k[2], (ncw,) * 3, DT) * 1e-2

lin_synth = lambda e: FIC.slab_valid(fine, e, HF, nslab)
bench("fine synthesis delta+psi (slab_valid fine)", lin_synth, e2)
bench("prolong delta coarse  P(cdw) + crop", lambda c: P(c)[off:off + nR, off:off + nR, off:off + nR], cdw)
bench("prolong phi coarse + gradient  D(P(cpw))", lambda c: D(P(c)[off - 8:off + nR + 8, off - 8:off + nR + 8, off - 8:off + nR + 8])[:, 8:-8, 8:-8, 8:-8], cpw)
psi = jax.jit(lambda e: lin_synth(e)["psi"])(e2)
bench("S2 (tidal tensor + invariant, slab_periodic)", lambda p: FIC.slab_periodic(S2f, p, 12, nslab), psi)
S2 = jax.jit(lambda p: FIC.slab_periodic(S2f, p, 12, nslab))(psi)
a = E1 - RH
q = RH // FC
bench("restrict S2 -> coarse core block", lambda s: rs.restrict(s[a:a + C + 2 * RH, a:a + C + 2 * RH, a:a + C + 2 * RH], "coif3", 2)[q:q + Cc, q:q + Cc, q:q + Cc], S2)
a2 = E1 - B - HP
bench("psi2 fine synthesis (slab_valid fine2)", lambda s: FIC.slab_valid(fine2, s[a2:a2 + L + 2 * HP, a2:a2 + L + 2 * HP, a2:a2 + L + 2 * HP], HP, nslab), S2)
del psi, S2


def s_pass2(e2, cdw, cpw):                                  # the module's s_pass2, verbatim
    r = FIC.slab_valid(fine, e2, HF, nslab)
    dlt, psi = r["delta"], r["psi"]
    dlt = dlt + P(cdw)[off:off + nR, off:off + nR, off:off + nR]
    ph = P(cpw)[off - 8:off + nR + 8, off - 8:off + nR + 8, off - 8:off + nR + 8]
    psi = psi + D(ph)[:, 8:-8, 8:-8, 8:-8]
    S2 = FIC.slab_periodic(S2f, psi, 12, nslab)
    a = E1 - RH
    q = RH // FC
    s_lo = rs.restrict(S2[a:a + C + 2 * RH, a:a + C + 2 * RH, a:a + C + 2 * RH], "coif3", 2)[q:q + Cc, q:q + Cc, q:q + Cc]
    a = E1 - B - HP
    p2f = FIC.slab_valid(fine2, S2[a:a + L + 2 * HP, a:a + L + 2 * HP, a:a + L + 2 * HP], HP, nslab)
    b0 = E1 - B
    return (dlt[b0:b0 + L, b0:b0 + L, b0:b0 + L].astype(DT), psi[:, b0:b0 + L, b0:b0 + L, b0:b0 + L].astype(DT),
            p2f.astype(DT), s_lo.astype(DT))


tf = bench("PASS 2 forward total", s_pass2, e2, cdw, cpw)
outs = jax.jit(s_pass2)(e2, cdw, cpw)
cts = tuple(jnp.ones_like(o) * 1e-3 for o in outs)
del outs
tb = bench("PASS 2 VJP total (jax.vjp: forward recompute + transposes)", lambda e, c1, c2, g: jax.vjp(s_pass2, e, c1, c2)[1](g), e2, cdw, cpw, cts)
print(f"  VJP / forward = {tb / tf:.2f}", flush=True)

print("composite, built up stage by stage:", flush=True)
def c1(e2, cdw, cpw):
    r = FIC.slab_valid(fine, e2, HF, nslab)
    dlt = r["delta"] + P(cdw)[off:off + nR, off:off + nR, off:off + nR]
    psi = r["psi"] + D(P(cpw)[off - 8:off + nR + 8, off - 8:off + nR + 8, off - 8:off + nR + 8])[:, 8:-8, 8:-8, 8:-8]
    return dlt, psi
bench("c1: synthesis + prolonged coarse parts (dlt, psi on nR)", c1, e2, cdw, cpw)
def c2(e2, cdw, cpw):
    dlt, psi = c1(e2, cdw, cpw)
    return dlt, psi, FIC.slab_periodic(S2f, psi, 12, nslab)
bench("c2: + S2", c2, e2, cdw, cpw)
def c3(e2, cdw, cpw):
    dlt, psi, S2 = c2(e2, cdw, cpw)
    a2 = E1 - B - HP
    return dlt, psi, FIC.slab_valid(fine2, S2[a2:a2 + L + 2 * HP, a2:a2 + L + 2 * HP, a2:a2 + L + 2 * HP], HP, nslab)
bench("c3: + psi2 fine synthesis", c3, e2, cdw, cpw)
def c4(e2, cdw, cpw):
    dlt, psi, p2f = c3(e2, cdw, cpw)
    b0 = E1 - B
    return dlt[b0:b0 + L, b0:b0 + L, b0:b0 + L], psi[:, b0:b0 + L, b0:b0 + L, b0:b0 + L], p2f
bench("c4: + crops to the chunk window", c4, e2, cdw, cpw)
