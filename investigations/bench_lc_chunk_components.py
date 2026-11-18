"""Per-component timing of the lightcone chunk model at one chunk shape (single GPU, warm).
Read-only use of the repo. Usage: python bench_lc_chunk_components.py C B"""
import os, sys, time
import numpy as onp
C, B = int(sys.argv[1]), int(sys.argv[2])
os.environ.setdefault("LH_NP", "16")
from hyppm.lightcone import lightcone_hmc_mosaic as LH
from hyppm.lightcone import chunk_hmc_mosaic as M
from hyppm.lightcone import lightcone_mosaic as LM
import jax, jax.numpy as jnp

DT, DX = M.DT, M.DX
cosmo = M.hc.build_cosmo()
NP = LH.NP
G = M.make_global(C, M.gf.load_pk(), cosmo, nz_chunks=1, nxy_chunks=1)   # periodic C^3 box for realistic ICs
T = LM.tables(cosmo, M)
LC = LH.make_lc_chunk(C, B, cosmo, G["sched"], G["src"], T)
R, CH = LC["raw"], LC["CH"]
RR = CH["raw"]
L, n = LC["L"], LC["L"] ** 3
BOXL = L * DX
ch = min(n, 2 ** 21)
print(f"C {C} B {B} L {L} n {n/1e6:.1f}M particles, tracer {LH.TRACER_KIND}", flush=True)

eps = jax.random.normal(jax.random.PRNGKey(0), G["shape"], DT)
dL, p1, p2 = jax.jit(G["ics"])(eps)
idx = (onp.arange(L) - B) % C
win = lambda f: f[..., idx, :, :][..., :, idx, :][..., :, :, idx]
dLw = win(dL)
P1 = jnp.moveaxis(win(p1), 0, -1).reshape(-1, 3)
P2 = jnp.moveaxis(win(p2), 0, -1).reshape(-1, 3)
q, own = jnp.asarray(CH["q_host"]), jnp.asarray(CH["own_host"])
FL = jnp.zeros((NP, LC["nwin"], LC["nwin"], LC["nwin"]), DT)
# observer 150 Mpc/h outside the window corner: crossings land in the last few steps, as for a mid-distance chunk
obs = jnp.asarray([-150.0, L * DX / 2, L * DX / 2], DT)
key = jax.random.PRNGKey(777)


def bench(name, f, *a, rep=5):
    jf = jax.jit(f)
    out = jf(*a); jax.block_until_ready(out)
    t = time.time()
    for _ in range(rep):
        out = jf(*a)
    jax.block_until_ready(out)
    dt = (time.time() - t) / rep
    print(f"  {name:44s} {1e3 * dt:9.1f} ms", flush=True)
    return out, dt


# realistic end state: the full lightcone dynamics
(x, pi, st), t_dyn = bench("dynamics_lc (16 steps + select)", R["dynamics_lc"], P1, P2, FL, q, obs, rep=2)
xl, pl, Dl, tt, bb, found = st
print(f"    crossed {float(jnp.mean(found)):.3f}; brackets used {sorted(set(onp.asarray(bb).tolist()))}", flush=True)

print("per-step pieces (on the z=0 state):")
ones = jnp.ones((n, 1), DT)
dep = lambda x: M.scatter_multi_scan(x, ones, L, BOXL, ch)[0].reshape((L,) * 3)
m, t_sc = bench("TSC scatter (count)", dep, x)
spec = M.sg.fit_kernel_potential(1.8, DX)[0]
F, t_sr = bench("short-range force (potential form)", lambda m: M.sg.force_periodic_potential(m - 1.0, spec), m)
_, t_ga = bench("TSC gather, 3 channels", lambda F, x: M.gather_multi(F, x, L, BOXL, ch), F, x)
# fwin is a closure of make_lc_chunk: rebuild it the same way
FC, HCW, HF4 = LH.FC, LH.HCW, LH.HF4
s0 = FC * HCW - HF4
def fwin(w):
    fine = M.lr.prolong_lagrange(w, FC, 5)[s0:s0 + L + 2 * HF4, s0:s0 + L + 2 * HF4, s0:s0 + L + 2 * HF4]
    return (-M.lr.grad4_fine(fine, DX)[:, HF4:-HF4, HF4:-HF4, HF4:-HF4]).astype(DT)
_, t_fw = bench("long-range window (prolong + grad4)", fwin, FL[0] + 1.0)
c0 = tuple(float(v) for v in RR["consts"][NP - 1])
_, t_step = bench("one full step (acc + kick/drift)", lambda x, pi, Fw: RR["step"](x, pi, Fw, c0), x, pi, F)
_, t_acc_vjp = bench("acc VJP (backward step core)", lambda x, Fw, g: jax.vjp(RR["acc"], x, Fw)[1](g), x, F, pi)
# per-term cost of the short-range Gaussian sum
from hyppm.ic import sepconv as sc
print(f"  short-range spec: sigmas {[round(s, 2) for s in spec[0].sigmas]} halo {spec[0].halo} cells; taps per sigma "
      f"{[len(g) for g in spec[0].g_taps]}; deriv taps {len(spec[1])}", flush=True)
for gt, cd in zip(spec[0].g_taps, spec[0].c_delta):
    one = sc.FineSpec(spec[0].h, (0.0,), (cd,), (0.0,), (gt,), ((),))
    bench(f"    one term, {len(gt)} taps (on halo-{spec[0].halo} pad)",
          lambda m, o=one: sc.synthesize_fine(jnp.pad(m, spec[0].halo, mode="wrap"), o, spec[0].halo, ("delta",))["delta"], m)
    J = (len(gt) - 1) // 2
    bench(f"    one term, {len(gt)} taps (on its own halo-{J} pad)",
          lambda m, o=one, J=J: sc.synthesize_fine(jnp.pad(m, J, mode="wrap"), sc.FineSpec(o.h, o.sigmas, o.c_delta, o.c_phi, o.g_taps, o.d_taps), J, ("delta",))["delta"], m)

print("lightcone crossing:")
D0, D1_ = float(G["sched"]["all_D"][NP - 2]), float(G["sched"]["all_D"][NP - 1])
st0 = (jnp.zeros_like(x), jnp.zeros_like(pi), jnp.zeros(n, DT), jnp.zeros(n, DT), jnp.full(n, -1, jnp.int32), jnp.zeros(n, bool))
# select is a closure too: time f-evaluations directly
Dt, rt = jnp.asarray(T["D"], DT), jnp.asarray(T["r"], DT)
fev = lambda x0, x1, t: jnp.linalg.norm(x0 + (x1 - x0) * t[:, None] - obs, axis=-1) - jnp.interp(D0 + (D1_ - D0) * t, Dt, rt)
tt0 = jnp.full(n, 0.5, DT)
_, t_f = bench("one crossing f-evaluation (norm + interp)", fev, x, x, tt0)
fev2 = lambda x0, x1, t: jnp.linalg.norm(x0 + (x1 - x0) * t[:, None] - obs, axis=-1)
_, t_f2 = bench("  ... norm only (no interp)", fev2, x, x, tt0)
_, t_i = bench("  ... interp only", lambda t: jnp.interp(D0 + (D1_ - D0) * t, Dt, rt), tt0)

print("painting:")
cv = None
if LH.HEFT:
    fog = jnp.asarray(LH.HEFT_FOG, DT)
    g, t_p = bench("paint_heft forward", lambda *a: R["paint_heft"](*a), xl, pl, Dl, dLw, P1, own, obs, fog)
    gct = jax.random.normal(jax.random.PRNGKey(3), (L,) * 3, DT)
    raw = LC["raw"]
else:
    g, t_p = bench("paint (ladder) forward", R["paint"], xl, pl, Dl, dLw, own, obs, key)
    O, SA = jax.jit(R["prefix"])(dLw * (Dl / T["D1"]).reshape((L,) * 3))
    _, t_pre = bench("  ladder prefix only", R["prefix"], dLw)
    for l in M.LEVELS:
        w = jax.jit(lambda o, sa, own, l=l: RR["level_weight"](o, sa, own, l))(O[l], SA[l], own)
        wa = onp.abs(onp.asarray(w))
        print(f"    level {l}: weight>1e-6 max on {100 * float((wa > 1e-6 * wa.max()).mean()):.1f}% of particles, "
              f">1e-3 max on {100 * float((wa > 1e-3 * wa.max()).mean()):.1f}%", flush=True)
    gct = jax.random.normal(jax.random.PRNGKey(3), (L,) * 3, DT)
    _, t_pv = bench("paint_vjp (ladder)", R["paint_vjp"], xl, pl, Dl, dLw, own, obs, key, gct, rep=2)

print("whole chunk:")
_, t_cf = bench("chunk_fwd", R["chunk_fwd"], P1, P2, dLw, FL, q, own, obs, key, rep=2)
print(f"SUMMARY per chunk: dynamics_lc {t_dyn:.2f}s; 16 x (scatter {t_sc*1e3:.0f} + short {t_sr*1e3:.0f} + gather "
      f"{t_ga*1e3:.0f} + LR window {t_fw*1e3:.0f}) ms; f-eval {t_f*1e3:.0f} ms (interp {t_i*1e3:.0f})", flush=True)
