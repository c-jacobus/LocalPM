"""Mass deposition in the inference model, measured (2026-10-27, user: "look into the phase-sheet tessellation ... compare to CIC or TSC,
can we make it faster in an inference context?"). One C = 256 chunk's particle load (L^3 = 304^3 lattice-ordered particles, smooth
displacements of a few Mpc/h, the open 320^3 mesh), float32, compiled, best of 5:
  * today's deposits: CIC / TSC `scatter_multi_scan` (chunked lax.scan), and their VJPs wrt positions;
  * the phase-sheet / tetrahedral deposit of the closed tessellation line (archive/investigations/tessellation_deposit.py, n_q = 1);
  * CIC scatter formulations: one unchunked scatter-add, jax.ops.segment_sum, sort + sorted segment_sum.
Values of every CIC variant are checked against today's CIC.     python bench_deposit_methods.py -> results/bench_deposit_methods.json
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp

from hyppm import paint_gather as PG

REPO = Path(__file__).resolve().parents[1]
L, NM = int(os.environ.get("BD_L", 304)), int(os.environ.get("BD_MESH", 320))
DX = 1000.0 / 512
BOX = NM * DX
n = L ** 3
rec = dict(L=L, mesh=NM, n=n)


def t(name, f, *a, reps=5):
    jf = jax.jit(f)
    o = jf(*a); jax.block_until_ready(o)
    b = 1e9
    for _ in range(reps):
        t0 = time.time(); o = jf(*a); jax.block_until_ready(o); b = min(b, time.time() - t0)
    try:
        temp = jf.lower(*a).compile().memory_analysis().temp_size_in_bytes / 2 ** 30
    except Exception:
        temp = float("nan")
    rec[name] = dict(ms=b * 1e3, temp_gib=temp)
    print(f"  {name:58s} {b * 1e3:8.2f} ms   temp {temp:5.2f} GiB", flush=True)
    return o


# lattice-ordered particles with a smooth, physical-amplitude displacement (sum of a few long-wave modes, ~3 Mpc/h rms)
ax = onp.arange(L, dtype=onp.float32) * DX + 8 * DX
Q = onp.stack(onp.meshgrid(ax, ax, ax, indexing="ij"), -1)
rng = onp.random.default_rng(0)
disp = onp.zeros_like(Q)
for _ in range(6):
    kv = rng.normal(size=3) * 2 * onp.pi / (40.0)
    amp = rng.normal(size=3).astype(onp.float32) * 1.5
    disp += amp * onp.sin(Q @ kv.astype(onp.float32) + rng.uniform(0, 6.28))[..., None]
Xg = jnp.asarray(Q + disp, jnp.float32)                    # (L, L, L, 3) Lagrangian-indexed (the tessellation input)
X = Xg.reshape(-1, 3)
W1 = jnp.ones((n, 1), jnp.float32)
ch = PG._chunk_step(n, 2 ** 21)
print(f"particles {L}^3 = {n / 1e6:.1f} M on a {NM}^3 mesh (dx {DX:.3f}); displacement rms {float(onp.sqrt((disp ** 2).mean())):.2f} Mpc/h", flush=True)

print("today's deposits:", flush=True)
ref = t("CIC scatter_multi_scan (production)", lambda x: PG.scatter_multi_scan(x, W1, NM, BOX, ch, 2), X)
t("TSC scatter_multi_scan", lambda x: PG.scatter_multi_scan(x, W1, NM, BOX, ch, 3), X)
gm = jax.random.normal(jax.random.PRNGKey(1), (1, NM, NM, NM), jnp.float32)
t("CIC deposit VJP wrt positions (block gather)", lambda x, g: jax.vjp(lambda y: PG.scatter_multi_scan(y, W1, NM, BOX, ch, 2), x)[1](g)[0], X, gm)
t("TSC deposit VJP wrt positions (block gather)", lambda x, g: jax.vjp(lambda y: PG.scatter_multi_scan(y, W1, NM, BOX, ch, 3), x)[1](g)[0], X, gm)

print("phase-sheet / tetrahedral deposit (closed tessellation line):", flush=True)
sys.path.insert(0, str(REPO / "archive" / "investigations"))
try:
    import tessellation_deposit as TD
    rho_t = t("tessellation deposit n_q = 1 (archived)", lambda xg: TD.tessellation_deposit(xg, BOX, NM, 1), Xg, reps=3)
    rec["tess_mass_ratio"] = float(jnp.sum(rho_t) / jnp.sum(ref))
except Exception as e:
    print("   tessellation deposit failed:", repr(e)[:300], flush=True)

print("CIC scatter formulations (values vs production):", flush=True)


def cic_taps(x):
    d, W, flat = PG._stencil_o(x, NM, BOX, 2)
    return PG._outer(W).reshape(-1), flat.reshape(-1)


def v_unchunked(x):
    w, f = cic_taps(x)
    return jnp.zeros(NM ** 3, jnp.float32).at[f].add(w)


def v_segsum(x):
    w, f = cic_taps(x)
    return jax.ops.segment_sum(w, f, num_segments=NM ** 3)


def v_sorted(x):
    w, f = cic_taps(x)
    o = jnp.argsort(f)
    return jax.ops.segment_sum(w[o], f[o], num_segments=NM ** 3, indices_are_sorted=True)


refl = ref.reshape(-1)
for name, f in (("one unchunked scatter-add", v_unchunked), ("jax.ops.segment_sum", v_segsum),
                ("argsort + sorted segment_sum", v_sorted)):
    try:
        o = t(f"CIC {name}", f, X)
        rel = float(jnp.max(jnp.abs(o - refl)) / jnp.max(jnp.abs(refl)))
        rec[f"CIC {name}"]["max_rel_vs_production"] = rel
        print(f"      max rel vs production {rel:.1e}", flush=True)
    except Exception as e:
        print(f"   {name} failed:", repr(e)[:300], flush=True)
(REPO / "results" / "bench_deposit_methods.json").write_text(json.dumps(rec, indent=1))
