"""Memory audit of the mosaic chunk on the 2x force mesh (2026-11-04, user: "look at the memory cost of the 2x mesh, ideally we would
like to run this on a single GPU rather than chunks. What savings exist?"). Measured, not estimated: one production forward is started to
capture a chunk's REAL inputs and aborted before the chunk call (at C = 512, MF = 2 that call OOMs); then XLA's compiled memory plan
(arguments, outputs, temporaries; no execution) of every stage of the chunk:
  * accel     : one force evaluation (lattice-mesh deposit + B_k far field + fine deposit + pyramid + fine gather), and its VJP;
  * dynamics  : dynamics_lc (2LPT start + B_k precompute + the steps + crossing), forward only;
  * chunk_fwd : dynamics + PGD + HEFT painting (+ the matter deposit) -- what LC["fwd"] runs;
  * chunk_bwd : the painting VJP + back_lc (reversible adjoint) + the precompute / 2LPT VJPs;
plus what is already resident on the device when the chunk call starts (jax.live_arrays at the capture point) and the big arrays' sizes.
    LH_NCH=1 LH_NDEV=1 LH_DEVCACHE=lite LH_TRACER=heft LH_LR=lptbc CH_GHOST=8 LH_MF=2 BENCH_C=512 python mem_audit_2x.py
    -> results/mem_audit_2x_c{C}_mf{MF}.json"""
import json, os
from pathlib import Path
import numpy as onp
from hyppm.lightcone import lightcone_hmc_mosaic as LH
import jax
import jax.numpy as jnp

C, B = int(os.environ.get("BENCH_C", 512)), int(os.environ.get("BENCH_B", 32))
GiB = 2 ** 30
CAP = {}
_orig = LH.make_lc_chunk


class _Stop(Exception):
    pass


def _wrap(*a, **k):
    LC = _orig(*a, **k)

    def fwd(*args):
        CAP["args"] = args
        _dev = [x for x in jax.live_arrays() if getattr(x.sharding, "memory_kind", "device") == "device"]
        CAP["resident"] = sum(x.nbytes for x in _dev) / GiB            # GPU only (pinned-host parked arrays excluded)
        CAP["resident_pinned_host"] = sum(x.nbytes for x in jax.live_arrays()) / GiB - CAP["resident"]
        CAP["resident_top"] = sorted(((x.nbytes / GiB, tuple(x.shape), str(x.dtype)) for x in _dev), reverse=True)[:12]
        raise _Stop()
    LC["fwd"] = fwd
    CAP["LC"] = LC
    return LC


LH.make_lc_chunk = _wrap
Mdl = LH.build(C, B)
eps = jax.random.normal(jax.random.PRNGKey(0), Mdl["shape"], LH.DT)
try:
    Mdl["forward"](eps)
except _Stop:
    pass
LC, args = CAP["LC"], CAP["args"]
raw, CH = LC["raw"], LC["CH"]
MF, L, Lp = CH["MF"], CH["L"], CH["Lp"]
Lm = CH["Lm"]
one = lambda a: a[0] if hasattr(a, "shape") and getattr(a, "ndim", 0) and a.shape[0] == LH.NDEV else a
a1 = [one(a) for a in args]
HEFT = LH.TRACER_KIND == "heft"
fwd_fn = (lambda *a: raw["chunk_fwd"](*a[:8], fog=a[8], pga=a[9])) if HEFT else (lambda *a: raw["chunk_fwd"](*a[:8], pga=a[8]))


def plan(name, f, *xs, donate=()):
    try:
        ma = jax.jit(f, donate_argnums=donate).lower(*xs).compile().memory_analysis()
        r = dict(args=ma.argument_size_in_bytes / GiB, out=ma.output_size_in_bytes / GiB, temp=ma.temp_size_in_bytes / GiB,
                 alias=ma.alias_size_in_bytes / GiB)
        r["peak_est"] = r["args"] + r["out"] + r["temp"] - r["alias"]
    except Exception as e:  # noqa: BLE001
        r = dict(error=repr(e)[:300])
    print(f"[plan] {name:28s} " + (" ".join(f"{k} {v:6.2f}" for k, v in r.items()) if "error" not in r else r["error"]), flush=True)
    return r


rec = dict(C=C, B=B, MF=MF, L=L, Lp=Lp, Lm=Lm, n_particles=L ** 3, resident_at_chunk_call_gib=CAP["resident"],
           resident_pinned_host_gib=CAP["resident_pinned_host"], tag=os.environ.get("AUDIT_TAG", ""),
           resident_top=CAP["resident_top"], gpu=jax.devices()[0].device_kind, plans={})
print(f"C {C} B {B} MF {MF}: particles {L}^3 = {L ** 3 / 1e6:.0f} M, lattice mesh {Lp}^3, force mesh {Lm}^3; resident at the chunk call "
      f"{CAP['resident']:.1f} GiB on the GPU (+ {CAP['resident_pinned_host']:.1f} GiB pinned host)", flush=True)
for s_ in CAP["resident_top"][:8]:
    print("   resident", f"{s_[0]:6.2f} GiB", s_[1], s_[2], flush=True)
# sizes of the big per-chunk objects
f32 = 4
rec["sizes_gib"] = dict(particle_vec3=L ** 3 * 3 * f32 / GiB, lattice_mesh=Lp ** 3 * f32 / GiB, force_mesh=Lm ** 3 * f32 / GiB,
                        force_mesh_3ch=3 * Lm ** 3 * f32 / GiB, force_mesh_padded=(Lm + 48) ** 3 * f32 / GiB)
print("sizes (GiB):", {k: round(v, 2) for k, v in rec["sizes_gib"].items()}, flush=True)
out_shapes = jax.eval_shape(fwd_fn, *a1)
x_s, pi_s = out_shapes[2], out_shapes[3]
Bk_s = out_shapes[10] if LC["convf"] else None
rec["plans"]["chunk_fwd"] = plan("chunk_fwd", fwd_fn, *a1)
rec["plans"]["dynamics_lc"] = plan("dynamics_lc", lambda p1, p2, FL, q, obs: raw["dynamics_lc"](p1, p2, FL, q, obs), a1[0], a1[1], a1[3], a1[4], a1[6])
if LC["convf"]:
    acc = raw["convf"]["accel"]
    ng = Lp ** 3 - L ** 3
    xm = jax.ShapeDtypeStruct((L ** 3, 3), LH.DT)
    gp = jax.ShapeDtypeStruct((ng, 3), LH.DT)
    bk = jax.ShapeDtypeStruct(Bk_s.shape[1:], LH.DT)
    rec["plans"]["accel_fwd"] = plan("accel (one force eval)", acc, xm, gp, bk)
    rec["plans"]["accel_vjp"] = plan("accel VJP (incl. fwd)", lambda a, b, c, g: jax.vjp(acc, a, b, c)[1](g), xm, gp, bk, xm)
# the backward
gct = jax.ShapeDtypeStruct(out_shapes[0].shape[-3:], out_shapes[0].dtype)     # the cotangent of the combined field (one L^3)
bargs = list(a1[:4]) + [out_shapes[i] for i in range(2, 9)] + [gct] + [a1[4], a1[5], a1[6], a1[7]]
if LC["convf"]:
    bargs[3] = Bk_s
bwd_fn = (lambda *a: raw["chunk_bwd"](*a[:16], cvec=None, fog=a[16], pga=a[17])) if HEFT else (lambda *a: raw["chunk_bwd"](*a[:16], cvec=None, pga=a[16]))
extra = [a1[8], a1[9]] if HEFT else [a1[8]]
rec["plans"]["chunk_bwd"] = plan("chunk_bwd", bwd_fn, *bargs, *extra)
rec["plans"]["chunk_bwd_donated"] = plan("chunk_bwd (FL, cache, gct donated)", bwd_fn, *bargs, *extra, donate=tuple(range(3, 12)))
rec["plans"]["chunk_bwd_donated_windows"] = plan("chunk_bwd (+ windows donated)", bwd_fn, *bargs, *extra, donate=tuple(range(0, 12)))
(Path(__file__).resolve().parents[1] / "results" / f"mem_audit_2x_c{C}_mf{MF}{os.environ.get('AUDIT_TAG', '')}.json").write_text(json.dumps(rec, indent=1, default=str))
