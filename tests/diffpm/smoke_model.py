"""Compile-and-run smoke test of diffpm.Model (2026-11-16: "build rest of functions and smoke test compilation").

One configuration per process (the engine is configured at import):
    python tests/diffpm/smoke_model.py one '<json of Config overrides>' <tag>
runs build -> forward (twice: compile, warm) -> vjp (twice), checks every output is finite and non-trivial, prints one JSON line.

    python tests/diffpm/smoke_model.py matrix [C]
runs the v1 matrix as subprocesses (512 and 256 per Gpc/h x 1x / 2x mesh x tracer none / heft / s3 x with / without the IC stage,
small tiles) and writes results/smoke_diffpm_model.json. A configuration that fails is REPORTED with its error, not skipped."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def one(over, tag):
    import numpy as np
    import diffpm
    cfg = diffpm.Config(**over)
    t0 = time.time()
    m = diffpm.Model(cfg)
    import jax
    rec = dict(tag=tag, config=over, shape=list(m.shape), t_build=time.time() - t0)
    eps = m.noise(0)
    ic = None
    if not cfg.with_ics:
        t = time.time(); ic = m.ic_stage(eps); jax.block_until_ready(ic); rec["t_ic_stage_first"] = time.time() - t
        t = time.time(); ic = m.ic_stage(eps); jax.block_until_ready(ic); rec["t_ic_stage"] = time.time() - t
    tf, tg = [], []
    for _ in range(2):
        t = time.time()
        out, mat, cache = m.forward(eps, keep=True, ic=ic)
        jax.block_until_ready((out, mat)); tf.append(time.time() - t)
        ct = jax.random.normal(jax.random.PRNGKey(1), out.shape if out.ndim == 3 else out.shape[-3:], out.dtype) * 1e-3
        t = time.time()
        g = m.vjp(eps, ct, cache)
        jax.block_until_ready(g); tg.append(time.time() - t)
        del cache
    first = out if out.ndim == 3 else out[0]
    f = np.asarray(first, np.float64); mm = np.asarray(mat, np.float64)
    rec.update(t_forward_first=tf[0], t_forward=tf[1], t_vjp_first=tg[0], t_vjp=tg[1], out_shape=list(out.shape),
               out_finite=bool(np.isfinite(np.asarray(out)).all()), matter_mean=float(mm.mean()), matter_sigma_over_mean=float(mm.std() / mm.mean()),
               matter_max_over_mean=float(mm.max() / mm.mean()), out_std=float(f.std()))
    if isinstance(g, dict):
        w = g["windows"][0]
        rec.update(vjp_kind="IC window cotangents", vjp_shapes=[list(np.shape(a)) for a in w],
                   vjp_finite=bool(all(np.isfinite(np.asarray(a)).all() for a in w)), vjp_rms=float(np.sqrt(np.mean(np.asarray(w[0], np.float64) ** 2))))
    else:
        ga = np.asarray(g, np.float64)
        rec.update(vjp_kind="noise gradient", vjp_shapes=[list(ga.shape)], vjp_finite=bool(np.isfinite(ga).all()), vjp_rms=float(np.sqrt(np.mean(ga ** 2))))
    peak = [(d.memory_stats() or {}).get("peak_bytes_in_use", 0) / 2 ** 30 for d in jax.local_devices()]
    rec["gpu_peak_gib"] = max(peak) if any(peak) else None
    rec["ok"] = bool(rec["out_finite"] and rec["vjp_finite"] and rec["vjp_rms"] > 0 and rec["matter_sigma_over_mean"] > 0.1
                     and abs(rec["matter_mean"] - 1.0) < 0.05)
    print("SMOKE " + json.dumps(rec), flush=True)


def matrix(C):
    f_out = REPO / "results" / "smoke_diffpm_model.json"
    out = json.loads(f_out.read_text()) if f_out.exists() and os.environ.get("SMOKE_RESUME", "1") == "1" else {}   # resume: keep what is done
    cases = []
    for n in (512, 256, 128):                              # 128 per Gpc/h since 2026-11-17 (its BAO level; buffer / ghost floored at 8 cells)
        for mf in (1, 2):
            for tr in ("none", "heft", "s3"):
                for wi in (True, False):
                    if tr != "none" and not wi:
                        continue                                   # the without-IC path is tracer-independent: once per (tier, mesh)
                    cases.append(dict(n_per_gpc=n, core=C, mesh_factor=mf, tracer=tr, with_ics=wi, allocator="bfc"))
    for c in cases:
        tag = f"n{c['n_per_gpc']}_c{C}_mf{c['mesh_factor']}_{c['tracer']}_{'ic' if c['with_ics'] else 'noic'}"
        if tag in out and "t_forward" in out[tag]:
            print(f"[smoke] {tag:34s} (done earlier: {'ok' if out[tag].get('ok') else 'FAIL'})", flush=True)
            continue
        t = time.time()
        p = subprocess.run([sys.executable, __file__, "one", json.dumps(c), tag], capture_output=True, text=True, cwd=str(REPO / "investigations"))
        line = [l for l in p.stdout.splitlines() if l.startswith("SMOKE ")]
        if line:
            out[tag] = json.loads(line[-1][6:])
        else:
            err = [l for l in (p.stderr + p.stdout).splitlines() if ("Error" in l or "error" in l or "assert" in l.lower()) and "cuInit" not in l and "slow_operation" not in l]
            out[tag] = dict(tag=tag, config=c, ok=False, error=(err[-1][:400] if err else f"exit {p.returncode}, no SMOKE line"))
        r = out[tag]
        print(f"[smoke] {tag:34s} {'ok  ' if r.get('ok') else 'FAIL'} " + (f"fwd {r['t_forward']:.2f} s vjp {r['t_vjp']:.2f} s peak {r.get('gpu_peak_gib')} GiB "
              f"(first calls {r['t_forward_first']:.0f} / {r['t_vjp_first']:.0f} s, build {r['t_build']:.0f} s)" if "t_forward" in r else r.get("error", "")) + f"  [{time.time() - t:.0f} s]", flush=True)
        (REPO / "results" / "smoke_diffpm_model.json").write_text(json.dumps(out, indent=1))
    n_ok = sum(1 for r in out.values() if r.get("ok"))
    print(f"[smoke] {n_ok} / {len(out)} configurations ok", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "one":
        one(json.loads(sys.argv[2]), sys.argv[3])
    else:
        matrix(int(sys.argv[2]) if len(sys.argv) > 2 else 64)
