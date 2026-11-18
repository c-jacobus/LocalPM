"""DISCO-DJ's own PM N-body at OUR configuration, matched ICs (2026-11-14, user: "how do we compare in runtime to matched DISCO-DJ?").

DISCO-DJ (List, Hahn, Floss, Winkler 2025, arXiv:2510.05206; the local checkout ~/DISCO-DJ) evolves the SAME linear field as every matched-IC
benchmark (Quijote fiducial #0's own phases, dL_quijote_512.npy, z = 0 unit growth) -- injected as its linear potential fphi (grad^2 phi = delta
through DISCO-DJ's own inverse Laplacian) -- with its native pipeline: with_lpt(2, exact_growth) -> run_nbody(BullFrog, method "pm", CIC deposit,
4th-order gradient kernel, from 2LPT at a = 0.1 to a = 1, NSTEP steps uniform in D, PM mesh MF x 512^3). Times: warm forward, and the gradient
of <c, X> w.r.t. the linear potential through LPT + N-body (DISCO-DJ's adjoint). Accuracy: the benchmark's analysis (float64 CIC + window
removal) vs Quijote on the mosaic bands, plus the absolute evolved-field check.
    python bench_discodj_matched.py MF NSTEP -> results/bench_discodj_matched_mf<MF>_n<NSTEP>.json"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp

sys.path.insert(0, str(Path.home() / "DISCO-DJ" / "src"))
from discodj import DiscoDJ  # noqa: E402

MF, NSTEP = int(sys.argv[1]), int(sys.argv[2])
REPO = Path(__file__).resolve().parents[1]
OUT0 = Path("/pscratch/sd/c/cjacobus/hyppm_runs/bench_codes")
META = json.load(open("/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/0/meta.json"))
COSMO = dict(Omega_c=META["Omega_m"] - META["Omega_b"], Omega_b=META["Omega_b"], h=META["h"], n_s=META["n_s"], sigma8=META["sigma_8"])
RES, BOX, A0 = int(os.environ.get("BENCH_RES", 512)), 1000.0, 0.1   # BENCH_RES=256 (2026-11-15): timing + positions only
R256 = Path("/pscratch/sd/c/cjacobus/hyppm_runs/diffpm_ideas/res256")

dj = DiscoDJ(dim=3, res=RES, boxsize=BOX, cosmo=COSMO).with_timetables().with_linear_ps().with_ics(seed=0)
dL = jnp.asarray(onp.load(OUT0 / "dL_quijote_512.npy" if RES == 512 else R256 / f"dL_{RES}.npy"), dj.dtype)
fphi = jnp.fft.rfftn(dj.get_phi_from_delta(dL))
assert fphi.shape == dj._ics["fphi"].shape, (fphi.shape, dj._ics["fphi"].shape)
print(f"[djbench] dL std {float(dL.std()):.4f}; DISCO-DJ's own random ICs' potential rms {float(jnp.std(dj._ics['fphi'])):.3e} vs ours "
      f"{float(jnp.std(fphi)):.3e} (same normalisation -> same order)", flush=True)
del dL


def fwd(fp):
    d = dj
    d._ics = dict(d._ics, fphi=fp)
    d = d.with_lpt(n_order=2, exact_growth=True)
    X, P, _ = d.run_nbody(a_ini=A0, a_end=1.0, n_steps=NSTEP, time_var="D", stepper="bullfrog", method="pm", res_pm=RES * MF,
                          worder=2, grad_kernel_order=4, deconvolve=False, nlpt_order_ics=2, exact_growth=True)
    return X


f = jax.jit(fwd)
t = time.time(); X = jax.block_until_ready(f(fphi)); t_first = time.time() - t
tw = []
for _ in range(2):
    t = time.time(); X = jax.block_until_ready(f(fphi)); tw.append(time.time() - t)
print(f"[djbench] MF {MF} NSTEP {NSTEP}: forward first {t_first:.1f} s, warm {min(tw):.2f} s", flush=True)
pos = onp.asarray(X, onp.float64).reshape(-1, 3)
del X
rec = dict(code="DISCO-DJ (local checkout)", mesh=f"{MF}x ({RES * MF}^3)", nstep=NSTEP, a_ini=A0, integrator="BullFrog", deposit="CIC",
           grad_kernel_order=4, t_forward_first=t_first, t_forward=min(tw), gpu=jax.devices()[0].device_kind)
ct = jax.random.normal(jax.random.PRNGKey(1), (RES, RES, RES, 3), dj.dtype) * 1e-3     # run_nbody returns positions as (res, res, res, 3)
g = jax.jit(lambda fp, c: jax.vjp(fwd, fp)[1](c)[0])
try:
    jax.block_until_ready(g(fphi, ct))
    t = time.time(); jax.block_until_ready(g(fphi, ct)); rec["t_grad"] = time.time() - t
except Exception as e:                                       # noqa: BLE001  (report, do not fake)
    rec["t_grad"] = None; rec["grad_error"] = f"{type(e).__name__}: {str(e)[:300]}"
print(f"[djbench] gradient (fwd + adjoint): {rec.get('t_grad')} {rec.get('grad_error', '')}", flush=True)
jax.clear_caches()
if RES != 512:                                               # the 512^3 analysis module does not apply: keep the particles, analyse on the host
    onp.save(R256 / f"pos_discodj_mf{MF}_n{NSTEP}_r{RES}.npy", onp.mod(pos, BOX).astype(onp.float32))
    (REPO / "results" / f"bench_discodj_matched_mf{MF}_n{NSTEP}_r{RES}.json").write_text(json.dumps(rec, indent=1))
    sys.exit(0)
sys.argv = ["x"]
import bench_mosaic_codes as BM  # noqa: E402  (the shared analysis + bands)
delta = BM.analysis_delta(onp.mod(pos, BOX))
d = delta.astype(onp.float64); s = d.std()
rec["evolved"] = dict(sigma=float(s), skew=float(((d - d.mean()) ** 3).mean() / s ** 3), max=float(d.max()), frac_gt_10=float((d > 10).mean()))
print(f"[djbench] evolved field: sigma {s:.3f} skew {rec['evolved']['skew']:+.1f} max {d.max():.0f} frac>10 {rec['evolved']['frac_gt_10']:.4f}", flush=True)
rec["vs_quijote"] = BM.bands(delta, onp.load(BM.TRUTH))
print("[djbench] vs Quijote: " + "  ".join(f"{b['k_lo']:.2f}-{b['k_hi']:.2f} {100 * b['P_ratio_minus_1']:+.2f}% {b['one_minus_r']:.1e}"
                                           for b in rec["vs_quijote"][3:9]), flush=True)
(REPO / "results" / f"bench_discodj_matched_mf{MF}_n{NSTEP}.json").write_text(json.dumps(rec, indent=1))
