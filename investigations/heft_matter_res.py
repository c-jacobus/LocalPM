"""REALISTIC_HALO_MODEL.md 7.46: does the production forward's decorrelation from the Abacus matter (7.45: r = 0.974 at
k 0.28, 0.918 at 0.45) shrink at 2x resolution? The snapshot production forward of the Abacus TRUE ICs at grid spacing
dx = 1000 / (512 F) (CH_DX), FFT IC path (LH_IC=fft; the FFT-free fits exist only for F = 1), chunks C = 128 F with buffer
B = 32 F (same Mpc/h geometry: the 3x3x3 cube run, 750 Mpc/h). F = 1 with the FFT path is the CONTROL (same IC path as F = 2).
True ICs: the true delta_L in the model frame saved by the 1x `stoch` run (snapshot_post_<TAG>/truefwd_fields.npz, `dL`),
Fourier zero-padded to the finer grid for F = 2 (no new modes above the old Nyquist: this tests the DYNAMICS' resolution),
inverted to the driver's white noise through the IC map's measured per-|k| transfer (round trip logged). Then the
real-space matter vs the Abacus truth cube on the 3.906 voxels: per axis a centred top-hat-like window of 2F nodes
((1/4, 1/2, 1/4) at F = 1, (1/8, 1/4, 1/4, 1/4, 1/8) at F = 2), r(k) = P_ft / sqrt(P_ff P_tt) with P_tt from the truth's
two half-samples.
    env (snap_env_3x3x3 + HEFT tracer) HX_F=1|2 HX_TAG=lrg_held02_tsc CH_PM_ORDER=3 python heft_matter_res.py LABEL
        -> results/heft_matter_res_<LABEL>.json, $PSCRATCH/hyppm_runs/heft_matter_res_<LABEL>.npy (matter, float32)"""
import json, os, sys, time
from pathlib import Path
import numpy as onp

F = int(os.environ.get("HX_F", 1))
os.environ["LH_IC"] = "fft"
os.environ["CH_DX"] = repr(1000.0 / (512 * F))
import jax
jax.config.update("jax_enable_x64", True)
from hyppm.lightcone import snapshot_overrides as SO
SO.apply()
from hyppm.lightcone import lightcone_hmc_mosaic as LH
from hyppm.lightcone import chunk_hmc_mosaic as M
from hyppm.ic import fftfree_ic_chunked as FIC
from hyppm.lightcone import shard as SH

RUNS = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); RES = Path(__file__).resolve().parents[1] / "results"
lab = sys.argv[1]; tag = os.environ.get("HX_TAG", "lrg_held02_tsc")
log = lambda *a: print(*a, flush=True)
t0 = time.time()
assert abs(M.DX - 1000.0 / (512 * F)) < 1e-12, (M.DX, F)
C, B = 128 * F, 32 * F
shape = (LH.NCH * C, LH.NCH * C, LH.NZA * C)
log(f"[res] F {F}: dx {M.DX:.5f} Mpc/h, C {C}, B {B}, grid {shape}, PM order {M.PM_ORDER}, IC {os.environ['LH_IC']}")
Mdl = LH.build(C, B, 0, frame=None)                      # the global frame: the slab frame is FFT-free-only (sharded)
jax.config.update("jax_default_device", jax.local_devices(backend="cpu")[0])
DX = M.DX
# ---- the true delta_L on this grid
dt1 = onp.load(RUNS / f"snapshot_post_{tag}" / "truefwd_fields.npz")["dL"].astype(onp.float64)
if F == 1:
    dt = dt1
else:
    n1 = dt1.shape[0]; n2 = n1 * F
    A1 = onp.fft.rfftn(dt1)
    A2 = onp.zeros((n2, n2, n2 // 2 + 1), complex)
    h = n1 // 2
    for sx, dx_ in ((slice(0, h), slice(0, h)), (slice(n1 - h + 1, n1), slice(n2 - h + 1, n2))):
        for sy, dy_ in ((slice(0, h), slice(0, h)), (slice(n1 - h + 1, n1), slice(n2 - h + 1, n2))):
            A2[dx_, dy_, :h] = A1[sx, sy, :h]                  # Nyquist planes of the coarse grid dropped
    dt = onp.fft.irfftn(A2 * F ** 3, s=(n2,) * 3); del A1, A2
log(f"[res] true delta_L on the grid: std {dt.std():.4f} (1x {dt1.std():.4f})  ({time.time() - t0:.0f}s)")
# ---- the IC map's per-|k| transfer (two probes), and the inversion
k1 = 2 * onp.pi * onp.fft.fftfreq(shape[0], DX); k3 = 2 * onp.pi * onp.fft.rfftfreq(shape[2], DX)
km = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2)
eb = onp.geomspace(km[km > 0].min() * 0.999, km.max() * 1.001, 80); ib = onp.clip(onp.digitize(km, eb) - 1, 0, 78)
num = onp.zeros(79); den = onp.zeros(79)
for sd in (11, 12):
    e = onp.random.default_rng(sd).standard_normal(shape).astype(onp.float32)
    d = onp.asarray(Mdl["ics"](e)[0], onp.float64)
    Eh, Dh = onp.fft.rfftn(e), onp.fft.rfftn(d)
    num += onp.bincount(ib.ravel(), (Dh * Eh.conj()).real.ravel(), 79); den += onp.bincount(ib.ravel(), (onp.abs(Eh) ** 2).ravel(), 79)
    del e, d, Eh, Dh
Kk = onp.interp(km, onp.sqrt(eb[1:] * eb[:-1]), num / onp.maximum(den, 1e-30))
et = onp.fft.irfftn(onp.where(km > 0, onp.fft.rfftn(dt) / onp.where(Kk > 0, Kk, 1.0), 0.0), s=shape).astype(onp.float32)
d_back = onp.asarray(Mdl["ics"](et)[0], onp.float64)
rt = float(onp.corrcoef(d_back.ravel(), dt.ravel())[0, 1])
log(f"[res] IC round trip corr {rt:.5f}, std ratio {d_back.std() / dt.std():.4f}  ({time.time() - t0:.0f}s)")
del d_back
# ---- the forward
out = Mdl["forward"](et, channels=True)
m = onp.asarray(out[1], onp.float64); del out
dm = m / m.mean() - 1
sk = float(((dm - dm.mean()) ** 3).mean() / dm.std() ** 3)
log(f"[res] evolved real-space matter: sigma {dm.std():.3f} skew {sk:+.2f} max {dm.max():.1f}  ({time.time() - t0:.0f}s)")
onp.save(RUNS / f"heft_matter_res_{lab}.npy", dm.astype(onp.float32))
# ---- r(k) vs the Abacus truth cube (3.906 voxels)
M0 = 64 * F
w = onp.array([0.25, 0.5, 0.25]) if F == 1 else onp.array([0.125, 0.25, 0.25, 0.25, 0.125])


def coarse(f):
    def ax(a, axis):
        idx = M0 + 2 * F * onp.arange(128)
        return sum(wi * onp.take(a, (idx + o) % a.shape[axis], axis=axis) for o, wi in enumerate(w))
    return ax(ax(ax(f, 0), 1), 2)


fc = coarse(dm)
T = onp.load(RUNS / "abacus_lrg_cube_map" / "truth_cube.npz")
tr1, tr2 = (T[k].transpose(0, 2, 1).astype(onp.float64) for k in ("h1", "h2"))
DXC = 2000.0 / 512
edges = onp.array([0.013, 0.03, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8])
kk = [2 * onp.pi * onp.fft.fftfreq(128, DXC)] * 2 + [2 * onp.pi * onp.fft.rfftfreq(128, DXC)]
kq = onp.sqrt(kk[0][:, None, None] ** 2 + kk[1][None, :, None] ** 2 + kk[2][None, None, :] ** 2)
wH = onp.full(kq.shape, 2.0); wH[..., 0] = 1; wH[..., -1] = 1
idx = onp.digitize(kq, edges) - 1; ok = (idx >= 0) & (idx < len(edges) - 1)
nm = onp.bincount(idx[ok], wH[ok], len(edges) - 1)
kc = onp.bincount(idx[ok], (wH * kq)[ok], len(edges) - 1) / onp.maximum(nm, 1)
P = lambda A, Bf: onp.bincount(idx[ok], (wH * (A * onp.conj(Bf)).real)[ok], len(edges) - 1)
T1, T2, Fm = onp.fft.rfftn(tr1), onp.fft.rfftn(tr2), onp.fft.rfftn(fc)
Ptt = P(T1, T2); Pff = P(Fm, Fm); Pft = 0.5 * (P(Fm, T1) + P(Fm, T2))
r = Pft / onp.sqrt(Pff * Ptt)
log("[res] k    " + " ".join(f"{x:6.3f}" for x in kc))
log("[res] r    " + " ".join(f"{x:6.3f}" for x in r))
log("[res] 1-r2 " + " ".join(f"{x:6.3f}" for x in 1 - r ** 2))
(RES / f"heft_matter_res_{lab}.json").write_text(json.dumps(dict(
    label=lab, F=F, dx=DX, shape=list(shape), pm_order=M.PM_ORDER, ic="fft", ic_roundtrip=rt, sigma=float(dm.std()), skew=sk,
    k=kc.tolist(), r=r.tolist(), one_minus_r2=(1 - r ** 2).tolist(), T_cross=(Pft / Ptt).tolist()), indent=1))
log(f"[res] -> {RES / f'heft_matter_res_{lab}.json'}  ({time.time() - t0:.0f}s)")
