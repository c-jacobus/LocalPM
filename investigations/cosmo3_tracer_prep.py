"""A dense LINEAR-LAGRANGIAN-BIAS TRACER cut from an N-body simulation's own particles (SAMPLING_RESULTS 9.183; user 2026-12-03): each particle of
Abacus small c000 ph<box> (z = 0.2 subsample A, positions + PIDs) is kept with probability ~ 1 + b delta_L(q), q its Lagrangian lattice site (from the PID),
delta_L the MODEL's own smoothed linear field (HEFT channel 1: growth of the end epoch, Gaussian smoothing default_rs(dx)) built from the box's true
whitened phases at the true cosmology. So the bias model is exact by construction, the noise is Poisson by construction, and what is left between data
and model is the forward's displacement error.

    source cosmo3_jh128_env.sh; source cosmo3_jh_tracer_env.sh; python cosmo3_tracer_prep.py 3000 [3001 ...]
    -> $R/cosmo3_sbi_tr128/sim_0<box>.npz (d = mean-1 tracer field on 128^3 / 500 Mpc/h, p, s8, n_tracer), strue_0<box>.npy, results/cosmo3_tracer_prep_<box>.json

ABSOLUTE checks printed: the PID lattice -> position displacement rms (a wrong lattice convention gives ~ BOX / sqrt(12) per axis); tracer count; the
kept fraction's weight range; P_data / P_model, r and the residual power per k band against the shot noise 1 / n (forward at the true phases with the same b).
"""
import glob, json, os, sys, time
from pathlib import Path
import numpy as onp
BOXES = sys.argv[1:] or ["3000"]; sys.argv = [sys.argv[0], "none"]
import jax.numpy as jnp                                # noqa: E402
import cosmo3_sbi_score as S                           # noqa: E402
from hyppm.tracer import heft_local as HL              # noqa: E402
from hyppm.tracer import halo_surrogate as hs          # noqa: E402
from abacusnbody.data.read_abacus import read_asdf     # noqa: E402
from abacusnbody.data.bitpacked import unpack_pids     # noqa: E402
M = S.M; n = M.RES; BOX = M.BOX; NH = 256; R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); OUT = R / ("cosmo3_sbi_tr128" + os.environ.get("TR_TAG", "")); OUT.mkdir(exist_ok=True); D0 = R / "cosmo3_sbi_dm128"
B = float(os.environ.get("TR_B", 0.5)); NBAR = float(os.environ.get("TR_NBAR", 0.05)); NT = NBAR * BOX ** 3; p = onp.asarray(S.P0, float).copy(); p[3:] = 0.0; p[3] = B; assert n == 128 and BOX == 500.0
t0 = time.time(); log = lambda m: print(f"[trprep] {m}  ({time.time() - t0:.0f}s)", flush=True)


def cic_dep(pos, m, w=None):
    g = pos / (BOX / m); i0 = onp.floor(g).astype(onp.int64); f = g - i0; out = onp.zeros(m ** 3)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                wt = onp.abs(1 - dx - f[:, 0]) * onp.abs(1 - dy - f[:, 1]) * onp.abs(1 - dz - f[:, 2]); idx = (((i0[:, 0] + dx) % m) * m + (i0[:, 1] + dy) % m) * m + (i0[:, 2] + dz) % m
                out += onp.bincount(idx, wt if w is None else wt * w, m ** 3)
    return out.reshape(m, m, m)


def win(m):
    a1 = 2 * onp.pi * onp.fft.fftfreq(m, BOX / m); a3 = 2 * onp.pi * onp.fft.rfftfreq(m, BOX / m); sc = lambda k: onp.sinc(k * BOX / m / 2 / onp.pi) ** 2; return sc(a1)[:, None, None] * sc(a1)[None, :, None] * sc(a3)[None, None, :]


def trunc(Fh, scale):
    h = n // 2; idx = onp.r_[0:h, NH - h + 1:NH]; out = onp.zeros((n, n, h + 1), complex); dst = onp.r_[0:h, h + 1:n]; out[onp.ix_(dst, dst, onp.arange(h))] = Fh[onp.ix_(idx, idx, onp.arange(h))]; return out * scale


def to128(da):
    da = da / da.mean(); return 1.0 + onp.fft.irfftn(trunc(onp.fft.rfftn(da - 1.0) / win(NH), (n / NH) ** 3) * win(n), s=(n,) * 3)


Sv, vf, tb = S.T3.pack(jnp.asarray(p[:3])); s8 = float(S.T3.jit_s8(jnp.asarray(p[:3]))); gz = float(tb["ini"][3]) if M.A_END != 1.0 else 1.0
for b in BOXES:
    s = onp.load(D0 / f"strue_0{b}.npy").astype(onp.float64); dL = onp.asarray(jnp.fft.irfftn(jnp.fft.rfftn(jnp.asarray(s)) * Sv, s=M.SHAPE)) * gz
    ds = onp.asarray(hs.smooth_to_sigma(jnp.asarray(dL), HL.default_rs(M.DX) if M.HEFT_RS is None else M.HEFT_RS, M.DX))
    log(f"box {b}: model delta_L at the end epoch (growth {gz:.4f}): sigma {dL.std():.4f}; smoothed (the bias operator) sigma {ds.std():.4f} min {ds.min():.2f} max {ds.max():.2f}; sigma_8 {s8:.4f}")
    base = Path(f"/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/small/AbacusSummit_small_c000_ph{b}/halos/z0.200"); pos, lag = [], []; ppd = None
    for sub in ("halo", "field"):
        for fr, fp in zip(sorted((base / f"{sub}_rv_A").glob("*.asdf")), sorted((base / f"{sub}_pid_A").glob("*.asdf"))):
            pos.append(onp.asarray(read_asdf(str(fr), load=["pos"], verbose=False)["pos"], onp.float32)); t = read_asdf(str(fp), load=["pid"], verbose=False); ppd = int(round(float(t.meta["ppd"])))
            lag.append(unpack_pids(onp.asarray(t["pid"]), box=BOX, ppd=ppd, lagr_idx=True)["lagr_idx"].astype(onp.int16))
    pos = (onp.concatenate(pos).astype(onp.float64) + 0.5 * BOX) % BOX; lag = onp.concatenate(lag).astype(onp.int64); N = len(pos); assert len(lag) == N
    best = None                                        # the lattice convention: q = (idx + off) * BOX / ppd (+ the same half-box shift as the positions, or none)
    for sh in (0.0, 0.5 * BOX):
        for off in (0.0, 0.5):
            q = ((lag[:1000000] + off) * (BOX / ppd) + sh) % BOX; dq = pos[:1000000] - q; dq -= BOX * onp.round(dq / BOX); rms = float(onp.sqrt((dq ** 2).sum(1).mean()))
            if best is None or rms < best[0]:
                best = (rms, sh, off)
    rms, sh, off = best; q = ((lag + off) * (BOX / ppd) + sh) % BOX; log(f"box {b}: {N} particles (ppd {ppd}); Lagrangian convention shift {sh} offset {off}: rms |x - q| {rms:.2f} Mpc/h (a wrong convention: ~{BOX / 2:.0f})")
    assert rms < 30.0, "the PID lattice does not map to the particles' positions"
    gi = onp.floor(q / M.DX + 0.5).astype(onp.int64) % n; w = 1.0 + B * ds[gi[:, 0], gi[:, 1], gi[:, 2]]; wneg = float((w < 0).mean()); w = onp.maximum(w, 0.0)   # the model's lattice sites are at integer cells: nearest site
    pk = NT * w / w.sum(); assert pk.max() < 1.0, pk.max(); keep = onp.random.default_rng(int(b) + 77).random(N) < pk; nk = int(keep.sum())
    log(f"box {b}: weights 1 + {B} delta_L(q): mean {w.mean():.4f} sd {w.std():.4f} negative (clipped) fraction {wneg:.2e}; kept {nk} tracers (target {NT:.4g}; n = {nk / BOX ** 3:.4f})")
    d = to128(cic_dep(pos[keep], NH)); dd = to128(cic_dep(pos, NH, w))          # the Poisson tracer, and its dense limit (every particle, weighted)
    G = S.GCH(jnp.asarray(s), Sv, vf * 0.0, dict(tb, vir_alpha=0.0)); Gf, dfix = S.SPF(G, jnp.zeros(M.SHAPE)); m = onp.asarray(-dfix + jnp.tensordot(jnp.asarray(p[3:3 + Gf.shape[0]]), Gf, 1)); m = m / m.mean()
    st = lambda x: (float(x.std()), float(((x - x.mean()) ** 3).mean() / x.std() ** 3), float(x.max()))
    log(f"box {b} ABSOLUTE: tracer field mean {d.mean():.5f} sigma {st(d)[0]:.4f} skew {st(d)[1]:.2f} max {st(d)[2]:.1f} | dense limit sigma {st(dd)[0]:.4f} skew {st(dd)[1]:.2f} | forward at the true phases, b = {B}: sigma {st(m)[0]:.4f} skew {st(m)[1]:.2f} max {st(m)[2]:.1f}")
    ed = onp.array([0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4]); k1 = 2 * onp.pi * onp.fft.fftfreq(n, BOX / n); k3 = 2 * onp.pi * onp.fft.rfftfreq(n, BOX / n); KM = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2)
    W = onp.full(KM.shape, 2.0); W[..., 0] = 1; W[..., -1] = 1; ok = (KM > 0) & (KM <= ed[-1]); IB = onp.digitize(KM, ed) - 1; nb = len(ed) - 1; band = lambda x: onp.bincount(IB[ok], (W * x)[ok], nb) / onp.bincount(IB[ok], W[ok], nb); nrm = BOX ** 3 / n ** 6
    Fm = onp.fft.rfftn(m - 1); rec = {}
    for nm, x in (("tracer", d), ("dense", dd)):
        Fd = onp.fft.rfftn(x - 1); pd, pm, pr = band(onp.abs(Fd) ** 2) * nrm, band(onp.abs(Fm) ** 2) * nrm, band(onp.abs(Fd - Fm) ** 2) * nrm; r = band((Fd * onp.conj(Fm)).real) * nrm / onp.sqrt(pd * pm)
        log(f"box {b} {nm}: k bands {ed}\n    P_data {onp.round(pd, 1)}\n    P_data / P_model {onp.round(pd / pm, 4)}\n    r {onp.round(r, 5)}\n    residual power (Mpc/h)^3 {onp.round(pr, 2)}  (shot noise 1 / n = {BOX ** 3 / nk:.2f} for the tracer; 0 for the dense limit: that row is the model error)")
        rec[nm] = dict(P_data=pd.tolist(), ratio=(pd / pm).tolist(), r=r.tolist(), P_res=pr.tolist())
    onp.savez(OUT / f"sim_0{b}.npz", d=d.astype(onp.float32), p=p, s8=s8, n_tracer=nk); onp.savez(OUT / f"dense_0{b}.npz", d=dd.astype(onp.float32), p=p, s8=s8); onp.save(OUT / f"strue_0{b}.npy", s.astype(onp.float32))
    (Path(__file__).resolve().parents[1] / "results" / f"cosmo3_tracer_prep{os.environ.get('TR_TAG', '')}_{b}.json").write_text(json.dumps(dict(box=b, b=B, nbar=nk / BOX ** 3, n_tracer=nk, ppd=ppd, lattice=dict(shift=sh, offset=off, rms_disp=rms), neg_weight_frac=wneg, edges=ed.tolist(), shot=BOX ** 3 / nk, **rec), indent=1))
