"""DM-only pyramid joint HMC on SEVERAL Abacus c000 boxes (SAMPLING_RESULTS 9.164): data, true phases and the forward at the truth on the 128^3 / 500 Mpc/h grid
for every box of cosmo3_dm/data_ph*_cbmf2.npz (256^3 CIC matter + whitened true phases, 9.75), as cosmo3_dmpyr_prep.py does for ph3001.

    source cosmo3_sbi_env.sh; SB_N=0 SB_RUN=dm128 OM_MF=2 python cosmo3_dmpyr_boxes.py fwd [boxes...]     (GPU)
        -> $R/cosmo3_sbi_dm128/sim_0<box>.npz (d, p, s8), strue_0<box>.npy, fwd_mf2_0<box>.npz (the forward at the true theta and phases + shell spectra)
    python cosmo3_dmpyr_boxes.py build TEST1,TEST2,...                                                    (CPU)
        -> $R/cosmo3_sbi_dm128/tfield128_mf2.npz (k, T: the least-squares FIELD transfer T = <P_x / P_fwd> over the TRAIN boxes = every box but the tests,
           measured on every shell up to the grid corner, T(0) = 1) and results/cosmo3_dmpyr_boxes.json (per box: P ratio, r, and the residual's white level
           in the pyramid levels' cells with and without T; train means = the OM_NBAR of each arm).
"""
import glob, json, re, sys
from pathlib import Path
import numpy as onp
MODE = sys.argv[1]; ARGS = sys.argv[2:]; R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); OUT = R / "cosmo3_sbi_dm128"; n, NH, BOX = 128, 256, 500.0
k1 = 2 * onp.pi * onp.fft.fftfreq(n, BOX / n); k3 = 2 * onp.pi * onp.fft.rfftfreq(n, BOX / n); KM = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2)
KF = 2 * onp.pi / BOX; ED = onp.arange(0.5, KM.max() / KF + 2, 2.0) * KF; IB = onp.digitize(KM, ED) - 1; nb = len(ED) - 1; W = onp.full(KM.shape, 2.0); W[..., 0] = 1; W[..., -1] = 1; ok = (KM > 0) & (IB < nb)
band = lambda x: onp.bincount(IB[ok], (W * x)[ok], nb) / onp.maximum(onp.bincount(IB[ok], W[ok], nb), 1); KB = band(KM); nrm = BOX ** 3 / n ** 6
boxes_on_disk = sorted(re.search(r"ph(\d+)_", f).group(1) for f in glob.glob(str(R / "cosmo3_dm/data_ph*_cbmf2.npz")))


def lev_white(res):
    o = {}
    for l in (1, 2, 3):
        c = res.reshape(n // 2 ** l, 2 ** l, n // 2 ** l, 2 ** l, n // 2 ** l, 2 ** l).mean(axis=(1, 3, 5)); o[l] = float(c.var() * (BOX / n * 2 ** l) ** 3)
    return o


if MODE == "fwd":
    sys.argv = [sys.argv[0], "none"]
    import jax.numpy as jnp                            # noqa: E402
    import cosmo3_sbi_score as S                       # noqa: E402
    M = S.M; assert M.RES == n and M.BOX == BOX; p = onp.asarray(S.P0); Sv, vf, tb = S.T3.pack(jnp.asarray(p[:3])); s8 = float(S.T3.jit_s8(jnp.asarray(p[:3])))

    def trunc(Fh, scale):
        h = n // 2; idx = onp.r_[0:h, NH - h + 1:NH]; out = onp.zeros((n, n, h + 1), complex); dst = onp.r_[0:h, h + 1:n]; out[onp.ix_(dst, dst, onp.arange(h))] = Fh[onp.ix_(idx, idx, onp.arange(h))]; return out * scale

    def cic(m):
        a1 = 2 * onp.pi * onp.fft.fftfreq(m, BOX / m); a3 = 2 * onp.pi * onp.fft.rfftfreq(m, BOX / m); hh = BOX / m / 2; sc = lambda k: onp.sinc(k * hh / onp.pi) ** 2
        return sc(a1)[:, None, None] * sc(a1)[None, :, None] * sc(a3)[None, None, :]
    for b in (ARGS or boxes_on_disk):
        fo = OUT / f"fwd_mf2_0{b}.npz"
        if fo.exists():
            continue
        z = onp.load(R / f"cosmo3_dm/data_ph{b}_cbmf2.npz"); da = z["abacus"]; da = da / da.mean()
        d = 1.0 + onp.fft.irfftn(trunc(onp.fft.rfftn(da - 1.0) / cic(NH), (n / NH) ** 3) * cic(n), s=(n,) * 3); s = onp.fft.irfftn(trunc(onp.fft.rfftn(z["s"]), (n / NH) ** 1.5), s=(n,) * 3)
        G = S.GCH(jnp.asarray(s), Sv, vf * 0.0, dict(tb, vir_alpha=0.0)); Gf, dd = S.SPF(G, jnp.zeros(M.SHAPE)); m = onp.asarray(-dd)
        Fd, Fm = onp.fft.rfftn(d - 1), onp.fft.rfftn(m - m.mean()); Pd, Pm, Px = band(onp.abs(Fd) ** 2) * nrm, band(onp.abs(Fm) ** 2) * nrm, band((Fd * onp.conj(Fm)).real) * nrm
        sk = float(((d - d.mean()) ** 3).mean() / d.std() ** 3)
        print(f"[boxes] ph{b} ABSOLUTE: data sigma {d.std():.4f} skew {sk:.2f} max {d.max():.1f} | forward sigma {m.std():.4f} max {m.max():.1f} | sigma_8 {s8:.4f}; phases sd {s.std():.4f} | "
              f"P_d / P_m at k {onp.round(KB[[1, 3, 7, 11]], 3)}: {onp.round((Pd / Pm)[[1, 3, 7, 11]], 4)}; r {onp.round((Px / onp.sqrt(Pd * Pm))[[1, 3, 7, 11]], 5)}", flush=True)
        if b == "3001":
            d0 = onp.load(OUT / "sim_03001.npz")["d"]; print(f"[boxes] ph3001 against the existing sim_03001.npz: max |diff| {onp.abs(d0 - d).max():.2e}", flush=True)
        else:
            onp.savez(OUT / f"sim_0{b}.npz", d=d.astype(onp.float32), p=p, s8=s8); onp.save(OUT / f"strue_0{b}.npy", s.astype(onp.float32))
        onp.savez(fo, m=m.astype(onp.float32), d=d.astype(onp.float32), k=KB, Pd=Pd, Pm=Pm, Px=Px)
else:
    TEST = ARGS[0].split(","); Z = {b: onp.load(OUT / f"fwd_mf2_0{b}.npz") for b in boxes_on_disk if (OUT / f"fwd_mf2_0{b}.npz").exists()}; train = [b for b in Z if b not in TEST]
    Tb = onp.array([Z[b]["Px"] / Z[b]["Pm"] for b in train]); T = Tb.mean(0); sdT = Tb.std(0, ddof=1); Tg = onp.interp(KM, onp.r_[0.0, KB], onp.r_[1.0, T])
    onp.savez(OUT / "tfield128_mf2.npz", k=onp.r_[0.0, KB], T=onp.r_[1.0, T], sd=onp.r_[0.0, sdT], train=train, test=TEST)
    out = dict(train=train, test=TEST, k=KB.tolist(), T=T.tolist(), sdT=sdT.tolist(), boxes={})
    for b in Z:
        d, m = Z[b]["d"].astype(float), Z[b]["m"].astype(float); mT = m.mean() + onp.fft.irfftn(onp.fft.rfftn(m - m.mean()) * Tg, s=(n,) * 3)
        out["boxes"][b] = dict(ratio=(Z[b]["Pd"] / Z[b]["Pm"]).tolist(), r=(Z[b]["Px"] / onp.sqrt(Z[b]["Pd"] * Z[b]["Pm"])).tolist(), white=lev_white(d - m), white_T=lev_white(d - mT))
    mean = lambda key, bs: {l: float(onp.mean([out["boxes"][b][key][l] for b in bs])) for l in (1, 2, 3)}
    out["white_train"], out["white_T_train"] = mean("white", train), mean("white_T", train)
    out["nbar"] = {f"L{l}": 1 / out["white_train"][l] for l in (1, 2, 3)}; out["nbar_T"] = {f"L{l}": 1 / out["white_T_train"][l] for l in (1, 2, 3)}
    (Path(__file__).resolve().parents[1] / "results" / "cosmo3_dmpyr_boxes.json").write_text(json.dumps(out, indent=1))
    print(f"[build] {len(train)} train boxes {train}; test {TEST}\n   k       T       sd over boxes   P_d/P_m (train mean)   r (train mean)")
    Rt = onp.mean([out["boxes"][b]["ratio"] for b in train], 0); rr = onp.mean([out["boxes"][b]["r"] for b in train], 0)
    for i in list(range(0, 16)) + list(range(16, nb, 4)):
        print(f" {KB[i]:.3f}  {T[i]:.5f}  {sdT[i]:.5f}        {Rt[i]:.5f}              {rr[i]:.6f}")
    print(f"[build] residual white level (Mpc/h)^3 in level 1 / 2 / 3 cells (7.8 / 15.6 / 31.2 Mpc/h), train mean: no T {onp.round(list(out['white_train'].values()), 3)} -> OM_NBAR {onp.round(list(out['nbar'].values()), 4)};"
          f" with T {onp.round(list(out['white_T_train'].values()), 3)} -> OM_NBAR {onp.round(list(out['nbar_T'].values()), 4)}")
    for b in TEST:
        print(f"[build] test ph{b}: no T {onp.round(list(out['boxes'][b]['white'].values()), 3)}; with T {onp.round(list(out['boxes'][b]['white_T'].values()), 3)}")
