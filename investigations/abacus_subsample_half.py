"""Is the Abacus particle SUBSAMPLE behind the pull? (SAMPLING_RESULTS 9.171) The small boxes carry only subsample A (3% of 1728^3: shot noise V / N = 0.81
(Mpc/h)^3, about the forward's whole residual at k < 0.3). Split A at random into two halves (1.5% each, shot noise 1.62) and rebuild the matter field from
each: a pull that the subsample noise causes must grow with the noise.

    python abacus_subsample_half.py [boxes...]   (CPU; abacusnbody) -> $R/cosmo3_sbi_dm128_A1/, _A2/: sim_0<box>.npz (128^3 / 500 Mpc/h, as cosmo3_dmpyr_boxes.py)
    + strue links; results/abacus_subsample_half.json (deposit check against the existing 3% field, shot-noise level from the half difference)."""
import glob, json, os, re, sys
from pathlib import Path
import numpy as np
from abacusnbody.data.read_abacus import read_asdf
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); NH, n, BOX = 256, 128, 500.0; D0 = R / "cosmo3_sbi_dm128"; out = {}
boxes = sys.argv[1:] or sorted(re.search(r"ph(\d+)_", f).group(1) for f in glob.glob(str(R / "cosmo3_dm/data_ph*_cbmf2.npz")))


def cic(p, shift):
    x = (p / (BOX / NH) - shift) % NH; i0 = np.floor(x).astype(np.int64); f = x - i0; G = np.zeros(NH ** 3)
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                w = (f[:, 0] if a else 1 - f[:, 0]) * (f[:, 1] if b else 1 - f[:, 1]) * (f[:, 2] if c else 1 - f[:, 2])
                G += np.bincount((((i0[:, 0] + a) % NH) * NH + (i0[:, 1] + b) % NH) * NH + (i0[:, 2] + c) % NH, w, NH ** 3)
    return G.reshape(NH, NH, NH)


def to128(da):
    def trunc(Fh, scale):
        h = n // 2; idx = np.r_[0:h, NH - h + 1:NH]; o = np.zeros((n, n, h + 1), complex); dst = np.r_[0:h, h + 1:n]; o[np.ix_(dst, dst, np.arange(h))] = Fh[np.ix_(idx, idx, np.arange(h))]; return o * scale

    def win(m):
        a1 = 2 * np.pi * np.fft.fftfreq(m, BOX / m); a3 = 2 * np.pi * np.fft.rfftfreq(m, BOX / m); sc = lambda k: np.sinc(k * BOX / m / 2 / np.pi) ** 2; return sc(a1)[:, None, None] * sc(a1)[None, :, None] * sc(a3)[None, None, :]
    da = da / da.mean(); return 1.0 + np.fft.irfftn(trunc(np.fft.rfftn(da - 1.0) / win(NH), (n / NH) ** 3) * win(n), s=(n,) * 3, axes=(0, 1, 2))


for b in boxes:
    base = Path(f"/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/small/AbacusSummit_small_c000_ph{b}/halos/z0.200")
    p = np.concatenate([np.asarray(read_asdf(str(fn), load=["pos"], verbose=False)["pos"], np.float64) for sub in ("halo_rv_A", "field_rv_A") for fn in sorted((base / sub).glob("*.asdf"))]); p = (p + 0.5 * BOX) % BOX
    m = np.random.default_rng(int(b)).random(len(p)) < 0.5; ref = np.load(R / f"cosmo3_dm/data_ph{b}_cbmf2.npz")["abacus"]; best = None
    for shift in (0.0,):                                  # the forward's deposit convention (node- or cell-centred): take the one that reproduces the existing field
        G1 = cic(p[m], shift); G2 = cic(p[~m], shift); A = (G1 + G2) / ((G1 + G2).mean()); err = float(np.abs(A - ref).max())
        if best is None or err < best[0]:
            best = (err, shift, G1, G2)
    err, shift, G1, G2 = best; d1, d2 = to128(G1), to128(G2); k1 = 2 * np.pi * np.fft.fftfreq(n, BOX / n); k3 = 2 * np.pi * np.fft.rfftfreq(n, BOX / n); KM = np.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2)
    Pd = np.abs(np.fft.rfftn(d1 - d2)) ** 2 * BOX ** 3 / n ** 6; lo = float(Pd[(KM > 0.02) & (KM < 0.1)].mean())
    for tag, d in (("A1", d1), ("A2", d2)):
        o = R / f"cosmo3_sbi_dm128_{tag}"; o.mkdir(exist_ok=True); z0 = np.load(D0 / f"sim_0{b}.npz"); np.savez(o / f"sim_0{b}.npz", d=d.astype(np.float32), p=z0["p"], s8=z0["s8"])
        if not (o / f"strue_0{b}.npy").exists():
            os.symlink(D0 / f"strue_0{b}.npy", o / f"strue_0{b}.npy")
    out[b] = dict(n=int(len(p)), n1=int(m.sum()), shift=shift, max_abs_diff_vs_existing=err, P_half_difference_lowk=lo, expected_2x_shot_sum=float(BOX ** 3 / m.sum() + BOX ** 3 / (~m).sum()))
    print(f"ph{b}: {len(p)} particles, halves {m.sum()} / {(~m).sum()}; deposit shift {shift}: max |A1 + A2 - existing 3% field| {err:.2e}; P(A1 - A2) at k 0.02-0.1 = {lo:.3f} (Mpc/h)^3, expected V/N1 + V/N2 = {out[b]['expected_2x_shot_sum']:.3f}", flush=True)
    json.dump(out, open(Path(__file__).resolve().parents[1] / "results" / f"abacus_subsample_half_{boxes[0]}.json", "w"), indent=1)
