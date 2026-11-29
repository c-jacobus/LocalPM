"""Zoom-in initial conditions (RAMSES grafic, multi-level) for a hydrodynamical galaxy-formation resimulation of the group at the centre of
the cube figure's zoom 3 (visualizations/Visualizations.ipynb, lightcone_cube; halo from make_data_lightcone_halos.py).

    python visualizations/make_ic_galaxy_zoom.py            (CPU, ~1 min; VIS_GZ_LMAX = finest particle level, 10 or 11)

The galaxy run is the SAME universe as the figure: its base level is the nested 1024-per-Gpc/h box's own linear field
(lightcone_zoom2hr_nested_dL.npy, unit growth, dx 0.977 h^-1 Mpc), a 256^3 crop = 250 h^-1 Mpc around the group (inside the box's untapered
interior: the crop's faces are >= 100 h^-1 Mpc from the group). The crop is used as a periodic box (its edges are not periodic in the
universe; they are >= 100 h^-1 Mpc away). Finer levels l = 9 .. LMAX (dx 0.488 / 0.244 / 0.122) cover nested sub-boxes around the group's
LAGRANGIAN region (the nested run's particles that end within 3 R_200m of it): each level = the parent's delta and displacement, Fourier-
interpolated (spectral zero-padding of a padded parent crop, shifted to the child cell centres), plus NEW modes above the parent's Nyquist
cube (seeded white noise x sqrt(P) on a padded child box; MUSIC's construction). Zel'dovich: psi_k = i k delta_k / k^2; at a_start
delta and psi scale by D(a), the peculiar velocity is v = a H f D psi (proper km/s). Baryons follow the dark matter (ic_deltab = delta).
Passive scalars: ic_pvar_00001 = metallicity (1e-3 solar, 2e-5), ic_pvar_00002 = 0 (delayed cooling's scalar, idelay = 7), ic_pvar_00003 = the zoom
tracer (1 in the finest Lagrangian region at every level; RAMSES refines only where it is > 0.01: ivar_refine = 8; build NPSCAL=2).
Absolute checks before writing: sigma_8 of the base crop vs the cosmology; the rms of each level's new modes vs the band prediction.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
BULK = Path(os.environ.get("VIS_BULK", "/pscratch/sd/c/cjacobus/hyppm_runs/visualizations"))
LMAX = int(os.environ.get("VIS_GZ_LMAX", 10))
OUTD = Path(os.environ.get("VIS_GZ_OUT", f"/pscratch/sd/c/cjacobus/hyppm_runs/galaxy_zoom/ic_L{LMAX}"))
SEED = int(os.environ.get("VIS_GZ_SEED", 2026))
Z_START = float(os.environ.get("VIS_GZ_ZSTART", 100.0))
OM, OB, H0, NS = 0.3175, 0.049, 0.6711, 0.9624
DX0, N0, L0 = 1000.0 / 1024, 256, 8
CROP0 = np.array([160, 96, 140])                         # the crop's origin in the nested box's core cells
# the finest region: the nested run's particles within 3 R_200m of the group at the end, in base-crop cells, + 1 cell
B = np.load(BULK / "lightcone_zoom2hr_nested_block.npz")
H = json.load(open(REPO / "visualizations" / "data" / "lightcone_zoom2_halos.json"))["chosen"]
d = np.sqrt(((B["X"] - (np.array(H["c"]) - B["centre"])) ** 2).sum(-1))
idx = np.argwhere(d < 3 * H["R200"]) + B["start"] - CROP0
MASK_LO, MASK_HI = idx.min(0) - 1, idx.max(0) + 2            # [lo, hi) in base cells
PAD = {9: 6.0, 10: 3.0, 11: 1.5}                          # each level's sub-box: the mask + PAD base cells on every side
print(f"[gz] finest region (base cells) {MASK_LO.tolist()} .. {MASK_HI.tolist()}; group M {H['M']:.3e}, R200 {H['R200']:.3f}", flush=True)

from diffpm.power import PowerSpectrum
pk = PowerSpectrum.load(str(REPO / "diffpm" / "data" / "pk_quijote_fiducial_camb_cb.npz"))


def growth(a):                                             # flat LCDM, D(1) = 1, and f = dlnD/dlna
    def D_(a_):
        x = np.linspace(1e-6, a_, 20001)
        E = np.sqrt(OM / x ** 3 + 1 - OM)
        return 2.5 * OM * np.sqrt(OM / a_ ** 3 + 1 - OM) * np.trapezoid(1 / (x * E) ** 3, x)
    E = np.sqrt(OM / a ** 3 + 1 - OM)
    eps = 1e-4
    f = (np.log(D_(a * (1 + eps))) - np.log(D_(a * (1 - eps)))) / (np.log(1 + eps) - np.log(1 - eps))
    return D_(a) / D_(1.0), f, E


A_START = 1 / (1 + Z_START)
D_S, F_S, E_S = growth(A_START)
VFAC = A_START * 100.0 * E_S * F_S * D_S                  # km/s per (h^-1 Mpc of unit-growth displacement)
print(f"[gz] a_start {A_START:.5f}: D {D_S:.5f}, f {F_S:.4f}, v factor {VFAC:.3f} km/s per h^-1 Mpc", flush=True)


def kgrid(n, dx, real=True):
    k = [2 * np.pi * np.fft.fftfreq(m, d=dx) for m in n]
    if real:
        k[2] = 2 * np.pi * np.fft.rfftfreq(n[2], d=dx)
    return np.meshgrid(*k, indexing="ij", sparse=True)


def psi_of(dk, K):                                         # psi_k = i k delta_k / k^2
    k2 = K[0] ** 2 + K[1] ** 2 + K[2] ** 2
    k2 = np.where(k2 == 0, 1.0, k2)
    return [1j * K[a] * dk / k2 for a in range(3)]


# ---- base level: the crop ---------------------------------------------------------------------------------------------------------
dL = np.load(BULK / "lightcone_zoom2hr_nested_dL.npy", mmap_mode="r")
d0 = np.array(dL[CROP0[0]:CROP0[0] + N0, CROP0[1]:CROP0[1] + N0, CROP0[2]:CROP0[2] + N0], np.float64)
d0 -= d0.mean()
K0 = kgrid(d0.shape, DX0)
dk0 = np.fft.rfftn(d0)
kk = np.sqrt(K0[0] ** 2 + K0[1] ** 2 + K0[2] ** 2); kk[0, 0, 0] = 1e-9
W8 = 3 * (np.sin(8 * kk) - 8 * kk * np.cos(8 * kk)) / (8 * kk) ** 3
s8 = float(np.sqrt(np.mean(np.fft.irfftn(dk0 * W8, s=d0.shape) ** 2)))
print(f"[gz] base crop: std(delta_L) {d0.std():.4f}, sigma_8 {s8:.4f} (cosmology 0.834; a 250 h^-1 Mpc crop scatters by a few %)", flush=True)
assert 0.75 < s8 < 0.92, "the base crop's amplitude is not the cosmology's"
LEV = {L0: dict(d=d0, psi=[np.fft.irfftn(p, s=d0.shape) for p in psi_of(dk0, K0)], o=np.zeros(3), dx=DX0, n=np.array(d0.shape))}


def upsample(f, shift):
    """spectral x2 of a (padded) array, samples moved by +shift child cells' worth (-0.5: the child cell centres)"""
    n = np.array(f.shape)
    F = np.fft.fftshift(np.fft.fftn(f))
    m = 2 * n
    G = np.zeros(m, complex)
    sl = tuple(slice(m_ // 2 - n_ // 2, m_ // 2 - n_ // 2 + n_) for m_, n_ in zip(m, n))
    G[sl] = F
    G = np.fft.ifftshift(G)
    k = [np.fft.fftfreq(m_) * 2 * np.pi for m_ in m]      # per child cell
    for a in range(3):
        sh = [1, 1, 1]; sh[a] = -1
        G = G * np.exp(1j * k[a] * shift).reshape(sh)
    return np.real(np.fft.ifftn(G)) * 8


rng = np.random.default_rng(SEED)
for lev in range(L0 + 1, LMAX + 1):
    P_ = LEV[lev - 1]
    dxc = P_["dx"] / 2
    # the child box in base cells, rounded out to EVEN parent cells (oct-aligned), then in parent cells
    pb = 2 ** (lev - 1 - L0)                               # parent cells per base cell
    lo_b, hi_b = MASK_LO - PAD[lev], MASK_HI + PAD[lev]
    lo_p = (np.floor(lo_b * pb / 2) * 2).astype(int) - (P_["o"] / P_["dx"]).round().astype(int)
    hi_p = (np.ceil(hi_b * pb / 2) * 2).astype(int) - (P_["o"] / P_["dx"]).round().astype(int)
    assert np.all(lo_p >= 4) and np.all(hi_p <= P_["n"] - 4), ("child box too close to its parent's edge", lev, lo_p, hi_p, P_["n"])
    nc = 2 * (hi_p - lo_p)
    # interpolated parent fields: a padded parent crop, spectral x2, cropped
    pad = 16
    a0 = np.maximum(lo_p - pad, 0); a1 = np.minimum(hi_p + pad, P_["n"])
    sel = tuple(slice(int(x), int(y)) for x, y in zip(a0, a1))
    off = 2 * (lo_p - a0)
    crop = tuple(slice(int(o_), int(o_ + n_)) for o_, n_ in zip(off, nc))
    d_c = upsample(P_["d"][sel], -0.5)[crop]
    psi_c = [upsample(p[sel], -0.5)[crop] for p in P_["psi"]]
    # new modes: above the parent's Nyquist cube, on a padded child box
    padc = max(16, int(nc.max() // 4))
    nb = nc + 2 * padc
    w = rng.standard_normal(nb)
    Kc = kgrid(nb, dxc)
    kc = np.sqrt(Kc[0] ** 2 + Kc[1] ** 2 + Kc[2] ** 2); kc[0, 0, 0] = 1e-9
    kny_p = np.pi / P_["dx"]
    hp = (np.abs(Kc[0]) >= kny_p) | (np.abs(Kc[1]) >= kny_p) | (np.abs(Kc[2]) >= kny_p)
    dk = np.fft.rfftn(w) * np.sqrt(pk(kc) / dxc ** 3) * hp
    dn = np.fft.irfftn(dk, s=nb)
    pn = [np.fft.irfftn(p, s=nb) for p in psi_of(dk, Kc)]
    inner = tuple(slice(padc, padc + n_) for n_ in nc)
    # the predicted rms of the new band (the parent Nyquist cube removed): sum P over the band
    pred = float(np.sqrt(np.sum(np.where(hp, pk(kc), 0.0) * np.where(Kc[2] > 0, 2, 1)) / (np.prod(nb) * dxc ** 3)))
    print(f"[gz] level {lev}: dx {dxc:.4f}, {nc.tolist()} cells at parent cells {lo_p.tolist()}; new-mode rms {dn[inner].std():.3f} "
          f"(band prediction {pred:.3f}); interpolated rms {d_c.std():.3f}", flush=True)
    assert abs(dn[inner].std() / pred - 1) < 0.05
    LEV[lev] = dict(d=d_c + dn[inner], psi=[a + b[inner] for a, b in zip(psi_c, pn)], o=P_["o"] + lo_p * P_["dx"], dx=dxc, n=nc)


# ---- grafic files ------------------------------------------------------------------------------------------------------------------
def write_grafic(path, arr, lv):
    n = arr.shape
    hdr = np.array([n[0], n[1], n[2]], np.int32).tobytes() + np.array(
        [lv["dx"] / H0, *(lv["o"] / H0), A_START, OM, 1 - OM, 100 * H0], np.float32).tobytes()
    with open(path, "wb") as f:
        f.write(np.int32(len(hdr)).tobytes() + hdr + np.int32(len(hdr)).tobytes())
        rec = np.int32(4 * n[0] * n[1]).tobytes()
        for k in range(n[2]):
            f.write(rec + np.ascontiguousarray(arr[:, :, k].T, np.float32).tobytes() + rec)


summary = dict(lmax=LMAX, seed=SEED, z_start=Z_START, crop0=CROP0.tolist(), mask_base=[MASK_LO.tolist(), MASK_HI.tolist()], levels={})
for lev, lv in LEV.items():
    dd = OUTD / f"level_{lev:03d}"
    dd.mkdir(parents=True, exist_ok=True)
    write_grafic(dd / "ic_deltab", lv["d"] * D_S, lv)
    for a, nm in enumerate("xyz"):
        write_grafic(dd / f"ic_velc{nm}", lv["psi"][a] * VFAC, lv)
    write_grafic(dd / "ic_pvar_00001", np.full(lv["d"].shape, 2e-5), lv)
    # the zoom tracer: cell centres inside the finest region (base cells)
    c = [(lv["o"][a] + (np.arange(lv["n"][a]) + 0.5) * lv["dx"]) / DX0 for a in range(3)]
    ins = [(c[a] > MASK_LO[a]) & (c[a] < MASK_HI[a]) for a in range(3)]
    write_grafic(dd / "ic_pvar_00002", np.zeros(lv["d"].shape), lv)            # the delayed-cooling scalar
    write_grafic(dd / "ic_pvar_00003", (ins[0][:, None, None] & ins[1][None, :, None] & ins[2][None, None, :]).astype(np.float32), lv)
    summary["levels"][lev] = dict(n=lv["n"].tolist(), dx=lv["dx"], origin=lv["o"].tolist(), std_delta_start=float(lv["d"].std() * D_S),
                                  max_psi_start=float(max(np.abs(p).max() for p in lv["psi"]) * D_S))
    print(f"[gz] wrote {dd}: {lv['n'].tolist()}, origin {np.round(lv['o'], 3).tolist()} h^-1 Mpc, std(delta) at a_start "
          f"{lv['d'].std() * D_S:.4f}, max |psi| {summary['levels'][lev]['max_psi_start']:.3f} h^-1 Mpc", flush=True)
(OUTD / "zoom_ic.json").write_text(json.dumps(summary, indent=1))
