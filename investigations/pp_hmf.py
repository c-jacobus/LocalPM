"""FoF halo mass function and matched-halo masses for the Phase 0 pair correction and the record's 2x force mesh, against Quijote
(P3M_HALO_CORRECTION_DESIGN.md sec 10.9). The SAME finder on truth and model: periodic FoF, b = 0.2 of the mean spacing, cKDTree +
connected components (`collapse_roc.build_fof_catalog_from_positions`, the HC2 catalogue machinery); the fid512 truth catalogue is the
HC2 cache. Particle mass m_p = Omega_m rho_crit dx^3 = 6.566e11 (512^3) / 8.207e10 (1024^3) Msun/h.

  python pp_hmf.py fof512 <tag> <file.npy>        FoF on a lattice-indexed (512, 512, 512, 3 | 6) float32 position file -> catalogue cache
  python pp_hmf.py hmf512 <tag> [<tag> ...]       HMF (differential + cumulative) and matched-halo masses vs the truth -> results/pp_hmf_fid512.json
  python pp_hmf.py hr <tag> <file.npy | truth>    HR sim 0: FoF on the [100, 400]^3 Mpc/h sub-volume (4 Mpc/h pad, non-periodic), HMF of the
                                                  haloes whose centre lies inside -> results/pp_hmf_hr0.json[tag]
Figures: pp_hmf_plot.py. Data only in results/.
"""
import glob
import json
import sys
import time
from pathlib import Path

import numpy as onp
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
CACHE = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse")
BOX = 1000.0
OMEGA_M = {"fid512": 0.3175, "0": 0.1755}                  # Quijote fiducial; latin_hypercube_HR sim 0 (Cosmo_params.dat: Om 0.1755, s8 0.664)
RHO_M = {k: 2.7754e11 * v for k, v in OMEGA_M.items()}      # Msun/h per (Mpc/h)^3
N_MIN = 15                                                   # the record's floor (M >= 1e13 at 512^3)
M_EDGES = 10.0 ** onp.arange(12.0, 15.51, 0.25)              # differential bins, quarter dex
M_CUM = [1.5e12, 3e12, 1e13, 3e13, 1e14, 3e14, 1e15]


def m_p(res, sim):
    return RHO_M[sim] * (BOX / res) ** 3


def sizes_of(gid):
    return onp.bincount(gid)


def hmf_counts(nh, mp, n_min):
    """nh: particle counts of every halo (>= 1). Differential counts in M_EDGES bins and cumulative counts at M_CUM, with the n_min floor."""
    nh = nh[nh >= n_min]
    M = nh * mp
    diff = onp.histogram(M, bins=M_EDGES)[0]
    cum = [int((M >= m).sum()) for m in M_CUM]
    return dict(n_halos=int(len(nh)), diff=diff.tolist(), cum=cum, mass_fraction=float(nh.sum()) * mp)      # callers divide by the volume's mass


# --------------------------------------------------------------------------------------------------------- fid512, full periodic box
def fof512(tag, path):
    sys.path.insert(0, str(REPO / "investigations"))
    import collapse_roc as CR
    x = onp.load(path, mmap_mode="r")
    assert x.shape[:3] == (512, 512, 512), x.shape
    pos = onp.ascontiguousarray(x[..., :3]).reshape(-1, 3)
    del x
    CR.build_fof_catalog_from_positions(pos, tag=f"pp_{tag}")


def matched(gt, gm, ct, cm, n_min):
    """For every truth halo with >= n_min particles: the model group holding the plurality of its particles, that group's size and the overlap."""
    sel = ct[gt] >= n_min
    key = gt[sel].astype(onp.int64) * len(cm) + gm[sel]
    uk, cnt = onp.unique(key, return_counts=True)
    tg, mg = uk // len(cm), uk % len(cm)
    order = onp.lexsort((-cnt, tg))
    tg, mg, cnt = tg[order], mg[order], cnt[order]
    first = onp.r_[True, tg[1:] != tg[:-1]]
    T, Ms, O = tg[first], mg[first], cnt[first]
    return ct[T], cm[Ms], O


def hmf512(tags):
    mp = m_p(512, "fid512")
    gt = onp.load(CACHE / "fof_group_id_quijote_true_res512_blink0.2.npy")
    ct = sizes_of(gt)
    out = dict(meta=dict(res=512, dx=BOX / 512, m_p=mp, n_min=N_MIN, b_link=0.2, m_edges=M_EDGES.tolist(), m_cum=M_CUM,
                         truth="fof_group_id_quijote_true_res512_blink0.2.npy (HC2 cache, collapse_roc.build_fof_catalog)", omega_m=OMEGA_M["fid512"]),
               truth=hmf_counts(ct, mp, N_MIN), models={})
    out["truth"]["mass_fraction"] /= RHO_M["fid512"] * BOX ** 3
    print(f"truth: {out['truth']['n_halos']} haloes >= {N_MIN} p; cum {out['truth']['cum']}; mass fraction {out['truth']['mass_fraction']:.4f}")
    bins_t = [(15, 45), (45, 152), (152, 456), (456, 1520), (1520, 10 ** 9)]     # 1e13-3e13, 3e13-1e14, 1e14-3e14, 3e14-1e15, > 1e15
    for tag in tags:
        gm = onp.load(CACHE / f"fof_group_id_pp_{tag}_res512_blink0.2.npy")
        cm = sizes_of(gm)
        rec = hmf_counts(cm, mp, N_MIN)
        rec["mass_fraction"] /= RHO_M["fid512"] * BOX ** 3
        nt, nm, ov = matched(gt, gm, ct, cm, N_MIN)
        rec["matched"] = []
        for lo, hi in bins_t:
            s = (nt >= lo) & (nt < hi)
            r = nm[s] / nt[s]
            rec["matched"].append(dict(n_lo=lo, n_hi=hi, n_truth_haloes=int(s.sum()), median_mass_ratio=float(onp.median(r)),
                                       mean_log_ratio=float(onp.mean(onp.log(r))), median_overlap=float(onp.median(ov[s] / nt[s])),
                                       frac_recovered=float(((nm[s] >= N_MIN) & (ov[s] >= 0.5 * nt[s])).mean()),
                                       frac_dissolved=float((nm[s] < N_MIN).mean()), frac_over2=float((r > 2).mean())))
        out["models"][tag] = rec
        print(f"{tag}: {rec['n_halos']} haloes ({rec['n_halos'] / out['truth']['n_halos']:.3f} of truth); cum ratio "
              + " ".join(f"{a / b:.3f}" if b else "--" for a, b in zip(rec['cum'], out['truth']['cum'])) + f"; mass fraction {rec['mass_fraction']:.4f}")
        for m in rec["matched"]:
            print(f"   truth N in [{m['n_lo']}, {m['n_hi']}): {m['n_truth_haloes']:7d} haloes, median M_model/M_true {m['median_mass_ratio']:.3f}, "
                  f"recovered {m['frac_recovered']:.3f}, dissolved {m['frac_dissolved']:.3f}, > 2x {m['frac_over2']:.3f}, median overlap {m['median_overlap']:.3f}")
    json.dump(out, open(RESULTS / "pp_hmf_fid512.json", "w"), indent=1)
    print("wrote", RESULTS / "pp_hmf_fid512.json")


# --------------------------------------------------------------------------------------------------------- HR sim 0, sub-volume
X0, L_SUB, PAD = 100.0, 300.0, 4.0          # (300 Mpc/h)^3: the 400 version needs > 45 GB at the pair query (jupyter job limit 56 GiB)


def in_cube(p, lo, hi):
    return onp.all((p >= lo) & (p < hi), axis=1)


def hr(tag, path, sim="0"):
    """Sub-volume FoF + HMF of HR sim 0: the truth (1024^3 snapshot) or a lattice-indexed model file of ANY res (its shape)."""
    res = 1024 if path == "truth" else onp.load(path, mmap_mode="r").shape[0]
    mp = m_p(res, sim)
    b = 0.2 * BOX / res
    lo, hi = X0 - PAD, X0 + L_SUB + PAD
    t0 = time.time()
    if path == "truth":
        files = sorted(glob.glob("/pscratch/sd/c/cjacobus/Quijote/latin_hypercube_HR/0/snapdir_004/snap_004.*.hdf5"))
        import hdf5plugin  # noqa: F401
        import h5py
        parts = []
        for f in files:
            with h5py.File(f, "r") as h:
                p = h["PartType1/Coordinates"][:] / 1000.0
            parts.append(p[in_cube(p, lo, hi)].astype(onp.float32))
        pos = onp.concatenate(parts); del parts
    else:
        x = onp.load(path, mmap_mode="r")
        assert x.shape[:3] == (res, res, res) and x.shape[3] >= 3, x.shape
        parts = []
        for i in range(0, res, 64):
            p = onp.ascontiguousarray(x[i:i + 64][..., :3]).reshape(-1, 3)
            parts.append(p[in_cube(p, lo, hi)])
        pos = onp.concatenate(parts); del parts, x
    print(f"[{tag}] {pos.shape[0]} particles in the padded cube, read {time.time() - t0:.0f} s", flush=True)
    t1 = time.time()
    tree = cKDTree(pos)
    pairs = tree.query_pairs(r=b, output_type="ndarray")
    del tree
    n_pairs = len(pairs)
    row, col = pairs[:, 0].astype(onp.int32), pairs[:, 1].astype(onp.int32)      # int32 copies, the int64 list freed: half the peak
    del pairs
    print(f"[{tag}] tree + {n_pairs} pairs, {time.time() - t1:.0f} s", flush=True)
    n = pos.shape[0]
    g = coo_matrix((onp.ones(n_pairs, dtype=onp.int8), (row, col)), shape=(n, n))
    del row, col
    n_g, gid = connected_components(g, directed=False)
    del g
    cnt = onp.bincount(gid, minlength=n_g)
    cen = onp.stack([onp.bincount(gid, weights=pos[:, a], minlength=n_g) for a in range(3)], 1) / cnt[:, None]
    keep = (cnt >= N_MIN) & in_cube(cen, X0, X0 + L_SUB)
    rec = hmf_counts(cnt[keep], mp, N_MIN)
    rec["volume"] = L_SUB ** 3
    rec["mass_fraction"] = float(cnt[keep].sum() * mp / (RHO_M[sim] * L_SUB ** 3))
    rec["res"], rec["m_p"] = int(res), float(mp)
    rec["n_particles_cube"] = int(n)
    print(f"[{tag}] {rec['n_halos']} haloes >= {N_MIN} p in ({L_SUB:.0f} Mpc/h)^3; cum {rec['cum']}; mass fraction {rec['mass_fraction']:.4f}; "
          f"{time.time() - t0:.0f} s", flush=True)
    outp = RESULTS / "pp_hmf_hr0.json"
    out = json.load(open(outp)) if outp.exists() else dict(meta=dict(sim=sim, omega_m=OMEGA_M[sim], n_min=N_MIN, b_link=0.2, x0=X0, l_sub=L_SUB, pad=PAD,
                                                                        m_edges=M_EDGES.tolist(), m_cum=M_CUM, note="m_p and res per model record"), models={})
    out["models"][tag] = rec
    json.dump(out, open(outp, "w"), indent=1)
    print("wrote", outp)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "fof512":
        fof512(sys.argv[2], sys.argv[3])
    elif mode == "hmf512":
        hmf512(sys.argv[2:])
    elif mode == "hr":
        hr(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(__doc__)
