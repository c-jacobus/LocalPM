"""The halo density field with the collapse correction, against Quijote -- as a field and as spectra.

Target: the density of FoF halo MEMBER particles (`N >= 50`) at their real z=0 positions, the same
field the real/redshift-space slice figures show and deposited the same way, so it is directly
comparable to them. It is a density of ~10^7 member particles, not a catalogue of halo centres,
so its shot noise is small and its spectrum is a statement about the model rather than about
discreteness.

Three fits, S2's own fit imported unchanged (constant `b_i` over `k < K_FIT`, band-balanced
weight, `O_1` pinned where HEFT is present, `1e-3` second-difference smoothness on the collapse
coefficients):

  H     HEFT alone -- the uncorrected baseline
  H+C   HEFT with the halo-collapse correction
  C     the collapse operators alone

The H and H+C spectra must reproduce `hs_rsd_fog_compare.py`'s real-space numbers, which built the
same operators from scratch; that is checked. Slabs are thin along a transverse axis, like every
other slice figure since sec 44.3.

Env: HS_REAL (default 2), HS_BARRIER (default sc), HS_NMIN (default 50).
"""
import json, os, time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import hs_s2_headtohead as S2
import heft_operators as hops
import hs_seed
from hs_c1_s1 import halo_table

RES, BOX, DX = S2.RES, S2.BOX, S2.DX
CORE_LEVELS = S2.CORE_LEVELS
REAL = int(os.environ.get("HS_REAL", 2))
BARRIER = os.environ.get("HS_BARRIER", "sc")
N_MIN = int(os.environ.get("HS_NMIN", 50))
SLAB_LO, SLAB_W = 0.0, 20.0
OUT = Path(__file__).resolve().parent.parent / "results"
CACHE = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_surrogate")
TAG = f"_real{REAL}_raw_pwhessian" + ("" if BARRIER == "smt" else f"_{BARRIER}")


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def rfft_gpu(a):
    return onp.asarray(jnp.fft.rfftn(jnp.asarray(a, dtype=jnp.float64)))


def main():
    t0 = time.time()
    log(f"=== halo density with the collapse correction (seed {REAL}, {BARRIER}, N>={N_MIN}) ===")
    # ---- target: FoF member density, deposited exactly as hs_rsd_fog_compare does ----
    tbl = halo_table(hs_seed.load_fof(REAL), N_MIN)
    mem = tbl["members"]
    disp = onp.load(f"/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/{REAL}/disp_z0.0.npy"
                    ).astype(onp.float64).reshape(-1, 3)
    qm = onp.stack(onp.unravel_index(mem, (RES, RES, RES)), axis=-1) * DX
    x_mem = (qm + disp[mem]) % BOX
    del qm, disp
    raw = S2.deposit(x_mem, onp.ones(x_mem.shape[0]))
    target = onp.asarray(raw) / (x_mem.shape[0] / RES ** 3) - 1.0
    log(f"[target] {tbl['mass'].size} halos, {mem.size} member particles, std {target.std():.4f}")
    del raw, x_mem, tbl

    z = onp.load(CACHE / f"s2_ops_res{RES}_lam{S2.LAM_FRAC}_{S2.MOMENT}{TAG}.npz")
    heft = list(hops.OPERATOR_NAMES)
    coll = [f"C{l}" for l in CORE_LEVELS]
    real_ops = {n: z[f"H_{n}"] for n in heft}
    real_ops.update({f"C{l}": z[f"C_{l}"] for l in CORE_LEVELS})
    d_all = {n: rfft_gpu(v) for n, v in real_ops.items()}
    tk = rfft_gpu(target)
    log(f"[ops] 15 operators transformed, {time.time()-t0:.0f}s")

    kmag = S2.kgrid()
    w_H = S2.hermitian_weight(kmag.shape)
    edges = onp.geomspace(2 * onp.pi / BOX * 0.999, onp.pi * RES / BOX * 1.001, 25)
    w_fit = S2.band_balanced_weight(kmag, w_H, edges)
    sel = (kmag > 0) & (kmag < S2.K_FIT)
    i0, i1 = int(SLAB_LO / DX), int((SLAB_LO + SLAB_W) / DX)
    slab = (slice(i0, i1), slice(None), slice(None))
    slabs = {"truth": target[slab].mean(axis=0).astype(onp.float32)}
    del target

    CONFIGS = {"H": (heft, ("O_1",)), "H+C": (heft + coll, ("O_1",)), "C": (coll, ())}
    res = {}
    for name, (names, pin) in CONFIGS.items():
        lam = 1e-3 if any(n.startswith("C") for n in names) else 0.0
        b, cond = S2.fit_and_score(d_all, names, tk, kmag, w_fit, sel, pin,
                                   smooth_levels=[n for n in names if n.startswith("C")],
                                   lam_smooth=lam)
        sp = S2.spectra(sum(b[n] * d_all[n] for n in names), tk, kmag, w_H, edges)
        f = sum(b[n] * real_ops[n] for n in names)
        slabs[name.replace("+", "")] = f[slab].mean(axis=0).astype(onp.float32)
        del f
        res[name] = dict(cond=cond, b={k: float(v) for k, v in b.items()},
                         **{k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in sp.items()})
        i4 = int(onp.argmin(abs(sp["k"] - 0.4)))
        log(f"  {name:<4s} cond={cond:9.2e}  r(0.4)={sp['r'][i4]:.4f}  "
            f"P_m/P_t(0.4)={sp['P_model'][i4]/sp['P_target'][i4]:.4f}  P_err(0.4)={sp['P_err'][i4]:.2f}")

    # ---- verification against the redshift-space harness's own real-space arm ----
    ref = OUT / f"HS_RSD_FOG_res512{TAG}.json"
    if ref.exists() and N_MIN == 50:
        rr = json.load(open(ref))["results"]["real"]
        for a, b_ in (("H", "H"), ("H+C", "HC")):
            dv = max(abs(x / y - 1) for x, y in zip(res[a]["P_err"], rr[b_]["P_err"]) if y > 0)
            log(f"[verify] {a} P_err vs hs_rsd_fog_compare real-space: max rel dev {dv:.2e}")

    onp.savez_compressed(CACHE / f"density_collapse_slabs{TAG}.npz", slab=SLAB_W, dx=DX,
                         box=BOX, slab_axis=0, **slabs)
    json.dump(dict(results=res, meta=dict(seed=REAL, barrier=BARRIER, n_min=N_MIN,
                                          wall_seconds=time.time() - t0)),
              open(OUT / f"HS_DENSITY_COLLAPSE{TAG}.json", "w"), indent=1)
    log(f"=== done in {time.time()-t0:.0f}s ===")


if __name__ == "__main__":
    main()
