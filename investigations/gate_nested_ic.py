"""DIFFPM_DESIGN.md 14.2, the first nesting gate (IC stage only): an INNER box whose periodicity is only bookkeeping, inside an OUTER
periodic box at the same tier (so the outer box is also the exact reference for the inner region).

  outer:  NEST=outer  -- the production IC stage (IR level on) on the outer box; saves the noise, delta_L, psi_1 and the IR fields
                          (delta, phi on the outer coarse grid, computed by the same function the model uses).
  inner:  NEST=inner  -- an inner box of half the side at offset NEST_OFF (cells): its noise = the outer noise on its region (its own
                          periodic wrap is wrong near its faces), its long band = the OUTER box's IR fields cropped to its region
                          (HYPPM_IC_IR_EXT=1). delta_L and psi_1 against the outer box's, as a function of the distance to the inner
                          box's nearest face (rms over shells of constant distance, relative to the TOTAL field's rms), and with the
                          uniform shift / the affine part of the psi difference removed (N4a's measures).

    NEST=outer HYPPM_IC_IR=2 HYPPM_IC_IR_KS=0.025 LH_NCH=2 LH_NZ=2 GATE_C=256 ... python gate_nested_ic.py
    NEST=inner HYPPM_IC_IR=2 HYPPM_IC_IR_KS=0.025 HYPPM_IC_IR_EXT=1 LH_NCH=2 LH_NZ=2 GATE_C=128 ... python gate_nested_ic.py
    NEST_INT=1 on the inner run: the INTERNAL IR level of the inner box instead (what nesting would cost without the outer field).
"""
import json
import os
from pathlib import Path

import numpy as onp
from hyppm.lightcone import lightcone_hmc_mosaic as LH
from hyppm import physics as PH
from hyppm.ic import fftfree_ic_chunked as FIC, irlevel as IL, restriction as RS
import jax

MODE = os.environ["NEST"]
SAVE = Path(os.environ.get("NEST_DIR", "/pscratch/sd/c/cjacobus/hyppm_runs/nested_ic"))
SAVE.mkdir(parents=True, exist_ok=True)
C, B = int(os.environ.get("GATE_C", 256)), int(os.environ.get("GATE_B", 16))
Mdl = LH.build(C, B)
shape = Mdl["shape"]
N = shape[0]
assert shape[0] == shape[1] == shape[2], shape
h = LH.DX


ASM = {}


def assemble(eps):
    W, icc = Mdl["ic_groups"](eps)
    ASM["g2"] = icc["g2"] if isinstance(icc, dict) else None           # S2 restricted to the coarse grid (the psi_2 Poisson's source)
    chunks = [tuple(int(v) for v in c) for c in Mdl["chunks"]]
    nd = W[0][0].shape[0]
    dL = onp.zeros(shape, onp.float32)
    psi = onp.zeros((3,) + tuple(shape), onp.float32)
    psi2 = onp.zeros((3,) + tuple(shape), onp.float32)
    for gi, (P1, P2, DLw) in enumerate(W):
        P1, P2, DLw = onp.asarray(P1), onp.asarray(P2), onp.asarray(DLw)
        Lp = int(round(P1.shape[1] ** (1 / 3)))
        Bp = (Lp - C) // 2
        P1 = onp.moveaxis(P1.reshape(nd, Lp, Lp, Lp, 3), -1, 1)
        P2 = onp.moveaxis(P2.reshape(nd, Lp, Lp, Lp, 3), -1, 1)
        for i, c in enumerate(chunks[gi * nd:(gi + 1) * nd]):
            x, y, z = (v * C for v in c)
            dL[x:x + C, y:y + C, z:z + C] = DLw[i] if DLw.shape[-1] == C else DLw[i, B:B + C, B:B + C, B:B + C]
            psi[:, x:x + C, y:y + C, z:z + C] = P1[i, :, Bp:Bp + C, Bp:Bp + C, Bp:Bp + C]
            psi2[:, x:x + C, y:y + C, z:z + C] = P2[i, :, Bp:Bp + C, Bp:Bp + C, Bp:Bp + C]
    ASM["psi2"] = psi2
    return dL, psi


if MODE == "outer":
    eps = (onp.load(os.environ["NEST_EPS"]) if os.environ.get("NEST_EPS") else onp.asarray(jax.random.normal(jax.random.PRNGKey(7), shape, LH.DT)))
    assert eps.shape == tuple(shape), (eps.shape, shape)
    dL, psi = assemble(jax.numpy.asarray(eps))
    if os.environ.get("NEST_G2"):                          # the coarse-grid 2LPT source of this (coarser-tier) run, for the cross-tier root
        onp.save(os.environ["NEST_G2"], onp.asarray(ASM["g2"]))
    Fq = FIC.load_fits(h)
    if Fq.get("ir") is not None:
        irf, _ = IL.make_on_coarse(tuple(n // 4 for n in shape), Fq["ir"], LH.DT)
        ird, irp = (onp.asarray(v) for v in jax.jit(irf)(RS.restrict(jax.numpy.asarray(eps), "coif3", 2).astype(LH.DT)))
    else:
        ird = irp = onp.zeros(tuple(n // 4 for n in shape), onp.float32)
        Fq = dict(Fq, ir={})
    ir2 = onp.zeros_like(ird)
    if Fq["ir"].get("c2_band"):
        irf2, _ = IL.make_on_coarse2(tuple(n // 4 for n in shape), Fq["ir"], LH.DT)
        ir2 = onp.asarray(jax.jit(irf2)(jax.numpy.asarray(ASM["g2"])))
    _tag = os.environ.get("NEST_TAG", "")
    onp.savez(SAVE / f"outer_n{N}{_tag}.npz", eps=eps, dL=dL, psi=psi, psi2=ASM["psi2"], ird=ird, irp=irp, ir2=ir2)
    if os.environ.get("NEST_CMP"):                         # another outer run of the same noise (e.g. without the IR level): field differences
        q = onp.load(SAVE / os.environ["NEST_CMP"])
        rr = lambda a_, b_: float(onp.sqrt(((a_.astype(onp.float64) - b_) ** 2).mean() / (b_.astype(onp.float64) ** 2).mean()))
        print(f"[nest] vs {os.environ['NEST_CMP']}: rel rms delta {rr(dL, q['dL']):.2e}, psi_1 {rr(psi, q['psi']):.2e}, psi_2 {rr(ASM['psi2'], q['psi2']):.2e}", flush=True)
    print(f"[nest] psi_2 (unit growth, bare) rms {onp.sqrt((ASM['psi2'].astype(onp.float64) ** 2).sum(0).mean()):.4f} Mpc/h", flush=True)
    print(f"[nest] outer {N}^3 saved: std delta {dL.std():.4f}, |psi| rms {onp.sqrt((psi.astype(onp.float64) ** 2).sum(0).mean()):.4f} Mpc/h; "
          f"IR fields std {ird.std():.4e} / {irp.std():.4e}", flush=True)
else:
    o = onp.load(SAVE / f"outer_n{os.environ.get('NEST_OUTER', 2 * N)}.npz")
    off = int(os.environ.get("NEST_OFF", N // 2))
    assert off % 16 == 0
    sl = (slice(off, off + N),) * 3
    eps = o["eps"][sl]
    internal = os.environ.get("NEST_INT", "0") == "1"
    if not internal:
        assert FIC.IR_EXT["on"], "run the inner box with HYPPM_IC_IR_EXT=1 (or NEST_INT=1 for its own IR level)"
        cs = (slice(off // 4, (off + N) // 4),) * 3
        _nt = int(os.environ.get("NEST_TAPER", 12))                 # coarse cells (7.8 Mpc/h each): 12 = 94 Mpc/h, inside the apron
        _q = onp.load(os.environ["NEST_FIELDS"]) if os.environ.get("NEST_FIELDS") else o      # IR fields from another root (a coarser tier)
        FIC.IR_EXT["fields"] = tuple(IL.taper_box(v, _nt) if _nt else v for v in (_q["ird"][cs], _q["irp"][cs]))
        FIC.IR_EXT["fields2"] = IL.taper_box(_q["ir2"][cs], _nt) if _nt else _q["ir2"][cs]
    dL, psi = assemble(jax.numpy.asarray(eps))
    rd, rp = o["dL"][sl].astype(onp.float64), o["psi"][(slice(None),) + sl].astype(onp.float64)
    dd, dp = dL - rd, psi - rp
    i = onp.arange(N)
    d1 = onp.minimum(i, N - 1 - i)
    D = onp.minimum.reduce(onp.meshgrid(d1, d1, d1, indexing="ij"))                 # cells to the nearest face of the inner box
    tot_d, tot_p = 1.97, 10.2                                                       # the TOTAL fields' rms (FFT_FREE_IC_RESULTS N4a)
    edges = [e for e in [0, 8, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 192, 224, 256] if e <= N // 2]
    rec = dict(N=N, outer=str(os.environ.get("NEST_OUTER", 2 * N)), off=off, dx=h, internal_ir=internal, ic_ir=int(PH.ic_ir()), spectrum=PH.spectrum_tag(h), profile=[])
    # the psi difference with the uniform shift / the affine (shift + linear) part over the INNER HALF removed: what modes much longer
    # than the box do, nearly irrelevant to internal structure
    core = D >= N // 4
    xyz = onp.stack(onp.meshgrid(i, i, i, indexing="ij"), -1).reshape(-1, 3).astype(onp.float64)
    A = onp.c_[onp.ones(len(xyz)), xyz]
    msk = core.reshape(-1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (D >= lo) & (D < hi)
        rec["profile"].append(dict(d_lo_mpc=lo * h, d_hi_mpc=hi * h, delta=float(onp.sqrt((dd[s] ** 2).mean()) / tot_d),
                                   psi=float(onp.sqrt((dp[:, s] ** 2).sum(0).mean()) / tot_p)))
    if "psi2" in o.files:                                   # psi_2: its coarse Poisson level has NO IR split (the inner box's own periodic solve)
        r2 = o["psi2"][(slice(None),) + sl].astype(onp.float64)
        d2 = ASM["psi2"] - r2
        rms2 = float(onp.sqrt((r2 ** 2).sum(0).mean()))
        rec["psi2_rms_mpc"] = rms2
        rec["psi2_profile"] = [dict(d_lo_mpc=lo * h, d_hi_mpc=hi * h, over_own_rms=float(onp.sqrt((d2[:, (D >= lo) & (D < hi)] ** 2).sum(0).mean()) / rms2))
                               for lo, hi in zip(edges[:-1], edges[1:])]
        b2 = d2[:, core].mean(1)
        rec["psi2_inner_half"] = dict(over_own_rms=float(onp.sqrt((d2[:, core] ** 2).sum(0).mean()) / rms2),
                                      bulk_removed=float(onp.sqrt(((d2[:, core] - b2[:, None]) ** 2).sum(0).mean()) / rms2), bulk_mpc=[float(v) for v in b2])
        print(f"[nest] psi_2 (rms {rms2:.3f} Mpc/h, bare unit growth): error / its own rms by distance: " + "  ".join(
            f"{p['d_lo_mpc']:.0f}-{p['d_hi_mpc']:.0f}: {p['over_own_rms']:.1e}" for p in rec["psi2_profile"]) +
            f"; inner half {rec['psi2_inner_half']['over_own_rms']:.2e}, bulk removed {rec['psi2_inner_half']['bulk_removed']:.2e}, bulk {rec['psi2_inner_half']['bulk_mpc']}", flush=True)
    bulk = dp[:, core].mean(1)
    coef = [onp.linalg.lstsq(A[msk], dp[a].reshape(-1)[msk], rcond=None)[0] for a in range(3)]
    aff = onp.stack([(A @ c_).reshape(N, N, N) for c_ in coef])
    rec["inner_half"] = dict(delta=float(onp.sqrt((dd[core] ** 2).mean()) / tot_d), psi=float(onp.sqrt((dp[:, core] ** 2).sum(0).mean()) / tot_p),
                             psi_bulk_removed=float(onp.sqrt(((dp[:, core] - bulk[:, None]) ** 2).sum(0).mean()) / tot_p),
                             psi_affine_removed=float(onp.sqrt(((dp - aff)[:, core] ** 2).sum(0).mean()) / tot_p),
                             bulk_mpc=[float(v) for v in bulk])
    print(f"[nest] inner {N}^3 at offset {off} in the outer {rec['outer']}^3, {'INTERNAL IR level' if internal else 'OUTER IR fields'}: error / total rms by distance to the "
          f"inner box's face (Mpc/h: delta | psi): " + "  ".join(f"{p['d_lo_mpc']:.0f}-{p['d_hi_mpc']:.0f}: {p['delta']:.1e} | {p['psi']:.1e}" for p in rec["profile"]), flush=True)
    ih = rec["inner_half"]
    print(f"[nest] inner half (>= {N // 4 * h:.0f} Mpc/h from the faces): delta {ih['delta']:.2e}, psi {ih['psi']:.2e}, bulk removed {ih['psi_bulk_removed']:.2e}, "
          f"affine removed {ih['psi_affine_removed']:.2e}; bulk shift {ih['bulk_mpc']} Mpc/h", flush=True)
    tag = os.environ.get("GATE_TAG", f"n{int(round(1000 / h))}_N{N}_{'int' if internal else 'ext'}_ir{rec['ic_ir']}")
    (Path(__file__).resolve().parents[1] / "results" / f"gate_nested_ic_{tag}.json").write_text(json.dumps(rec, indent=1))
