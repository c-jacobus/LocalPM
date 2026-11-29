"""Phase 0 item 1 (P3M_HALO_CORRECTION_DESIGN.md sec 6): F_PM_pair(r) of the CURRENT force -- the convf step's mesh channel at a
given spacing (CIC deposit on the padded open mesh, multilevel short-range Gaussian sum + the open multilevel far field at the
production split 1.8 * 4 * dx, 4th-order derivative, CIC gather) -- measured, not derived: two unit masses on an open test mesh,
the force on B minus the force B feels from its own deposit alone (exact linear response), averaged over sub-cell placements and
orientations. Writes results/pp_pairforce_dx{DX}.json.

    PP_DX=1.953125 python pp_phase0_pairforce.py        (one GPU, ~1 min)
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
from hyppm.lightcone import chunk_hmc_mosaic as M                      # noqa: E402
from hyppm.lightcone.lightcone_hmc_mosaic import FC, HCW, HF4          # noqa: E402
from hyppm.gravity.split import multilevel_conv as MLC                 # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DX = float(os.environ.get("PP_DX", 1000.0 / 512))
# PP_ALPHA (2026-11-19): the split in units of 4 cells of THIS mesh: 1.8 for the 1x mesh; on the 2x force mesh of a dx_p lattice the mesh
# is dx_p / 2 and the split stays 1.8 * 4 * dx_p, i.e. PP_DX = dx_p / 2, PP_ALPHA = 3.6 (harness QH_MF=2)
ALPHA = float(os.environ.get("PP_ALPHA", 1.8))
LP = int(os.environ.get("PP_LP", 96))                                   # open test mesh (cells); r up to 5 dx << LP dx
DT = jnp.float64 if os.environ.get("PP_F64", "1") == "1" else jnp.float32
FCL = 4
PADF = FCL * HCW
NF = LP + 2 * PADF
nwin = LP // FCL + 2 * HCW
S0W = FCL * HCW - HF4
BOXL, BOXF = LP * DX, NF * DX
SIG_A = 2.0 * DX


def build():
    s0c = float(onp.sqrt((ALPHA * FCL * DX) ** 2 - SIG_A ** 2))
    Sg, Wg = MLC.tail_gaussians(s0c, nwin * FCL * DX)
    Sg = M.sg.soft_widths(Sg, DX)
    far, far_info = MLC.make(nwin, FCL * DX, Sg, Wg)
    sd, sr_fit = M.sg.fit_kernel_potential(ALPHA, DX)
    _, sr_info = M.sg.make_open_multilevel(sd, LP)
    sr_pot, sr_der = sr_info["potential"], sr_info["deriv"]
    print(f"[build] dx {DX:.4f}: short range {sr_fit['n_terms']} Gaussians (sigma/h {[round(s / DX, 2) for s in sr_fit['sigmas']]}), "
          f"fine {[round(v, 1) for v in sr_info['fine_sigmas_h']]} moved {[round(v, 1) for v in sr_info['moved_sigmas_h']]}; "
          f"far {far_info['n_gauss']} Gaussians on {far_info['levels']} levels of the {nwin}^3 window; test mesh {LP}^3 (+{PADF} pad)", flush=True)

    def RS(m):
        return M.lr.restrict_lagrange(M.lr.gaussian_fine(m, SIG_A, DX), FCL, 5)

    def lr_comp(w, a):
        fine = M.lr.prolong_lagrange(w, FCL, 5)[S0W:S0W + LP + 2 * HF4, S0W:S0W + LP + 2 * HF4, S0W:S0W + LP + 2 * HF4]
        c = (1.0 / 12, -8.0 / 12, 0.0, 8.0 / 12, -1.0 / 12)
        g = sum(cj * jnp.roll(fine, -(j - 2), a) for j, cj in enumerate(c) if cj != 0.0) / DX
        return -g[HF4:-HF4, HF4:-HF4, HF4:-HF4]

    def force_at(pos_src, pos_probe):
        """mesh force at pos_probe (n, 3) from unit masses at pos_src (m, 3); positions in the LP frame."""
        m = M.scatter_multi_scan((pos_src + PADF * DX).astype(DT), jnp.ones((pos_src.shape[0], 1), DT), NF, BOXF, None, 2)[0].reshape((NF,) * 3)
        u = sr_pot(m[PADF:PADF + LP, PADF:PADF + LP, PADF:PADF + LP])
        w = far(RS(m))
        F = jnp.stack([sr_der(u, a) + lr_comp(w, a) for a in range(3)])
        return M.gather_multi(F.astype(DT), pos_probe.astype(DT), LP, BOXL, None, 2)

    @jax.jit
    def pair_force(pos_a, pos_b):
        both = jnp.stack([pos_a, pos_b])
        fb = force_at(both, pos_b[None])[0] - force_at(pos_b[None], pos_b[None])[0]     # B's own deposit removed: the pair force
        return fb
    return pair_force


def main():
    pf = build()
    rng = onp.random.default_rng(0)
    centre = onp.full(3, BOXL / 2)
    rs = onp.geomspace(0.1 * DX, float(os.environ.get('PP_RMAX', 5.0)) * DX, int(os.environ.get('PP_NR', 30)))
    n_sub, n_orient = int(os.environ.get('PP_NSUB', 6)), int(os.environ.get('PP_NORIENT', 16))
    rows = []
    t0 = time.time()
    for r in rs:
        vals, vecs = [], []
        for i_sub in range(n_sub):
            off = rng.uniform(0, DX, size=3)
            for i_or in range(n_orient):
                if i_or == 0:
                    u = onp.array([1.0, 0.0, 0.0])
                elif i_or == 1:
                    u = onp.ones(3) / onp.sqrt(3)
                else:
                    v = rng.normal(size=3); u = v / onp.linalg.norm(v)
                pa = centre + off
                pb = pa + u * r
                fb = onp.asarray(pf(jnp.asarray(pa), jnp.asarray(pb)))
                vals.append(float(fb @ u))                     # radial component (negative = attraction toward A)
                vecs.append(float(onp.linalg.norm(fb - (fb @ u) * u)))   # transverse part: the anisotropy
        vals = onp.asarray(vals)
        rows.append(dict(r=float(r), r_over_dx=float(r / DX), F_PM_pair=float(vals.mean()), std=float(vals.std()),
                         transverse_rms=float(onp.sqrt(onp.mean(onp.square(vecs)))), n=len(vals)))
        print(f"  r = {r:7.4f} ({r / DX:5.3f} dx)  F_PM_pair {vals.mean():+.5e}  scatter {vals.std():.1e}  transverse {rows[-1]['transverse_rms']:.1e}", flush=True)
    r_arr = onp.asarray([z["r"] for z in rows]); f_arr = onp.asarray([z["F_PM_pair"] for z in rows])
    tail = r_arr >= 3.0 * DX
    gm_eff = float(onp.mean(-f_arr[tail] * r_arr[tail] ** 2))
    gm_an = DX ** 3 / (4 * onp.pi)
    print(f"[fit] Gm_effective (tail r >= 3 dx) {gm_eff:.5f}; analytic dx^3 / 4 pi = {gm_an:.5f} (ratio {gm_eff / gm_an:.4f}); {time.time() - t0:.0f} s", flush=True)
    rec = dict(dx=DX, alpha=ALPHA, LP=LP, gm_effective=gm_eff, gm_analytic=gm_an, rows=rows, n_sub=n_sub, n_orient=n_orient,
               note="F_PM_pair = radial force on B from a unit mass at A on the convf operator (CIC, multilevel SR + open far field, split 1.8*4*dx), B's self-deposit removed")
    out = REPO / "results" / ((f"pp_pairforce_dx{DX:.4f}.json" if ALPHA == 1.8 else f"pp_pairforce_dx{DX:.4f}_a{ALPHA:g}.json")
                              .replace(".json", (f"_soft{os.environ['SR_SOFT']}" if os.environ.get("SR_SOFT") else "") + ".json"))
    out.write_text(json.dumps(rec, indent=1))
    print(f"[fit] wrote {out}")
    # the correction at a few softenings: where it falls below 1% of F_exact
    for eps in (0.15, 0.2, 0.3, 0.45, 0.6, 0.9):
        fe = -gm_eff * r_arr / (r_arr ** 2 + eps ** 2) ** 1.5
        rel = onp.abs(fe - f_arr) / onp.abs(fe)
        idx = len(r_arr)
        for i in range(len(r_arr) - 1, -1, -1):
            if rel[i] < 0.01:
                idx = i
            else:
                break
        rc = r_arr[min(idx, len(r_arr) - 1)]
        print(f"  eps {eps:.2f} Mpc/h ({eps / DX:.3f} dx): |Delta_F| < 1% of F_exact beyond r = {rc:.3f} Mpc/h ({rc / DX:.2f} dx); "
              f"Delta_F / F_exact at 0.5 / 1 / 1.5 / 2 dx: " + " / ".join(f"{onp.interp(m * DX, r_arr, (fe - f_arr) / onp.abs(fe)):+.3f}" for m in (0.5, 1, 1.5, 2)))


if __name__ == "__main__":
    main()
