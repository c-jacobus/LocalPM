"""Gate G1 -- fit and transition sweep (FFT_FREE_IC_LPT.md sec 4/G1). Not pass/fail; produces the
sec 2.2 table with measured entries and resolves P3 (M), P4 (sigma_max vs 1/k_s), P7 (signs).

Interpretation recorded in FFT_FREE_IC_RESULTS.md: the fit band is [k_lo, k_hi] with
k_lo = k_Nyq,coarse = 3 k_s (the doc's sec 2.1 statement) and k_hi = k_band = 0.65 k_Nyq,fine
(G2: no positive Gaussian sum with sigma_min >= 0.4h reaches the fine Nyquist, and band-optimised
stencils are exact only inside k_band). Stencils: "bandopt" below 1.2h, sampled above, trunc 5 sigma.
The doc's own construction (sampled stencils, trunc 4, band to k_Nyq) is run alongside as the
registered-as-written arm.

    python tests/gates/g1.py
"""
import sys
import os

import numpy as onp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from hyppm.ic import gauss_fit as gf  # noqa: E402
from hyppm.ic.ledger import record  # noqa: E402

H = 1000.0 / 512
KN = onp.pi / H
K_HI = 0.65 * KN
TRUNC = 5.0
TOL = 1e-3
DISP_BUF = 25.0          # sCOLA's displacement buffer, doc sec 2.2
L_CHUNK = 1000.0
L_SURVEY = 6000.0
BW = 2.5e12              # bytes/s, doc Appendix A
PASSES = {"both": 9, "delta": 3, "phi": 8}


def best_fit(kind, k_lo, pk, stencil):
    """Smallest-M fit meeting TOL over sigma_min_h in a small grid; if none does, the lowest error."""
    best = None
    for smin in ([0.4, 0.5, 0.6] if stencil == "bandopt" else [0.6]):
        kw = dict(kband=K_HI, trunc=TRUNC) if stencil == "bandopt" else dict(trunc=4.0)
        k_hi = K_HI if stencil == "bandopt" else KN
        r = gf.fit_operator(kind, k_lo, k_hi, H, pk, nonneg=True, sigma_min_h=smin, tol=TOL,
                            prune=True, n_dir=48, **kw)
        key = (r.err_avg > TOL, r.M if r.err_avg <= TOL else 0, r.err_avg)
        if best is None or key < best[0]:
            best = (key, r, smin)
    return best[1], best[2]


def main():
    pk = gf.load_pk()
    rows = []
    for k_s in [0.10, 0.15, 0.20, 0.30]:
        k_lo = 3 * k_s
        row = dict(k_s=k_s, k_lo=k_lo, k_hi=K_HI)
        fits = {}
        for kind in ["delta", "phi"]:
            r, smin = best_fit(kind, k_lo, pk, "bandopt")
            free = gf.fit_operator(kind, k_lo, K_HI, H, pk, nonneg=False, sigma_min_h=smin,
                                   prune=False, n_dir=48, kband=K_HI, trunc=TRUNC)
            nz = onp.abs(free.coeffs) > 1e-9 * onp.abs(free.coeffs).max()
            fits[kind] = r
            row[kind] = dict(M=r.M, err=r.err_avg, err_all_dirs=r.err_all, sigma_min_h=smin,
                             sigmas=r.sigmas.tolist(), coeffs=r.coeffs.tolist(),
                             sigma_max=r.sigma_max,
                             free_fit=dict(err=free.err_avg, n_nonzero=int(nz.sum()),
                                           all_positive=bool(onp.all(free.coeffs[nz] > 0)),
                                           cancel=free.extra["cancel"]))
            asdoc = gf.fit_operator(kind, k_lo, KN, H, pk, nonneg=True, sigma_min_h=0.6,
                                    prune=False, n_dir=48, trunc=4.0)
            row[kind]["as_written"] = dict(err_to_kNyq=asdoc.err_avg, err_all=asdoc.err_all)
        sd = set(onp.round(fits["delta"].sigmas, 9))
        sp = set(onp.round(fits["phi"].sigmas, 9))
        passes = sum(PASSES["both"] for _ in sd & sp) + PASSES["delta"] * len(sd - sp) + \
            PASSES["phi"] * len(sp - sd)
        smax = max(fits["delta"].sigma_max, fits["phi"].sigma_max)
        op_buf = TRUNC * smax
        tot_buf = op_buf + DISP_BUF
        n_chunk = int(onp.ceil((L_CHUNK + 2 * tot_buf) / H))
        dx_lo_doc = onp.pi / (3 * k_s)
        row.update(M_union=len(sd | sp), passes=passes, sigma_max=smax, sigma_max_ks=smax * k_s,
                   op_buffer=op_buf, total_buffer=tot_buf,
                   chunk_vol_factor=((L_CHUNK + 2 * tot_buf) / L_CHUNK) ** 3, chunk_cells=n_chunk,
                   dx_lo_doc=dx_lo_doc, coarse_cells_doc=int(L_SURVEY / dx_lo_doc),
                   coarse_frac_doc=(H / dx_lo_doc) ** 3,
                   est_ms_per_chunk=1e3 * passes * 2 * 4 * n_chunk ** 3 / BW)
        rows.append(row)
        print(f"k_s={k_s:.2f} k_lo={k_lo:.2f}: M_d={fits['delta'].M} (err {fits['delta'].err_avg:.1e})"
              f" M_p={fits['phi'].M} (err {fits['phi'].err_avg:.1e}) M_union={len(sd | sp)} "
              f"sigma_max={smax:.2f} ({smax * k_s:.2f}/k_s) buffer={tot_buf:.0f} "
              f"vol={row['chunk_vol_factor']:.2f} cells={n_chunk}^3 passes={passes} "
              f"~{row['est_ms_per_chunk']:.0f} ms", flush=True)
    p3 = [r for r in rows if r["k_s"] == 0.15][0]
    record("G1", dict(
        prediction=dict(P3="M <= 12 for 1e-3 over [k_Nyq,c, k_Nyq,f] at k_s=0.15",
                        P4="sigma_max within 30% of 1/k_s",
                        P7="all c^d, c^p > 0 (else report cancel = sum|c|/max|R|, warn > 30)"),
        config=dict(h=H, k_hi=K_HI, trunc=TRUNC, tol=TOL, stencil="bandopt<1.2h, sampled above",
                    band_lower="3 k_s"),
        rows=rows,
        P3_measured=dict(M_delta=p3["delta"]["M"], M_phi=p3["phi"]["M"], M_union=p3["M_union"],
                         err_delta=p3["delta"]["err"], err_phi=p3["phi"]["err"],
                         note="band upper edge 0.65 k_Nyq, not k_Nyq: see as_written.err_to_kNyq"),
        P4_measured={r["k_s"]: r["sigma_max_ks"] for r in rows},
        P7_measured={r["k_s"]: {k: r[k]["free_fit"] for k in ["delta", "phi"]} for r in rows},
    ))


if __name__ == "__main__":
    main()
