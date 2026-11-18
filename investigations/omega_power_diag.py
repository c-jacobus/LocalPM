"""REALISTIC_HALO_MODEL.md 7.27 (2026-10-11): why do the truth-free joint (Omega_m, phases) chains drift to high Omega_m?
Scale-by-scale anatomy, INSIDE THE FOOTPRINT, of chain states vs the truth, at each state's own Omega_m:
  * A_lin(k): windowed power of delta_L whitened by the TRUE cosmology's P_lin (delta_L / S(Om_true)); 1 for a field with
    the true cosmology's spectrum; a field drawn at a higher Omega_m (fixed sigma_8) reads > 1 at high k;
  * A_own(k): the same whitened by the state's OWN P_lin(Om) (the prior's expectation is 1 at any Omega_m);
  * r_lin(k): correlation of delta_L with the truth's (diagnostic only -- the truth is not used by the sampler);
  * the evolved galaxy field: P_model / P_data and r(model, data), per k bin, footprint only;
  * chi^2 per footprint cell of the likelihood (exact target) and U.
Windowed spectra: FFT of the footprint-masked field on the super-box, |.|^2 / (f_obs N) per log k bin (12 bins) -- a
unit white field reads 1 exactly in expectation. Reads states from $PSCRATCH (omega_hmc_<TAG>/chain<k>/state.npz).
    OM_PARAM=partial OM_FISHER=.../omega_fisher_128.npy python omega_power_diag.py TAG1[,TAG2...] [wfcr]
        -> results/omega_power_diag.json (+ printed table)"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp
import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import omega_hmc_open as OH                                   # noqa: E402

R = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
RESDIR = Path(__file__).resolve().parents[1] / "results"
log = OH.log


def main(tags, with_wfcr):
    t0 = time.time()
    PO = OH.Posterior()
    SH, RES, NC, O = OH.SHAPE, OH.RES, OH.NC, OH.ORIGIN
    km = OH.kgrid()
    w = onp.full(km.shape[-1], 2.0); w[0] = 1.0; w[-1] = 1.0
    wH = onp.broadcast_to(w, km.shape) * (km > 0)
    kb = onp.geomspace(km[km > 0].min() * 0.999, km.max() * 1.001, 13)
    bi = onp.clip(onp.digitize(km, kb) - 1, 0, 11)
    kc = onp.sqrt(kb[1:] * kb[:-1])
    fp = onp.zeros(SH); fp[O:O + NC, O:O + NC, O:O + NC] = 1.0
    f_obs = fp.mean(); N = float(RES ** 3)
    bsum = lambda a: onp.bincount(bi.ravel(), (wH * a).ravel(), 12)
    nb = bsum(onp.ones(km.shape))
    S_true = onp.asarray(OH.pack(OH.OM_TRUE)["sqrt_var"])

    def wspec(a, b=None):
        ah = onp.fft.rfftn(a * fp); bh = ah if b is None else onp.fft.rfftn(b * fp)
        return bsum((ah * bh.conj()).real) / (nb * f_obs * N)

    # the galaxy field: footprint cube itself; embedded in the super-box for the same windowed estimator
    emb = lambda g: onp.asarray(jnp.zeros(SH).at[O:O + NC, O:O + NC, O:O + NC].set(g - g.mean()))
    D = emb(onp.asarray(PO.data))
    PD = wspec(D)
    dL_true = onp.asarray(jnp.fft.irfftn(jnp.fft.rfftn(PO.s_true) * PO.p0["sqrt_var"], s=SH))
    PT = wspec(dL_true)

    def anatomy(name, s, om):
        p = OH.pack(om)
        fe = PO.fe(om)
        dL = onp.asarray(jnp.fft.irfftn(jnp.fft.rfftn(jnp.asarray(s)) * fe, s=SH))
        Sown = onp.asarray(p["sqrt_var"])
        wt = lambda x, S: onp.fft.irfftn(onp.where(S > 0, onp.fft.rfftn(x) / onp.where(S > 0, S, 1.0), 0.0), s=SH)
        A_lin = wspec(wt(dL, S_true)); A_own = wspec(wt(dL, Sown))
        r_lin = wspec(dL, dL_true) / onp.sqrt(wspec(dL) * PT)
        g = onp.asarray(PO.galaxy(jnp.asarray(s), fe, p["vfac"], p["tab"]))
        G = emb(g)
        PG = wspec(G)
        r_g = wspec(G, D) / onp.sqrt(PG * PD)
        chi2 = float(OH.N_BAR * OH.DX ** 3 * ((g - onp.asarray(PO.data)) ** 2).mean())
        keep = PO.Tk; PO.Tk = None
        u = PO.U(jnp.asarray(s), om); PO.Tk = keep
        row = dict(name=name, om=float(om), U=float(u), chi2_per_cell=chi2, A_lin=A_lin.tolist(), A_own=A_own.tolist(),
                   r_lin=r_lin.tolist(), Pg_ratio=(PG / PD).tolist(), r_g=r_g.tolist(), gbar=float(g.mean()))
        log(f"{name:22s} Om {om:.4f} U {u:12.1f} chi2/cell {chi2:.4f} gbar {g.mean():.3f}  ({time.time() - t0:.0f}s)")
        return row

    rows = [anatomy("truth", PO.s_true, OH.OM_TRUE)]
    for tag in tags:
        for c in range(4):
            f = R / f"omega_hmc_{tag}" / f"chain{c}" / "state.npz"
            if not f.exists():
                continue
            z = onp.load(f, allow_pickle=True)
            if str(z.get("coords", "partial")) != "partial":
                continue
            rows.append(anatomy(f"{tag}/c{c}", z["s"], float(z["om"])))
    if os.environ.get("DIAG_SNAPS"):                  # the history: every snapshot of these tags (OM_SNAP_EVERY runs)
        for tag in os.environ["DIAG_SNAPS"].split(","):
            for c in range(4):
                for f in sorted((R / f"omega_hmc_{tag}" / f"chain{c}").glob("snap_*.npz")):
                    z = onp.load(f)
                    rows.append(anatomy(f"{tag}/c{c}/{f.stem[5:]}", z["s"].astype(onp.float64), float(z["om"])))
    if with_wfcr:
        for c, om in ((0, None), (2, None)):
            om = float(onp.random.default_rng(9000 + c).uniform(OH.LO + 0.02, OH.HI - 0.02))
            rows.append(anatomy(f"wfcr start c{c}", PO.wfcr(om, 4242 + 100 * c), om))
        rows.append(anatomy("wfcr at Om_true", PO.wfcr(OH.OM_TRUE, 4242), OH.OM_TRUE))
    if os.environ.get("DIAG_PCG", "0") == "1":                # the masked-PCG Hoffman-Ribak start (2026-10-11)
        for c in (0, 1, 2, 3):
            om = float(onp.random.default_rng(9000 + c).uniform(OH.LO + 0.02, OH.HI - 0.02))
            rows.append(anatomy(f"pcg start c{c}", PO.wfcr_pcg(om, 4242 + 100 * c), om))
        rows.append(anatomy("pcg at Om_true", PO.wfcr_pcg(OH.OM_TRUE, 4242), OH.OM_TRUE))
    out = dict(k=kc.tolist(), modes=nb.tolist(), f_obs=f_obs, rows=rows)
    (RESDIR / os.environ.get("DIAG_OUT", "omega_power_diag.json")).write_text(json.dumps(out, indent=1))
    sel = [i for i in range(12) if 0.03 < kc[i] < 1.2]
    hdr = "k: " + " ".join(f"{kc[i]:6.3f}" for i in sel)
    for key in ("A_lin", "A_own", "r_lin", "Pg_ratio", "r_g"):
        log(f"\n== {key}   {hdr}")
        for r_ in rows:
            log(f"{r_['name']:22s} " + " ".join(f"{r_[key][i]:6.3f}" for i in sel))
    log(f"-> {RESDIR / 'omega_power_diag.json'}")


if __name__ == "__main__":
    main(sys.argv[1].split(","), len(sys.argv) > 2 and sys.argv[2] == "wfcr")
