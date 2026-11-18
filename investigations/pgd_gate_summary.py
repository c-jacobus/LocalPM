"""PGD gate summary (2026-11-05): the 9.72 fixed-phase matter P(k) likelihood (1x cb set) on Abacus boxes, Laplace at the truth per in-loop
PGD force strength g (omega_hmc_open OM_PGDL=f; g = 0 = no PGD). Per box and k_max: U(truth), the quadratic minimum U_min = U0 - g'H^-1 g/2,
and the MAP pulls (Newton step / Laplace sigma) of (omega_m, ln A_s, h); 'free g' = the g minimising U_min (quadratic through the grid),
pulls interpolated there. -> results/pgd_gate_summary.json"""
import json
from pathlib import Path
import numpy as onp
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm"); OUT = Path(__file__).resolve().parents[1] / "results" / "pgd_gate_summary.json"
GS = [0.0, 0.3, 0.6, 0.9, 1.2]; rec = {}
for ph in ("3001", "3005", "3013"):
    for k in ("0.3", "0.4"):
        rows = []
        for g in GS:
            f = R / f"laplace_ph{ph}_abacus_pk_k{k}_cb_pgdgate_g{g:g}.npz"
            if not f.exists():
                continue
            z = onp.load(f); H, gr = z["H"], z["g"]
            Ci = onp.linalg.inv(H); sd = onp.sqrt(onp.diag(Ci)); sh = -Ci @ gr
            rows.append(dict(g=g, U0=float(z["U0"]), Umin=float(z["U0"] - 0.5 * gr @ Ci @ gr), pull=(sh / sd).tolist(), sd=sd.tolist()))
        if len(rows) < 3:
            continue
        gg = onp.array([r["g"] for r in rows]); um = onp.array([r["Umin"] for r in rows]); P = onp.array([r["pull"] for r in rows])
        c = onp.polyfit(gg, um, 2); gfree = float(onp.clip(-c[1] / (2 * c[0]), gg.min(), gg.max())) if c[0] > 0 else float(gg[onp.argmin(um)])
        pfree = [float(onp.interp(gfree, gg, P[:, i])) for i in range(3)]
        rec[f"ph{ph}_k{k}"] = dict(rows=rows, g_free=gfree, pull_free=pfree)
        print(f"ph{ph} k_max {k}:")
        for r in rows:
            print(f"   g {r['g']:.1f}: U(truth) {r['U0']:9.1f}  U_min {r['Umin']:9.1f}  pulls omega_m / lnA / h " + " / ".join(f"{v:+6.2f}" for v in r["pull"]))
        print(f"   FREE g -> {gfree:.2f}: pulls " + " / ".join(f"{v:+6.2f}" for v in pfree))
OUT.write_text(json.dumps(rec, indent=1)); print("wrote", OUT)
