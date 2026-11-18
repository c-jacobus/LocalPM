"""Is the Omega_m <-> phase ridge captured by a dense mass block? (2026-10-27; SAMPLING_RESULTS 9.26). At a state (the truth by default)
in the chain's coordinates (OM_PARAM=partial): h = d(dU/ds)/dOm by a central difference of the gradient, m = d2U/dOm2, D = 1 + F(k)
(the chain's phase mass). rho^2 = h^T D^-1 h / m; conditional sigma = 1/sqrt(m), Schur marginal sigma = 1/sqrt(m - h^T D^-1 h).
Saves h for a block mass (OM_MASS_DENSE).   python omega_dense_mass_probe.py OUT.npz"""
import json, os, sys, time
from pathlib import Path
import numpy as onp
R = "/pscratch/sd/c/cjacobus/hyppm_runs"
for k, v in dict(OM_FORWARD="split", OM_SEED="0", OM_RES="128", OM_BOX="250.0", OM_NC="128", OM_BUF="16", OM_PARAM="partial",
                 OM_TRACER="heft", OM_FOG_KERNEL="exact", OM_WORDER_NB="3", OM_WORDER_PAINT="3", OM_PAINT_CHUNK="1048576", OM_LIK_GPYR="2",
                 OM_FISHER=f"{R}/omega_fisher_per128_nb3p3_g2.npy", OM_LO="0.1", OM_HI="0.7", OM_TAG="densemass").items():
    os.environ.setdefault(k, v)
out = sys.argv[1]
sys.argv = [sys.argv[0], "run"]
import omega_hmc_open as OH                                            # noqa: E402
import jax, jax.numpy as jnp                                            # noqa: E402
PO = OH.Posterior()
s, om = PO.s_true, OH.OM_TRUE
if os.environ.get("DM_STATE"):                                         # a chain snapshot (snap_*.npz: PHYSICAL s, om) -> chain coords
    z = onp.load(os.environ["DM_STATE"]); om = float(z["om"]); s = jnp.asarray(z["s"])
Mk = jnp.asarray(1.0 + onp.load(os.environ["OM_FISHER"]))
rec = dict(om=om)
for dlt in (1e-3, 3e-4):
    _, gp, wp = PO.grad(s, om + dlt); _, gm, wm = PO.grad(s, om - dlt)
    h = (gp - gm) / (2 * dlt); m = (wp - wm) / (2 * dlt)
    hk = jnp.fft.rfftn(h)
    wH = onp.full(hk.shape[-1], 2.0); wH[0] = 1.0; wH[-1] = 1.0
    hDh = float(jnp.sum(jnp.asarray(wH) * jnp.abs(hk) ** 2 / Mk) / h.size)       # h^T D^-1 h, D diagonal in Fourier (Parseval)
    rho2 = hDh / m
    rec[f"d{dlt}"] = dict(m=m, hDh=hDh, rho2=rho2, sig_cond=float(1 / onp.sqrt(m)),
                          sig_marg=float(1 / onp.sqrt(m - hDh)) if m > hDh else float("nan"))
    print(f"[dense] dOm {dlt}: m = d2U/dOm2 {m:.4e}; h^T D^-1 h {hDh:.4e}; rho^2 {rho2:.4f}; sigma(Om|s) {1 / onp.sqrt(m):.4f}; "
          f"Schur marginal sigma {rec[f'd{dlt}']['sig_marg']:.4f}", flush=True)
# where in k the coupling lives
km = OH.kgrid()
cum = onp.asarray(jnp.asarray(wH) * jnp.abs(hk) ** 2 / Mk / h.size)
for kc in (0.05, 0.1, 0.2, 0.4):
    print(f"   share of h^T D^-1 h at k < {kc}: {cum[km < kc].sum() / cum.sum():.3f}", flush=True)
onp.savez(out, h=onp.asarray(h), m=m, om=om, Mk=onp.asarray(Mk))
Path(__file__).resolve().parents[1].joinpath("results", "omega_dense_mass_probe.json").write_text(json.dumps(rec, indent=1))
