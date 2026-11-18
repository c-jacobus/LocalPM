"""SAMPLING_RESULTS.md 9.12: what limits the step in practice? Leapfrog in the phases only (Omega_m held, whitened s,
mass Mk = 1 + F(k) from the chain's state), the SAME momentum, L steps, at a list of fixed step sizes; reports |dH| per
eps and the log-log slope (2 = smooth surface; < 2 = kink-dominated energy errors; a jump = linear instability, whose
bound is 2 / sqrt(lambda_max) from omega_stiff_direction.py). Also splits dH into its kinetic, prior and likelihood
parts at the end of each trajectory.
    OM_... python omega_dh_scan.py TAG CHAIN [L=20] [EPS=0.001,0.002,0.005,0.01,0.02,0.035]  -> results/omega_dhscan_<TAG>_c<C>.json"""
import json, sys, time
from pathlib import Path
import numpy as onp
import jax, jax.numpy as jnp
sys.path.insert(0, str(Path(__file__).resolve().parent))
import omega_hmc_open as OH                                   # noqa: E402

R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); RES = Path(__file__).resolve().parents[1] / "results"
tag, c = sys.argv[1], int(sys.argv[2])
L = int(sys.argv[3]) if len(sys.argv) > 3 else 20
EPS = [float(e) for e in (sys.argv[4] if len(sys.argv) > 4 else "0.001,0.002,0.005,0.01,0.02,0.035").split(",")]
t0 = time.time()
PO = OH.Posterior()
z = onp.load(R / f"omega_hmc_{tag}" / f"chain{c}" / "state.npz", allow_pickle=True)
da = json.loads(str(z["da"])); om = float(z["om"])
sp = onp.asarray(z["s"], onp.float64)
Cf = R / f"omega_hmc_{tag}" / f"chain{c}" / "shear_C_current.npy"
if Cf.exists() and da.get("relax_done"):
    sp = sp + onp.load(Cf) * (om - float(da["theta_ref"]))
s0 = jnp.asarray(sp); Mk = jnp.asarray(z["Mk"]); SH = OH.SHAPE
p = OH.pack(om)
vg = lambda x: PO.vg_(x, p["sqrt_var"], p["vfac"], p["tab"], PO.data)
Minv = lambda v: jnp.fft.irfftn(jnp.fft.rfftn(v) / Mk, s=SH)
p0 = jnp.fft.irfftn(jnp.fft.rfftn(jax.random.normal(jax.random.PRNGKey(11), SH)) * jnp.sqrt(Mk), s=SH)
K = lambda q: 0.5 * float(jnp.vdot(q, Minv(q)))
u0, g0 = vg(s0); u0 = float(u0); K0 = K(p0); pr0 = 0.5 * float(jnp.sum(s0 * s0))
rows = []
for eps in EPS:
    s, q, g = s0, p0, g0
    ok = True
    for _ in range(L):
        q = q - 0.5 * eps * g
        s = s + eps * Minv(q)
        u, g = vg(s)
        if not onp.isfinite(float(u)):
            ok = False; break
        q = q - 0.5 * eps * g
    u = float(u); K1 = K(q); pr1 = 0.5 * float(jnp.sum(s * s))
    dH = (u + K1) - (u0 + K0) if ok else float("inf")
    rows.append(dict(eps=eps, dH=dH, dK=K1 - K0, dprior=pr1 - pr0, dlik=(u - pr1) - (u0 - pr0), move=float(jnp.linalg.norm(s - s0))))
    print(f"[dh {tag}] eps {eps:.4f} L {L}: dH {dH:+.3e}  (dK {K1 - K0:+.3e}, dprior {pr1 - pr0:+.3e}, dlik {(u - pr1) - (u0 - pr0):+.3e}) "
          f"|ds| {rows[-1]['move']:.3e}  ({time.time() - t0:.0f}s)", flush=True)
fin = [r_ for r_ in rows if onp.isfinite(r_["dH"]) and abs(r_["dH"]) > 0]
sl = [float(onp.log(abs(b["dH"]) / abs(a["dH"])) / onp.log(b["eps"] / a["eps"])) for a, b in zip(fin[:-1], fin[1:])]
print("[dh] successive log-log slopes of |dH| vs eps: " + " ".join(f"{v:.2f}" for v in sl))
(RES / f"omega_dhscan_{tag}_c{c}{OH.os.environ.get('OM_STIFF_LABEL', '')}.json").write_text(json.dumps(dict(tag=tag, chain=c, om=om, L=L, rows=rows, slopes=sl), indent=1))
