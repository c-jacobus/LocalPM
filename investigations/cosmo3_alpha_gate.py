"""Gate for the sampled FoG strength (SAMPLING_RESULTS 9.144): (1) forward with tab['vir_alpha'] = OM_VIR_ALPHA equals the forward without the key;
(2) dU/dalpha by autodiff against a central finite difference, U = 1/2 sum Tk |d - model(alpha)|^2-like scalar on a self-mock; (3) the field responds.
    source cosmo3_sbi_env.sh (RES=128); python cosmo3_alpha_gate.py   -> results/gate_fog_alpha.json"""
import json, os, sys
from pathlib import Path
import numpy as onp
sys.argv = [sys.argv[0], "none"]
import jax, jax.numpy as jnp                           # noqa: E402
import cosmo3_sbi_score as S                           # noqa: E402
M = S.M; p = jnp.asarray(S.P0); A0 = float(os.environ.get("OM_VIR_ALPHA", 0.6)); rng = onp.random.default_rng(3); s = jnp.asarray(rng.standard_normal(M.SHAPE)); Sv, vf, tb = S.T3.pack(p[:3])


def model(a):
    G = S.GCH(s, Sv, vf, tb if a is None else dict(tb, vir_alpha=a)); Gf, dd = S.SPF(G, jnp.zeros(M.SHAPE)); return -dd + jnp.tensordot(p[3:], Gf, 1)


m0 = model(None); m1 = model(jnp.asarray(A0)); d = model(jnp.asarray(0.9)) + jnp.asarray(rng.standard_normal(M.SHAPE)) / onp.sqrt(M.N_BAR * M.DX ** 3)
same = float(jnp.max(jnp.abs(m1 - m0))); U = lambda a: 0.5 * M.N_BAR * M.DX ** 3 * jnp.sum((d - model(a)) ** 2); g = float(jax.grad(U)(jnp.asarray(A0))); h = 1e-4
fd = float((U(jnp.asarray(A0 + h)) - U(jnp.asarray(A0 - h))) / (2 * h)); resp = float(jnp.std(model(jnp.asarray(0.9)) - m0) / jnp.std(m0))
scan = {a: float(U(jnp.asarray(a))) for a in (0.5, 0.7, 0.9, 1.1, 1.3)}; amin = min(scan, key=scan.get)
print(f"[gate] RES {M.RES}: (1) max |model(tab alpha = {A0}) - model(default)| = {same:.2e}   (2) dU/dalpha autodiff {g:.6e}  FD {fd:.6e}  rel {abs(g - fd) / abs(fd):.2e}"
      f"   (3) rms change of the field alpha {A0} -> 0.9: {resp:.4f} of its sigma;  U(alpha) on a mock made at 0.9: {scan} -> minimum at {amin}")
ok = same < 1e-9 and abs(g - fd) / abs(fd) < 1e-4 and amin == 0.9
(Path(__file__).resolve().parents[1] / "results" / "gate_fog_alpha.json").write_text(json.dumps(dict(res=M.RES, same=same, grad=g, fd=fd, response=resp, scan=scan, passed=bool(ok)), indent=1)); print("[gate]", "PASS" if ok else "FAIL")
