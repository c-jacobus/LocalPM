"""Fiducial simulations for the mean MAP score at a given FoG strength (SAMPLING_RESULTS 9.143): N self-mocks at the bank's fiducial p0 with THIS
process's OM_VIR_ALPHA (white noise 1/N_BAR, as the bank), written in the SBI format next to the Abacus 1 Gpc/h data (index 100).
    source cosmo3_sbi_env.sh (RES=256); export OM_VIR_ALPHA=a; SB_RUN=aba256_a<a> SB_N=0 python cosmo3_muse_alpha_sims.py [N=8]
"""
import shutil, sys
import numpy as onp
N = int(sys.argv[1]) if len(sys.argv) > 1 else 8; sys.argv = [sys.argv[0], "none"]
import jax.numpy as jnp                                # noqa: E402
import cosmo3_sbi_score as S                           # noqa: E402
M = S.M; p = S.P0; Sv, vf, tb = S.T3.pack(jnp.asarray(p[:3])); s8 = float(S.T3.jit_s8(jnp.asarray(p[:3]))); S.RUN.mkdir(parents=True, exist_ok=True)
for i in range(N):
    rng = onp.random.default_rng(770000 + i); s = rng.standard_normal(M.SHAPE); G = S.GCH(jnp.asarray(s), Sv, vf, tb); Gf, dd = S.SPF(G, jnp.zeros(M.SHAPE))
    d = onp.asarray(-dd + jnp.tensordot(jnp.asarray(p[3:]), Gf, 1)) + rng.standard_normal(M.SHAPE) / onp.sqrt(M.N_BAR * M.DX ** 3)
    onp.savez(S.RUN / f"sim_{i:05d}.npz", d=d.astype(onp.float32), p=p, pk=S.pk_summary(d), s8=s8); print(f"[alpha sims] {S.RUN.name} sim {i}: mean {d.mean():.4f} sigma {d.std():.3f}", flush=True)
z = onp.load(S.RUN.parent / "cosmo3_sbi_aba256/sim_00100.npz"); d = z["d"].astype(float); onp.savez(S.RUN / "sim_00100.npz", d=d.astype(onp.float32), p=p, pk=S.pk_summary(d), s8=s8); print("[alpha sims] Abacus data -> sim_00100")
