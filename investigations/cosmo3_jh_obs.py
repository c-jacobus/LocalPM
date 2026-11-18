"""The joint-HMC self-mock (cosmo3_muse.py sim_at's random stream: phases, 4 unused normals, noise) written in the SBI format, so the SBI bank can
give the P(k)-only and field-summary posteriors of the SAME data (SAMPLING_RESULTS 9.132 / 9.134).
    source cosmo3_sbi_env.sh (RES=...); SB_RUN=<obs run> SB_N=0 python cosmo3_jh_obs.py [SEED]     -> $R/cosmo3_sbi_<obs run>/sim_00000.npz, strue_00000.npy
then compress with the bank's own recipe (cosmo3_sbi_score.py comp, SB_N=1) and fit with ABA_TAG=<obs run> cosmo3_sbi_abacus.py fit BANK."""
import sys
import numpy as onp
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1000; sys.argv = [sys.argv[0], "none"]
import jax.numpy as jnp                                # noqa: E402
import cosmo3_sbi_score as S                           # noqa: E402
M = S.M; p = S.P0; rng = onp.random.default_rng(SEED); s = rng.standard_normal(M.SHAPE); _ = rng.standard_normal(4)
Sv, vf, tb = S.T3.pack(jnp.asarray(p[:3])); G = S.GCH(jnp.asarray(s), Sv, vf, tb); Gf, dd = S.SPF(G, jnp.zeros(M.SHAPE)); n = rng.standard_normal(M.SHAPE) / onp.sqrt(M.N_BAR * M.DX ** 3)
d = onp.asarray(-dd + jnp.tensordot(jnp.asarray(p[3:]), Gf, 1)) + n; s8 = float(S.T3.jit_s8(jnp.asarray(p[:3])))
print(f"[obs] RES {M.RES} BOX {M.BOX} seed {SEED} at p0 {onp.round(p, 4)} (sigma_8 {s8:.4f}): mean {d.mean():.4f} sigma {d.std():.3f} skew {((d - d.mean()) ** 3).mean() / d.std() ** 3:+.2f} max {d.max():.1f}")
onp.savez(S.RUN / "sim_00000.npz", d=d.astype(onp.float32), p=p, pk=S.pk_summary(d), s8=s8); onp.save(S.RUN / "strue_00000.npy", s.astype(onp.float32))
