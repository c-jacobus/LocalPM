"""SAMPLING_RESULTS 9.52: per cosmology, sims with that simulation's OWN CLASS spectrum (the header), one random sampled FoG kernel per sim, HEFT channels + coloured noise. For the bias + kernel calibration of the prior.
    python cosmo_prior_sims.py W NW LIST  (GPU; env abacus_heft_chain_env.sh, OM_FS=0)  ->  $PSCRATCH/hyppm_runs/cosmo_prior/sims/<NAME>_w<W>.npz"""
import json, os, sys, time
from pathlib import Path
import numpy as onp
W, NW, LF = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; sys.argv = sys.argv[:1]; os.environ["OM_PARAM"] = "whitened"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jax, jax.numpy as jnp, asdf, abacusnbody.data.asdf  # noqa
import omega_hmc_open as M, fog_sampled as FS
from scipy.stats import qmc
from scipy.interpolate import make_interp_spline
from discodj.cosmology.cosmo_utils import get_sigma8_squared_from_Pk as S8
OUT = Path("/pscratch/sd/c/cjacobus/hyppm_runs/cosmo_prior/sims"); OUT.mkdir(parents=True, exist_ok=True); NS = int(os.environ.get("CP_NS", 1000)); BOX, RES = 500.0, 256; PO = M.Posterior(); t0 = time.time(); state, channels = FS.make(M)
LOK = onp.array([onp.log(1.5), 0.0, 0.2]); HIK = onp.array([onp.log(9.0), 2.2, 1.0]); Rn = json.load(open(M.RESDIR / "abacus_heft_fixed_afog6.json"))["hods"]["sat"]["mean1"]
kf = 2 * onp.pi / BOX; k1 = onp.fft.fftfreq(RES, 1.0 / RES) * kf; k3 = onp.fft.rfftfreq(RES, 1.0 / RES) * kf; kx, ky, kz = onp.meshgrid(k1, k1, k3, indexing="ij"); km = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2); mu = onp.where(km > 0, kz / onp.where(km > 0, km, 1.0), 0.0); w = onp.full(km.shape, 2.0); w[..., 0] = 1.0; w[..., -1] = 1.0
ed = kf * (0.5 + 2 * onp.arange(int((0.4 / kf - 0.5) / 2) + 1)); ib = onp.digitize(km, ed) - 1; ok = (ib >= 0) & (ib < len(ed) - 1); nb = len(ed) - 1; cnt = onp.bincount(ib[ok], w[ok], nb); kc = 0.5 * (ed[1:] + ed[:-1]); ibj, wj, L2j = jnp.asarray(onp.where(ok, ib, nb)), jnp.asarray(onp.where(ok, w, 0.0)), jnp.asarray(0.5 * (3 * mu ** 2 - 1)); norm = BOX ** 3 / RES ** 6
Pe = onp.interp(km, kc, onp.asarray(Rn["Pe"])); filt = jnp.asarray(onp.where(km > 0, onp.sqrt(Pe * M.N_BAR), 0.0)); sig_n = 1.0 / onp.sqrt(M.N_BAR * M.DX ** 3)
@jax.jit
def cross(G):
    F = jax.vmap(jnp.fft.rfftn)(G); K = G.shape[0]
    def one(i, j):
        P = (F[i] * jnp.conj(F[j])).real * norm * wj
        return jnp.stack([jax.ops.segment_sum(P.ravel(), ibj.ravel(), nb + 1)[:-1], 5 * jax.ops.segment_sum((P * L2j).ravel(), ibj.ravel(), nb + 1)[:-1]])
    X = jnp.stack([jnp.stack([one(i, j) for j in range(K)], -1) for i in range(K)], -1)
    return X / jnp.asarray(cnt)[None, :, None, None], jnp.mean(G, axis=(1, 2, 3))
AMPK = 0.8079 / 0.81242777   # the header's CLASS file is CDM + baryons: sigma_8 at c000 reads 0.8124 for Abacus's total-matter 0.8079. One constant, measured at c000, keeps every cosmology on the c000 emulator's total-matter convention (same neutrino mass in all)
kg = onp.where(km > 0, km, 1.0); hd = asdf.open("/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/abacussummit_headers.asdf"); k8 = onp.geomspace(1e-5, 1e3, 1000)
for NAME in [l.strip() for l in open(LF) if l.strip()]:
    f = OUT / f"{NAME}_w{W}.npz"
    if f.exists():
        continue
    t_ = hd.tree[NAME]; par = t_["param"]; T = t_["CLASS_power_spectrum"]; kk = onp.asarray(T["k (h/Mpc)"], float); PP = onp.asarray(T["P (Mpc/h)^3"], float); Om = float(par["Omega_M"]); h_ = float(par["H0"]) / 100; c_ = M.build_cosmo(Om).cosmo; zf = float(par["ZD_Pk_file_redshift"]); gf = float(c_.Dplus(1.0)) / float(c_.Dplus(1 / (1 + zf)))
    lnP = lambda q: onp.interp(onp.log(q), onp.log(kk), onp.log(PP)) + 2 * onp.log(gf) + 2 * onp.log(AMPK); s8 = float(onp.sqrt(S8(jnp.asarray(k8), jnp.asarray(onp.exp(lnP(k8))))))
    Sk = jnp.asarray(onp.where(km > 0, onp.exp(0.5 * lnP(kg)) / M.DX ** 1.5, 0.0)); _s, vf, tb = M.split_table()["ev"](Om); ctrl = dict(Om=Om, h=h_, s8=s8, n_s=float(par["n_s"]), ob=float(par["omega_b"]), oc=float(par["omega_cdm"]), N_ur=float(par.get("N_ur", 2.0328)))
    print(f"[sim] worker {W} {NAME}: {ctrl} ({time.time() - t0:.0f}s)", flush=True)
    U = qmc.Sobol(3, scramble=True, seed=sum(map(ord, NAME))).random(NS); FK = LOK + U * (HIK - LOK); seed0 = 10_000 * (sum(map(ord, NAME)) % 997); Xs, ms, ids = [], [], []
    for i in range(NS)[W::NW]:
        s = jnp.asarray(onp.random.default_rng(seed0 + i).standard_normal(M.SHAPE)); spos, ops, pL = state(s, Sk, vf, tb); G = channels(spos, ops, pL, float(FK[i, 0]) - 1.5 * float(FK[i, 1]), float(FK[i, 1]), float(FK[i, 2]), jax.random.PRNGKey(seed0 + i)); n = jnp.fft.irfftn(jnp.fft.rfftn(jnp.asarray(onp.random.default_rng(seed0 + i + 500_000).standard_normal(M.SHAPE) * sig_n)) * filt, s=M.SHAPE); X, m = cross(jnp.concatenate([G, n[None]])); Xs.append(onp.asarray(X)); ms.append(onp.asarray(m)); ids.append(i)
    onp.savez(str(f) + ".tmp.npz", X=onp.array(Xs), m=onp.array(ms), fk=FK[ids], ids=onp.array(ids), kc=kc, cnt=cnt, ctrl=json.dumps(ctrl)); os.replace(str(f) + ".tmp.npz", f); print(f"[sim] worker {W} {NAME} done ({time.time() - t0:.0f}s)", flush=True)
print(f"[sim] worker {W} ALL DONE", flush=True)
