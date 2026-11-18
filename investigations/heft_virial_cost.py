"""SAMPLING_RESULTS 9.82: what the deep-well LOS width costs at the field level, one arm per PROCESS (clean peak memory), on 9.74's periodic
256^3 / 500 Mpc/h forward (heft_virial_env.sh, BFC allocator for the peak statistic). The field-level quantity an HMC needs:
U(s) = 0.5 sum_{k <= 0.3} w |d_k - sum_i c_i G_ik(s)|^2 / N  and its gradient w.r.t. the 256^3 phases s, coefficients held.
    python heft_virial_cost.py ARM      ARM = none | mix | thr | thr_noD (thr with the depth precomputed, to split the cost)
Times: compile, then the median of 5 warm calls of the forward U and of value_and_grad; peak = device peak_bytes_in_use."""
import json
import sys
import time
from pathlib import Path
import numpy as onp
ARM = sys.argv[1]; sys.argv = [sys.argv[0], "import"]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import heft_virial_profile as HV                       # noqa: E402
import jax                                             # noqa: E402
import jax.numpy as jnp                                # noqa: E402
from hyppm.paint import deposit_plain                  # noqa: E402
RES, BOX, DX = HV.RES, HV.BOX, HV.DX; CH = HV.CH
import os as _os; MF_ = _os.environ.get("OM_MF"); assert MF_ in ("1", "2"), "set OM_MF explicitly (user 2026-11-05: specify the mesh)"
nbody, lpt2 = HV.nbody, HV.lpt2; T3 = HV.T3; PH = "3001"
th = jnp.asarray([HV.OMT * HV.HT ** 2, float(T3.lnA_at_sigma8(HV.OMT, HV.S8T, HV.HT)), HV.HT])
s0 = jnp.asarray(onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm/data_ph{PH}_cbmf2.npz")["s"].astype(onp.float64))
T = onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/abacus_tracer_val/ph{PH}.npz")["T_sat"].astype(onp.float64); Fd = jnp.asarray(onp.fft.rfftn(T / T.mean() - 1.0))
G_ = json.load(open(Path(__file__).resolve().parents[1] / "results" / "heft_virial_grid_k0.3.json"))["variants"]
VN = {"none": "none", "mix": "mix_s10_f0.2", "thr": "thr_d90_a0.6", "thr_noD": "thr_d90_a0.6", "thr_ck": "thr_d90_a0.6", "thrb": "thrb_d30_a0.9", "thrb_ck": "thrb_d30_a0.9", "thrb_cv": "thrb_d30_a0.9", "thrb_cvck": "thrb_d30_a0.9"}[ARM]
PGDL_ = _os.environ.get("OM_PGDL", "")
os_ = __import__("os"); os_.environ["HV_ALLV"] = "1"
c = jnp.asarray(onp.r_[1.0, G_.get(VN, G_["mix_s10_f0.2"])["field"]["iso"]["x"]])      # O_1 at 1 (cost only; the values do not matter for timing)
KM = jnp.asarray(HV.KM); MASK = jnp.asarray((HV.KM <= 0.3) & (HV.KM > 0)) * jnp.asarray(HV.WR); N = 2000.0
n = RES ** 3; key = jax.random.PRNGKey(1); k1_, k2_ = jax.random.split(key); ZZ = jax.random.normal(k1_, (n,), jnp.float64); UU = jax.random.uniform(k2_, (n,), jnp.float64)
dep = lambda pos, w: deposit_plain(pos, w.reshape(-1, 1), RES, BOX, worder=2, chunk_size=CH)


def depth4(x):
    """D_4 = Phi_R - Phi at the particles (R = 4 cells): one CIC deposit, one rfft, two irffts, one CIC gather -- the extra work of the width."""
    xm = jnp.mod(x, BOX); dens = dep(xm, jnp.ones(n)); dk = jnp.fft.rfftn(dens / jnp.mean(dens) - 1.0)
    return HV.gather(jnp.fft.irfftn(dk * HV.INV * (jnp.exp(-0.5 * HV.k2 * (4.0 * DX) ** 2) - 1.0), s=(RES,) * 3), xm)


def depth_band(x):
    """9.83: PGD's band potential K delta (K = O_l O_s / k^2) at the particles through the production Gaussian-sum operator (sepconv
    synthesis, linear: no FFT, nothing taped by the Gaussian passes) -- the scalar potential whose gradient in-loop PGD applies as a force."""
    xm = jnp.mod(x, BOX); dens = dep(xm, jnp.ones(n))
    return HV.gather(HV.SCV.synthesize_periodic(dens / jnp.mean(dens) - 1.0, HV.SPEC_BAND, fields=("delta",))["delta"], xm)


@jax.custom_vjp
def band_pot(rho):
    """K (*) rho by the Gaussian-sum synthesis with an EXPLICIT adjoint: K is symmetric, so the VJP is K (*) g -- no tape (the PGD operator's
    construction, short_range_gsum.force_periodic_potential, without the derivative taps)."""
    return HV.SCV.synthesize_periodic(rho, HV.SPEC_BAND, fields=("delta",))["delta"]


band_pot.defvjp(lambda rho: (band_pot(rho), None), lambda _r, g: (HV.SCV.synthesize_periodic(g, HV.SPEC_BAND, fields=("delta",))["delta"],))


def depth_band_cv(x):
    xm = jnp.mod(x, BOX); dens = dep(xm, jnp.ones(n)); return HV.gather(band_pot(dens / jnp.mean(dens) - 1.0), xm)


def U(s, Dfix=None):
    Sv, vf, tb = T3.pack(th); dL = jnp.fft.irfftn(jnp.fft.rfftn(s) * Sv, s=(RES,) * 3); p1, p2 = lpt2(dL); x, pi = nbody(p1, p2, tb); gz = tb["ini"][3]
    spos = x.at[:, 2].add(vf * pi[:, 2]); ops = HV.HL.operators(dL * gz, p1.reshape((RES,) * 3 + (3,)) * gz, DX).reshape(5, -1)
    if ARM == "none":
        u = 0.0
    elif ARM == "mix":
        u = 10.0 * ZZ * (UU < 0.2)
    elif ARM in ("thrb_cv", "thrb_cvck"):              # 9.83: the band depth with the explicit adjoint (and rematerialised deposit / gather)
        Db = (jax.checkpoint(depth_band_cv) if ARM == "thrb_cvck" else depth_band_cv)(x); t = 1.5 * jax.nn.softplus((Db - 30.0) / 1.5)
        u = jnp.minimum(0.9 * jnp.sqrt(t / 3.0), 15.0) * ZZ
    elif ARM in ("thrb", "thrb_ck"):                   # threshold on the band potential: D0 30, alpha 0.9 (the in-loop-PGD forward's best)
        Db = (jax.checkpoint(depth_band) if ARM == "thrb_ck" else depth_band)(x); t = 1.5 * jax.nn.softplus((Db - 30.0) / 1.5)
        u = jnp.minimum(0.9 * jnp.sqrt(t / 3.0), 15.0) * ZZ
    else:
        D = (jax.checkpoint(depth4) if ARM == "thr_ck" else depth4)(x) if Dfix is None else Dfix
        t = 5.0 * jax.nn.softplus((D - 90.0) / 5.0)      # smooth threshold (width 5 Mpc^2): sqrt(max(D - D0, 0)) has a 0 x inf = NaN gradient below D0
        u = jnp.minimum(0.6 * jnp.sqrt(t / 3.0), 15.0) * ZZ
    pos = jnp.mod(spos.at[:, 2].add(u), BOX); g = jnp.einsum("i,i...->...", c, jax.lax.map(lambda w: dep(pos, w), ops))
    r = Fd - jnp.fft.rfftn(g - jnp.mean(g)); return 0.5 * jnp.sum(MASK * jnp.abs(r) ** 2) * HV.NORM / N


dev = jax.devices()[0]
Dfix = None
if ARM == "thr_noD":
    Sv, vf, tb = T3.pack(th); dL = jnp.fft.irfftn(jnp.fft.rfftn(s0) * Sv, s=(RES,) * 3); x, _ = nbody(*lpt2(dL), tb); Dfix = jax.block_until_ready(jax.jit(depth4)(x)); del x, dL
f = jax.jit(lambda s: U(s, Dfix)); vg = jax.jit(jax.value_and_grad(lambda s: U(s, Dfix)))
out = dict(arm=ARM, variant=VN, mf=int(MF_), reversible=_os.environ.get("OM_REVERSIBLE", "0"), pgdl=PGDL_, pgdl_a=_os.environ.get("OM_PGDL_A"))
t = time.time(); u0 = float(f(s0)); out["compile_fwd_s"] = time.time() - t
tt = []
for _ in range(5):
    t = time.time(); jax.block_until_ready(f(s0)); tt.append(time.time() - t)
out["fwd_s"] = float(onp.median(tt)); pk_f = dev.memory_stats()["peak_bytes_in_use"] / 2 ** 30
t = time.time(); v, g = vg(s0); jax.block_until_ready(g); out["compile_grad_s"] = time.time() - t
tt = []
for _ in range(5):
    t = time.time(); jax.block_until_ready(vg(s0)[1]); tt.append(time.time() - t)
out["grad_s"] = float(onp.median(tt)); out["peak_GiB_after_fwd"] = pk_f; out["peak_GiB"] = dev.memory_stats()["peak_bytes_in_use"] / 2 ** 30
out["U"] = u0; out["grad_rms"] = float(jnp.sqrt(jnp.mean(g ** 2)))
if ARM in ("thr", "thrb", "thrb_ck", "thr_ck", "thrb_cv", "thrb_cvck") or _os.environ.get("HV_FD") == "1":   # the gradient through the depth is exact? central FD along a random direction
    e = jax.random.normal(jax.random.PRNGKey(7), s0.shape); ad = float(jnp.vdot(g, e))
    for h in (1e-3, 3e-4):
        fd = (float(f(s0 + h * e)) - float(f(s0 - h * e))) / (2 * h); out[f"fd_rel_h{h:g}"] = abs(fd / ad - 1)
print(json.dumps(out), flush=True)
json.dump(out, open(Path(__file__).resolve().parents[1] / "results" / f"heft_virial_cost_{ARM}_mf{MF_}{'_pgdl' + PGDL_ if PGDL_ else ''}.json", "w"), indent=1)
