"""CPU-only linear-model checks of the joint (Omega_m, phases) sampler (SAMPLING_RESULTS 9.20).

  JAX_PLATFORMS=cpu python omega_shear_ramp_check.py FISHER.npy [RES BOX SEED]

Prints, from the shell Fisher F(k) of the sampled target and d ln P / d Omega_m at fixed sigma_8 (DISCO-DJ Eisenstein-Hu):
  * the RELEASE RAMP of a linear shear C solved at the state it is applied to:
    slope of U(Om) at fixed s' = -(1/2) sum_dof dlnP/dOm F/(1+F)  (Stein: E[div C]); conditional shift = -slope / Schur;
  * the linear (cosmic-variance-limited) marginal Fisher K = sum_dof (1/2) (F/(1+F))^2 (dlnP/dOm)^2;
  * the conditional curvature of Omega_m at fixed sampled field for whitened (a = 0) and partial (a = F/(1+F)) coordinates;
  * the linear-Gaussian evidence's score at the truth from the mock's REALISED white noise (+ its galaxy noise mapped to
    s units), i.e. where the CV-limited linear marginal of this mock sits (a truth-free yardstick if run on the data's power).
"""
import os, sys
os.environ.setdefault("JAX_PLATFORMS", "cpu"); os.environ.setdefault("JAX_ENABLE_X64", "1")
from pathlib import Path
import numpy as onp
import jax.numpy as jnp
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm.inference import heft_common as hc
from discodj import DiscoDJ

fn = sys.argv[1]
RES = int(sys.argv[2]) if len(sys.argv) > 2 else 128
BOX = float(sys.argv[3]) if len(sys.argv) > 3 else 250.0
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 0
OM0, DX = 0.3175, BOX / RES
k1 = 2 * onp.pi * onp.fft.fftfreq(RES, DX); kz = 2 * onp.pi * onp.fft.rfftfreq(RES, DX)
km = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
w = onp.full(km.shape[-1], 2.0); w[0] = 1; w[-1] = 1; w = onp.broadcast_to(w, km.shape) * (km > 0)   # real dof per entry
ks = onp.geomspace(km[km > 0].min() * 0.99, km.max() * 1.01, 400)


def lnP(om):
    kw = dict(hc.QUIJOTE_COSMO_KWARGS); kw["Omega_c"] = om - kw["Omega_b"]          # as omega_hmc_open.cosmo_kwargs
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOX, cosmo=kw, precision="double").with_timetables() \
        .with_linear_ps(transfer_function="Eisenstein-Hu")
    return onp.log(onp.asarray(dj.evaluate_linear_ps(1.0, jnp.asarray(ks))))


dl = (lnP(OM0 + 2e-3) - lnP(OM0 - 2e-3)) / 4e-3
dlk = onp.interp(km, ks, dl); dlk[km == 0] = 0
F = onp.load(fn); a = F / (1 + F); m = km > 0
print("dlnP/dOm (fixed sigma_8): " + " ".join(f"k={k}: {onp.interp(k, ks, dl):+.2f}" for k in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5)))
K = onp.sum((w * 0.5 * a ** 2 * dlk ** 2)[m])
ramp = -0.5 * onp.sum((w * dlk * a)[m])
print(f"linear marginal Fisher K {K:.0f} (sigma {K ** -0.5:.4f})")
print(f"release ramp (C solved at the state it is applied to): slope {ramp:+.0f} per unit Om -> conditional shift "
      f"{-ramp / K:+.2f} in Om (k-diagonal; restricted to k <= 0.4: {-0.5 * onp.sum((w * dlk * a)[m & (km <= 0.4)]):+.0f})")
L2 = (0.5 * dlk) ** 2
for name, aa in (("whitened a = 0", 0 * F), ("partial a = F/(1+F)", a)):
    c = onp.sum((w * (2 * aa ** 2 + F * (1 - aa) ** 2) * L2)[m])
    print(f"conditional curvature at fixed field, {name}: {c:.0f} (sigma {c ** -0.5:.4f})")
N3 = RES ** 3
sk = onp.fft.rfftn(onp.random.default_rng(SEED).standard_normal((RES,) * 3)) / onp.sqrt(N3)
nu = onp.fft.rfftn(onp.random.default_rng(12345).standard_normal((RES,) * 3)) / onp.sqrt(N3)
Fp = onp.maximum(F, 1e-12)
sc_cv = onp.sum((w * 0.5 * a ** 2 * dlk * (abs(sk) ** 2 - 1))[m])
sc_all = onp.sum((w * 0.5 * a * dlk * (abs(sk + nu / onp.sqrt(Fp)) ** 2 / (1 + 1 / Fp) - 1))[m])
print(f"linear CV-limited marginal of mock seed {SEED}: realised IC power only -> Om {OM0 + sc_cv / K:.4f}; "
      f"+ the mock's noise -> Om {OM0 + sc_all / K:.4f} (+- {K ** -0.5:.4f})")
