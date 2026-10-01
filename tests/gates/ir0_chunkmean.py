"""IR0 -- the k = 0 end of the IR sector: chunk means of delta_L (user plan, step A, gate 1).

Three measurements:
  1. DC gain. The synthesis delta = R_d eps + P C_d S eps applied to eps = 1 (periodic). The target
     T_delta(0) = sqrt(P(0)/h^3) = 0, so any nonzero gain g is spurious: in a periodic box it puts
     g * mean(eps) (std g / sqrt(N)) into the k = 0 mode, which the FFT path zeroes.
  2. Chunk means from the k > 0 modes, per seed: sub-cubes of side L_c = 125 / 250 / 500 Mpc/h tiling
     the 1 Gpc/h periodic box, synthesised (two-level, production coarse settings) against the exact
     FFT target on the SAME noise, with the k = 0 mode handled both ways (as synthesised / removed).
  3. Closed-form variance of a chunk mean, two ways:
       * box sum  Var = (1/N) sum_{k != 0} T_delta(k)^2 |W_c(k)|^2   (what a periodic 1 Gpc box can hold)
       * continuum  int d^3k/(2pi)^3 P(k) W_cube(k)^2                 (an infinite universe)
     Their difference is the chunk-mean variance carried by modes BELOW the box fundamental, i.e.
     what the survey-scale (IR) level must supply for a chunk of that size.

    CUDA_VISIBLE_DEVICES=0 python tests/gates/ir0_chunkmean.py SEED          (one seed -> npz)
    python tests/gates/ir0_chunkmean.py report                               (combine -> ledger)
"""
import glob
import json
import os
import sys

import numpy as onp
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from hyppm.ic import gauss_fit as gf, sepconv as sc, multilevel as ml, synthesis as sy, twolevel as tl  # noqa
from hyppm.ic.ledger import record  # noqa: E402

RES = 512
BOX = 1000.0
NC = 2
CO = dict(rmax=200.0, dr=6.0, screen_min=5.0, poles_per_decade=3, corner_weight=0.3)
NCYC = 16
SUBS = [64, 128, 256]                        # chunk sides in cells: 125, 250, 500 Mpc/h
OUT = os.path.join(os.environ.get("SCRATCH", "/pscratch/sd/c/cjacobus"), "hyppm_runs/ic_gates/ir0")


def fits():
    pk = gf.load_pk()
    fd, fp = gf.fits_from_ledger(0.25, key="G1_profile")
    spec = sc.make_spec(fd, fp)
    h = spec.h
    cd = ml.fit_coarse("delta", fd, fp, pk, k_max=onp.pi / (4 * h), **CO)
    cp = ml.fit_coarse("phi", fd, fp, pk, k_max=onp.pi / (4 * h), **CO)
    return pk, spec, cd, cp


def dc_gain(spec, cd, cp, n=64):
    """Response of each part of the synthesis to eps = 1 on a small periodic box."""
    ones = jnp.ones((n,) * 3, jnp.float64)
    fine = sc.synthesize_periodic(ones, spec)
    dtaps = sy.deriv_taps(spec.h, 0.5 * onp.pi / spec.h)
    dc, pc = sy.coarse_part(ones, cd, cp, n_cycles=NCYC, dtaps=dtaps)
    return dict(fine_delta=float(jnp.mean(fine["delta"])), coarse_delta=float(onp.mean(dc)),
                fine_delta_spread=float(jnp.std(fine["delta"])), coarse_delta_spread=float(onp.std(dc)),
                fine_psi_max=float(jnp.max(jnp.abs(fine["psi"]))), coarse_psi_max=float(onp.max(abs(pc))))


def chunk_means(a, s):
    n = a.shape[0]
    m = n // s
    return a.reshape(m, s, m, s, m, s).mean(axis=(1, 3, 5)).ravel()


def theory(pk, h):
    """Chunk-mean std: periodic-box sum over k != 0, and the infinite-volume continuum integral."""
    n = RES
    k1 = 2 * onp.pi * onp.fft.fftfreq(n, d=h)
    kz = 2 * onp.pi * onp.fft.rfftfreq(n, d=h)
    K = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
    w = onp.full(K.shape, 2.0)
    w[..., 0] = 1.0
    w[..., -1] = 1.0
    T2 = onp.where(K > 0, pk(onp.where(K > 0, K, 1.0)) / h ** 3, 0.0)
    out = {}
    for s in SUBS:
        L = s * h

        def wd(kk):                        # discrete mean over s cells of exp(i k x)
            x = kk * h / 2
            with onp.errstate(invalid="ignore", divide="ignore"):
                r = onp.sin(s * x) / (s * onp.sin(x))
            return onp.where(onp.abs(onp.sin(x)) < 1e-14, 1.0, r)

        W2 = (wd(k1)[:, None, None] * wd(k1)[None, :, None] * wd(kz)[None, None, :]) ** 2
        box = onp.sqrt((w * T2 * W2).sum() / n ** 3)
        # continuum, Monte-Carlo-free: radial integral of the angle-averaged cube window
        kk = onp.geomspace(1e-5, 2.0, 1500)
        mu = onp.random.default_rng(0).normal(size=(4000, 3))
        mu /= onp.linalg.norm(mu, axis=1, keepdims=True)
        sinc = lambda x: onp.sinc(x / onp.pi)
        Wang = onp.array([onp.mean(onp.prod(sinc(k * mu * L / 2), axis=1) ** 2) for k in kk])
        cont = onp.sqrt(onp.trapezoid(kk ** 2 * pk(kk) * Wang, kk) / (2 * onp.pi ** 2))
        out[s] = dict(L_mpc=L, std_box=float(box), std_continuum=float(cont))
    return out


def run_seed(seed):
    os.makedirs(OUT, exist_ok=True)
    pk, spec, cd, cp = fits()
    g = dc_gain(spec, cd, cp)
    print("DC gain:", g, flush=True)
    eps = jax.random.normal(jax.random.PRNGKey(seed), (RES,) * 3, jnp.float64)
    d, _, _ = sy.synthesize_two_level(eps, spec, cd, cp, nc=NC, n_cycles=NCYC)
    d = onp.asarray(d, onp.float64)
    epsh = onp.asarray(eps)
    rd, _ = tl.global_reference(epsh, spec.h, pk)
    res = dict(seed=seed, eps_mean=float(epsh.mean()), mean_synth=float(d.mean()),
               mean_ref=float(rd.mean()), dc=g)
    for s in SUBS:
        cs, cr = chunk_means(d, s), chunk_means(rd, s)
        res[f"s{s}"] = dict(synth=cs.tolist(), ref=cr.tolist(), synth_dcfree=(cs - d.mean()).tolist())
    with open(f"{OUT}/seed{seed}.json", "w") as f:
        json.dump(res, f)
    print(f"seed {seed}: mean eps {res['eps_mean']:+.3e}, mean synth {res['mean_synth']:+.3e} "
          f"(ratio {res['mean_synth'] / res['eps_mean']:.2f}), mean ref {res['mean_ref']:+.1e}", flush=True)


def report():
    pk = gf.load_pk()
    h = BOX / RES
    th = theory(pk, h)
    rows = [json.load(open(p)) for p in sorted(glob.glob(f"{OUT}/seed*.json"))]
    g = rows[0]["dc"]
    gain = g["fine_delta"] + g["coarse_delta"]
    out = dict(n_seeds=len(rows), dc_gain=g, dc_gain_total=gain,
               spurious_dc_std=abs(gain) / onp.sqrt(RES ** 3),
               measured_mean_over_eps_mean=[r["mean_synth"] / r["eps_mean"] for r in rows],
               per_chunk={})
    print(f"DC gain: fine {g['fine_delta']:+.4f}, coarse {g['coarse_delta']:+.4f}, total {gain:+.4f}; "
          f"spurious box-mean std {out['spurious_dc_std']:.2e}")
    for s in SUBS:
        syn = onp.concatenate([r[f"s{s}"]["synth"] for r in rows])
        syn0 = onp.concatenate([r[f"s{s}"]["synth_dcfree"] for r in rows])
        ref = onp.concatenate([r[f"s{s}"]["ref"] for r in rows])
        t = th[s]
        row = dict(**t, n_chunks=len(ref),
                   std_ref=float(ref.std()), std_synth=float(syn.std()),
                   std_synth_dcfree=float(syn0.std()),
                   rms_diff_over_std_box=float(onp.sqrt(onp.mean((syn - ref) ** 2)) / t["std_box"]),
                   rms_diff_dcfree_over_std_box=float(onp.sqrt(onp.mean((syn0 - ref) ** 2)) / t["std_box"]),
                   # chunk-mean variance a periodic 1 Gpc/h box cannot hold (infinite universe minus box sum)
                   missing_fraction_of_variance=float(1 - t["std_box"] ** 2 / t["std_continuum"] ** 2))
        out["per_chunk"][s] = row
        print(f"L_c {t['L_mpc']:5.0f}: std box-theory {t['std_box']:.3e} continuum {t['std_continuum']:.3e} "
              f"(a 1 Gpc box misses {100 * row['missing_fraction_of_variance']:.0f}% of variance) | "
              f"measured ref {row['std_ref']:.3e} synth {row['std_synth']:.3e} ({row['n_chunks']} chunks) | "
              f"rms(synth-ref)/std {row['rms_diff_over_std_box']:.1e}, DC removed "
              f"{row['rms_diff_dcfree_over_std_box']:.1e}")
    record("IR0", dict(question="does the chunk mean of delta_L have the correct variance?", **out))


def verify_fix():
    """After the multilevel C(0) fix: the total k = 0 response must be 0 (FFT convention)."""
    pk, spec, cd, cp = fits()
    g = dc_gain(spec, cd, cp)
    tot = g["fine_delta"] + g["coarse_delta"]
    print(f"after fix: fine {g['fine_delta']:+.6f} coarse {g['coarse_delta']:+.6f} total {tot:+.2e} "
          f"(coarse dc {cd.dc:+.6f})", flush=True)
    record("IR0_fix", dict(what="multilevel CoarseSpec.dc = -R(0) F^-1.5 applied to mean(eps_lo)",
                           dc_gain=g, total=tot, passed=bool(abs(tot) < 1e-10)))


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    elif sys.argv[1] == "verify":
        verify_fix()
    else:
        run_seed(int(sys.argv[1]))
