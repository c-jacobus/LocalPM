"""SAMPLING_RESULTS 9.51: the FoG kernel by SAMPLING, per particle, for forward-only work: u_i = sigma_i z_i with sigma_i = min(sigma_1 exp(beta p_L(q_i)), cap), p_L = delta_L at the end epoch, Gaussian R = 3 Mpc/h (REALISTIC_HALO_MODEL 7.53), a fraction f_s of particles displaced (Bernoulli). One displacement per particle shared by every channel, so g = c . G stays linear in c and P_l(c) an exact quadratic form. No gradient is meant to pass through this."""
import jax
import jax.numpy as jnp
import numpy as onp
from hyppm.paint import deposit_plain
from hyppm.tracer import heft_local as HL


def make(M, cap=15.0, R=3.0):
    km = jnp.asarray(M.kgrid()); nbody, lpt2 = M._SPLIT["fns"]; GS = jnp.exp(-0.5 * (km * R) ** 2); ch = int(__import__("os").environ.get("OM_PAINT_CHUNK", 1048576))

    @jax.jit
    def state(s, Sk, vf, tab):
        dL = jnp.fft.irfftn(jnp.fft.rfftn(s) * Sk, s=M.SHAPE); p1, p2 = lpt2(dL); x, pi = nbody(p1, p2, tab); gz = tab["ini"][3]
        spos = jnp.mod(x.at[:, M.LOS].add(vf * pi[:, M.LOS]), M.BOX); ops = HL.operators(dL * gz, p1.reshape(M.SHAPE + (3,)) * gz, M.DX).reshape(5, -1)
        return spos, ops, jnp.fft.irfftn(jnp.fft.rfftn(dL * gz) * GS, s=M.SHAPE).reshape(-1)

    @jax.jit
    def channels(spos, ops, pL, lns1, beta, fs, key):
        k1, k2 = jax.random.split(key); n = spos.shape[0]; sig = jnp.minimum(jnp.exp(lns1 + beta * pL), cap); u = sig * jax.random.normal(k1, (n,), spos.dtype) * (jax.random.uniform(k2, (n,), spos.dtype) < fs)
        pos = jnp.mod(spos.at[:, M.LOS].add(u), M.BOX)
        return jax.lax.map(lambda w: deposit_plain(pos, w.reshape(-1, 1), M.RES, M.BOX, worder=2, chunk_size=ch), ops)
    return state, channels


def make_vir(M, cap=15.0, r_cells=4.0):
    """REALISTIC_HALO_MODEL 7.56 proposal 1, sampled: sigma_i = alpha sqrt(max(Phi_R(x_i) - Phi(x_i), 0) / 3), Phi the potential of
    the forward's OWN evolved density (grad^2 Phi = delta; DISCO-DJ normalisation, comoving Mpc/h), Phi_R its Gaussian smoothing at
    R = r_cells dx (the well depth read at 4 cells: R 8 Mpc/h at dx 1.95, R 4 at dx 0.98; alpha 0.6 at both). u_i = sigma_i z_i for a
    fraction fs of the particles (the satellite channel), as in `make`."""
    km = jnp.asarray(M.kgrid()); nbody, lpt2 = M._SPLIT["fns"]; k2 = km ** 2; R = r_cells * M.DX; GS = jnp.exp(-0.5 * k2 * R ** 2)
    inv = jnp.where(k2 > 0, -1.0 / jnp.where(k2 > 0, k2, 1.0), 0.0); ch = int(__import__("os").environ.get("OM_PAINT_CHUNK", 1048576))

    def gather(grid, pos):
        u = pos / M.DX; i0 = jnp.floor(u).astype(jnp.int32); f = u - i0; i0 = i0 % M.RES; i1 = (i0 + 1) % M.RES; out = 0.0
        for cx in (0, 1):
            for cy in (0, 1):
                for cz in (0, 1):
                    w = (f[:, 0] if cx else 1 - f[:, 0]) * (f[:, 1] if cy else 1 - f[:, 1]) * (f[:, 2] if cz else 1 - f[:, 2])
                    out = out + w * grid[(i1 if cx else i0)[:, 0], (i1 if cy else i0)[:, 1], (i1 if cz else i0)[:, 2]]
        return out

    @jax.jit
    def state(s, Sk, vf, tab):
        dL = jnp.fft.irfftn(jnp.fft.rfftn(s) * Sk, s=M.SHAPE); p1, p2 = lpt2(dL); x, pi = nbody(p1, p2, tab); gz = tab["ini"][3]
        spos = jnp.mod(x.at[:, M.LOS].add(vf * pi[:, M.LOS]), M.BOX); ops = HL.operators(dL * gz, p1.reshape(M.SHAPE + (3,)) * gz, M.DX).reshape(5, -1)
        xm = jnp.mod(x, M.BOX); dens = deposit_plain(xm, jnp.ones((x.shape[0], 1), x.dtype), M.RES, M.BOX, worder=2, chunk_size=ch)
        phik = jnp.fft.rfftn(dens / jnp.mean(dens) - 1.0) * inv
        depth = gather(jnp.fft.irfftn(phik * GS, s=M.SHAPE) - jnp.fft.irfftn(phik, s=M.SHAPE), xm)
        return spos, ops, depth.astype(spos.dtype)

    @jax.jit
    def channels(spos, ops, depth, alpha, fs, key):
        k1, k2_ = jax.random.split(key); n = spos.shape[0]; sig = jnp.minimum(alpha * jnp.sqrt(jnp.maximum(depth, 0.0) / 3.0), cap)
        u = sig * jax.random.normal(k1, (n,), spos.dtype) * (jax.random.uniform(k2_, (n,), spos.dtype) < fs)
        pos = jnp.mod(spos.at[:, M.LOS].add(u), M.BOX)
        return jax.lax.map(lambda w: deposit_plain(pos, w.reshape(-1, 1), M.RES, M.BOX, worder=2, chunk_size=ch), ops)
    return state, channels


def make_pgd(M, k_l=0.35, k_s=1.6, alpha_v=1.0, fs=0.7, cap=10.0):
    """SAMPLING_RESULTS 9.62, REALISTIC_HALO_MODEL 7.57 a, b, for forward-only design sims: x' = x - alpha grad psi, psi = O_l O_s phi, and the LOS width sigma^2 = alpha_v^2 max(-psi(x'), 0) / 3 for a fraction fs of the particles,
    the same forward as omega_hmc_open.pgd_kick (there with frozen draws, here drawn per sim). The operators are read at the Lagrangian particles, deposited at the displaced redshift-space positions."""
    km = jnp.asarray(M.kgrid()); nbody, lpt2 = M._SPLIT["fns"]; k2 = km ** 2; k2s = jnp.where(k2 > 0, k2, 1.0); ch = int(__import__("os").environ.get("OM_PAINT_CHUNK", 1048576)); kf = 2 * jnp.pi / M.BOX
    FILT = jnp.where(k2 > 0, -jnp.exp(-k_l ** 2 / k2s - k2s ** 2 / k_s ** 4) / k2s, 0.0); k1 = jnp.fft.fftfreq(M.RES, 1.0 / M.RES) * kf; k3 = jnp.fft.rfftfreq(M.RES, 1.0 / M.RES) * kf; KV = (k1[:, None, None], k1[None, :, None], k3[None, None, :])

    def gather(grid, pos):
        u = pos / M.DX; i0 = jnp.floor(u).astype(jnp.int32); f = u - i0; i0 = i0 % M.RES; i1 = (i0 + 1) % M.RES; out = 0.0
        for cx in (0, 1):
            for cy in (0, 1):
                for cz in (0, 1):
                    w = (f[:, 0] if cx else 1 - f[:, 0]) * (f[:, 1] if cy else 1 - f[:, 1]) * (f[:, 2] if cz else 1 - f[:, 2])
                    out = out + w * grid[(i1 if cx else i0)[:, 0], (i1 if cy else i0)[:, 1], (i1 if cz else i0)[:, 2]]
        return out

    @jax.jit
    def channels(s, Sk, vf, tab, alpha, key):
        dL = jnp.fft.irfftn(jnp.fft.rfftn(s) * Sk, s=M.SHAPE); p1, p2 = lpt2(dL); x, pi = nbody(p1, p2, tab); gz = tab["ini"][3]
        spos = x.at[:, M.LOS].add(vf * pi[:, M.LOS]); ops = HL.operators(dL * gz, p1.reshape(M.SHAPE + (3,)) * gz, M.DX).reshape(5, -1); xm = jnp.mod(x, M.BOX)
        dens = deposit_plain(xm, jnp.ones((x.shape[0], 1), x.dtype), M.RES, M.BOX, worder=2, chunk_size=ch); psik = jnp.fft.rfftn(dens / jnp.mean(dens) - 1.0) * FILT
        S = -alpha * jnp.stack([gather(jnp.fft.irfftn(1j * kj * psik, s=M.SHAPE), xm) for kj in KV], 1); depth = -gather(jnp.fft.irfftn(psik, s=M.SHAPE), jnp.mod(xm + S, M.BOX))
        k1_, k2_ = jax.random.split(key); n = x.shape[0]; sig = jnp.minimum(alpha_v * jnp.sqrt(jnp.maximum(depth, 0.0) / 3.0), cap); u = sig * jax.random.normal(k1_, (n,), x.dtype) * (jax.random.uniform(k2_, (n,), x.dtype) < fs)
        pos = jnp.mod((spos + S).at[:, M.LOS].add(u), M.BOX)
        return jax.lax.map(lambda w: deposit_plain(pos, w.reshape(-1, 1), M.RES, M.BOX, worder=2, chunk_size=ch), ops)
    return channels

