"""HMC + non-reversible scale-space parallel tempering (MULTISCALE_LIKELIHOOD.md Route B engine).

Target family (plan sec 5): rung j's density is the posterior with the likelihood residual tapered
by `W_j(k)` -- algebraically the exact posterior of a noisier dataset (mode k's noise inflated by
1/W_j), so every rung is normalisable. The coldest rung has `W = 1` everywhere: it targets the
EXACT posterior. Conventions are `hs_band_hmc`'s, unchanged (the ones `hs_band_hmc_gate` gated):
whitened complex rfft coordinates `x`, `U = -log_prior + 0.5 norm_ll sum_k W |r_hat|^2`, gradients
`conj(grad U)`, momentum `sqrt(M) * (a whitened prior draw)` (a valid rfft of a REAL field -- the
Re/Im trap of `heft_prior.draw_prior_s_hat`), kinetic `0.5 sum |p|^2 / M`.

**Swap ATTEMPTS cost no forward pass.** All rungs share one forward model and differ only in the
taper, so the log swap ratio needs only each state's residual power:
    log a_ij = -0.5 norm_ll sum_k (W_i - W_j) (|r_hat(x_j)|^2 - |r_hat(x_i)|^2)
and `|r_hat(x)|^2` at each rung's current state is kept from its last HMC evaluation. (The plan
budgets two forward passes per attempt.) An ACCEPTED swap costs one gradient per rung involved,
because the gradient -- unlike the value -- depends on the rung's own taper.

Non-reversible PT (Syed, Bouchard-Cote, Deligiannidis, Doucet 2021): deterministic even/odd
(DEO) swap sweeps, alternating. Round trips are counted on the replica index process (a replica
completes one when it travels coldest -> hottest -> coldest). Rung placement is adapted during
warm-up by the same paper's schedule update: the cumulative rejection `Lambda(beta)` is estimated
from the per-pair rejection rates and the rungs are re-placed uniformly in `Lambda`.
"""
import time

import numpy as onp
import jax
import jax.numpy as jnp


class Rung:
    """One tempered target: taper `W` (rfft grid, hermitian weight folded in) and its HMC state."""

    def __init__(self, beta, W):
        self.beta, self.W = beta, W
        self.x = None
        self.u = None
        self.g = None
        self.rpow = None          # |r_hat|^2 at x (untapered, hermitian weight folded in)
        self.eps = None
        self.acc = []


class ScalePT:
    """`resid_pow(x)` -> |r_hat|^2 * wH (untapered likelihood integrand); `taper(beta)` -> W on the
    rfft grid in [0, 1]; `prior_u(x)` -> -log prior; `norm_ll`; `draw_p(rng)` -> a whitened prior
    draw in x-coordinates; `M` the mass (rfft grid); `band` the sampled set (bool rfft grid)."""

    def __init__(self, resid_pow_and_grad, prior_u, taper, norm_ll, draw_p, M, band, betas,
                 n_leap=10, eps0=0.02, seed=0):
        self.rpg = resid_pow_and_grad
        self.prior_u = prior_u
        self.taper = taper
        self.norm_ll = norm_ll
        self.draw_p = draw_p
        self.M = M
        self.band = band
        self.n_leap = n_leap
        self.rng = onp.random.default_rng(seed)
        self.rungs = [Rung(float(b), taper(float(b))) for b in betas]
        for r in self.rungs:
            r.eps = eps0
        self.index = list(range(len(betas)))     # replica label at each rung
        self.dirn = [0] * len(betas)             # +1 heading hot, -1 heading cold, per replica
        self.round_trips = 0
        self.swap_att = onp.zeros(len(betas) - 1)
        self.swap_acc = onp.zeros(len(betas) - 1)
        self.swap_rej_sum = onp.zeros(len(betas) - 1)
        self.sweep = 0

    # U_W(x) and its conj-gradient, from one forward: prior + 0.5 norm_ll sum W |r|^2
    def _eval(self, x, W):
        rpow, gr, pu, gp = self.rpg(x, W)
        return float(pu + 0.5 * self.norm_ll * jnp.sum(W * rpow)), gr, rpow

    def init(self, x0s):
        for r, x0 in zip(self.rungs, x0s):
            r.x = x0
            r.u, r.g, r.rpow = self._eval(x0, r.W)

    def _kin(self, p):
        return 0.5 * float(jnp.sum(jnp.where(self.band, jnp.abs(p) ** 2 / self.M, 0.0)))

    def hmc_step(self, r, adapt):
        p = jnp.where(self.band, jnp.sqrt(self.M) * self.draw_p(self.rng), 0.0)
        H0 = r.u + self._kin(p)
        xp, gp = r.x, r.g
        p = p - 0.5 * r.eps * gp
        u_new, rp_new = None, None
        for l in range(self.n_leap):
            xp = xp + r.eps * jnp.where(self.band, p / self.M, 0.0)
            u_new, gp, rp_new = self._eval(xp, r.W)
            p = p - (r.eps if l < self.n_leap - 1 else 0.5 * r.eps) * gp
        dH = u_new + self._kin(p) - H0
        a = 0.0 if not onp.isfinite(dH) else float(onp.exp(min(0.0, -dH)))
        if onp.isfinite(dH) and self.rng.random() < a:
            r.x, r.u, r.g, r.rpow = xp, u_new, gp, rp_new
        r.acc.append(a)
        if adapt:
            r.eps *= 0.5 if not onp.isfinite(dH) else float(onp.exp(0.3 * (a - 0.75)))
        return a, dH

    def swap_sweep(self):
        """DEO: even pairs on even sweeps, odd pairs on odd sweeps. Free: residual powers cached."""
        start = self.sweep % 2
        for j in range(start, len(self.rungs) - 1, 2):
            ri, rj = self.rungs[j], self.rungs[j + 1]
            dW = ri.W - rj.W
            loga = -0.5 * self.norm_ll * float(jnp.sum(dW * (rj.rpow - ri.rpow)))
            a = float(onp.exp(min(0.0, loga)))
            self.swap_att[j] += 1
            self.swap_rej_sum[j] += 1.0 - a
            if self.rng.random() < a:
                self.swap_acc[j] += 1
                # exchange the STATES; each rung keeps its own taper, so re-derive u and g for it
                ri.x, rj.x = rj.x, ri.x
                ri.rpow, rj.rpow = rj.rpow, ri.rpow
                ri.u = float(self.prior_u(ri.x) + 0.5 * self.norm_ll * jnp.sum(ri.W * ri.rpow))
                rj.u = float(self.prior_u(rj.x) + 0.5 * self.norm_ll * jnp.sum(rj.W * rj.rpow))
                ri.g = rj.g = None                     # gradients recomputed lazily below
                self.index[j], self.index[j + 1] = self.index[j + 1], self.index[j]
        # round trips: the replica at the coldest rung that last visited the hottest one
        n = len(self.rungs)
        if self.dirn[self.index[n - 1]] != 1:
            self.dirn[self.index[n - 1]] = 1           # reached the hottest rung (last)
        cold = self.index[0]
        if self.dirn[cold] == 1:
            self.round_trips += 1
            self.dirn[cold] = -1
        for r in self.rungs:
            if r.g is None:
                r.u, r.g, r.rpow = self._eval(r.x, r.W)
        self.sweep += 1

    def adapt_schedule(self):
        """Syed+21: re-place rungs uniformly in the cumulative rejection Lambda(beta). Rungs are
        ordered cold -> hot (rung 0 has beta = 1, the exact posterior; the last rung is the
        hottest); pair j sits between rungs j and j+1. The two end rungs stay fixed. Returns the
        new betas (cold -> hot)."""
        rej = self.swap_rej_sum / onp.maximum(self.swap_att, 1)
        b_hot_to_cold = onp.array([r.beta for r in self.rungs])[::-1]
        lam = onp.concatenate([[0.0], onp.cumsum(rej[::-1])])
        if lam[-1] <= 0:
            return onp.array([r.beta for r in self.rungs])
        new = onp.interp(onp.linspace(0.0, lam[-1], len(b_hot_to_cold)), lam, b_hot_to_cold)
        new[0], new[-1] = b_hot_to_cold[0], b_hot_to_cold[-1]
        for r, b in zip(self.rungs, new[::-1]):
            r.beta = float(b)
            r.W = self.taper(r.beta)
            r.u, r.g, r.rpow = self._eval(r.x, r.W)
        self.swap_att[:] = 0
        self.swap_acc[:] = 0
        self.swap_rej_sum[:] = 0
        return onp.array([r.beta for r in self.rungs])

    def status(self):
        acc = self.swap_acc / onp.maximum(self.swap_att, 1)
        return dict(betas=[r.beta for r in self.rungs], eps=[r.eps for r in self.rungs],
                    hmc_acc=[float(onp.mean(r.acc[-20:])) if r.acc else None for r in self.rungs],
                    swap_acc=acc.tolist(), round_trips=self.round_trips, sweep=self.sweep)
