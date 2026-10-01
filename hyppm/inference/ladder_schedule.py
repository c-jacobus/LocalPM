"""DESIGN_ladder_and_painting.md Part I sec 2-3: the two-axis (N_s, N_g) continuation ladder.

Lives in `investigations/`, NOT `hyppm/ladder/` as sec 10's module layout proposes, deliberately:
sec 0.1 is an explicit MERGE gate -- "neither part should be merged to the production path ahead
of the S_theta measurement against Quijote derivative sims" -- and this project's own convention
is that `hyppm/` means production. Same file split as sec 10, different root.

The two axes are not symmetric (sec 1.1): `N_s` is the continuation parameter proper and is
ANNEALED; `N_g` is a cost lever and is SLAVED to the active band. `k_max` follows `N_g`, not the
other way round.
"""
from dataclasses import dataclass

import numpy as onp


@dataclass(frozen=True)
class Rung:
    n_steps: int          # N_s, BullFrog step count -- the continuation parameter
    n_grid: int           # N_g, force mesh AND particle grid AND deposit mesh (sec 2.2: N_p tied)
    k_max: float          # h/Mpc, active band edge
    taper_dlnk: float     # taper width, constant in Delta ln k (sec 3.1), not in Delta k
    iter_budget: int
    inner_tol: float = 0.0

    @property
    def taper_width(self):
        """`smoothstep_taper` takes the FACTOR spanned, `lo=k_max/sqrt(w)`, `hi=k_max*sqrt(w)`,
        so the span in log k is `ln(w)`. The design specifies `Delta ln k`; convert."""
        return float(onp.exp(self.taper_dlnk))


@dataclass(frozen=True)
class LadderConfig:
    rungs: tuple
    R_L: float            # Mpc/h -- INVARIANT across rungs (sec 2.2, the key invariant)
    eps_soft: float       # Mpc/h, not units of dx -- INVARIANT
    R_nyq: float = 4.0
    tau_g: float = 0.10
    tau_jump: float = 0.25
    max_backtrack: int = 3


def kmax_for_ngrid(n_grid, boxsize, R_nyq=4.0):
    """sec 2.1 inverted: the largest active band edge a mesh may carry.

    `k_Nyq = pi N_g / L >= R_nyq * k_max`. `R_nyq = 4` puts the active band below `k_Nyq/4`,
    where CIC/TSC aliasing and force-kernel anisotropy are both well under 0.5%. The floor is 3;
    below that, Gate L3 must be re-run."""
    return onp.pi * n_grid / boxsize / R_nyq


def ngrid_for_kmax(k_max, boxsize, R_nyq=4.0):
    """sec 2.1: smallest power-of-two mesh that does not contaminate `k_max`."""
    n_min = R_nyq * k_max * boxsize / onp.pi
    return int(2 ** onp.ceil(onp.log2(max(n_min, 1.0))))


# sec 3.5 -- iteration budget is allocated INVERSELY to rung cost, or the ladder does not pay for
# itself (equal shares on a doubling ladder cost ~1.9x the final rung alone).
BUDGET_SHARES = (0.45, 0.30, 0.15, 0.07, 0.03)


def build_ladder(boxsize, n_grid_final, n_steps_final, total_iters, R_nyq=4.0,
                 n_grid_min=32, taper_dlnk=(0.30, 0.30, 0.25, 0.20, 0.20), n_steps_min=1):
    """Doubling ladder in `N_g` (and in `N_s`) terminating at the production config.

    sec 3.1 spaces rungs by equal ADDED FISHER INFORMATION, which for a roughly flat SNR band
    means `k_max ~ n^(1/3)`; the doubling schedule approximates that. `N_s` doubles alongside so
    the coarse rungs are cheap on both axes at once.
    """
    grids = []
    g = n_grid_final
    while g >= n_grid_min:
        grids.append(int(g))
        g //= 2
    grids = grids[::-1]
    n_r = len(grids)
    # `n_steps_min` is Gate L1's deliverable: the smallest step count at which the stepper is
    # still clean at low k. Annealing below it would make the coarse rungs biased surrogates at
    # the very scales they are fitting, which is the one thing sec 1.2 forbids. If `N_s*` (Gate
    # L2) is already at or near that floor, the step axis has NO annealing range and the ladder
    # is the resolution axis alone -- a real possible outcome, not a misconfiguration.
    steps = [max(n_steps_min, int(round(n_steps_final / 2 ** (n_r - 1 - i)))) for i in range(n_r)]
    shares = onp.asarray(BUDGET_SHARES[:n_r], dtype=float)
    shares = shares / shares.sum()
    budgets = [int(round(total_iters * s)) for s in shares]
    budgets[-1] += total_iters - sum(budgets)
    rungs = []
    for i, (ns, ng) in enumerate(zip(steps, grids)):
        rungs.append(Rung(n_steps=ns, n_grid=ng, k_max=float(kmax_for_ngrid(ng, boxsize, R_nyq)),
                          taper_dlnk=float(taper_dlnk[min(i, len(taper_dlnk) - 1)]),
                          iter_budget=budgets[i]))
    return tuple(rungs)


def relative_cost(rung, n_grid_final, n_steps_final):
    """Forward-model cost of one rung relative to the final config.

    Mesh work per BullFrog step scales as `N_g^3`; the CFL substep budget over the run is set by
    elapsed conformal time and `dx`, so total field substeps scale as `N_g` INDEPENDENTLY of
    `N_s` (CLAUDE.md records this directly: `sum(m_n)` is 5385 vs 5386 at N_P=16 vs 8). What DOES
    scale with `N_s` is the per-step scatter/gather/kick traffic. Model the two additively with
    the field solve dominant:  cost ~ (N_g/N_g*)^4  +  (N_s/N_s*)(N_g/N_g*)^3, normalized."""
    fg = rung.n_grid / n_grid_final
    fs = rung.n_steps / n_steps_final
    return float((fg ** 4 + fs * fg ** 3) / 2.0)
