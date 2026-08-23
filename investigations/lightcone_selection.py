"""Post-hoc onion-shell lightcone selection over a driver.run_no_split(collect_all=True) history.

Standard "onion-shell"/replica lightcone construction (as used e.g. in N-body lightcone catalogs):
`driver.run_no_split` evolves ALL particles together on one shared time schedule (no per-particle
time variation -- unlike the KALEIDO reference's own ML surrogate, which feeds a spatially-varying
`da` array directly into its network). Instead, run the WHOLE box/chunk forward uniformly with
`collect_all=True`, then select each particle's own final recorded state at the epoch its comoving
distance from the observer crosses the shrinking lightcone-shell radius `r_shell(a) =
comoving_dist(z(a))` -- decreasing in `a` from a large value at a_ini down toward 0 at a=1. A
particle at roughly-fixed comoving distance R crosses EXACTLY ONCE, at the unique a* solving
r_shell(a*) = R (mathematically: f(a) = r_particle(a) - r_shell(a) is negative at a_ini, since
r_shell(a_ini) is far larger than any particle distance within one chunk's small box, and positive
by a_end -- provided a_end is chosen >= a*(r_min_chunk), the crossing epoch of the CLOSEST point in
the chunk to the observer, which is always the LATEST of any particle in the chunk to cross).

This mechanism is completely orthogonal to (and reusable on top of) any dynamics/chunking scheme
that can produce a `collect_all=True`-style history -- it does not touch the validated core
stepper.
"""
import numpy as onp


def select_lightcone_shell(snapshots, comoving_dist_fn, observer_pos, global_offset=None):
    """
    :param snapshots: list of {"a": float, "pos": (n_part, 3) array}, STRICTLY INCREASING "a",
        starting with the a_ini initial state (driver.run_no_split's own `history` omits this --
        prepend it, so a crossing within the first BullFrog step is still captured). "pos" is in
        chunk-LOCAL comoving coordinates (as returned by driver.run_no_split).
    :param comoving_dist_fn: vectorized forward z -> Mpc/h function (lightcone_geometry)
    :param observer_pos: (3,) GLOBAL observer position (Mpc/h)
    :param global_offset: (3,) added to every snapshot's "pos" to place this chunk in global
        coordinates (e.g. (I*boxsize, J*boxsize, 0) for chunk (I, J)); default zeros
    :return: dict with "pos_global" (n_part,3) -- position at the interpolated crossing epoch,
        "a_cross" (n_part,), "z_cross" (n_part,), "crossed" (n_part,) bool (False means the
        particle's distance never bracketed the shell within the given snapshots -- e.g. a_end
        chosen too small; treat as a configuration warning, not expected for a correctly-scoped
        chunk run)
    """
    global_offset = onp.zeros(3) if global_offset is None else onp.asarray(global_offset, dtype=onp.float64)
    a_arr = onp.array([float(s["a"]) for s in snapshots], dtype=onp.float64)
    assert onp.all(onp.diff(a_arr) > 0), "snapshots must be strictly increasing in 'a'"
    pos_arr = onp.stack([onp.asarray(s["pos"], dtype=onp.float64) for s in snapshots], axis=0)
    pos_arr = pos_arr + global_offset[None, None, :]
    n_snap, n_part, _ = pos_arr.shape

    z_arr = 1.0 / a_arr - 1.0
    r_shell_arr = comoving_dist_fn(z_arr)

    r_particle = onp.linalg.norm(pos_arr - onp.asarray(observer_pos, dtype=onp.float64)[None, None, :], axis=-1)
    f = r_particle - r_shell_arr[:, None]

    crossed_per_snap = f >= 0.0
    ever_crossed = crossed_per_snap.any(axis=0)
    idx_hi = onp.argmax(crossed_per_snap, axis=0)
    idx_hi = onp.clip(idx_hi, 1, n_snap - 1)
    idx_lo = idx_hi - 1

    part_idx = onp.arange(n_part)
    f_lo, f_hi = f[idx_lo, part_idx], f[idx_hi, part_idx]
    denom = f_hi - f_lo
    denom_safe = onp.where(onp.abs(denom) < 1e-300, 1.0, denom)
    t = onp.clip(-f_lo / denom_safe, 0.0, 1.0)

    a_lo, a_hi = a_arr[idx_lo], a_arr[idx_hi]
    a_cross = a_lo + t * (a_hi - a_lo)

    pos_lo, pos_hi = pos_arr[idx_lo, part_idx], pos_arr[idx_hi, part_idx]
    pos_cross = pos_lo + t[:, None] * (pos_hi - pos_lo)

    return dict(pos_global=pos_cross, a_cross=a_cross, z_cross=1.0 / a_cross - 1.0, crossed=ever_crossed)


class IncrementalLightconeSelector:
    """Streaming equivalent of `select_lightcone_shell`, O(n_part) host memory instead of
    O(n_snap * n_part) -- needed at large n_part (RES_SUB_CORE=512, ~1.8e8 particles/chunk), where
    materializing the FULL stacked history (`select_lightcone_shell`'s own `pos_arr`/`f` arrays,
    each ~17x bigger than one snapshot) pushed host RAM past this project's own SLURM cgroup
    budget (measured: a silent OOM-kill, no Python traceback, RESULTS.md's newest section).
    Processes one snapshot at a time, keeping only the immediately-previous one; reproduces
    `select_lightcone_shell`'s math and (verified directly, not assumed) its output exactly on a
    small synthetic case first, before being trusted at production scale.
    """
    def __init__(self, a0, pos0, comoving_dist_fn, observer_pos):
        self.comoving_dist_fn = comoving_dist_fn
        self.observer_pos = onp.asarray(observer_pos, dtype=onp.float64)
        pos0 = onp.asarray(pos0, dtype=onp.float64)
        n_part = pos0.shape[0]
        self.prev_a = float(a0)
        self.prev_pos = pos0
        self.prev_f = self._f(pos0, a0)
        self.crossed = onp.zeros(n_part, dtype=bool)
        self.pos_cross = onp.zeros((n_part, 3), dtype=onp.float64)
        self.a_cross = onp.full(n_part, onp.nan, dtype=onp.float64)

    def _f(self, pos, a):
        r_particle = onp.linalg.norm(pos - self.observer_pos[None, :], axis=-1)
        z = 1.0 / a - 1.0
        r_shell = float(onp.asarray(self.comoving_dist_fn(onp.array([z])))[0])
        return r_particle - r_shell

    def update(self, a, pos):
        pos = onp.asarray(pos, dtype=onp.float64)
        f = self._f(pos, a)
        newly = (f >= 0.0) & (self.prev_f < 0.0) & (~self.crossed)
        if onp.any(newly):
            f_lo, f_hi = self.prev_f[newly], f[newly]
            denom = f_hi - f_lo
            denom_safe = onp.where(onp.abs(denom) < 1e-300, 1.0, denom)
            t = onp.clip(-f_lo / denom_safe, 0.0, 1.0)
            self.a_cross[newly] = self.prev_a + t * (a - self.prev_a)
            self.pos_cross[newly] = self.prev_pos[newly] + t[:, None] * (pos[newly] - self.prev_pos[newly])
            self.crossed[newly] = True
        self.prev_a, self.prev_pos, self.prev_f = float(a), pos, f
        return self

    def finalize(self):
        return dict(pos_global=self.pos_cross, a_cross=self.a_cross,
                   z_cross=1.0 / self.a_cross - 1.0, crossed=self.crossed)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "investigations")
    from lightcone_geometry import build_lightcone_geometry

    geo = build_lightcone_geometry()
    comoving_dist, r_to_z = geo["comoving_dist"], geo["r_to_z"]

    rng = onp.random.default_rng(0)

    print("=== Test 1: static particles at known distances, fine uniform a-grid ===")
    n_part = 2000
    r_true = rng.uniform(50.0, 1700.0, size=n_part)
    theta = rng.uniform(0, onp.pi / 2, size=n_part)
    phi = rng.uniform(0, onp.pi / 2, size=n_part)
    pos_static = onp.stack([
        r_true * onp.sin(theta) * onp.cos(phi),
        r_true * onp.sin(theta) * onp.sin(phi),
        r_true * onp.cos(theta),
    ], axis=-1)

    a_grid = onp.linspace(0.02, 1.0, 4000)
    snapshots = [{"a": float(a), "pos": pos_static} for a in a_grid]
    out = select_lightcone_shell(snapshots, comoving_dist, observer_pos=onp.zeros(3))

    z_expected = r_to_z(r_true)
    z_err = onp.abs(out["z_cross"] - z_expected)
    print(f"  n_part={n_part}, all crossed: {out['crossed'].all()}")
    print(f"  max |z_cross - z_expected| = {z_err.max():.3e}, mean = {z_err.mean():.3e}")
    assert out["crossed"].all()
    assert z_err.max() < 5e-3, f"static-particle crossing redshift error too large: {z_err.max()}"

    pos_err = onp.linalg.norm(out["pos_global"] - pos_static, axis=-1)
    print(f"  max position error (should be ~0, static particles) = {pos_err.max():.3e} Mpc/h")
    assert pos_err.max() < 1.0

    print("\n=== Test 2: coarse a-grid (like a real BullFrog schedule, N_P~16) -- check interpolation error ===")
    for n_p in [6, 16, 32]:
        # BullFrog-like: roughly uniform in D, which is denser at low a -- approximate with a grid
        # uniform in sqrt(a) as a stand-in for "denser sampling at late times" without depending on
        # a live cosmo/DiscoDJ instance in this standalone geometry test.
        u = onp.linspace(onp.sqrt(0.02), 1.0, n_p + 1)
        a_grid_coarse = u ** 2
        snaps_coarse = [{"a": float(a), "pos": pos_static} for a in a_grid_coarse]
        out_c = select_lightcone_shell(snaps_coarse, comoving_dist, observer_pos=onp.zeros(3))
        z_err_c = onp.abs(out_c["z_cross"] - z_expected)
        print(f"  N_P={n_p:3d}: all crossed={out_c['crossed'].all()}, "
             f"max|z_cross-z_expected|={z_err_c.max():.4f}, mean={z_err_c.mean():.5f}")

    print("\n=== Test 3: moving particles (uniform comoving velocity) -- sanity, no ground truth ===")
    vel = rng.normal(0, 50.0, size=(n_part, 3))  # Mpc/h per unit `a`, exaggerated to stress-test
    snaps_moving = [{"a": float(a), "pos": pos_static + vel * (a - a_grid[0])} for a in a_grid]
    out_m = select_lightcone_shell(snaps_moving, comoving_dist, observer_pos=onp.zeros(3))
    print(f"  all crossed: {out_m['crossed'].all()}")
    print(f"  a_cross range: [{out_m['a_cross'].min():.4f}, {out_m['a_cross'].max():.4f}]")
    assert out_m["crossed"].all()

    print("\n=== Test 4: global_offset placement (chunk far from observer) ===")
    offset = onp.array([4000.0, 4000.0, 0.0])
    snaps_offset = [{"a": float(a), "pos": pos_static} for a in a_grid]
    out_o = select_lightcone_shell(snaps_offset, comoving_dist, observer_pos=onp.zeros(3), global_offset=offset)
    r_true_global = onp.linalg.norm(pos_static + offset, axis=-1)
    z_expected_global = r_to_z(r_true_global)
    z_err_o = onp.abs(out_o["z_cross"] - z_expected_global)
    print(f"  all crossed: {out_o['crossed'].all()}  (expect False for some -- shell may never reach "
         f"this far without a later a_end)")
    valid = out_o["crossed"]
    if valid.any():
        print(f"  max|z_cross-z_expected| (crossed only) = {z_err_o[valid].max():.3e}")

    print("\nDONE")
