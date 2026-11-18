"""DiffPM v1 configuration: one frozen object, JSON round-trip, no environment variables (documentation/DIFFPM_DESIGN.md sec 5).

v1 scope (user, 2026-11-16): particle spacings of 128, 256 and 512 per Gpc/h; the 1x and 2x force meshes; the basic model is
DARK MATTER ONLY; the galaxy layers kept for production are the potential-FoG HEFT ("heft") and the S3 collapse tracer ("s3"); the
model must run with / without galaxies and with / without the IC stage (timing each part separately).
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field

from .cosmology import CosmoParams, QUIJOTE_FIDUCIAL

N_PER_GPC = (128, 256, 512)
MESH_FACTORS = (1, 2)
TRACERS = ("none", "heft", "s3")
DEFAULT_STEPS = {1: 8, 2: 16}            # per force mesh (CLAUDE.md "Default steps per force mesh")


@dataclass(frozen=True)
class Config:
    # --- resolution
    n_per_gpc: int = 512                 # particles per Gpc/h per dimension: dx = 1000 / n_per_gpc Mpc/h (7.8125 | 3.90625 | 1.953125)
    mesh_factor: int = 1                 # force mesh per particle spacing: 1 (convf) | 2 (pyramid)
    # --- tile geometry, in CELLS of the particle lattice
    core: int = 512                      # tile core C (the cells a tile owns)
    buffer: int | None = None            # evolved buffer B per side; None -> buffer_mpc / dx rounded up to a multiple of 4
    ghost: int | None = None             # 2LPT ghost shell G per side; None -> ghost_mpc / dx rounded up to a multiple of 4
    buffer_mpc: float = 31.25            # = 16 cells at dx 1.953 (the validated production minimum, 2026-11-14), 8 at 3.906; 128: the 8-cell floor
    ghost_mpc: float = 31.25             # = 16 cells at dx 1.953, 8 at 3.906; 128 per Gpc/h: the 8-cell floor (user, 2026-11-17)
    # --- dynamics
    a_ini: float = 0.1                   # 2LPT start
    a_end: float = 1.0
    n_steps: int | None = None           # BullFrog steps; None -> DEFAULT_STEPS[mesh_factor]
    # --- stages
    with_ics: bool = True                # True: white noise -> (delta_L, psi_1, psi_2) inside the model. False: the caller supplies the
                                         # displacement windows (the N-body / painting are timed and differentiated on their own)
    tracer: str = "none"                 # "none" = dark matter only (the basic model) | "heft" (potential FoG) | "s3"
    lightcone: bool = True               # False: a snapshot at a_end (no crossing)
    # --- cosmology + spectrum
    cosmo: CosmoParams = QUIJOTE_FIDUCIAL
    power_table: str | None = None       # path of a diffpm-pk-1 table; None -> the packaged table of `cosmo` if there is one
    # --- numerics / memory (each has a measured default; see the design doc)
    field_cache: bool = False            # per-step force-potential cache for the reverse scan (memory for gradient time)
    hand_kernels: str = "auto"           # "auto" (on a GPU) | "off": the Pallas particle read kernels
    allocator: str = "auto"

    def __post_init__(self):
        assert self.n_per_gpc in N_PER_GPC, f"n_per_gpc must be one of {N_PER_GPC}"
        assert self.mesh_factor in MESH_FACTORS, f"mesh_factor must be one of {MESH_FACTORS}"
        assert self.tracer in TRACERS, f"tracer must be one of {TRACERS}"
        assert self.core % 4 == 0 and self.B % 4 == 0 and self.G % 4 == 0, "core / buffer / ghost must be multiples of 4 cells"
        assert 0.0 < self.a_ini < self.a_end <= 1.0

    @property
    def dx(self):
        return 1000.0 / self.n_per_gpc

    MIN_CELLS = 8                        # floor on buffer and ghost, in cells (user, 2026-11-17: "set the 128 default to 8/8 cells")

    @staticmethod
    def _cells(mpc, dx):
        """a width in Mpc/h as cells (a multiple of 4, rounded up), NEVER below MIN_CELLS: the force-split scale is 7.2 cells at every
        spacing, so the depth beyond the core is needed in cells -- 4 / 4 at 128 per Gpc/h fails the mosaic gate at the per-cent level,
        8 / 8 is clean to ~1e-4 (DIFFPM_DESIGN.md section 7.1b)."""
        return max(Config.MIN_CELLS, int(4 * -(-mpc // (4 * dx))))

    @property
    def B(self):
        return self.buffer if self.buffer is not None else self._cells(self.buffer_mpc, self.dx)

    @property
    def G(self):
        """the 2LPT ghost shell in cells: ghost_mpc / dx with an 8-cell floor = 16 / 8 / 8 at 512 / 256 / 128 per Gpc/h (user, 2026-11-17). Measured mosaic
        low-k power error against a wide-ghost tile (DIFFPM_DESIGN.md section 7.1b): 512: 5e-4 at 8 cells, 1e-4 at 16; 256: 2e-3 at 4,
        7e-4 at 8, 7e-6 at 16 -- the force-split scale is 7.2 CELLS at every spacing, so the coarser tiers remain the less converged."""
        return self.ghost if self.ghost is not None else self._cells(self.ghost_mpc, self.dx)

    @property
    def steps(self):
        return self.n_steps if self.n_steps is not None else DEFAULT_STEPS[self.mesh_factor]

    @property
    def with_galaxies(self):
        return self.tracer != "none"

    def to_dict(self):
        d = dataclasses.asdict(self)
        d["cosmo"] = self.cosmo.to_dict()
        d["format"] = "diffpm-config-1"
        return d

    def to_json(self):
        return json.dumps(self.to_dict(), sort_keys=True, indent=1)

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        assert d.pop("format", "diffpm-config-1") == "diffpm-config-1"
        d["cosmo"] = CosmoParams.from_dict(d["cosmo"])
        return cls(**d)

    @classmethod
    def from_json(cls, s):
        return cls.from_dict(json.loads(s))
