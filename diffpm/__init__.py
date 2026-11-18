"""DiffPM: a local, differentiable particle-mesh forward model for field-level inference on lightcones.

Started 2026-11-16 (documentation/DIFFPM_DESIGN.md: choices and formats; documentation/DIFFPM_REBUILD_PLAN.md: the plan).
This package imports nothing from DISCO-DJ. What exists so far:

    diffpm.cosmology   CosmoParams, Cosmology (background, growth D1 / D2 tables, distances), extension registries
    diffpm.bullfrog    BullFrog step coefficients from the growth tables
    diffpm.power       linear power spectrum tables (CAMB writer, table format, sigma_R)
    diffpm.config      Config: resolution tier, mesh factor, tracer, with / without ICs
    diffpm.model       Model(config): forward / vjp / ic_stage (transitional facade over the engine)
"""
from .cosmology import CosmoParams, Cosmology, register_dark_energy, register_growth_modifier  # noqa: F401
from .config import Config  # noqa: F401


def __getattr__(name):                      # Model imports JAX and (later) the engine: only when asked for
    if name == "Model":
        from .model import Model
        return Model
    raise AttributeError(name)
