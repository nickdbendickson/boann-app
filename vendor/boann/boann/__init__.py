"""Boann, the suite's flood engine and terrain conditioner: the one copy (DamSafety Core 1.7.0).

    hydro/   BoannHydro, the flood engine (was DamSafety_Runner/core/metalflood): engines, Metal
             kernels, their CPU build, the deck reader, the standalone command line (boann.py)
    grid/    BoannGrid, the terrain conditioner (was DamSafety_Runner/core/metalterrain): fill,
             flow, burn, condition, audit, culverts
    FILES.json   sha256 of every file here and BOANN_VERSION (regenerated at release; CI checks it)

The Runner's core/metalflood and core/metalterrain and Screening's core/metalflood are two-line
shims onto these packages (DamSafety_Core/alias.py), so their old import paths keep working.
Boann's version is hydro/version.BOANN_VERSION.

Public flood-engine entry points are re-exported here for `from boann import run_par, available`.
Importing this package still loads only hydro's public API (not the grid conditioner).

Boann solves in SI: every run_par refuses a case whose coordinate system or declared grid units are
in feet or degrees (deckio.enforce_si), the same stop the `boann` command line applies, so an
embedder cannot get a silently wrong answer from a feet grid read as metres. Supply metre grids and
declare 'z_units metres' / 'xy_units metres' in the deck.
"""
from .hydro import (  # noqa: F401
    BOANN_VERSION,
    NAME, VERSION, EngineError, Cancelled, run_par,
    FV_NAME, FV_VERSION, run_par_fv,
    FV2_NAME, FV2_VERSION, run_par_fv2,
    FV2H_NAME, FV2H_VERSION, run_par_fv2h,
    DG2_NAME, DG2_VERSION, run_par_dg2,
    NIT_NAME, NIT_VERSION, run_par_nit,
    SUBFV_NAME, SUBFV_VERSION, run_par_subfv,
    ACCQ_NAME, ACCQ_VERSION, run_par_accq,
    FVQ_NAME, FVQ_VERSION, run_par_fvq,
    BackendError, metal_available, find_compiler, prebuilt_available, available,
)

__all__ = [
    "BOANN_VERSION",
    "NAME", "VERSION", "EngineError", "Cancelled", "run_par",
    "FV_NAME", "FV_VERSION", "run_par_fv",
    "FV2_NAME", "FV2_VERSION", "run_par_fv2",
    "FV2H_NAME", "FV2H_VERSION", "run_par_fv2h",
    "DG2_NAME", "DG2_VERSION", "run_par_dg2",
    "NIT_NAME", "NIT_VERSION", "run_par_nit",
    "SUBFV_NAME", "SUBFV_VERSION", "run_par_subfv",
    "ACCQ_NAME", "ACCQ_VERSION", "run_par_accq",
    "FVQ_NAME", "FVQ_VERSION", "run_par_fvq",
    "BackendError", "metal_available", "find_compiler", "prebuilt_available", "available",
]
