"""Boann flood engine: local-inertial (ACC), shock-capturing finite-volume (FV1/FV2/DG2) and sub-grid
solvers as Metal / OpenCL compute kernels, with a CPU build of the same kernels. See README.md.

    from boann.hydro import run_par, run_par_fv, run_par_nit, available
    stats = run_par("run.par", backend="auto")      # stats dict: steps, volumes, wall time

Boann has its own version (version.BOANN_VERSION, recorded in the Runner's run manifest) and a
standalone command line that needs no QGIS: `python boann.py run DECK.par --solver fv2` (cli.py),
or the installed `boann` console script / `python -m boann.hydro`.
Nothing in this folder imports from outside it; what a host plugin lends comes in through host.py.

This is the one copy (DamSafety_Core/boann/hydro since Core 1.7.0; it was the Runner's
core/metalflood). The Runner's and Screening's core/metalflood are shims onto it
(DamSafety_Core/alias.py); DamIT Runner ports it.
"""
from .version import BOANN_VERSION  # noqa: F401
from .engine_acc9 import NAME, VERSION, EngineError, Cancelled, run_par  # noqa: F401
from .engine_fv import NAME as FV_NAME, VERSION as FV_VERSION, run_par as run_par_fv  # noqa: F401
from .engine_fv2 import NAME as FV2_NAME, VERSION as FV2_VERSION, run_par as run_par_fv2  # noqa: F401,E501
from .engine_fv2h import NAME as FV2H_NAME, VERSION as FV2H_VERSION, run_par as run_par_fv2h  # noqa: F401,E501
from .engine_dg2 import NAME as DG2_NAME, VERSION as DG2_VERSION, run_par as run_par_dg2  # noqa: F401,E501
from .engine_nit import NAME as NIT_NAME, VERSION as NIT_VERSION, run_par as run_par_nit  # noqa: F401,E501
from .engine_subfv import NAME as SUBFV_NAME, VERSION as SUBFV_VERSION, run_par as run_par_subfv  # noqa: F401,E501
from .engine_accq import NAME as ACCQ_NAME, VERSION as ACCQ_VERSION, run_par as run_par_accq  # noqa: F401,E501
from .engine_fvq import NAME as FVQ_NAME, VERSION as FVQ_VERSION, run_par as run_par_fvq  # noqa: F401,E501
from .backends import BackendError, metal_available, find_compiler, prebuilt_available  # noqa: F401

__all__ = [
    "BOANN_VERSION", "NAME", "VERSION", "EngineError", "Cancelled", "run_par",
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


def available():
    """(True, device text) when the engine can run here: a Metal GPU, a CPU build shipped with the
    plugin, or a C++ compiler for the CPU build. (False, why) otherwise."""
    ok, why = metal_available()
    if ok:
        return True, "Apple GPU ({})".format(why)
    import os
    import sys
    if sys.platform == "win32" and \
            (os.environ.get("DAMSAFETY_MF_BACKEND") or "auto").lower() in ("auto", "opencl"):
        from .opencl_backend import arc_available
        arc, name = arc_available()
        if arc:
            return True, "{} through OpenCL (acc, fv, fv2, fv2h, dg2, subfv; the CPU build for the rest)".format(name)
    if prebuilt_available():
        return True, "CPU build of the GPU kernels, shipped with the plugin (no Metal GPU: {})".format(why)
    if find_compiler():
        return True, "CPU build of the GPU kernels, compiled here (no Metal GPU: {})".format(why)
    return False, "no Metal GPU ({}), no CPU build shipped for this computer and no C++ compiler".format(why)
