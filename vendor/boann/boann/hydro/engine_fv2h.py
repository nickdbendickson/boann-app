"""Boann, FV2 in one stage (solver fv2h): the finite-volume engine with FV2's limited reconstruction and
one sweep a step. Each cell's own state is taken half a step ahead with its slopes, the bed and the
friction (MUSCL-Hancock), and one set of HLLC fluxes between those states makes the step, where FV2
(engine_fv2.py) makes two sweeps (SSP-RK2). The accuracy is FV2's; the grids it reads and writes in a
step are about FV1's. The deck, the result files, the options and the backends are FV2's.

Run it alone:  python -m boann.hydro.engine_fv2h run.par [-backend metal|opencl|cpu]"""
from . import precision as pr
from .engine_fv import Deck, Engine, EngineError, Cancelled  # noqa: F401
from .engine_fv import run_par as _run_par_fv

NAME = "Boann, shock-capturing 2nd order in one stage (MUSCL-Hancock)"
VERSION = "0.2.1"    # 0.2.1 (Boann 17.0.1): a water level that stands above the conjugate depth of water running out supercritically comes in against it (mf_ghost_level); it was ignored.
# was: VERSION = "0.2.0"    # 0.2.0 (Boann 17.0.0): FREE is taken per edge cell and links that share a cell are held to the water it has, as in FV2 0.13.0.
# was: VERSION = "0.1.0"    # 0.1.0: new


def run_par(par_path, progress=None, cancel=None, log=None, backend="auto",
            precision=None):
    """Run a .par file with the one-stage 2nd-order scheme. Same inputs and outputs as
    engine_fv2.run_par."""
    return _run_par_fv(par_path, progress=progress, cancel=cancel, log=log,
                       backend=backend, order=2, precision=precision, one_stage=True)


def main(argv):
    prec, argv = pr.from_argv(argv)
    backend = "auto"
    for i, x in enumerate(argv):
        if x in ("-backend", "--backend") and i + 1 < len(argv):
            backend = argv[i + 1]
    args = [x for x in argv[1:] if not x.startswith("-") and x != backend]
    if "-version" in argv or not args:
        print(NAME + " " + VERSION)
        return 0
    try:
        stats = run_par(args[-1], log=print, backend=backend, precision=prec)
    except (EngineError, OSError, ValueError) as e:
        print("ERROR: {}".format(e))
        return 1
    print("wall {:.1f} s".format(stats["wall_s"]))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main(sys.argv))
