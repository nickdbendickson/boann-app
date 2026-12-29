"""Boann, shock-capturing 2nd order (FV2): the finite-volume engine run with the MUSCL + SSP-RK2
scheme (order 2). A thin wrapper over engine_fv so the Runner's engine selection can pick the
2nd-order solver by its own path (core/metalflood/engine_fv2.py) the same way the 1st-order one is
picked by engine_fv.py. Everything else - the deck reader, the .mass/.max/.discharge writers, the
batching and windowing, the Metal/CPU backend - is shared with engine_fv; only the reconstruction
order differs (kernels_fv2.metal instead of kernels_fv.metal, run with order=2).

Run it alone:  python -m metalflood.engine_fv2 run.par [-backend metal|cpu] [-v]"""
from . import precision as pr
from .engine_fv import Deck, Engine, EngineError, Cancelled  # noqa: F401
from .engine_fv import run_par as _run_par_fv

NAME = "Boann, shock-capturing 2nd order (MUSCL + SSP-RK2, on the GPU via Metal)"
VERSION = "0.13.1"    # 0.13.1 (Boann 17.0.1): a water level that stands above the conjugate depth of water running out supercritically comes in against it (mf_ghost_level); it was ignored.
# was: VERSION = "0.13.0"    # 0.13.0 (Boann 17.0.0): FREE is taken per edge cell (a FREE and HFIX side could end in NaN), links that share a cell are held to the water it has, a breach cuts the breaklines on its notch; 0.12.0 (Boann 16.0.0): each cell keeps what rounding leaves over of its depth in a run with rain (mf_add_rk), so rain on deep water is all kept; without rain nothing moves.
# was: VERSION = "0.12.1"    # 0.12.1 (Boann 16.1.9): the outflow floor at a FREE edge stops at the wave speed, a cell under a water level takes no FREE edge slope, and a water level lets water in no faster than its own waves (results move at those edges).
# was: VERSION = "0.12.0"    # 0.12.0 (Boann 16.0.0): each cell keeps what rounding leaves over of its depth in a run with rain (mf_add_rk), so rain on deep water is all kept; without rain nothing moves.
# was: VERSION = "0.11.1"    # 0.11.1 (Boann 15.0.1): the step also counts the wave speed of the depth a point source reaches in it (mf_src_dt), so the first step of an inflow on dry ground no longer makes water in the depth clip.
# was: VERSION = "0.11.0"    # 0.11.0 (Boann 14.17.0): a breakline can carry its own weir coefficient (`weir_c`, or `breakline_weir_c` for the deck; breakline.py). Where that cap binds, the upstream cell keeps the full water pressure on the crest. Off by default: without it every result is bit for bit as before.
# was: VERSION = "0.10.1"    # 0.10.1 (Boann 14.16.4): wet-window fix: on a GPU a SIMD group reported its wet cells only when its first cell was wet, so in a flood a few cells wide the run window could stop growing and the water past it was lost. CPU-build results do not move.
# was: VERSION = "0.10.0"    # 0.10.0 (Boann 14.10.0): rainfall and rainfall losses (rainfall, losses; new inputs, no existing result moves).
                      # 0.9.0 (Boann 14.10.0): weirs, roads, gates and pumps (structurefile; new input, no existing result moves).
                      # 0.8.0 (Boann 14.10.0): breaklines (breaklinefile; new input, no existing result moves).
                      # 0.7.0 (Boann 14.10.0): bridges (bridgefile; new input, no existing result moves).
                      # 0.6.0 (Boann 14.10.0): culverts (culvertfile; new input, no existing result moves).
                      # 0.5.0 (Boann 14.0.0): FREE edge cells extend their slopes outward and the floor is capped by the bed fall (results move at FREE edges). 0.4.0 (Boann 6.8.0): water-level (HFIX / HVAR) edge faces (new input, no existing
                      # result moves). 0.3.1: FV2's GPU dry-tile skip (no result moves). 0.3.0 (Runner 3.93.0): a face
                      # against NoData is a reflecting wall; 0.2.0 (Runner 3.66.0): face velocities
                      # reconstructed, not discharges


def run_par(par_path, progress=None, cancel=None, log=None, backend="auto",
            precision=None):
    """Run a .par file with the 2nd-order finite-volume scheme (MUSCL + SSP-RK2). backend:
    'auto', 'metal' or 'cpu'. Same inputs and outputs as engine_fv.run_par; order 2."""
    return _run_par_fv(par_path, progress=progress, cancel=cancel, log=log,
                       backend=backend, order=2, precision=precision)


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
