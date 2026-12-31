"""Boann, discontinuous Galerkin 2nd order (DG2): the finite-volume engine's machinery run with the
second-order Runge-Kutta discontinuous Galerkin scheme (the "slope-decoupled" RKDG2 of Kesserwani et
al. 2018). A thin wrapper over engine_fv so the Runner's engine
selection can pick the discontinuous-Galerkin solver by its own path (core/metalflood/engine_dg2.py)
the same way the finite-volume solvers are picked by engine_fv.py / engine_fv2.py. Everything else -
the deck reader, the .mass/.max/.discharge writers, the batching and windowing, the Metal/CPU backend
- is shared with engine_fv; DG2 carries a per-cell planar expansion (an element average and an x- and
a y-slope coefficient, evolved through the Galerkin weak form) rather than reconstructing the slopes
from the neighbours (MUSCL), run with order=3 and kernels_dg2.metal.

The local slope limiter (the deck word "limitslopes") is on by default: Boann's float32 DG2 needs it
to hold a lake at rest (the unlimited scheme slowly amplifies slope round-off at standing water).
Put 'nolimitslopes' in the .par, or pass limiter=False, for the raw unlimited scheme (sharper on
dynamic flows; not for long near-rest ponding).

p-adaptivity (the deck word 'padaptive', off by default) runs full DG2 (p1) only where it matters --
a wave front ('padapt_deta' m free-surface jump, 'padapt_fr' Froude, or a wet/dry edge) or an active
inflow / structure cell -- and first order (p0, the slope modes held at 0, the well-balanced dry-cell
path) on the calm interior, riding on the dry-tile skip; with the skip off every on cell is p1 =
uniform DG2. 'padaptive_all' forces every wet cell p1 (uniform DG2, a bit-for-bit reference). It saves
the per-cell slope work on calm tiles -- a modest win that scales with the p0 share, since only the
slope volume term (one k_cont_dg2 sub-block) is skipped while the dominant interface Riemann sweep
(k_faces_dg2) runs for p0 and p1 alike: ~1.05-1.15x on a calm CPU pool, ~1.0x (sometimes a touch
slower) on a memory-bound GPU, not a step-count win; a deck without 'padaptive' is unchanged.

Run it alone:  python -m metalflood.engine_dg2 run.par [-backend metal|cpu] [-nolimit] [-v]"""
from . import precision as pr
from .engine_fv import Deck, Engine, EngineError, Cancelled  # noqa: F401
from .engine_fv import run_par as _run_par_fv

NAME = "Boann, discontinuous Galerkin 2nd order (RKDG2, on the GPU via Metal)"
VERSION = "0.14.2"    # 0.14.2 (Boann 17.0.5): the outflow floor of a FREE edge stops at the wave speed; a flood that still sped up there left a false spike behind the edge.
# was: VERSION = "0.14.1"    # 0.14.1 (Boann 17.0.1): a water level that stands above the conjugate depth of water running out supercritically comes in against it (mf_ghost_level); it was ignored.
# was: VERSION = "0.14.0"    # 0.14.0 (Boann 17.0.0): FREE is taken per edge cell, links that share a cell are held to the water it has, a breach cuts the breaklines on its notch, and the eddy viscosity stops at a crest or gate as far as it is shut; 0.13.0 (Boann 16.0.0): each cell keeps what rounding leaves over of its depth in a run with rain (mf_add_rk), so rain on deep water is all kept; without rain nothing moves.
# was: VERSION = "0.13.1"    # 0.13.1 (Boann 16.1.7): water comes in through a water-level edge no faster than the level's own wave speed (mf_ghost_level, as FV1).
# was: VERSION = "0.13.0"    # 0.13.0 (Boann 16.0.0): each cell keeps what rounding leaves over of its depth in a run with rain (mf_add_rk), so rain on deep water is all kept; without rain nothing moves.
# was: VERSION = "0.12.1"    # 0.12.1 (Boann 15.0.1): the step also counts the wave speed of the depth a point source reaches in it (mf_src_dt), so the first step of an inflow on dry ground no longer makes water in the depth clip.
# was: VERSION = "0.12.0"    # 0.12.0 (Boann 14.17.0): a breakline can carry its own weir coefficient (`weir_c`, or `breakline_weir_c` for the deck; breakline.py). Where that cap binds, the upstream cell keeps the full water pressure on the crest. Off by default: without it every result is bit for bit as before.
# was: VERSION = "0.11.1"    # 0.11.1 (Boann 14.16.4): wet-window fix: on a GPU a SIMD group reported its wet cells only when its first cell was wet, so in a flood a few cells wide the run window could stop growing and the water past it was lost. CPU-build results do not move.
# was: VERSION = "0.11.0"    # 0.11.0 (Boann 14.15.0): p-adaptivity (`padaptive`): full DG2 (p1) at wave fronts and active inflows / structures, first order (p0, slopes held at 0) on the calm interior, riding on the dry-tile skip; off by default, no result moves without the word.
# was: VERSION = "0.10.0"    # 0.10.0 (Boann 14.9.0): weirs, roads, gates and pumps (structurefile; FV1's mf_structure / mf_pump byte-for-byte; new input, no existing result moves).
# was: 0.9.0 (Boann 14.8.0): rainfall (rainfall; into each cell's element average, FV1's rule) and its losses (losses.py); new input, no existing result moves.
# was: 0.8.0 (Boann 14.6.0): Wu eddy viscosity (visc wu; k_viscn/viscf/visca_dg2), ice cover and depth-varying n, off by default.
# was: 0.7.0 (Boann 14.5.0): breaklines (breaklinefile; new input, no existing result moves). A crest face is reconstructed on the crest (Audusse, FV1's mf_crest / mf_crest_cap, byte-for-byte) from the element averages; both the average and slope equations take the step's bed terms; FV2 and sub-grid FV still refuse.
                      # 0.6.0 (Boann 14.4.0, first numbered 14.1.0): culverts and bridges (culvertfile, bridgefile; new inputs, no existing result moves).
                      # 0.5.0 (Boann 14.0.0): FREE edge faces solved like interior faces against a ghost on the falling ground (results move at FREE edges). 0.4.0 (Boann 6.8.0): water-level (HFIX / HVAR) edge faces (new input, no existing
                      # result moves). 0.3.1: DG2's GPU dry-tile skip (no result moves). 0.3.0 (Runner 3.93.0): a face against NoData is a reflecting wall; 0.2.0 (Runner 3.67.0): edge/Gauss velocities reconstructed as primitives


def run_par(par_path, progress=None, cancel=None, log=None, backend="auto", limiter=None,
            precision=None):
    """Run a .par file with the 2nd-order discontinuous-Galerkin scheme (RKDG2). backend: 'auto',
    'metal' or 'cpu'. limiter: the local slope limiter; None reads the deck (on unless the .par has
    'nolimitslopes'), True/False overrides it. Same inputs and outputs as engine_fv.run_par; order 3."""
    return _run_par_fv(par_path, progress=progress, cancel=cancel, log=log,
                       backend=backend, order=3, limiter=limiter, precision=precision)


def main(argv):
    prec, argv = pr.from_argv(argv)
    backend = "auto"
    for i, x in enumerate(argv):
        if x in ("-backend", "--backend") and i + 1 < len(argv):
            backend = argv[i + 1]
    limiter = False if "-nolimit" in argv else None
    args = [x for x in argv[1:] if not x.startswith("-") and x != backend]
    if "-version" in argv or not args:
        print(NAME + " " + VERSION)
        return 0
    try:
        stats = run_par(args[-1], log=print, backend=backend, precision=prec, limiter=limiter)
    except (EngineError, OSError, ValueError) as e:
        print("ERROR: {}".format(e))
        return 1
    print("wall {:.1f} s".format(stats["wall_s"]))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main(sys.argv))
