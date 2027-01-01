"""Boann's command line: run a .par deck with any Boann solver, no QGIS needed.

    boann run DECK.par [--solver acc|accq|fv|fv2|fv2h|fvq|dg2|subfv|nit] [--backend auto|metal|cpu|opencl]
                       [--no-limiter] [--progress] [--quiet] [--stats-json PATH] [--profile]
                       [--outputs tif,csv,geojson,nc|all|none] [--restart FILE]
    boann ensemble CASE.par --vary nscale=0.8,1,1.2 [--vary qscale=...] [--members CSV]
                       [--solver ...] [--out DIR] [--depths 0.001,0.3,0.6]
    boann mesh CASE.toml|DECK.par   build the quadtree and write its block map, no run
    boann check          which device a run would use here (Apple GPU, shipped CPU build, compiler)
    boann solvers        the solvers and the Runner engine words that pick each
    boann version        Boann's version and each solver's
    boann DECK.par [--solver ...] [--backend ...] [-v]   the old short form of run (_legacy)
"""
import argparse
import gc
import importlib
import json
import math
import os
import re
import sys
import time

from .version import BOANN_VERSION

SOLVERS = (
    ("acc", "engine_acc9", "local inertial (Bates et al. 2010 with de Almeida et al. 2012 "
     "weighting); the default. The step's inflow counts as the cell's water, series are sampled "
     "at mid-step, float64 on the CPU", ("gpu", "metal", "metalflood", "acc9", "gpu-acc9",
                                         "boann9-acc")),
    ("fv", "engine_fv", "shock-capturing HLLC finite volume, 1st order",
     ("gpu-fv", "shock", "fv1")),
    ("fv2", "engine_fv2", "shock-capturing HLLC finite volume, 2nd order (MUSCL + SSP-RK2)",
     ("gpu-fv2", "fv2")),
    ("fv2h", "engine_fv2h", "fv2 with one sweep a step (MUSCL-Hancock) in place of two: about a third "
     "faster, the same accuracy", ("gpu-fv2h", "fv2-hancock")),
    ("fvq", "engine_fvq", "shock-capturing HLLC finite volume, 1st order, on a block quadtree "
     "(fine cells where the ground needs them; 'qt_tol' / 'qt_maxlevel' / 'qt_levels' in the "
     ".par)", ("quadtree", "fv1q", "fv-quadtree")),
    ("accq", "engine_accq", "local inertial (the acc solver) on a block quadtree (the same mesh "
     "words as fvq); for subcritical floodplain flow, not steep fast dam-break fronts",
     ("acc-quadtree", "acc9q", "quadtree-acc")),
    ("dg2", "engine_dg2", "discontinuous Galerkin, 2nd order (RKDG2; slope limiter on by default)",
     ("gpu-dg2", "dg2")),
    ("subfv", "engine_subfv", "sub-grid finite volume (coarse HLLC with fine sub-cells; "
     "'subgrid <r>' in the .par, default 4)", ("gpu-subfv", "subfv")),
    ("nit", "engine_nit", "NIT sub-grid local inertial (coarse local inertial with fine "
     "sub-cells, after Nithila Devi & Kuiry 2024, with the barrier scan and channel sinuosity; "
     "'subgrid <r>' in the .par, default 4)", ("gpu-nit", "gpu-subli", "subli")),
)
# Boann 9.0.0: the old sub-grid local-inertial solver is gone; its words run NIT
DEPRECATED = {"subli": "nit", "gpu-subli": "nit"}
_KEYS = {k: k for k, _m, _d, _w in SOLVERS}
for _k, _m, _d, _words in SOLVERS:
    for _w in _words:
        _KEYS[_w] = _k
COMMANDS = ("run", "convert", "ensemble", "prep", "losses", "downscale", "score", "init", "mesh", "check", "solvers", "version")
OUTPUTS = ((".max", "maximum depth (Depth)"), (".maxVc", "maximum velocity (Velocity)"),
           (".maxDV", "maximum depth x velocity, m2/s, at the same step "
            "(total water depth, not above the arrival depth)"),
           (".inittm", "arrival time (Arrival Time)"), (".mxe", "maximum water surface (WSE)"),
           (".maxtm", "time of maximum depth"), (".mass", "mass balance"),
           (".discharge", "gauge discharge"),
           (".bed", "final bed after an in-terrain breach, m (only when a breach file is set)"),
           (".pool", "reservoir volume and outflow through an in-terrain breach "
            "(only when a breach file gives a pool mask)"),
           (".reservoir.csv", "level-pool reservoir routing: level, volume, inflow, breach and "
            "spillway flow, breach invert and width (only with a reservoirfile)"))


class CliError(RuntimeError):
    pass


# Boann 8.8.0: the sub-grid-channel solver (sgc) is retired. Its words stay known so an old deck,
# script or saved Runner setting gets this pointer instead of "unknown solver".
SGC_WORDS = ("sgc", "gpu-sgc", "boann-sgc", "metal-sgc")
SGC_RETIRED_MSG = ("the sgc (sub-grid channels) solver was retired in Boann 8.8.0. Run the deck "
                   "with the sub-grid local-inertial solver instead (--solver nit, or its alias "
                   "subli), which keeps a coarse cell's fine terrain, or "
                   "with acc / fv on a cell fine enough to resolve the channel.")

# Optional external solver: not shipped here. Decks that need one (for example a site-specific
# binary) set DAMSAFETY_EXTERNAL_SOLVER to an importable module that exports run_par, then pass
# --solver external. See docs/EMBEDDING.md.
EXTERNAL_WORDS = ("external", "plugin", "optional")
EXTERNAL_OPTIONAL_MSG = (
    "the external solver is optional and is not shipped in this package. Set "
    "DAMSAFETY_EXTERNAL_SOLVER to an importable module that exports run_par, or use a built-in "
    "solver: " + ", ".join(k for k, _m, _d, _w in SOLVERS))


def solver_key(word):
    w = str(word or "").strip().lower()
    if w in SGC_WORDS:
        raise CliError(SGC_RETIRED_MSG)
    if w in EXTERNAL_WORDS:
        return "external"
    k = _KEYS.get(w)
    if not k:
        raise CliError("unknown solver {!r}; one of: {} (optional: external)".format(
            word, ", ".join(k for k, _m, _d, _w in SOLVERS)))
    return k


def solver_module(key):
    key = solver_key(key)
    if key == "external":
        mod_name = (os.environ.get("DAMSAFETY_EXTERNAL_SOLVER") or "").strip()
        if not mod_name:
            raise CliError(EXTERNAL_OPTIONAL_MSG)
        try:
            mod = importlib.import_module(mod_name)
        except ImportError as e:
            raise CliError("DAMSAFETY_EXTERNAL_SOLVER={!r} could not be imported ({})".format(
                mod_name, e))
        # Boann 14.12.1: a plugin that exports no run_par would otherwise fail deep in cli.run with
        # an uncaught AttributeError (not in main()'s handled tuple). Refuse it here, loudly, with
        # the same contract the optional-solver message states.
        if not callable(getattr(mod, "run_par", None)):
            raise CliError("DAMSAFETY_EXTERNAL_SOLVER={!r} exports no callable run_par; an external "
                           "solver module must define run_par(par_path, **kw)".format(mod_name))
        return mod
    mod = dict((k, m) for k, m, _d, _w in SOLVERS)[key]
    try:
        return importlib.import_module("." + mod, __package__)
    except ImportError as e:
        raise CliError("solver {!r} is not in this copy of Boann ({}); the Runner's copy carries "
                       "every solver".format(key, e))


def solver_versions():
    out = {}
    for k, _m, _d, _w in SOLVERS:
        try:
            m = solver_module(k)
        except CliError:
            continue
        out[k] = (m.NAME, m.VERSION)
    return out


def _finite_number(v):
    """True only if v is a real, finite number (not None, NaN, inf, or a non-numeric value)."""
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def _external_grid_warnings(path):
    """Divergence/validity warnings for an external plugin's peak-depth grid. Read in this helper
    so the (possibly very large) grid arrays are released when it returns, before post_run reads
    the grid again -- holding them across post_run would roughly double peak memory on a big grid.
    Non-finite/negative values are counted only OUTSIDE the grid's declared nodata cells, so an
    ordinary nodata border never reads as a divergence (when nodata is itself NaN the two cannot be
    told apart, so only +/-inf in real cells is caught, as before)."""
    import numpy as _np
    from . import outputs
    try:
        a, _xll, _yll, _dx, nd = outputs.read_grid_raw(path)
    except (OSError, ValueError, KeyError) as e:
        return ["Boann could not read the external solver's peak-depth grid to check it "
                "({}): the result is not confirmed".format(e)]
    nodata = _np.isnan(a) if (nd is None or not _finite_number(nd)) else (a == nd)
    real = a[~nodata]
    n_bad = int(real.size - int(_np.isfinite(real).sum()))
    if n_bad:
        return ["the external solver's peak-depth grid holds {} non-finite value(s) outside its "
                "nodata cells (the run diverged): the result is not usable".format(n_bad)]
    finite = real[_np.isfinite(real)]
    if finite.size and float(finite.min()) < 0.0:
        return ["the external solver's peak-depth grid holds negative depths (min {:.3g} m): the "
                "result is not physical".format(float(finite.min()))]
    return []


def deckio_par(par_path):
    from . import deckio
    return deckio.read_par(par_path)


def result_root(par_path):
    from . import deckio
    par = deckio.read_par(par_path)
    wd = os.path.dirname(os.path.abspath(par_path))
    return os.path.join(wd, str(par.get("dirroot", "results")), str(par.get("resroot", "run")))


def profile_lines(stats):
    pr = (stats or {}).get("profile") or {}
    if not pr:
        return []
    wall = float(stats.get("wall_s") or 0.0)
    steps = int(stats.get("steps") or 0)
    cells = int(stats.get("cells") or stats.get("coarse_cells") or pr.get("grid_cells") or 0)
    lines = ["profile ({}): {} steps in {} batches; {:,} window cell updates dispatched".format(
        pr.get("mode"), steps, pr.get("batches"), int(pr.get("window_cell_steps") or 0))]
    if wall > 0 and steps and cells:
        lines.append("  whole grid: {:.1f} million cell updates a second of wall time".format(
            cells * steps / wall / 1e6))
    host = pr.get("host") or {}
    if "encode_s" in host:
        lines.append("  Python encoding the GPU's commands: {:.2f} s ({:.1f} us a step); waiting "
                     "for the GPU: {:.2f} s; encoding is {:.1f}% of the two".format(
                         host["encode_s"], host.get("encode_us_per_step", 0.0), host["wait_s"],
                         100.0 * host.get("encode_share", 0.0)))
        if wall > 0:
            lines.append("  the rest of the host's time (reading the deck, looking in between "
                         "batches, writing results): {:.2f} s".format(
                             max(wall - host["encode_s"] - host["wait_s"]
                                 - (pr.get("split") or {}).get("host_s", 0.0)
                                 - (pr.get("wet") or {}).get("host_s", 0.0), 0.0)))
        if host.get("run_share_of_window", 1.0) < 1.0:
            lines.append("  the GPU's dry-tile skip ran about {:.1f}% of the window's cell "
                         "updates".format(100.0 * host["run_share_of_window"]))
    elif "run_s" in host:
        lines.append("  in the CPU kernels: {:.2f} s{}".format(
            host["run_s"], " ({:.1f} million window cell updates a second)".format(
                host["mcups_window"]) if "mcups_window" in host else ""))
        if host.get("run_share_of_window", 1.0) < 1.0:
            lines.append("  the dry-cell skip ran {:.1f}% of the window's cell updates".format(
                100.0 * host["run_share_of_window"]))
    gpu = pr.get("gpu") or {}
    if gpu.get("steps"):
        lines.append("  GPU's own time: {:.2f} s ({:.1f} us a step{})".format(
            gpu["gpu_s"], gpu.get("gpu_us_per_step", 0.0),
            ", {:.1f} million window cell updates a second".format(gpu["mcups_window"])
            if "mcups_window" in gpu else ""))
    kern = pr.get("kernels") or []
    if kern:
        lines.append("  GPU time by kernel (timed on the first {} steps of each batch; shares "
                     "{}):".format((pr.get("split") or {}).get("steps_per_batch", 0),
                                   "weighted by each kernel's calls over the whole run"
                                   if pr.get("kernel_shares") == "runs" else "as sampled"))
        lines.append("    {:<18s} {:>10s} {:>8s}   {:>10s} {:>6s} {:>12s}".format(
            "", "us a call", "share", "net us", "share", "threads"))
        for k in kern:
            lines.append("    {:<18s} {:10.1f} {:7.1f}%   {:10.1f} {:5.1f}% {:>12,}".format(
                k["name"], 1e6 * k["gpu_s"] / max(k["calls"], 1), 100.0 * k["share"],
                k.get("net_us_per_call", 0.0), 100.0 * k.get("net_share", 0.0),
                k["threads_per_call"]))
        lines.append("    net: above the {:.1f} us a command buffer costs the GPU whatever it "
                     "holds (the cheapest one-thread kernel); its share is among the grid "
                     "kernels, the nearer guide to their shares of a real step".format(
                         pr.get("kernel_floor_us", 0.0)))
    wet = pr.get("wet") or {}
    if "wet" in wet:
        lines.append("  the window is {:.1f}% of the grid; of the window's cells, on average:"
                     .format(100.0 * wet.get("window_share_of_grid", 0.0)))
        lines.append("    wet {:.1f}%   in wet 16/32/64-cell tiles and their neighbours "
                     "{:.1f}% / {:.1f}% / {:.1f}%   in the CPU dry skip's row ranges {:.1f}%"
                     .format(100.0 * wet["wet"], 100.0 * wet.get("tiles_16", 0.0),
                             100.0 * wet.get("tiles_32", 0.0), 100.0 * wet.get("tiles_64", 0.0),
                             100.0 * wet.get("row_ranges", 0.0)))
    return lines


def _shown(path):
    """A result path as the run summary prints it: relative to the current folder, or whole when it
    is on another drive (Windows: os.path.relpath raises ValueError across drives)."""
    try:
        return os.path.relpath(path)
    except ValueError:
        return os.path.abspath(path)


def run(par_path, solver=None, backend=None, limiter=None, progress=False, quiet=False,
        stats_json=None, out=print, profile=False, products=None, command=None,
        restart_from=None, precision=None):
    """Run a .par deck, or a TOML case (tomldeck.py: written to <dirroot>/<resroot>.par first).
    solver / backend None: the TOML's [solver] name / backend, else acc / auto.
    precision: single or double (precision.py); None: the deck's `precision`, else auto."""
    if str(par_path).lower().endswith(".toml"):
        from . import tomldeck
        if not os.path.isfile(par_path):
            raise CliError("no such TOML case: {}".format(par_path))
        try:
            par_path, t_solver, t_backend, notes = tomldeck.par_for_run(par_path)
        except tomldeck.TomlError as e:
            raise CliError(str(e))
        solver = solver or t_solver
        backend = backend or t_backend
        if not quiet:
            for n in notes:
                out("note: " + n)
            out("TOML case -> {}".format(par_path))
    solver = solver or "acc"
    backend = backend or "auto"
    key = solver_key(solver)
    if str(solver or "").strip().lower() in DEPRECATED and not quiet:
        out("note: '{}' is deprecated since Boann 9.0.0 and runs NIT (the clean-room sub-grid local "
            "inertial solver that replaced it); use --solver nit".format(solver))
    mod = solver_module(key)
    if not os.path.isfile(par_path):
        raise CliError("no such .par file: {}".format(par_path))
    kw = {"backend": backend, "log": None if quiet else out}
    if progress and not quiet:              # --quiet prints errors only (16.2.1)
        kw["progress"] = lambda t, s: out("t = {:.2f} h of {:.2f} h".format(t / 3600.0,
                                                                         s / 3600.0))
    if key == "dg2" and limiter is not None:
        kw["limiter"] = limiter
    from . import precision as pr
    try:
        prec = pr.word(precision)
        if key != "external":
            pr.wanted(precision, deckio_par(par_path))      # a wrong word stops before anything is solved
    except ValueError as e:
        raise CliError(str(e))
    if prec != "auto":
        if key == "external":
            raise CliError("--precision is for Boann's own solvers")
        kw["precision"] = prec
    if not quiet:
        # getattr defaults: a validated external plugin is guaranteed run_par but not NAME/VERSION
        out("Boann {} - {} {}".format(BOANN_VERSION, getattr(mod, "NAME", key),
                                       getattr(mod, "VERSION", "?")))
    from . import deckwords, outputs
    if key != "external":                       # a plugin may read words of its own
        why = deckwords.refusal(deckio_par(par_path))    # before anything is solved (14.16.0)
    else:                                       # but Boann makes its maps by these (17.0.5)
        why = deckwords.bad_list(deckio_par(par_path), ("extent_depths", "arrival_bands"))
    if why:
        raise CliError(why)
    if restart_from and (key == "external" or key in deckwords.NO_RESTART):
        raise CliError("--restart works with acc, fv, fv2, fv2h, dg2 and nit, not {}".format(key))
    try:
        outputs.products_wanted(deckio_par(par_path), products)    # a bad outputs word stops here
    except ValueError as e:
        raise CliError(str(e))
    # Boann 12.5.0: a case whose coordinate system is in feet or degrees stops here (crs_units.py)
    from . import crs_units
    try:
        case_crs = outputs.case_crs(deckio_par(par_path), os.path.dirname(os.path.abspath(par_path)))
    except ValueError as e:
        raise CliError(str(e))
    trouble = crs_units.unit_problem(case_crs)
    from . import deckio
    if trouble:
        # Boann 14.1.0: the stop says what its route does to the heights the deck declares in
        # feet (converted by the reprojection, or to be multiplied once), and how gdalwarp,
        # which does not read the deck, is given a crs key's system
        par = deckio_par(par_path)
        raise CliError(crs_units.stop_message(
            trouble, case_crs.source, crs=case_crs, key=par.get("crs") not in (None, True, ""),
            declared=deckio.declared_feet(par)))
    # Boann 14.1.0, the DEM unit contract: refuse a feet deck before the run. After the
    # coordinate-system check, so a case whose .prj or crs is in feet gets the route for its
    # own system (a local or ArcInfo one cannot take deckio's gdalwarp -s_srs route)
    try:
        z_units, xy_units = deckio.resolve_units(deckio_par(par_path))
    except deckio.EngineError as e:
        raise CliError(str(e))
    if stats_json:
        _can_write(stats_json)              # before the solve, not once it is done (17.0.5)
    # Boann 13.4.0 (#687): a level-pool reservoir with a breach (reservoirfile) is routed here and
    # its outflow put on the grid as point inflows in a derived deck (reservoir.py). After the
    # coordinate-system check and the declaration, so a .par case they stop writes nothing (a
    # TOML case's deck went into its results folder above, before any check). The breakline unit
    # checks run in the engine, after the derived deck is written beside the deck, so the routed
    # table goes into the results folder only once the run has finished (Boann 14.1.0): a case
    # they stop leaves an earlier run's table as it was
    from . import reservoir, restart
    resumed = restart_from or deckio_par(par_path).get("restartfile") not in (None, True, "")
    if resumed and key in deckwords.NO_RESTART:
        raise CliError("restartfile works with acc, fv, fv2, fv2h, dg2 and nit, not {}".format(key))
    try:
        if resumed and reservoir.passes(par_path) > 1:
            raise CliError("a run whose reservoir has tailwater \"grid\" cannot go on from a "
                           "restart file: it is made in several passes, which write over the "
                           "restart file and the depth snapshots. Run the case from the start "
                           "(without --restart / restartfile)")
        par_in = par_path
        par_path, res_summary = reservoir.prepare(par_in, log=None if quiet else out,
                                                  table_now=False)
    except reservoir.ReservoirError as e:
        raise CliError(str(e))
    # the results already there, for left_over_warning. A resumed run takes its own out of them
    # (restart.Checkpoints.stats, outputs.post_run); a plugin's Boann cannot tell, but for its grids
    root = result_root(par_path)
    earlier = outputs.run_files(root)
    if resumed and key == "external":
        earlier = {n: s for n, s in earlier.items()
                   if n[len(os.path.basename(root)):] in outputs.EXTERNAL_RESULT_EXTS}
    if res_summary and res_summary["reservoir_tailwater"] == "grid":
        # Boann 13.5.0 (#695): the grid's level drowns the breach (tailwater "grid"). Each pass
        # runs the deck (points only), reads the level at the tailwater point and routes the
        # pool again against it; the table of the last routing is the one written
        peaks = [res_summary["reservoir_peak_m3s"]]
        tw_prev = None
        # the passes write their results over each other's, so the start file must be none of them
        start, was = deckio_par(par_path).get("startfile"), None
        if start not in (None, True, "") and res_summary["reservoir_passes_max"] > 1:
            start = os.path.join(os.path.dirname(os.path.abspath(par_path)), start)
            own = ("the start file {} is a result file of this run, which is made in several passes: the "
                   "first {} over it, and the next would start from other water. Start from a copy "
                   "under another name")
            if restart.writes_over(start, root, deckio_par(par_path), key)[1] or (
                    os.path.exists(root + ".max") and os.path.exists(start) and
                    os.path.samefile(start, root + ".max")):
                raise CliError(own.format(start, "would write"))
            was = outputs.sha256(start) if os.path.isfile(start) else None
        for k in range(res_summary["reservoir_passes_max"] - 1):
            from . import outputs as _o
            _o.ACTIVE = ("csv",)
            try:
                mod.run_par(par_path, **dict(
                    {w: v for w, v in kw.items() if w != "progress"}, log=None))
            finally:
                _o.ACTIVE = None
            if was and outputs.sha256(start) != was:        # by a way not foreseen above
                raise CliError(own.format(start, "wrote"))
            pts = result_root(par_path) + "_points.csv"
            try:
                tw = reservoir.read_tailwater(pts)
                tw = tw_prev = reservoir.relax(tw_prev, tw)
                par_path, res_summary = reservoir.prepare(par_in, log=None if quiet else out,
                                                          tw_series=tw, table_now=False)
            except (OSError, ValueError, reservoir.ReservoirError) as e:
                raise CliError("reservoir tailwater pass {}: {} ({})".format(k + 2, e, pts))
            peaks.append(res_summary["reservoir_peak_m3s"])
            if abs(peaks[-1] - peaks[-2]) <= res_summary["reservoir_tol"] * max(peaks[-2], 1e-9):
                break
        if len(peaks) > 1 and "csv" not in outputs.products_wanted(deckio_par(par_path), products):
            old = outputs.left_over(root, earlier)          # the passes' own are no product of this run
            for n in (os.path.basename(root) + x for x in ("_points.csv", "_flowlines.csv")):
                p = os.path.join(os.path.dirname(root), n)
                if n not in old and os.path.isfile(p):
                    os.remove(p)
        res_summary["reservoir_pass_peaks_m3s"] = peaks
        res_summary["reservoir_passes"] = len(peaks)
        if not quiet:
            out("reservoir: tailwater from the grid, peak by pass " +
                ", ".join("{:.1f}".format(q) for q in peaks) + " m3/s")
    res_table = res_summary.pop("reservoir_table", None) if res_summary else None
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    from . import backends
    was = os.environ.get(backends.PROFILE_ENV)
    if profile:
        os.environ[backends.PROFILE_ENV] = "1"
    outputs.ACTIVE = outputs.products_wanted(deckio_par(par_path), products)
    outputs.EARLIER = earlier
    if restart_from:
        restart.RESUME = os.path.abspath(restart_from)
    restart.CASE = par_in if res_summary else None
    restart.SAY = None if quiet else out
    try:
        stats = mod.run_par(par_path, **kw)
    except restart.RestartError as e:
        raise CliError(str(e))
    finally:
        outputs.ACTIVE = None
        outputs.EARLIER = {}
        restart.RESUME = restart.CASE = restart.SAY = None
        # Boann 17.1.1: an engine's grids hang in reference cycles (its own closures) and stayed
        # in memory, with the run over, while the result grids were read back for run.json: about
        # 50 bytes a fine cell of a sub-grid FV run. Let them go now.
        gc.collect()
        if profile:
            if was is None:
                os.environ.pop(backends.PROFILE_ENV, None)
            else:
                os.environ[backends.PROFILE_ENV] = was
    # whether the plugin's own return was empty (None or {}), captured before Boann merges the
    # reservoir summary and its own bookkeeping keys in, which would otherwise mask it (#1)
    external_empty = (key == "external") and not stats
    stats = dict(stats or {})
    if res_summary:
        reservoir.write_table(res_summary["reservoir_csv"], res_table)
        stats.update(res_summary)
        stats["case_deck"] = par_in         # names the reservoir's files; the derived deck does not
        stats["outputs_written"] = list(stats.get("outputs_written") or ()) + \
            [res_summary["reservoir_csv"]]
    stats["boann_version"] = BOANN_VERSION
    stats["solver"] = key
    stats["z_units"] = z_units
    stats["xy_units"] = xy_units
    if key == "external":
        # Boann 14.12.1 / 14.13.2: the external solver is not one of Boann's engines, so Boann
        # cannot vouch for its result the way a built-in run's mass log and clip accounting do.
        # Record loudly in run.json (manifest_warnings surfaces external_unverified) every way the
        # result cannot be confirmed -- the plugin returned nothing, left stale files from an
        # earlier run, reported no (or a non-finite) mass balance, wrote no peak-depth grid for the
        # products asked, or wrote one holding non-finite/negative depths -- so an external run can
        # never quietly understate (or fabricate) the hazard. These are warnings, not stops, so the
        # plugin's outputs and run.json are still written for review, as a built-in diverged run is.
        unverified = []
        exts = {os.path.basename(root) + ext for ext in outputs.EXTERNAL_RESULT_EXTS}
        stale = exts & outputs.left_over(root, earlier)

        def _fresh(ext):
            # True only if this run actually wrote (or rewrote) root+ext, not for a leftover
            return os.path.isfile(root + ext) and os.path.basename(root) + ext not in stale

        if external_empty:
            unverified.append("the external solver returned no run statistics: Boann has no mass "
                              "balance, timing or grid accounting to confirm the result")

        if stale:
            unverified.append(outputs.left_over_warning(stale))

        # Mass balance: a non-finite reported error is divergence; an empty or stale .mass log is
        # no accounting at all; a finite mass_error_m3 or a freshly written .mass with samples is.
        me = stats.get("mass_error_m3")
        me_finite = me is not None and _finite_number(me)
        if me is not None and not me_finite:
            unverified.append("the external solver reported a non-finite mass balance "
                              "(mass_error_m3={!r}): the run diverged, the result is not usable"
                              .format(me))
        mass_samples = 0
        if _fresh(".mass"):
            try:
                mass_samples = len(outputs.read_mass(root + ".mass"))
            except (OSError, ValueError):
                mass_samples = 0
        if not (me_finite or mass_samples > 0):
            unverified.append("the external solver reported no mass balance: Boann cannot confirm "
                              "the result conserves water (return a finite mass_error_m3 in "
                              "run_par's stats, or write a .mass log with samples beside the grids)")

        if _fresh(".max"):
            unverified.extend(_external_grid_warnings(root + ".max"))
        else:
            want = outputs.products_wanted(deckio_par(par_path), products)
            need = want & {"tif", "geojson"}
            if need:
                unverified.append("the external solver wrote no peak-depth grid, but peak-depth "
                                  "product(s) ({}) were requested: there is nothing to map"
                                  .format(", ".join(sorted(need))))
        if unverified:
            # Recorded in stats so post_run surfaces them through manifest_warnings and prints them
            # once (and only when not quiet); do not print them here too (would double them, and
            # would speak under --quiet, whose contract is errors only).
            stats["external_unverified"] = list(unverified)
    # Boann 10.2.0: the standalone products (GeoTIFF, CSV, GeoJSON, run.json) from the result grids
    try:
        manifest = outputs.post_run(par_path, stats, solver=key, products=products,
                                    command=command, started=started,
                                    log=None if quiet else out, earlier=earlier)
    except BaseException:
        # the statistics are kept all the same, and where they cannot be written either, the run
        # still ends with the products' error (17.0.6)
        try:
            _write_stats(stats_json, stats)
        except Exception as e:                                   # noqa: BLE001
            print("ERROR: --stats-json {} was not written: {}".format(
                stats_json, getattr(e, "strerror", None) or e), file=sys.stderr)
        raise
    stats["run_json"] = manifest.get("_path")
    # after the products, so that a disk that fails here costs the run none of them
    _write_stats(stats_json, stats)
    if not quiet:
        old = outputs.left_over(root, earlier)
        for ext, what in OUTPUTS:
            if os.path.isfile(root + ext) and os.path.basename(root) + ext not in old:
                out("  {:<40s} {}".format(_shown(root + ext), what))
        for e in manifest.get("outputs", ()):
            p = e["path"]
            if not any(p == root + ext for ext, _w in OUTPUTS):
                out("  {}".format(_shown(p)))
        if "mass_error_m3" in stats:
            out("wall {:.1f} s; volume error {:.3g} m3".format(float(stats.get("wall_s") or 0.0),
                                                              float(stats["mass_error_m3"])))
        if profile:
            for line in profile_lines(stats):
                out(line)
    return stats


def _write_stats(path, stats):
    """The run's statistics as JSON, where --stats-json asked for them."""
    if path:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2, default=str)


def _can_write(path):
    """Stop (CliError) where --stats-json cannot be written; its folder is made. An earlier run's
    file is left as it is, and no empty one is left behind."""
    new = not os.path.exists(path)
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "a", encoding="utf-8"):
            pass
        if new:
            os.remove(path)
    except OSError as e:
        raise CliError("--stats-json {} cannot be written: {}".format(path, e.strerror or e))


def _parser():
    p = argparse.ArgumentParser(
        prog="boann", description="Boann flood engine {} (BoannHydro): runs a .par "
        "deck on the Apple GPU (Metal), OpenCL or the CPU build of the same kernels."
        .format(BOANN_VERSION))
    p.add_argument("--version", action="version", version="boann " + BOANN_VERSION)
    sub = p.add_subparsers(dest="cmd")
    r = sub.add_parser("run", help="run a .par deck or a .toml case")
    r.add_argument("par", help="the .par deck (paths in it are relative to its folder) or a .toml "
                               "case (tomldeck.py)")
    r.add_argument("--solver", "-s", default=None,
                   help="acc (default, or the TOML's [solver] name), accq (ACC on the quadtree), fv, fv2, fv2h, fvq (quadtree), dg2, subfv or nit; "
                        "the Runner's words "
                        "(gpu, gpu-fv, gpu-fv2, gpu-dg2, gpu-subfv, gpu-subli) work too; "
                        "subli is a deprecated alias of nit")
    r.add_argument("--backend", "-b", default=os.environ.get("DAMSAFETY_MF_BACKEND") or None,
                   choices=("auto", "metal", "cpu", "opencl"),
                   help="auto (an Apple GPU, or on Windows an Intel Arc, when there is one, "
                        "else the CPU build), metal, cpu, or opencl")
    r.add_argument("--precision", default=None, type=str.lower, choices=("auto", "single", "double"),
                   help="the numbers the run computes in: single (32-bit) or double (64-bit), on the "
                        "CPU or a GPU that has it (Apple's have not); auto (default): what the deck "
                        "or DAMSAFETY_MF_PRECISION says, else double for acc, accq and nit on the "
                        "CPU and single for the rest")
    r.add_argument("--no-limiter", action="store_true",
                   help="dg2 only: the raw, unlimited scheme (same as 'nolimitslopes' in the .par)")
    r.add_argument("--progress", "-v", action="store_true", help="print the simulated time")
    r.add_argument("--quiet", "-q", action="store_true", help="print nothing but errors")
    r.add_argument("--stats-json", metavar="PATH", help="write the run's statistics as JSON")
    r.add_argument("--outputs", metavar="KINDS",
                   help="products beside the result grids, comma-separated: tif, csv, geojson, "
                        "nc, all or none (default: the case's outputs key, else tif,csv,geojson); "
                        "run.json is always written")
    r.add_argument("--restart", metavar="FILE",
                   help="pick up a run from its restart file (written every restartint s of "
                        "simulated time as <resroot>.restart.npz); acc, fv, fv2, fv2h, dg2, nit")
    r.add_argument("--profile", action="store_true",
                   help="report where the time went (changes no result)")
    c = sub.add_parser("convert", help="write the .par deck of a .toml case")
    c.add_argument("toml", help="the .toml case")
    c.add_argument("--out", "-o", help="the .par to write (default: beside the .toml, same name)")
    e = sub.add_parser("ensemble", help="run a case many times with inputs changed; map the spread")
    e.add_argument("par", help="the case: a .par deck or a .toml case")
    e.add_argument("--vary", action="append", metavar="KEY=V1,V2,...",
                   help="a case key, nscale (Manning n factor) or qscale (inflow factor) and "
                        "its values; several --vary make every combination")
    e.add_argument("--members", metavar="CSV",
                   help="members as rows of a CSV (a header of keys, optional name column)")
    e.add_argument("--solver", "-s", default=None,
                   help="as for run (default: a TOML case's [solver] name, else acc)")
    e.add_argument("--backend", "-b", default=os.environ.get("DAMSAFETY_MF_BACKEND"),
                   choices=("auto", "metal", "cpu", "opencl"))
    e.add_argument("--precision", default=None, type=str.lower, choices=("auto", "single", "double"),
                   help="as for run")
    e.add_argument("--out", metavar="DIR", help="where the members and maps go "
                   "(default: ensemble/ beside the case)")
    e.add_argument("--sample", type=int, default=0, metavar="N",
                   help="add N members drawn by Latin hypercube from the --dist entries")
    e.add_argument("--dist", action="append", metavar="KEY=KIND:VALUES",
                   help="a drawn key: tri:min,mode,max | uniform:min,max | lognormal:median,"
                        "sigma | choice:a,b | fixed:v (keys as --vary, plus res_width, "
                        "res_hours, res_kd ... for a reservoirfile case)")
    e.add_argument("--seed", type=int, default=1, help="seed of the --sample draw (default 1)")
    e.add_argument("--depths", metavar="D1,D2,...",
                   help="depths for the probability maps in m (default 0.001,0.3,0.6)")
    e.add_argument("--quiet", "-q", action="store_true", help="print nothing but errors")
    sub.add_parser("prep", help="before a run: crest burn, culvert guesses and checks "
                   "(boann prep -h)", add_help=False)
    sub.add_parser("losses", help="rainfall-loss grids (curve number, Green-Ampt) from land "
                   "cover and soils (boann losses -h)", add_help=False)
    sub.add_parser("downscale", help="lay a coarse flood surface over a fine DEM: fine depth "
                   "map (boann downscale -h)", add_help=False)
    sub.add_parser("score", help="score a peak-depth map against a reference map, points or "
                   "building footprints: CSI, F1, MCC (boann score -h)", add_help=False)
    i = sub.add_parser("init", help="write a commented starting .toml case with the "
                       "recommended settings (presets: everyday, final, screen)")
    i.add_argument("toml", nargs="?", default="case.toml", help="the case to write "
                   "(default case.toml)")
    i.add_argument("--preset", "-p", default="everyday", choices=("everyday", "final", "screen"),
                   help="everyday: ACC on 4 m cells (default); final: FV1 on 4 m cells, for a "
                        "result you sign; screen: ACC on 10 m cells")
    i.add_argument("--force", action="store_true", help="overwrite an existing file")
    mq = sub.add_parser("mesh", help="build a case's quadtree and write its block map, no run")
    mq.add_argument("par", help="a .par deck or a .toml case (its qt_* words / [mesh] table)")
    sub.add_parser("check", help="which device a run would use here")
    sub.add_parser("solvers", help="list the solvers")
    sub.add_parser("version", help="Boann's version and each solver's")
    return p


def _legacy(argv):
    """The old form `boann.py run.par [--solver WORD] [-backend auto|metal|cpu|opencl]
    [--precision auto|single|double] [-v]`, words in any order: ACC unless --solver names another, quiet unless -v. It takes no other word; one
    it does not know stops it before the run."""
    p = argparse.ArgumentParser(prog="boann", add_help=False, allow_abbrev=False,
                                usage="boann run DECK.par [--solver ...] [--backend ...]")
    p.add_argument("--solver", "-solver", "-s", default="acc")
    p.add_argument("--backend", "-backend", "-b", default="auto", type=str.lower,
                   choices=("auto", "metal", "cpu", "opencl"))
    p.add_argument("--precision", default=None, type=str.lower, choices=("auto", "single", "double"))
    p.add_argument("-v", dest="verbose", action="store_true")
    # the .par is picked from the words argparse leaves, so it can stand anywhere among them
    args, left = p.parse_known_args(argv[1:])
    pars = [a for a in left if a.lower().endswith(".par") and not a.startswith("-")]
    other = [a for a in left if a not in pars]
    if other:
        p.error("without a command only DECK.par, --solver, --backend, --precision and -v are taken, not: {} "
                "(use `boann run DECK.par|CASE.toml ...`; `boann run -h` lists its options)".format(
                    " ".join(other)))
    if not args.solver.strip():             # an unset shell variable: run() would take it as ACC
        p.error("--solver names no solver")
    if len(pars) != 1:
        p.print_usage(sys.stderr)
        return 2
    try:
        run(pars[0], args.solver, args.backend, quiet=not args.verbose,
            **({"precision": args.precision} if args.precision else {}))
    except Exception as e:  # noqa: BLE001  (the old form printed the error and returned 1)
        print("error: {}".format(e), file=sys.stderr)
        return 1
    return 0


def main(argv=None):
    argv = list(sys.argv if argv is None else argv)
    rest = argv[1:]
    if rest and rest[0] not in COMMANDS and rest[0] not in ("-h", "--help", "--version"):
        return _legacy(argv)
    if rest and rest[0] == "prep":                  # 10.10.0: its own parser (grid/prep.py)
        # looked up by name, not imported: this engine folder also runs alone (a copy of
        # hydro/ without the grid package), and then prep is simply not there
        try:
            prep = importlib.import_module(__name__.rsplit(".", 2)[0] + ".grid.prep")
        except ImportError as e:
            print("ERROR: boann prep needs the whole Boann package (its grid folder): {}"
                  .format(e), file=sys.stderr)
            return 1
        return prep.main(rest[1:])
    if rest and rest[0] == "losses":                # 11.2.0: its own parser (losses_prep.py)
        from . import losses_prep
        return losses_prep.main(rest[1:])
    if rest and rest[0] == "downscale":             # 13.5.0: its own parser (downscale.py)
        from . import downscale
        return downscale.main(rest[1:])
    if rest and rest[0] == "score":                 # 14.13.0: its own parser (score.py)
        from . import score
        return score.main(rest[1:])
    args = _parser().parse_args(rest)
    if args.cmd in (None, "version"):
        print("boann " + BOANN_VERSION)
        for k, (name, ver) in solver_versions().items():
            print("  {:<6s} {} {}".format(k, name, ver))
        return 0
    if args.cmd == "solvers":
        have = solver_versions()
        for k, _m, desc, words in SOLVERS:
            print("{:<6s} {}{}\n       Runner words: {}".format(
                k, desc, "" if k in have else " [not in this copy]", ", ".join(words)))
        print("external  optional (not shipped); set DAMSAFETY_EXTERNAL_SOLVER to an importable "
              "run_par module\n       words: {}".format(", ".join(EXTERNAL_WORDS)))
        return 0
    if args.cmd == "check":
        from . import available
        ok, why = available()
        print(("ready: " if ok else "cannot run here: ") + why)
        from . import opencl_backend as ob
        try:
            ds = ob.devices()
        except Exception as e:
            ds = None
            print("OpenCL: none ({})".format(e))
        if ds == []:
            print("OpenCL: no device")
        for i, d in enumerate(ds or []):
            print("OpenCL device {}: {} ({}, {}, {:.1f} GB, {} compute units{}, {})".format(
                i, d[2], d[0], d[3], d[5] / 2.0 ** 30, d[6], ", GPU" if d[4] else "",
                "double precision" if ob.has_double(ob._load(), d[1]) else "single precision only"))
        return 0 if ok else 1
    if args.cmd == "init":                          # 10.13.0
        from . import case_template
        try:
            case_template.write(args.toml, args.preset, force=args.force)
        except (OSError, ValueError) as e:
            print("ERROR: {}".format(e), file=sys.stderr)
            return 1
        print("wrote {} ({}); point [domain] dem and [sources] at your files, then "
              "`boann run {}`".format(args.toml, case_template.PRESETS[args.preset][2],
                                      args.toml))
        return 0
    if args.cmd == "convert":
        from . import tomldeck
        par = args.out or os.path.splitext(args.toml)[0] + ".par"
        try:
            name, backend, notes = tomldeck.write_par(args.toml, par)
        except (tomldeck.TomlError, OSError) as e:
            print("ERROR: {}".format(e), file=sys.stderr)
            return 1
        for n in notes:
            print("note: " + n)
        print("wrote {}{}".format(par, " (solver {})".format(name) if name else ""))
        return 0
    from .deckio import EngineError, Cancelled
    from .backends import BackendError
    if args.cmd == "mesh":
        from . import qtbuild, qtmesh
        par = args.par
        try:
            if str(par).lower().endswith(".toml"):
                from . import tomldeck
                par, _n, _b, notes = tomldeck.par_for_run(par)
                for n in notes:
                    print("note: " + n)
            qtbuild.mesh_command(par)
        except (EngineError, qtmesh.MeshError, OSError, ValueError) as e:   # TomlError too
            print("ERROR: {}".format(e), file=sys.stderr)
            return 1
        return 0
    if args.cmd == "ensemble":
        from . import ensemble
        try:
            depths = None
            if args.depths:
                depths = [float(x) for x in re.split(r"[,;\s]+", args.depths.strip()) if x]
            ensemble.run(args.par, vary=args.vary or (), members_csv=args.members,
                         solver=args.solver, backend=args.backend, out_dir=args.out,
                         depths=depths, quiet=args.quiet, dists=args.dist or (),
                         sample=args.sample, seed=args.seed, precision=args.precision)
        except (ensemble.EnsembleError, CliError, EngineError, BackendError, OSError,
                ValueError) as e:
            print("ERROR: {}".format(e), file=sys.stderr)
            return 1
        except (Cancelled, KeyboardInterrupt):
            print("cancelled", file=sys.stderr)
            return 130
        return 0
    try:
        run(args.par, solver=args.solver, backend=args.backend,
            limiter=False if args.no_limiter else None, progress=args.progress,
            quiet=args.quiet, stats_json=args.stats_json, profile=args.profile,
            products=args.outputs, command=" ".join(["boann"] + rest),
            restart_from=args.restart, precision=args.precision)
    except (CliError, EngineError, BackendError, OSError, ValueError) as e:
        print("ERROR: {}".format(e), file=sys.stderr)
        return 1
    except (Cancelled, KeyboardInterrupt):
        print("cancelled", file=sys.stderr)
        return 130
    return 0


def main_entry():
    """The installed `boann` command (pyproject.toml [project.scripts])."""
    sys.exit(main(["boann"] + sys.argv[1:]))
