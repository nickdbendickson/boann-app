"""A TOML case file for Boann (Boann 10.1.0), beside the .par deck.

The TOML case is translated into an ordinary .par deck and run by the same solver code, so a TOML
case and the .par deck it becomes give the same result bit for bit. `boann convert CASE.toml`
writes that .par so it can be read or kept.

    [domain]
    dem = "dem.asc"              # DEMfile (with [solver] subgrid r: the fine DEM of NIT / subfv)
    roughness = 0.05             # fpfric (uniform Manning n)
    roughness_file = "n.asc"     # manningfile (optional)
    start = "start.asc"          # startfile: initial depth (optional)
    arrival_depth = 0.0305       # inittm_depth, m
    z_units = "metres"           # the DEM's height unit; feet are refused (convert first)
    xy_units = "metres"          # the DEM's horizontal unit; feet are refused (reproject first)
    crs = "EPSG:26914"           # the outputs' coordinate system (EPSG, WKT or a .prj path)
    dem_fine = "dem1m.asc"       # NIT: a fine DEM that becomes the DEMfile, with r below
    r = 4                        # NIT / subfv: sub-grid factor (the deck word "subgrid")
    roughness_classes = "lc.asc" # nclassfile: land-cover class grid for depth-varying n (14.6.0)
    roughness_depth_table = "nd.txt"  # ndepthfile: CLASS Y1 N1 Y2 N2 per line (with the above)

    [time]
    sim_time = 86400.0           # s
    initial_tstep = 10.0
    cfl = 0.7
    theta = 1.0
    massint = 300.0

    [sources]
    bci = "run.bci"
    bdy = "run.bdy"
    rain = "storm.rain"          # rainfall
    breach = "breach.txt"        # breachfile
    reservoir = "dam.reservoir.json"  # reservoirfile: level-pool reservoir + breach (reservoir.py)
    gauges = "run.gauge"         # gaugefile
    culverts = "run.culvert"     # culvertfile (ACC, NIT, FV1, DG2, subfv; culvert_* in [solver])
    bridges = "run.bridge"       # bridgefile (ACC, NIT, FV1, DG2, subfv; bridge_rules in [solver])
    breaklines = "fills.geojson" # breaklinefile: crests on cell edges (ACC, FV1, DG2, subfv)
    breakline_dem = "lidar1m.asc"  # breaklinedem: where crests come from when the lines carry no z
    structures = "works.geojson" # structurefile: weirs, roads, gates, pumps (ACC, NIT, FV1, FV2, DG2, subfv)
    ice = "ice.geojson"          # icefile: static ice cover polygons (14.6.0; ice_thickness,
                                 # ice_n, ice_sg go in [solver])
    physicalinflow = true        # kept for other programs' decks: every Boann solver counts
                                 # a step's inflow as available water without it

    [output]
    dirroot = "results"
    resroot = "run"
    saveint = 3600.0
    outputs = "tif,csv,geojson"  # products beside the result grids (also nc, all, none)
    extent_depths = [0.001, 0.3, 0.6, 1, 2, 3]   # peak-depth class edges for the GeoJSON
    arrival_bands = [0.25, 0.5, 1, 2, 4, 8, 12, 24, 48]   # arrival bands, hours
    arrival_depths = [0.001, 0.3, 0.6]           # arrival / duration / recession maps
    sampleint = 60.0             # how often the engine's state is sampled for those
    ncint = 600.0                # NetCDF frame interval (with outputs = "nc" or "all")
    pointfile = "points.csv"     # name, x, y per line: depth, level, velocity at each
    flowlines = "lines.geojson"  # discharge across each line
    restartint = 3600.0          # write <resroot>.restart.npz this often
    restartfile = "results/run.restart.npz"     # pick a run up from a restart file

    [solver]
    name = "acc"                 # acc, fv, fv2, fv2h, dg2, subfv, nit (the command line's --solver wins)
    nolimitslopes = true         # any other key is a .par word: true writes the bare word,
    facerule = "slope"           # a value writes "word value", and false leaves the word out,
    nitcrests = false            # or turns off what is on without it: "word 0" for a word read by its
                                 # value (nitcrests, nitfloor, runon, culvert_relax ...), nolimitslopes
                                 # for limitslopes = false (or 0), "outputs none" for outputs = false
    ndepth = "0.2 0.06 2.0 0.025"  # one depth-varying n curve everywhere (ACC, FV1, DG2; 14.6.0)
    visc = "wu"                  # DG2 Wu eddy viscosity ("wu C3D C2D"; 14.6.0)

    [losses]                     # losses (losses.py, Boann 11.2.0 / 13.3.0); off when absent
    method = "scs"               # losses: scs (curve number) or greenampt
    interval = 60.0              # lossint, s
    cn = 75                      # cn (one value) ...
    cn_file = "cn.asc"           # ... and / or cnfile (a grid on the DEM's grid)
    lambda = 0.2                 # scs_lambda (initial abstraction ratio)
    ks = 10.9                    # ga_ks, mm/h (or ks_file -> ga_ksfile)
    psi = 110.1                  # ga_psi, mm (or psi_file -> ga_psifile)
    dtheta = 0.3                 # ga_dtheta (or dtheta_file -> ga_dthetafile)
    f0 = 0.0                     # ga_f0, mm infiltrated at the start
    runon = true                 # runon: standing water soaks in too (greenampt; 13.3.0)
    dry_hours = 6                # scs_dry_h: a cell dry this long starts a new storm
    recovery_hours = 24          # ga_recover_h: e-folding hours of the soil's recovery
    frozen = "limited"           # frozen: restricted, limited or unlimited
    frozen_cap = 10              # frozen_cap, mm (or frozen_cap_file -> frozen_capfile)
    frozen_until = 12            # frozen_until, hours from the start
    snowmelt_file = "melt.rain"  # snowmelt: melt-rate series, mm/h ...
    snow_temp_file = "t.txt"     # ... or snow_tempfile: air temperature, deg C, with
    ddf = 3.0                    # snow_ddf, mm per deg C per day, and tbase -> snow_tbase
    swe = 40                     # swe, mm on the ground (or swe_file -> swefile)
    return_frac = 0.3            # return_frac: share of the soaked-in water that comes back
                                 # (or return_frac_file -> return_fracfile; 13.3.0)
    return_hours = 12            # return_k_h: the store's time constant, hours

    [mesh]                       # Boann 12.2.0: the quadtree (qtbuild.py); kind = "uniform" is the default
    kind = "quadtree"            # runs FV1 on the quadtree (solver fvq; name "fv" or none), or
                                 # ACC with name "acc" (solver accq, Boann 12.3.0)
    finest = 2.0                 # m: must be the DEM's cell (qt_finest, checked)
    coarsest = 16.0              # m (qt_coarsest; default 8x finest)
    tol = 0.10                   # m: relief rule (qt_tol)
    relief = "plane"             # relief from each cell's plane, not its mean (qt_relief; 13.7.0)
    dry_skip = false             # quadtree FV1's dry-tile skip off (qt_dryskip 0; on by default)
    refine_channels = true       # qt_channels; channel_km2 / channel_buffer (m)
    line_buffer = 20.0           # m each side of breaklines (qt_line_buffer)
    point_radius = 300.0         # m around inflow points (qt_point_radius)
    refine_areas = "towns.geojson"   # polygons, optional cell_m property (qt_areas)
    block_map = "results/blocks"     # where the block map goes (qt_blockmap: .asc/.tif/.geojson)
    levels = "edited_blocks.asc"     # run on an edited copy of a block map (qt_levels)

    [terrain]                    # conditioning: not run by `boann run` yet (refused, not ignored)

Relative paths are relative to the TOML file's folder. An unknown table or key is an error, so a
typing slip does not run a different case. The schema follows the earlier clean-room core's
case file ([domain] / [time] / [sources] / [output], plus [terrain]); `roughness` there
defaults to 0.05 here too.
"""
import math
import os
import re

from .deckio import word_off

TABLES = ("domain", "time", "sources", "output", "solver", "losses", "mesh", "terrain")

# (table, key) -> .par keyword; a path is written relative to the .par (or absolute).
PATHS = {("domain", "dem"): "DEMfile", ("domain", "roughness_file"): "manningfile",
         ("domain", "start"): "startfile", ("sources", "bci"): "bcifile",
         ("sources", "bdy"): "bdyfile", ("sources", "rain"): "rainfall",
         ("sources", "breach"): "breachfile", ("sources", "gauges"): "gaugefile",
         ("sources", "reservoir"): "reservoirfile",
         ("sources", "culverts"): "culvertfile", ("sources", "bridges"): "bridgefile",
         ("sources", "breaklines"): "breaklinefile", ("sources", "breakline_dem"): "breaklinedem",
         ("sources", "autocrest"): "autocrest",
         ("sources", "structures"): "structurefile",
         ("sources", "ice"): "icefile", ("domain", "roughness_classes"): "nclassfile",
         ("domain", "roughness_depth_table"): "ndepthfile",
         ("output", "pointfile"): "pointfile", ("output", "flowlines"): "flowlines",
         ("output", "restartfile"): "restartfile", ("losses", "cn_file"): "cnfile",
         ("losses", "ks_file"): "ga_ksfile", ("losses", "psi_file"): "ga_psifile",
         ("losses", "dtheta_file"): "ga_dthetafile", ("losses", "frozen_cap_file"): "frozen_capfile",
         ("losses", "snowmelt_file"): "snowmelt", ("losses", "snow_temp_file"): "snow_tempfile",
         ("losses", "swe_file"): "swefile", ("losses", "return_frac_file"): "return_fracfile",
         ("mesh", "refine_areas"): "qt_areas",
         ("mesh", "block_map"): "qt_blockmap", ("mesh", "levels"): "qt_levels"}
NUMBERS = {("domain", "roughness"): "fpfric", ("domain", "arrival_depth"): "inittm_depth",
           ("time", "sim_time"): "sim_time", ("time", "initial_tstep"): "initial_tstep",
           ("time", "cfl"): "cfl", ("time", "theta"): "theta", ("time", "massint"): "massint",
           ("output", "saveint"): "saveint", ("output", "sampleint"): "sampleint",
           ("output", "ncint"): "ncint", ("output", "restartint"): "restartint",
           ("losses", "interval"): "lossint", ("losses", "cn"): "cn",
           ("losses", "lambda"): "scs_lambda", ("losses", "ks"): "ga_ks",
           ("losses", "psi"): "ga_psi", ("losses", "dtheta"): "ga_dtheta",
           ("losses", "f0"): "ga_f0", ("losses", "dry_hours"): "scs_dry_h",
           ("losses", "recovery_hours"): "ga_recover_h", ("losses", "frozen_cap"): "frozen_cap",
           ("losses", "frozen_until"): "frozen_until", ("losses", "ddf"): "snow_ddf",
           ("losses", "tbase"): "snow_tbase", ("losses", "swe"): "swe",
           ("losses", "return_frac"): "return_frac", ("losses", "return_hours"): "return_k_h",
           ("mesh", "finest"): "qt_finest", ("mesh", "coarsest"): "qt_coarsest",
           ("mesh", "tol"): "qt_tol", ("mesh", "tile"): "qt_tile",
           ("mesh", "channel_km2"): "qt_channel_km2", ("mesh", "channel_buffer"): "qt_channel_buffer",
           ("mesh", "line_buffer"): "qt_line_buffer", ("mesh", "point_radius"): "qt_point_radius"}
WORDS = {("output", "dirroot"): "dirroot", ("output", "resroot"): "resroot",
         ("losses", "method"): "losses", ("losses", "frozen"): "frozen",
         ("mesh", "relief"): "qt_relief"}
FLAGS = {("sources", "physicalinflow"): "physicalinflow", ("losses", "runon"): "runon",
         ("mesh", "refine_channels"): "qt_channels"}
# the DEM unit contract (deckio.resolve_units): written as the .par words of the same name
UNITS = {("domain", "z_units"): "z_units", ("domain", "xy_units"): "xy_units"}
OFF_FLAGS = {("mesh", "dry_skip"): "qt_dryskip"}    # on by default; false writes '<word> 0'
# [solver] words an engine reads by their value: false writes '<word> 0', so one that is on by
# default (nitcrests, qt_dryskip) is turned off and not left on by being left out
SOLVER_SWITCHES = frozenset("""
nitcoarse nitcrests nitfloor nitsinuosity nitsubn qt_channels qt_dryskip runon""".split())
# [solver] words that are on by standing in the deck, whatever follows them: 0 leaves them out
SOLVER_BARE = frozenset("""
1dfriction advection depthoff nolimitslopes padaptive padaptive_all sourcecfl upwind""".split())
# [solver] words that act without standing in the deck and are not among those: the line for false
SOLVER_FALSE = {"limitslopes": ("nolimitslopes", None), "culvert_relax": ("culvert_relax", "0"),
                "culvert_sense": ("culvert_sense", "0"), "outputs": ("outputs", "none")}
KEPT = {("domain", "crs"), ("domain", "dx_fine"), ("output", "arrival_depths"),
        ("output", "outputs"), ("output", "extent_depths"), ("output", "arrival_bands")}
SPECIAL = {("domain", "dem_fine"), ("domain", "r"), ("solver", "name"), ("solver", "backend"),
           ("mesh", "kind")}


class TomlError(ValueError):
    pass


# ---------------------------------------------------------------- reading the TOML

def _load(path):
    """The TOML file as a dict: tomllib (Python 3.11+), else tomli, else the small reader below
    (tables, key = string / number / boolean / array, comments) for older Pythons."""
    with open(path, "rb") as f:
        data = f.read()
    try:
        import tomllib as _t
    except ImportError:
        try:
            import tomli as _t  # type: ignore
        except ImportError:
            _t = None
    if _t is not None:
        try:
            return _t.loads(data.decode("utf-8"))
        except _t.TOMLDecodeError as e:
            raise TomlError("{}: {}".format(path, e))
    return _mini_toml(data.decode("utf-8"), path)


_KEY = re.compile(r"^([A-Za-z0-9_-]+)\s*=\s*(.*)$")


def _strip_comment(s):
    out, q = [], None
    for ch in s:
        if q:
            out.append(ch)
            if ch == q:
                q = None
        elif ch in "\"'":
            q = ch
            out.append(ch)
        elif ch == "#":
            break
        else:
            out.append(ch)
    return "".join(out).strip()


def _breaks_a_line(v):
    """True when a string would not stay one .par line: a comment mark or any control
    character (a carriage return or line feed would start a new deck line)."""
    return any(c == "#" or ord(c) < 32 or ord(c) == 127 for c in v)


_ESC = {"\\": "\\", '"': '"', "n": "\n", "r": "\r", "t": "\t", "b": "\b", "f": "\f"}


def _unescape(body):
    """A basic string's escapes, as tomllib reads them (\\uXXXX included)."""
    out, i = [], 0
    while i < len(body):
        c = body[i]
        if c == "\\" and i + 1 < len(body):
            e = body[i + 1]
            if e in _ESC:
                out.append(_ESC[e])
                i += 2
                continue
            if e in "uU":
                n = 4 if e == "u" else 8
                out.append(chr(int(body[i + 2:i + 2 + n], 16)))
                i += 2 + n
                continue
        out.append(c)
        i += 1
    return "".join(out)


def _value(s, where):
    s = s.strip()
    if s in ("true", "false"):
        return s == "true"
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'":
        body = s[1:-1]
        return _unescape(body) if s[0] == '"' else body
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        parts, depth, q, cur = [], 0, None, []
        for ch in inner:
            if q:
                cur.append(ch)
                if ch == q:
                    q = None
                continue
            if ch in "\"'":
                q = ch
            elif ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
            elif ch == "," and depth == 0:
                parts.append("".join(cur))
                cur = []
                continue
            cur.append(ch)
        if "".join(cur).strip():
            parts.append("".join(cur))
        return [_value(p, where) for p in parts]
    try:
        v = s.replace("_", "")
        return int(v) if re.fullmatch(r"[+-]?\d+", v) else float(v)
    except ValueError:
        raise TomlError("{}: cannot read the value {!r}".format(where, s))


def _mini_toml(text, path):
    out = {}
    cur = out
    for n, raw in enumerate(text.splitlines(), 1):
        line = _strip_comment(raw)
        if not line:
            continue
        where = "{} line {}".format(path, n)
        if line.startswith("[") and line.endswith("]") and not line.startswith("[["):
            name = line[1:-1].strip()
            if name in out:
                raise TomlError("{}: table [{}] given twice".format(where, name))
            cur = out.setdefault(name, {})
            continue
        m = _KEY.match(line)
        if not m:
            raise TomlError("{}: cannot read {!r}".format(where, raw.strip()))
        if m.group(1) in cur:
            raise TomlError("{}: key {} given twice".format(where, m.group(1)))
        cur[m.group(1)] = _value(m.group(2), where)
    return out


# ---------------------------------------------------------------- TOML -> .par

def _num(v, what):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise TomlError("{} must be a number, not {!r}".format(what, v))
    return float(v)


def _fmt(v):
    """A number as deck text. An integer stays one: 0 written 0.0 is no "off" to a flag."""
    if isinstance(v, int):
        return str(v)
    return repr(float(v)) if not float(v).is_integer() else "{:.1f}".format(float(v))


def read_case(path):
    """(par lines as (keyword, value or None), solver name or None, backend or None, notes).
    Paths are absolute."""
    path = os.path.abspath(path)
    wd = os.path.dirname(path)
    cfg = _load(path)
    unknown = [t for t in cfg if t not in TABLES]
    if unknown:
        raise TomlError("{}: unknown table(s) {} (known: {})".format(
            path, ", ".join("[{}]".format(t) for t in unknown), ", ".join(TABLES)))
    for t in TABLES:
        if t in cfg and not isinstance(cfg[t], dict):
            raise TomlError("{}: {} must be a table".format(path, t))
    if cfg.get("terrain"):
        raise TomlError("{}: [terrain] (conditioning) is not run by boann yet; condition the DEM "
                        "first and point [domain] dem at the result".format(path))
    dom = cfg.get("domain", {})
    if "dem" not in dom and "dem_fine" not in dom:
        raise TomlError("{}: [domain] needs dem (or dem_fine)".format(path))
    lines, notes = [], []

    def p(rel):
        if not isinstance(rel, str) or not rel or _breaks_a_line(rel):
            raise TomlError("{}: a file name must be a one-line string without '#'".format(path))
        return os.path.normpath(os.path.join(wd, rel))

    r = None
    if "r" in dom:
        r = _num(dom["r"], "[domain] r")
        if not r.is_integer() or not 1 <= r <= 16:
            raise TomlError("[domain] r must be a whole number from 1 to 16")
        r = int(r)
    if "dem_fine" in dom:
        if r is None:
            raise TomlError("[domain] dem_fine needs r (the sub-grid factor)")
        lines.append(("DEMfile", p(dom["dem_fine"])))
        if "dem" in dom:
            notes.append("[domain] dem is not read when dem_fine is given (Boann runs the fine "
                         "DEM with subgrid r)")
    mesh = cfg.get("mesh", {})
    kind = mesh.get("kind", "uniform")
    if kind not in ("uniform", "quadtree"):
        raise TomlError("[mesh] kind must be \"uniform\" or \"quadtree\" (got {!r})".format(kind))
    if kind == "uniform" and any(k != "kind" for k in mesh):
        raise TomlError("[mesh] {} need kind = \"quadtree\" (the uniform grid has no mesh "
                        "words)".format(", ".join(sorted(k for k in mesh if k != "kind"))))
    for t, table in cfg.items():
        if t in ("terrain",):
            continue
        for k, v in table.items():
            key = (t, k)
            if key in PATHS:
                if key == ("domain", "dem") and "dem_fine" in dom:
                    continue
                lines.append((PATHS[key], p(v)))
            elif key in NUMBERS:
                _num(v, "[{}] {}".format(t, k))
                lines.append((NUMBERS[key], _fmt(v)))
            elif key in WORDS:
                if not isinstance(v, str) or not v or _breaks_a_line(v):
                    raise TomlError("[{}] {} must be a plain name".format(t, k))
                # resroot names files inside dirroot: one plain file name, no folder part, so
                # the .par and the results cannot land outside the results folder
                if k == "resroot" and (not re.fullmatch(r"[A-Za-z0-9_.-]+", v)
                                       or v in (".", "..")):
                    raise TomlError("[output] resroot must be a plain file name (letters, digits, "
                                    "'_', '-', '.'), not {!r}".format(v))
                lines.append((WORDS[key], p(v) if k == "dirroot" else v))
            elif key in UNITS:
                # a unit name may be several words ("US survey feet"): the .par line keeps the
                # rest of the line, and deckio.resolve_units names or refuses it
                if not isinstance(v, str) or not v.strip() or _breaks_a_line(v):
                    raise TomlError("[{}] {} must be a unit name such as \"metres\"".format(t, k))
                lines.append((UNITS[key], " ".join(v.split())))
            elif key in FLAGS:
                if not isinstance(v, bool):
                    raise TomlError("[{}] {} must be true or false".format(t, k))
                if v:
                    lines.append((FLAGS[key], None))
            elif key in OFF_FLAGS:
                if not isinstance(v, bool):
                    raise TomlError("[{}] {} must be true or false".format(t, k))
                if not v:
                    lines.append((OFF_FLAGS[key], "0"))
            elif key in KEPT:
                if (k == "crs" and isinstance(v, str)
                        and os.path.isfile(os.path.join(wd, v))):
                    lines.append((k, p(v)))          # a .prj or WKT file beside the case
                else:
                    lines.append((k, _plain(v, t, k)))
            elif key in SPECIAL:
                continue
            elif t == "solver":
                if not re.fullmatch(r"[A-Za-z0-9_]*[A-Za-z_][A-Za-z0-9_]*", k):    # 1dfriction too
                    raise TomlError("[solver] {}: not a deck word".format(k))
                word = k.lower()
                if word in SOLVER_BARE and not isinstance(v, bool):
                    # `nolimitslopes = 0` was written 'nolimitslopes 0.0' and switched the
                    # limiter off, for the word is on by standing in the deck (16.1.6)
                    if not isinstance(v, (int, float)) or v not in (0, 1):
                        raise TomlError("[solver] {} must be true or false (the word is on by "
                                        "standing in the deck), not {!r}".format(k, v))
                    v = bool(v)
                if isinstance(v, bool):
                    if v:
                        lines.append((k, None))
                    elif word in SOLVER_SWITCHES:
                        lines.append((k, "0"))
                    elif word in SOLVER_FALSE:
                        lines.append(SOLVER_FALSE[word])
                elif word == "limitslopes" and word_off(v):
                    lines.append(SOLVER_FALSE[word])
                elif isinstance(v, int):
                    # a whole number as it was typed: 0 was written '0.0', which the on/off words
                    # took for on, and subgrid = 4 as '4.0' stopped sub-grid FV (16.1.6)
                    lines.append((k, str(v)))
                else:
                    lines.append((k, _plain(v, t, k)))
            else:
                raise TomlError("{}: unknown key [{}] {}".format(path, t, k))
    if r is not None:
        lines.append(("subgrid", str(r)))
    if not any(k == "dirroot" for k, _ in lines):
        lines.append(("dirroot", os.path.join(wd, "results")))
    sol = cfg.get("solver", {})
    name = sol.get("name")
    backend = sol.get("backend")
    for what, v in (("name", name), ("backend", backend)):
        if v is not None and not isinstance(v, str):
            raise TomlError("[solver] {} must be a string".format(what))
    if kind == "quadtree":
        # the quadtree runs FV1 (the default) or ACC (Boann 12.3.0); a named solver becomes its
        # quadtree form
        if name in (None, "fv", "fv1", "shock", "gpu-fv", "fvq", "quadtree", "fv1q"):
            name = "fvq"
        elif name in ("acc", "acc9", "gpu", "metal", "gpu-acc9", "accq", "acc-quadtree"):
            name = "accq"
        else:
            raise TomlError("[mesh] kind = \"quadtree\" runs the FV1 or the ACC solver; "
                            "[solver] name is {!r}".format(name))
    return lines, name, backend, notes


def _plain(v, t, k):
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, (int, float)):
        return _fmt(v)
    if isinstance(v, list):
        return " ".join(_plain(x, t, k) for x in v)
    if isinstance(v, str) and v and not _breaks_a_line(v):
        return v
    raise TomlError("[{}] {}: cannot write {!r} into a deck".format(t, k, v))


def par_for_run(toml_path):
    """Write the .par deck of a TOML case into its results folder (<dirroot>/<resroot>.par, so the
    deck that ran sits with its results) and return (par path, solver, backend, notes)."""
    lines, _n, _b, _notes = read_case(toml_path)
    d = dict((k, v) for k, v in lines)
    folder = d["dirroot"]
    os.makedirs(folder, exist_ok=True)
    par = os.path.join(folder, "{}.par".format(d.get("resroot", "run")))
    name, backend, notes = write_par(toml_path, par)
    return par, name, backend, notes


def write_par(toml_path, par_path):
    """Write the .par deck for a TOML case; paths relative to the .par's folder where they can
    be. Returns (solver name or None, backend or None, notes)."""
    lines, name, backend, notes = read_case(toml_path)
    here = os.path.dirname(os.path.abspath(par_path))
    out = ["# written by boann from {}".format(os.path.basename(toml_path))]
    for k, v in lines:
        if v is not None and os.path.isabs(v):
            try:
                rel = os.path.relpath(v, here)
                v = rel if not rel.startswith("..") else v
            except ValueError:            # another drive on Windows
                pass
        if v is not None and "#" in v:
            # a .par line ends at '#': the path was cut there and the file "not found" (16.2.1)
            raise TomlError("{}: the path {!r} has a '#', which ends a line of the .par deck this "
                            "case runs as. Rename the folder or the file".format(toml_path, v))
        out.append(k if v is None else "{} {}".format(k, v))
    with open(par_path, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    return name, backend, notes
