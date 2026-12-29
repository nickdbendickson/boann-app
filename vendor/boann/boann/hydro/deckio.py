"""Readers and writers of the .par deck (with its .dem.asc / .bci / .bdy / .n / .start / .gauge
files) and of the ESRI ASCII result grids, for every Boann solver."""
import contextlib
import locale
import os
import warnings

import numpy as np

G = 9.80665
ALPHA = 0.7
DRY_M = 1e-3
MAX_HFLOW = 10.0       # face flow depth cap, m
VEL_MIN_DEPTH_M = 0.01
NODATA = -9999.0


class EngineError(RuntimeError):
    pass


class Cancelled(RuntimeError):
    pass


# -- input files ---------------------------------------------------------------------------

# what a cut-short or damaged input file raises while it is parsed
_INPUT_FAULTS = (ValueError, IndexError, KeyError, TypeError, OverflowError, MemoryError)


def _load(what, reader, path, *args):
    """reader(path, *args), with a damaged or truncated file reported as an EngineError that
    names the file (a raw IndexError or ValueError used to reach the user)."""
    try:
        return reader(path, *args)
    except EngineError:
        raise
    except _INPUT_FAULTS as e:
        detail = str(e) or type(e).__name__
        if isinstance(e, KeyError):
            detail = "no {} line".format(e)
        raise EngineError("the {} {} is truncated or damaged ({}); write the model files "
                          "again".format(what, os.path.basename(path), detail[:200])) from None


_KEPT = None                        # the grids read so far, inside grids_kept
KEPT_BYTES = 1 << 30


@contextlib.contextmanager
def grids_kept():
    """Inside it _read_asc reads an unchanged file once: `boann ensemble` judges every member's deck
    before the first run, and most of them name the same grids. At most KEPT_BYTES are held, the
    grids used last."""
    global _KEPT
    was, _KEPT = _KEPT, {}
    try:
        yield
    finally:
        _KEPT = was


def _read_asc(path, shape=None):
    if _KEPT is None or not os.path.isfile(path):
        return _parse_asc(path, shape)
    st = os.stat(path)
    key = (os.path.abspath(path), st.st_size, st.st_mtime_ns, shape and tuple(shape))
    got = _KEPT.pop(key, None) or _parse_asc(path, shape)
    _KEPT[key] = got                                        # the newest last
    while sum(g[0].nbytes for g in _KEPT.values()) > KEPT_BYTES:
        del _KEPT[next(iter(_KEPT))]
    return (got[0].copy(),) + got[1:]


def _parse_asc(path, shape):
    hdr = {}
    with open(path) as f:
        for _ in range(6):
            pos = f.tell()
            parts = f.readline().split()
            if len(parts) != 2 or parts[0][0].isdigit() or parts[0][0] == "-":
                f.seek(pos)
                break
            hdr[parts[0].lower()] = float(parts[1])
        data = np.loadtxt(f, ndmin=2)
    ny, nx = int(hdr["nrows"]), int(hdr["ncols"])
    dx = hdr["cellsize"]
    if ny <= 0 or nx <= 0 or not (np.isfinite(dx) and dx > 0):
        raise ValueError("the header gives {} rows, {} columns and cell size {}".format(
            ny, nx, dx))
    if data.size != ny * nx:
        raise ValueError("it holds {:,} values but its header says {:,} x {:,}".format(
            data.size, ny, nx))
    if shape is not None and (ny, nx) != tuple(shape):
        raise ValueError("it is {} x {} cells but the DEM is {} x {}".format(
            ny, nx, shape[0], shape[1]))
    xll = hdr.get("xllcorner", hdr.get("xllcenter", 0.0) - 0.5 * dx)
    yll = hdr.get("yllcorner", hdr.get("yllcenter", 0.0) - 0.5 * dx)
    return data.reshape(ny, nx), xll, yll, dx, hdr.get("nodata_value", NODATA)


def _write_asc(path, a, xll, yll, dx, fmt="%.3f"):
    header = ("ncols {}\nnrows {}\nxllcorner {:.6f}\nyllcorner {:.6f}\ncellsize {:.6f}\n"
              "NODATA_value {:g}".format(a.shape[1], a.shape[0], xll, yll, dx, NODATA))
    if not _write_asc_fast(path, a, header, fmt):
        np.savetxt(path, a, fmt=fmt, header=header, comments="")


# Runner 3.94.0: the result grids' text written by the CPU build's mf_format_rows, the same bytes
# np.savetxt writes (each value rounded from its exact binary value, ties to even, in integer
# arithmetic; tests/test_asc_writer.py compares them) about 7x faster: np.savetxt took 51 of 92 s
# of a 1 h sub-grid run on an 88 M-cell 2 m grid. np.savetxt still writes a grid the fast writer
# cannot (a value that is not finite or too large, another format), and every grid when no CPU
# build is to be had (no prebuilt library and no compiler) or DAMSAFETY_MF_FAST_ASC=0.
_FAST_ASC = {}


def _fast_asc_fn():
    """mf_format_rows from the CPU build, or None (looked up once per process)."""
    if "fn" in _FAST_ASC:
        return _FAST_ASC["fn"]
    fn = None
    if os.environ.get("DAMSAFETY_MF_FAST_ASC", "1").strip().lower() not in ("0", "no", "false",
                                                                             "off"):
        try:
            import ctypes
            from . import backends as _mfb
            lib = ctypes.CDLL(_mfb.build_cpu_library(_mfb.FV_SPEC))
            fn = lib.mf_format_rows
            fn.restype = ctypes.c_longlong
            fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                           ctypes.c_void_p, ctypes.c_longlong]
        except Exception:          # no CPU build here, or an older one without the writer
            fn = None
    _FAST_ASC["fn"] = fn
    return fn


def _write_asc_fast(path, a, header, fmt):
    """Write the grid as np.savetxt(path, a, fmt, header=header, comments="") would, through
    mf_format_rows; False (nothing left behind) when it cannot, and np.savetxt is to write it."""
    if (not isinstance(fmt, str) or len(fmt) != 4 or fmt[:2] != "%." or fmt[3] != "f"
            or not fmt[2].isdigit() or getattr(a, "ndim", 0) != 2 or a.shape[1] < 1):
        return False
    fn = _fast_asc_fn()
    if fn is None:
        return False
    prec = int(fmt[2])
    ny, nx = a.shape
    rows = max(1, (1 << 20) // nx)                     # about a million values per call
    buf = np.empty(rows * (nx * 29 + 1), dtype=np.uint8)
    ok = False
    try:
        # text mode, as np.savetxt opens it ('\n' becomes '\r\n' on Windows the same way)
        with open(path, "w") as fh:
            fh.write(header + "\n")
            for y0 in range(0, ny, rows):
                c = np.ascontiguousarray(a[y0:y0 + rows], dtype=np.float64)
                n = fn(c.ctypes.data, c.shape[0], nx, prec, buf.ctypes.data, buf.size)
                if n < 0:
                    return False
                fh.write(buf[:n].tobytes().decode("ascii"))
        ok = True
        return True
    finally:
        if not ok:
            try:
                os.remove(path)
            except OSError:
                pass


# -- DEM unit contract ---------------------------------------------------------------------
# An ESRI ASCII grid carries no unit field, so the DEM's vertical/horizontal unit can only
# come from the deck. Boann solves in SI and converts no unit; a grid in US survey feet read
# as metres inflates every elevation and depth ~3.28x and flips the ACER TM-11 hazard class.
_METRE_UNITS = {"m", "metre", "metres", "meter", "meters"}
_FOOT_UNITS = {"ft", "foot", "feet", "usft", "usfeet", "ussurveyfoot", "surveyfoot",
               "intlfoot", "internationalfoot", "ussurveyfeet"}


def _norm_unit(v):
    if v is None or v is True:
        return None
    return str(v).strip().lower().replace(" ", "").replace("_", "").replace("-", "")


def _feet(norm):
    return norm is not None and norm not in _METRE_UNITS and (
        norm in _FOOT_UNITS or "foot" in norm or "feet" in norm)


def declared_feet(par):
    """The axes, of "z" and "xy", whose declaration in the deck (z_units / xy_units) is feet, as
    resolve_units refuses them; nothing raised or warned. `boann run` adds to a coordinate-system
    stop what its route does to them (crs_units.stop_message). Boann 14.1.0."""
    return tuple(a for a in ("z", "xy") if _feet(_norm_unit(par.get(a + "_units"))))


def _declare(axis):
    return ("'{0}_units metres' in the .par deck ([domain] {0}_units = \"metres\" in a TOML "
            "case)".format(axis))


def resolve_units(par):
    """Resolve the deck's declared vertical/horizontal grid units, or refuse.

    A non-metre ``z_units`` / ``xy_units`` declaration is refused (convert the heights or reproject
    the grid to metres first); an undeclared unit warns and is recorded as an unverified metre
    assumption. The declaration covers every height and coordinate in the deck: breakline.load()
    also stops on breakline heights that read as feet, on a breakline file none of whose lines meets
    the grid while some lie far off it, and on a breaklinedem that reads as feet, misses the grid or
    is far from the model DEM. A TOML case declares them as [domain] z_units / xy_units (tomldeck.py
    writes them into the .par). Returns the (vertical, horizontal) unit strings for the run's stats
    and run.json's units (outputs.post_run, which warns there when one is assumed), so the basis is
    never left implicit. Nothing here reads the grid's values: a grid in feet declared metres, or
    left undeclared, runs.
    """
    def one(decl, axis):
        norm = _norm_unit(decl)
        if norm is None:
            return "metres (assumed; unverified)", True
        if norm in _METRE_UNITS:
            return "metres (declared)", False
        if _feet(norm):
            # `boann run` checks the case's coordinate system first (crs_units.py), so here its
            # crs key or .prj is not in feet, or there is none
            if axis == "z":
                fix = ("If the grid's heights are in metres, only change the declaration: set "
                       "{0}. If they are in feet, convert them once: multiply them by 0.3048 "
                       "(US survey feet: 0.3048006), keeping them as floating point (for "
                       "example gdal_calc.py --type=Float32), then set {0}; a .prj beside the "
                       "grid must then give the heights in metres, or nothing of them. `boann "
                       "run` read no height unit but the metre in the case's coordinate system "
                       "(its crs key or the .prj beside the DEM); it reads none from a system "
                       "with no vertical part, nor from an EPSG code newer than its lists, which "
                       "can be a compound system with heights in feet. "
                       "A reprojection converts heights only from a vertical system in feet; "
                       "from one in metres, or from none, it does not convert them (it can "
                       "shift them to another vertical datum or to ellipsoidal heights, unless "
                       "given -novshift), so do not "
                       "count one as their conversion, and once they are multiplied do not "
                       "reproject from a system that gives them in feet (that converts them "
                       "again). Convert a breaklinedem and breakline heights (vertex z, "
                       "crest_z) the same way.".format(_declare(axis)))
            else:
                fix = ("`boann run` read no unit but the metre in the case's coordinate "
                       "system (its crs key or the .prj beside the DEM), or there is none; it "
                       "judges an EPSG code by the registry's lists (projected, geographic, "
                       "Mercator, Plate Carree and compound codes), so a code newer than them "
                       "passes it. If the "
                       "grid is in metres, only change the declaration: set {0}. If it is in "
                       "feet, reproject the grid from the CRS it is really in (the case's "
                       "coordinate system is missing or wrong, or a code Boann does not read) to "
                       "a metre CRS, for example gdalwarp -s_srs EPSG:2265 "
                       "-t_srs EPSG:26914 -novshift -ot Float32 -tr 10 10 (without -s_srs "
                       "gdalwarp only relabels the grid; without -novshift it can shift the "
                       "heights of a source with a vertical CRS to another datum or to "
                       "ellipsoidal heights), which writes the target's coordinate system for "
                       "it. If the source CRS has a vertical CRS on NAVD88 or NGVD29, keep it "
                       "in metres in the target instead (EPSG:26914+5703 or EPSG:26914+7968) "
                       "and leave out -novshift: GDAL 3.4 or later then converts heights in "
                       "feet (with -novshift it does not). Multiply heights in feet that GDAL "
                       "did not convert "
                       "by 0.3048, keeping them as floating point; then set {0}. Reproject a "
                       "breakline file and a breaklinedem to the same CRS.".format(_declare(axis)))
            raise EngineError(
                "the deck's {0}_units '{1}' is feet: Boann solves in metres and does not "
                "convert units. {2}".format(axis, decl, fix))
        raise EngineError(
            "the deck's {0}_units '{1}' is not a known unit; supply a metre grid and "
            "set {2} (Boann solves in SI).".format(axis, decl, _declare(axis)))

    z_str, z_warn = one(par.get("z_units"), "z")
    xy_str, xy_warn = one(par.get("xy_units"), "xy")
    if z_warn or xy_warn:
        warnings.warn(
            "DEM units were not declared in the deck; Boann is assuming metres. A grid "
            "in feet read as metres inflates depths ~3.28x and can flip the hazard "
            "class. Set 'z_units metres' / 'xy_units metres' in the .par deck (in a TOML "
            "case: [domain] z_units = \"metres\" / xy_units = \"metres\") to silence this "
            "and record the basis in the run outputs.",
            stacklevel=2)
    return z_str, xy_str


def enforce_si(par, par_dir):
    """Refuse a case Boann cannot solve in SI: a coordinate system in feet or degrees, or grid
    units declared in feet. This is the guard ``boann run`` applies before a run (cli.run); calling
    it from every engine's ``run_par`` makes the SI basis intrinsic to the engine rather than
    CLI-only, so a library embedder or a ``python -m boann.hydro.engine_* case.par`` run gets the
    same stop instead of a silently wrong answer (a feet grid read as metres inflates depths
    ~3.28x). A case with no coordinate system and metre (or undeclared) grid units passes untouched.
    Raises EngineError. Boann 14.11.4.

    A deck that still names a reservoirfile is refused here too (Boann 14.19.1): the engines do not
    route a reservoir, and ran it without its dam break and without a word. The deck reservoir.prepare
    derives has no such line."""
    if par.get("reservoirfile") not in (None, True, ""):
        raise EngineError(
            "the deck names a reservoirfile ({}), which a solver does not read: this run would have "
            "no dam break. Run the case with `boann run` (boann.hydro.cli.run), or call "
            "boann.hydro.reservoir.prepare on it and give run_par the deck whose path that "
            "returns".format(par["reservoirfile"]))
    from . import crs_units, outputs           # lazy: avoid an import cycle with deckio
    crs = outputs.case_crs(par, par_dir)        # ValueError on a malformed crs/.prj is a stop
    trouble = crs_units.unit_problem(crs)
    if trouble:
        raise EngineError(crs_units.stop_message(
            trouble, crs.source, crs=crs, key=par.get("crs") not in (None, True, ""),
            declared=declared_feet(par)))
    # the feet/unknown z_units or xy_units stop; the "assumed metres" advisory it also raises is
    # left to the run's stats path (outputs.post_run records it in run.json), so running this on
    # every engine entry does not double-warn the CLI (which resolves units for stats itself)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        resolve_units(par)


def word_off(v):
    """True when the value of an on/off deck word turns it off: 0 (written any way a number can
    be, so 0.0 too), no, false or off. A bare word (True) and any other value are on."""
    s = str(v).strip().lower()
    if s in ("0", "no", "false", "off"):
        return True
    try:
        return float(s) == 0.0
    except ValueError:
        return False


def word_on(par, key):
    """True when a deck word that is on by standing in the deck is there and is not given a value
    that turns it off (`nolimitslopes 0`; 16.2.1: the 0 was not read and the word was on)."""
    return key in par and not word_off(par[key])


def deck_text(path):
    """The text of a .par, without its byte-order mark: UTF-8, as Boann writes its own decks, or the
    computer's own code page where it is not UTF-8, or else Windows-1252 (a deck from a Windows
    editor on Linux or macOS, whose own encoding is UTF-8 too). On Windows the code page is asked
    for by name, "mbcs": the default encoding is UTF-8 there as well when Python runs in UTF-8 mode
    (PYTHONUTF8, and Python 3.15 on). A byte that is no letter in any of them reads as U+FFFD, so
    the name it stands in is reported as not found."""
    with open(path, "rb") as f:
        data = f.read()
    own = "mbcs" if os.name == "nt" else locale.getpreferredencoding(False)
    for enc in ("utf-8-sig", own):
        try:
            return data.decode(enc)
        except (UnicodeDecodeError, LookupError):
            pass
    return data.decode("cp1252", "replace")


def read_par(path):
    """{keyword: value or True} from a .par deck file. Every word is kept as written; deckwords.py
    says what becomes of one Boann does not read. A byte-order mark (as Notepad writes) is dropped:
    it used to hide the deck's first word. The text is UTF-8, as Boann writes its own decks (a
    TOML case's, an ensemble member's), and the computer's own code page where it is not UTF-8
    (deck_text; before 16.2.1 the code page alone, so on Windows a deck Boann wrote for a case in a
    folder like 'Jos\u00e9' named files that were not there)."""
    par = {}
    for line in deck_text(path).splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        p = line.split(None, 1)
        par[p[0].lower()] = p[1].strip() if len(p) > 1 else True
    return par


def _check_series(name, ts, vals):
    """Reject a time series whose times go backwards or that holds a non-finite number, as
    bc9.Series does for the other solvers (Boann audit M1: NIT read its .bdy / .rain series
    through deckio, which skipped these checks, so a mistyped or NaN hydrograph ran silently
    wrong where every other solver refused it). Raises ValueError (deckio._load turns it into an
    EngineError that names the file)."""
    ts = np.asarray(ts, dtype=float)
    vals = np.asarray(vals, dtype=float)
    if ts.size and np.any(np.diff(ts) < 0.0):
        raise ValueError("series '{}': its times go backwards".format(name))
    if not (np.all(np.isfinite(ts)) and np.all(np.isfinite(vals))):
        raise ValueError("series '{}': it holds a value that is not a number".format(name))
    return ts, vals


# seconds per time unit of a series header ('<count> <unit>'): the table bc9.py uses for the
# ACC/FV family, so the NIT solver and the ensemble read a .bdy exactly as the other solvers do
_TIME_UNITS = {"seconds": 1.0, "second": 1.0, "secs": 1.0, "sec": 1.0, "s": 1.0,
               "minutes": 60.0, "minute": 60.0, "mins": 60.0, "min": 60.0,
               "hours": 3600.0, "hour": 3600.0, "hrs": 3600.0, "hr": 3600.0, "h": 3600.0,
               "days": 86400.0, "day": 86400.0}


def _time_scale(name, unit):
    """Seconds per `unit` for series `name`; an unknown unit is refused (Boann audit #43: read_bdy
    used to map only 'hours' and 'days' and read every other word -- 'minutes', 'mins', 'hrs',
    'h' -- as seconds, so a minutes hydrograph ran 60x too fast on NIT and in every ensemble
    member with no message). Raises ValueError (deckio._load turns it into an EngineError)."""
    try:
        return _TIME_UNITS[unit.lower()]
    except KeyError:
        raise ValueError("series '{}': unknown time unit '{}' (seconds, minutes, hours or days)"
                         .format(name, unit))


def read_bdy(path):
    """{name: (t_s, value)} from a .bdy file (values per unit width for QVAR). The series header
    is '<count> <unit>', unit one of seconds / minutes / hours / days or their usual
    abbreviations (as bc9.py reads them); no unit means seconds."""
    out = {}
    with open(path) as f:
        lines = [ln.strip() for ln in f]
    i = 1                                               # line 1 is a comment
    while i < len(lines):
        name = lines[i]
        i += 1
        if not name or i >= len(lines):
            continue
        p = lines[i].split()
        i += 1
        n, unit = int(float(p[0])), (p[1] if len(p) > 1 else "seconds")
        scale = _time_scale(name, unit)
        vals, ts = [], []
        for _ in range(n):
            v, t = lines[i].split()[:2]
            vals.append(float(v))
            ts.append(float(t) * scale)
            i += 1
        if not vals:
            raise ValueError("series '{}' has no values".format(name))
        out[name] = _check_series(name, ts, vals)
    return out


def read_rain(path):
    """(t_s, rate m/s) from a .rain file (the "rainfall" keyword): line 1 a comment,
    then "<count> <units>" (seconds / minutes / hours / days or their usual abbreviations, the
    table read_bdy / bc9.py use), then <count> lines "<mm/hr> <time>", (the usual time-series
    layout). One rate over the whole grid, linear between the times. A negative rate (evaporation)
    is refused. An unknown unit word is refused (Boann audit #43 follow-up): read_rain used to map
    only 'minutes'/'hours'/'days' and read every other word -- 'min', 'hr', 'h' or a typo -- as
    seconds with no message, so a '6 h' rain event ran as 6 s, ~3600x too little rain (a silent
    hazard understatement), on NIT and the whole FV family, which read .rain through this reader."""
    with open(path) as f:
        lines = [ln.strip() for ln in f]
    i = 1                                               # line 1 is a comment
    while i < len(lines) and not lines[i]:
        i += 1
    p = lines[i].split()
    n, unit = int(float(p[0])), (p[1] if len(p) > 1 else "seconds")
    scale = _time_scale("rainfall", unit)
    vals, ts = [], []
    for ln in lines[i + 1:]:
        if len(vals) == n:
            break
        if not ln:
            continue
        v, t = ln.split()[:2]
        vals.append(float(v))
        ts.append(float(t) * scale)
    if len(vals) < n or not vals:
        raise ValueError("the rainfall file has {} of the {} values it announces".format(len(vals), n))
    ts, rate = _check_series("rainfall", ts, vals)
    rate = rate / (1000.0 * 3600.0)                    # mm/hr -> m/s
    if (rate < 0).any():
        raise ValueError("negative rainfall rates (evaporation) are not supported")
    return ts, rate


def bci_lines(path):
    """[(line number, words)] of a .bci file's lines, blank ones left out. A byte-order mark is
    dropped, as read_par does: it hid the first boundary line."""
    with open(path, "rb") as f:
        marked = f.read(3) == b"\xef\xbb\xbf"
    with open(path, encoding="utf-8-sig" if marked else None) as f:
        return [(n, line.split()) for n, line in enumerate(f, 1) if line.strip()]


def read_bci(path):
    """(point sources [(x, y, name)], free edges {'N','S','E','W'}). A line it does not know is
    left out: NIT refuses those first (engine_nit.check_bci)."""
    pts, free = [], set()
    for _n, p in bci_lines(path):
        k = p[0].upper()
        if k == "P" and len(p) >= 5 and p[3].upper() == "QVAR":
            pts.append((float(p[1]), float(p[2]), p[4]))
        elif k in ("N", "S", "E", "W") and len(p) >= 4 and p[3].upper() == "FREE":
            free.add(k)
    return pts, free


def read_bci_levels(path):
    """The water-level (stage) lines of a .bci file, which read_bci leaves out (Boann 6.8.0):
    [(side, a, b, kind, payload)] in file order, side in N/S/E/W, (a, b) the coordinate range the
    line covers (x for N/S, y for E/W, as the .bci format defines it), kind FREE / CLOSED / HFIX /
    HVAR, and payload the level (HFIX, m in the DEM's datum), the series name (HVAR) or None
    (FREE, CLOSED). These two are listed too, so a later one can take a cell back from an earlier
    stage line (the last line that covers a cell wins). A point line
    ("P x y HFIX" / "P x y HVAR") is returned as side "P" with (x, y) in (a, b)."""
    out = []
    for _n, p in bci_lines(path):
        k = p[0].upper()
        if k in ("N", "S", "E", "W", "P") and len(p) >= 4:
            kind = p[3].upper()
            if kind in ("FREE", "CLOSED"):
                out.append((k, float(p[1]), float(p[2]), kind, None))
            elif kind == "HFIX" and len(p) >= 5:
                out.append((k, float(p[1]), float(p[2]), kind, float(p[4])))
            elif kind == "HVAR" and len(p) >= 5:
                out.append((k, float(p[1]), float(p[2]), kind, p[4]))
    return out


def read_gauges(path):
    with open(path) as f:
        n = int(f.readline().split()[0])
        out = []
        for _ in range(n):
            p = f.readline().split()
            out.append((float(p[0]), float(p[1]), p[2].upper(), float(p[3])))
    return out


# -- the model -----------------------------------------------------------------------------
