"""`boann prep`: get a case's ground and culverts ready before a run (Boann 10.10.0).

    boann prep crest DEM OUT.tif --lines roads.geojson [--lines rail.geojson] --fine LIDAR
          [--keep-open paths.geojson] [--bridges points.geojson] [--max-raise 16.4]
        raise each model cell a road or rail line crosses to the highest fine-DEM ground in it
        (crest.py), so the embankments survive the cell size
    boann prep culverts DEM OUT.geojson --roads roads.geojson [--roads rail.geojson]
          (--channels lines.geojson | --min-area A) [--known culverts.geojson]
          [--fine LIDAR] [--crs EPSG:n]
        guess a culvert at every road / drainage crossing (crossings.py) and write the ONE
        shared culvert file: every row is a "guess:" box 3.9 x 3.0 ft (1.2 x 0.9 m),
        surveyed false, inverts the lowest ground near each end; a crossing within 246 ft
        (75 m) of a known culvert is dropped, and the known culverts are written first
    boann prep deck CULVERTS.geojson OUT.culvert [--origin X0 Y0]
        the shared culvert file as the deck's `culvertfile` (coordinates shifted by the origin)
    boann prep check CULVERTS DEM [--origin X0 Y0]
        what the culverts (a .geojson or a .culvert file) would hit on that DEM before a run:
        ends off the grid, no cell under the soffit, overlapping ends, inverts above the ground

All of it is optional and none of it runs inside a flood: a case models exactly the ground and
the culvert file it is given. Vector inputs are GeoJSON in the DEM's coordinates.

Units: US by default (--units us): sizes, inverts, raises and messages in feet, drainage areas
in square miles, and the shared culvert file carries span_ft / rise_ft / invert_up_ft ...;
--units si gives metres and km2 (span_m ...). Either file is read back by deck and check.
Distances on the ground follow the DEM's CRS unit (a US-foot CRS is handled). A DEM's elevations
are in the unit --z-unit gives, else the one its band or its vertical coordinate system names, as
`boann.grid condition` reads them; when nothing names one, in feet in a foot CRS (with a warning) and
in metres otherwise. Each command says which it took. The deck's .culvert file and the engine stay in
metres.
"""
import argparse
import os
import sys
import warnings

import numpy as np

from . import condition as CD
from . import crest as C
from . import crossings as X


UNIT = {"us": ("ft", X.FT, "mi2", 2589988.110336), "si": ("m", 1.0, "km2", 1e6)}


def _len(v_m, units):
    """A length in metres as text in the chosen units."""
    sfx, f = UNIT[units][:2]
    return "{:.2f} {}".format(v_m / f, sfx)


def _crs_unit_m(wkt):
    """Metres per unit of a projected CRS (1.0 when unknown or geographic)."""
    if not wkt:
        return 1.0
    try:
        from osgeo import osr
        s = osr.SpatialReference()
        s.ImportFromWkt(wkt)
        return 1.0 if s.IsGeographic() else float(s.GetLinearUnits() or 1.0)
    except Exception:                                               # noqa - fall back to metres
        return 1.0


def _heights(path, wkt, flag, say, opt="--z-unit", out=None):
    """The unit of the elevations of the DEM `path`, as condition reads it (condition._z_unit): `flag`
    (what the option `opt` gave), else its band's or its vertical CRS'. When nothing states one, feet in
    a foot CRS, with a warning, and metres otherwise. Says what it took. Returns (metres per unit, the
    text for the band of `out`, the DEM to be written, and that DEM's coordinate system)."""
    z_m, name, stated, out_wkt, warn = CD._z_unit(path, wkt, flag, opt=opt, out=out)
    h = _crs_unit_m(wkt)
    h = h if CD._near(h, X.FT) else 1.0
    if z_m is None:
        why = "nothing in it states the unit; its coordinate system is in feet"
        warn.append("{}: its coordinate system is in feet, and nothing in it says whether its elevations "
                    "are in feet or in metres: they are taken to be in feet. If they are in metres pass "
                    "{} m ({} ft says they are in feet)".format(path, opt, opt))
    else:
        why = ("{} says so".format(opt) if flag else
               "its band or its vertical coordinate system says so" if stated else
               "nothing in it states another unit")
    was = h if flag is None else X.FT if flag == "ft" else 1.0
    if z_m is None or CD._near(z_m, was):
        z_m = was                           # one kind of foot or the other: the numbers stay as they were
    say("elevations of {}: read in {} ({})".format(path, "metres" if CD._near(z_m, 1.0) else "feet", why))
    for w in warn:
        say("WARNING: " + w)
    return z_m, name, out_wkt


def _raster_wkt(path):
    # never gdal.UseExceptions() (it switches GDAL for the whole process): gdalsafe raises in
    # both modes (Boann 14.1.0)
    from . import gdalsafe as GS
    return GS.open_raster(path).GetProjection()


def _read_dem(path):
    """(z float64 with NaN for no data, x0 top-left x, y0 top-left y, dx, wkt)."""
    from . import gdalsafe as GS
    ds = GS.open_raster(path)
    gt = ds.GetGeoTransform()
    if abs(gt[2]) > 0 or abs(gt[4]) > 0 or abs(abs(gt[1]) - abs(gt[5])) > 1e-9 * abs(gt[1]):
        raise ValueError("{}: the DEM must be north-up with square cells".format(path))
    b = GS.band(ds, path)
    z = GS.call("reading {}".format(path), b.ReadAsArray).astype(np.float64)
    nd = b.GetNoDataValue()
    if nd is not None:
        z[z == nd] = np.nan
    z[z < -1000] = np.nan
    return z, gt[0], gt[3], abs(gt[1]), ds.GetProjection()


def _lines(paths):
    out = []
    for p in paths or []:
        out.extend(C.read_lines(p))
    return out


def _parser():
    p = argparse.ArgumentParser(prog="boann prep", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="what")

    def units(q):
        q.add_argument("--units", choices=("us", "si"), default="us",
                       help="us (default): feet and square miles; si: metres and km2")
    c = sub.add_parser("crest", help="burn road / rail crests into a DEM")
    c.add_argument("dem")
    c.add_argument("out")
    c.add_argument("--lines", action="append", required=True, help="GeoJSON road / rail lines")
    c.add_argument("--fine", required=True, help="a 2 m or finer DEM (any CRS GDAL reads)")
    c.add_argument("--keep-open", action="append", help="GeoJSON lines left unburned (channels "
                   "crossed on a bridge or culvert)")
    c.add_argument("--bridges", action="append", help="GeoJSON points left unburned "
                   "(radius_m property = half the span)")
    c.add_argument("--max-raise", type=float, help="largest raise, in --units (default "
                   "{:.1f} ft / {:g} m)".format(C.MAX_RAISE_M / X.FT, C.MAX_RAISE_M))
    z_help = ("the {} elevation unit (default: what its band or its vertical coordinate system says, "
              "else feet in a foot CRS and metres otherwise)")
    c.add_argument("--z-unit", choices=("ft", "m"), help=z_help.format("DEM's"))
    c.add_argument("--fine-z-unit", choices=("ft", "m"), help=z_help.format("fine DEM's"))
    units(c)
    g = sub.add_parser("culverts", help="guess culverts at road / drainage crossings")
    g.add_argument("dem")
    g.add_argument("out")
    g.add_argument("--roads", action="append", required=True,
                   help="GeoJSON road (or rail) lines; repeat for more files")
    g.add_argument("--channels", action="append", help="GeoJSON drainage lines")
    g.add_argument("--min-area", type=float, help="without --channels: drainage lines are "
                   "the cells draining this much (square miles; km2 with --units si)")
    g.add_argument("--min-area-km2", type=float, help=argparse.SUPPRESS)
    g.add_argument("--known", help="a culvert GeoJSON of known culverts: crossings within "
                   "{:.0f} ft ({:g} m) of one are dropped, and they are written first".format(
                       X.MATCH_M / X.FT, X.MATCH_M))
    g.add_argument("--fine", help="a finer DEM for the inverts, same CRS (default the DEM)")
    g.add_argument("--z-unit", choices=("ft", "m"), help=z_help.format("DEM's"))
    g.add_argument("--fine-z-unit", choices=("ft", "m"), help=z_help.format("fine DEM's"))
    g.add_argument("--crs", help="recorded in the file (default: the DEM's EPSG code if any)")
    units(g)
    d = sub.add_parser("deck", help="the shared culvert file as a deck's culvertfile")
    d.add_argument("geojson")
    d.add_argument("out")
    d.add_argument("--origin", nargs=2, type=float, default=(0.0, 0.0), metavar=("X0", "Y0"))
    k = sub.add_parser("check", help="what a culvert file would hit on a DEM")
    k.add_argument("culverts", help=".geojson (shared file) or .culvert (deck file)")
    k.add_argument("dem")
    k.add_argument("--origin", nargs=2, type=float, default=(0.0, 0.0), metavar=("X0", "Y0"),
                   help="the deck origin a .culvert file's coordinates are relative to")
    k.add_argument("--z-unit", choices=("ft", "m"), help=z_help.format("DEM's"))
    units(k)
    return p


def _epsg(wkt):
    if not wkt:
        return None
    try:
        from osgeo import osr
        s = osr.SpatialReference()
        s.ImportFromWkt(wkt)
        s.AutoIdentifyEPSG()
        code = s.GetAuthorityCode(None)
        return "EPSG:{}".format(code) if code else None
    except Exception:                                               # noqa - a label only
        return None


def cmd_crest(a, say):
    f = UNIT[a.units][1]
    max_raise_m = C.MAX_RAISE_M if a.max_raise is None else a.max_raise * f
    z_m, unit, out_wkt = _heights(a.dem, _raster_wkt(a.dem), a.z_unit, say, out="The burned DEM")
    fine_z_m = _heights(a.fine, _raster_wkt(a.fine), a.fine_z_unit, say, "--fine-z-unit")[0]
    st = C.burn_file(a.dem, a.out, _lines(a.lines), a.fine,
                     paths=_lines(a.keep_open), points=sum(
                         (C.read_points(p) for p in a.bridges or []), []),
                     z_to_m=z_m, fine_z_to_m=fine_z_m, max_raise_m=max_raise_m, unit=unit,
                     out_wkt=out_wkt)
    if st.get("skipped"):
        say("crest burn skipped: cells are {}, finer than {}".format(
            _len(st["cell_m"], a.units), _len(C.MIN_CELL_M, a.units)))
    else:
        say("crest burn: {:,} of {:,} line cells raised (mean {}, max {}); {:,} kept open, "
            "{:,} over the raise limit of {}, {:,} without fine ground".format(
                st["raised"], st["line_cells"], _len(st["mean_raise_m"], a.units),
                _len(st["max_raise_m"], a.units), st["kept_open"], st["skipped_over_max"],
                _len(max_raise_m, a.units), st["fine_missing"]))
    for w in st.get("warnings", ()):
        say("WARNING: " + w)
    say("wrote " + a.out)
    return 0


def cmd_culverts(a, say):
    z, x0, y0, dx, wkt = _read_dem(a.dem)
    h = _crs_unit_m(wkt)                    # metres per CRS unit: ground distances scale by it
    asfx, af = UNIT[a.units][2:]
    roads = _lines(a.roads)
    area_m2 = (a.min_area * af if a.min_area is not None else
               a.min_area_km2 * 1e6 if a.min_area_km2 is not None else None)
    if a.channels:
        chans = _lines(a.channels)
    elif area_m2:
        chans = X.channels_from_dem(z, x0, y0, dx, area_m2 / (h * h))
        say("{:,} drainage lines from the DEM (>= {:g} {})".format(len(chans), area_m2 / af,
                                                                 asfx))
    else:
        raise ValueError("give --channels or --min-area")
    rows = X.guess_crossings(roads, chans, length_m=X.GUESS_LENGTH_M / h)
    rows, merged = X.merge_close(rows, max(3.0 * dx, X.GUESS_LENGTH_M / h))
    known = X.read_geojson(a.known) if a.known else []
    rows, dropped = X.drop_near(rows, [r["line"] for r in known], X.MATCH_M / h)
    if a.fine:
        fz, fx0, fy0, fdx, fwkt = _read_dem(a.fine)
        fz = fz * _heights(a.fine, fwkt, a.fine_z_unit, say, "--fine-z-unit")[0]
    else:
        fz, fx0, fy0, fdx = z * _heights(a.dem, wkt, a.z_unit, say)[0], x0, y0, dx
    for r in rows:
        r["barrel_line"] = X.burn_line(r, X.BURN_MARGIN_M / h, h)
    for n in X.set_inverts(rows, fz, fx0, fy0, fdx, crs_unit_m=h):
        say("note: " + n)
    out_rows = []
    for k, r in enumerate(known, 1):      # as given; keys already in the shared-file form
        nm = r.get("name") or "feature {}".format(k)
        gone = X.guessed_sizes(r, nm)
        if gone:                          # a size the file lacks is a guess, and says so
            what = " and ".join("{} {}".format(key, _len(
                X.GUESS_SPAN_M if key == "span" and X._shape(r, nm) == "box" else X.GUESS_RISE_M,
                a.units)) for key in gone)
            say("WARNING: known culvert {} has no {}: guessed {}, and surveyed set to false; size "
                "it before relying on it".format(nm, " or ".join(gone), what))
            r["surveyed"] = False
            r["note"] = "; ".join(t for t in (str(r.get("note") or ""), "guessed " + what) if t)
        out_rows.append({"name": r.get("name"), "shape": X._shape(r, nm),
                         "width_m": r.get("span_m"), "height_m": r.get("rise_m"),
                         "barrels": r.get("barrels"), "n": r.get("n"),
                         "invert_up_m": r.get("invert_up_m"),
                         "invert_dn_m": r.get("invert_dn_m"), "barrel_len_m": r.get("length_m"),
                         "source": r.get("source") or "known", "surveyed": r.get("surveyed"),
                         "note": r.get("note"), "barrel_line": r["line"]})
    X.write_geojson(a.out, out_rows + rows, crs=a.crs or _epsg(wkt), units=a.units)
    say("{:,} road / drainage crossings guessed ({:,} merged as the same crossing, {:,} dropped "
        "near a known culvert); {:,} known culverts kept".format(len(rows), len(merged),
                                                                  len(dropped), len(known)))
    size = "{} x {}".format(_len(X.GUESS_SPAN_M, a.units), _len(X.GUESS_RISE_M, a.units))
    say("every guess is a {} box named 'guess: ...' with surveyed false: size them before "
        "relying on them".format(size))
    say("sizes and inverts are in {} in the file".format(
        "feet" if a.units == "us" else "metres"))
    say("wrote " + a.out)
    return 0


def _culverts(specs, ox=0.0, oy=0.0, h=1.0):
    """The engine's culverts from crossings.specs, the ends shifted by (-ox, -oy) and times h.
    One the engine would refuse raises CulvertError (a ValueError) with the culvert's name."""
    from ..hydro import culvert as CV
    out = []
    for sp in specs:
        try:
            out.append(CV.Culvert(
                sp["name"], (sp["up"][0] - ox) * h, (sp["up"][1] - oy) * h,
                (sp["dn"][0] - ox) * h, (sp["dn"][1] - oy) * h, sp["shape"], sp["span"],
                sp["rise"], sp["inv_up"], sp["inv_dn"], barrels=sp["barrels"], n=sp["n"],
                length=sp["length"]))
        except CV.CulvertError as e:
            named = str(e).startswith(sp["name"] + ":")
            raise CV.CulvertError(str(e) if named else "{}: {}".format(sp["name"], e))
    return out


def cmd_deck(a, say):
    sp = X.specs(X.read_geojson(a.geojson))
    try:
        # a deck the run would refuse is not written: checked as write_culvert_file rounds it
        _culverts([dict(s, **{k: round(s[k], 4) for k in ("span", "rise", "n")}) for s in sp])
    except ValueError as e:
        raise ValueError("{}: {}".format(os.path.basename(a.geojson), e))
    X.write_culvert_file(a.out, sp, a.origin[0], a.origin[1])
    say("wrote {} ({:,} culverts)".format(a.out, len(sp)))
    return 0


def cmd_check(a, say):
    from ..hydro import bc9
    from ..hydro import culvert as CV
    z, x0, y0, dx, wkt = _read_dem(a.dem)
    z = z * _heights(a.dem, wkt, a.z_unit, say)[0]      # checked in metres, as the engine runs
    h = _crs_unit_m(wkt)                    # a foot CRS: the grid and the culverts in metres
    ny, nx = z.shape
    ox, oy = a.origin
    valid = np.isfinite(z)
    grid = bc9.Grid(nx, ny, dx * h, (x0 - ox) * h, (y0 - ny * dx - oy) * h, valid)
    if a.culverts.lower().endswith((".geojson", ".json")):
        cs = _culverts(X.specs(X.read_geojson(a.culverts)), ox, oy, h)
    else:
        cs = CV.read_culverts(a.culverts)
    st = CV.Settings()
    probs = X.check(cs, grid, np.where(valid, z, 1e9), st.coupling, st.depth_for, st.sense_for,
                    units=a.units)
    for name, kind, text in probs:
        say("{}: culvert {}: {}".format(kind.upper(), name, text))
    ne = sum(1 for p in probs if p[1] == "error")
    say("{:,} culverts checked: {} error(s), {} warning(s)".format(len(cs), ne, len(probs) - ne))
    return 1 if ne else 0


_GDAL_WARNED = "hasWarnedAboutUserHasNotSpecifiedIfUsingExceptions"   # osgeo's (GDAL 3.8)


def main(argv, say=print):
    a = _parser().parse_args(argv)
    if not a.what:
        _parser().print_help()
        return 2
    # GDAL 3.7+ warns, once per process, that the exception mode was never chosen. Boann leaves
    # the mode to the process (it is process-wide) and works in both, so here the warning says
    # nothing; it is hidden, and GDAL's once-only flag is put back so the host still gets it.
    try:
        from osgeo import gdal
        warned = hasattr(gdal, _GDAL_WARNED)
    except ImportError:
        gdal, warned = None, True
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", r"Neither (gdal|ogr|osr)\.UseExceptions\(\)",
                                    FutureWarning)
            return {"crest": cmd_crest, "culverts": cmd_culverts, "deck": cmd_deck,
                    "check": cmd_check}[a.what](a, say)
    except (ValueError, OSError, RuntimeError) as e:
        print("ERROR: {}".format(e), file=sys.stderr)
        return 1
    finally:
        if not warned and hasattr(gdal, _GDAL_WARNED):
            delattr(gdal, _GDAL_WARNED)


if __name__ == "__main__":                                          # pragma: no cover
    sys.exit(main(sys.argv[1:]))

