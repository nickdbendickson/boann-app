"""Boann's standalone result products, written beside the engine's own result grids.

Pure numpy and the standard library (struct, zlib, json, hashlib): no GIS library is needed to
write any of them.

* GeoTIFF: tiled, deflate-compressed float32 grids that carry their coordinate system
  (``write_geotiff``), BigTIFF when a grid is past 4 GB.
* NetCDF (classic, 64-bit offset): ``NetcdfFrames`` streams time frames (depth, water surface,
  velocity) into one CF-1.8 file, plus fixed grids written at the end.
* Mass balance as CSV with headers and the cumulative error in per cent (``mass_csv``).
* Polygons of the wet extent by depth class and of arrival-time bands as GeoJSON
  (``polygonize``, ``class_polygons``, ``write_geojson``).
* ``run.json``: what ran, on which inputs (with SHA-256), what it wrote, and the checks a reviewer
  asks for first (``manifest``).
* ``post_run``: all of the above from a finished run's result grids, for any solver.

The coordinate system comes from the case's ``crs`` key (``EPSG:26914``, ``26914``, a WKT string
or a path to a .prj / .wkt file), or else from a .prj file beside the DEM.
"""
import datetime
import hashlib
import json
import math
import os
import re
import struct
import time
import zlib

import numpy as np

from . import deckwords

NODATA = -9999.0
DRY = 0.001          # m: a cell holds water above this depth
TILE = 256

# the products `boann run` asked for, while it runs (None otherwise): the engines' samplers
# (tracker.py) only run when this is set, so a run from a plugin does no extra work
ACTIVE = None
# the result files there before that run (run_files), while it runs: none of them is its own until
# it is written again (left_over)
EARLIER = {}

# what each engine result grid becomes: (extension, product name, units, description)
GRIDS = (
    (".max", "peak_depth", "m", "peak water depth"),
    (".maxVc", "peak_speed", "m/s", "peak flow speed"),
    (".maxDV", "peak_depth_x_velocity", "m2/s", "peak depth x velocity at the same step"),
    (".inittm", "arrival_time", "h", "time water first arrives (deeper than 1 mm)"),
    (".maxtm", "time_of_peak", "h", "time of peak depth"),
    (".mxe", "peak_wse", "m", "peak water surface elevation"),
    (".bed", "final_bed", "m", "bed elevation after an in-terrain breach"),
    (".coarse.max", "coarse_peak_depth", "m", "peak water depth on the coarse solver grid"),
    (".coarse.inittm", "coarse_arrival_time", "h", "arrival time on the coarse solver grid"),
    (".infil", "infiltrated_depth", "m", "water the ground soaked up (losses)"),
    (".swe", "snow_water_left", "m", "snow water equivalent left on the ground (losses)"),
)

ALL_PRODUCTS = ("tif", "nc", "csv", "geojson")
DEFAULT_PRODUCTS = ("tif", "csv", "geojson")
DEFAULT_EXTENT_DEPTHS = (0.001, 0.3, 0.6, 1.0, 2.0, 3.0)                     # m
DEFAULT_ARRIVAL_BANDS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0, 48.0)     # h

# the input-file keys of a case whose files are hashed into run.json and compared by a resume
# (restart.py)
INPUT_KEYS = deckwords.FILES
# the files an input file names in turn: its key, then the names in it (relative to its folder)
INNER_FILES = {"breachfile": ("pool_mask",),
               "reservoirfile": ("storage", "area", "inflow", "spillway", "tailwater")}

# the engine result grids and logs an external solver is checked against (cli.run)
EXTERNAL_RESULT_EXTS = (".max", ".mass", ".maxVc", ".maxDV", ".inittm", ".maxtm", ".mxe", ".bed")

# what follows the result name in the files a run writes: an engine's, then the products
_RUN_FILE = re.compile(
    r"\.(max|maxVc|maxDV|inittm|maxtm|mxe|mass|discharge|bed|pool|infil|swe|culvert|structure|"
    r"coarse\.max|coarse\.inittm|ds\.max|ds\.mxe|reservoir\.csv)|-\d{4,}\.wd|"
    r"_(" + "|".join(g[1] for g in GRIDS) + r"|hazard_arr)\.tif|"
    r"_(arrival|duration|recession)_[-+.\de]+m\.tif|"
    r"_results\.nc|_(mass|points|flowlines)\.csv|_(extent|arrival)\.geojson")


# -- coordinate system -----------------------------------------------------------------------

class Crs(object):
    """A coordinate system as far as the writers need it: an EPSG code and / or WKT text."""

    def __init__(self, epsg=None, wkt=None, source=None):
        self.epsg = int(epsg) if epsg else None
        self.wkt = wkt or None
        self.source = source

    def __bool__(self):
        return bool(self.epsg or self.wkt)

    __nonzero__ = __bool__

    @property
    def geographic(self):
        from .crs_units import epsg_geographic, wkt_geographic
        if self.wkt:
            return wkt_geographic(self.wkt)         # searched: a compound or bound system wraps it
        return epsg_geographic(self.epsg)

    @property
    def authority(self):
        """'ESRI' for a code Boann reads as ESRI's (crs_units.esri_code: from 37000 up, not
        900913, and the few below it EPSG has no system for), else 'EPSG'."""
        from .crs_units import esri_code
        return "ESRI" if esri_code(self.epsg) else "EPSG"

    @property
    def in_geokey(self):
        """True when a GeoTIFF GeoKey holds the system as its code: an EPSG code below 32767.
        Any other system is user-defined there, which GDAL reads as a local system with no
        georeference (manifest_warnings says so)."""
        return bool(self.epsg and self.epsg < 32767 and self.authority == "EPSG")

    def label(self):
        if self.epsg:
            return "{}:{}".format(self.authority, self.epsg)
        return "WKT" if self.wkt else "none"

    def as_dict(self):
        return {"epsg": self.epsg, "wkt": self.wkt, "source": self.source}


_EPSG_RE = re.compile(r"^\s*(?:(EPSG|ESRI)\s*:\s*)?(\d{4,6})\s*$", re.I)


def _wkt_epsg(wkt):
    """The EPSG code of the CRS in a WKT (its horizontal system's own authority), or None."""
    from .crs_units import wkt_epsg
    return wkt_epsg(wkt)


_DATUMS = {   # geographic EPSG: (name, datum, spheroid, a, 1/f, datum EPSG, spheroid EPSG)
    4326: ("WGS 84", "WGS_1984", "WGS 84", 6378137.0, 298.257223563, 6326, 7030),
    4269: ("NAD83", "North_American_Datum_1983", "GRS 1980", 6378137.0, 298.257222101, 6269,
           7019),
}


def _geog_wkt(code):
    n, d, s, a, rf, de, se = _DATUMS[code]
    return ('GEOGCS["{n}",DATUM["{d}",SPHEROID["{s}",{a!r},{rf!r},AUTHORITY["EPSG","{se}"]],'
            'AUTHORITY["EPSG","{de}"]],PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],'
            'UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],'
            'AUTHORITY["EPSG","{c}"]]').format(n=n, d=d, s=s, a=a, rf=rf, se=se, de=de, c=code)


def builtin_wkt(epsg):
    """WKT for the coordinate systems the NetCDF writer can describe without a projection
    database: WGS 84 / NAD83 geographic and their UTM zones (EPSG 326zz, 327zz, 269zz).
    None for any other code (then give crs as a .prj path to carry its WKT)."""
    if epsg in _DATUMS:
        return _geog_wkt(epsg)
    if epsg is None:
        return None
    if 32601 <= epsg <= 32660 or 32701 <= epsg <= 32760:
        geog, zone, south, name = 4326, epsg % 100, epsg >= 32701, "WGS 84"
    elif 26901 <= epsg <= 26923:
        geog, zone, south, name = 4269, epsg - 26900, False, "NAD83"
    else:
        return None
    return ('PROJCS["{nm} / UTM zone {z}{h}",{g},PROJECTION["Transverse_Mercator"],'
            'PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",{cm}],'
            'PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],'
            'PARAMETER["false_northing",{fn}],UNIT["metre",1,AUTHORITY["EPSG","9001"]],'
            'AXIS["Easting",EAST],AXIS["Northing",NORTH],AUTHORITY["EPSG","{c}"]]').format(
                nm=name, z=zone, h="S" if south else "N", g=_geog_wkt(geog),
                cm=6 * zone - 183, fn=10000000 if south else 0, c=epsg)


def is_crs_code(value):
    """True for a crs value parse_crs reads as a code ('EPSG:26914', '26914', 'ESRI:102003'),
    not as WKT or a file (ensemble.write_member keeps such a value as it is)."""
    return bool(_EPSG_RE.match(str(value)))


def _read_crs_text(path):
    """Read a .prj / WKT file as text, honouring a UTF-8, UTF-16 or UTF-32 byte-order mark (some
    Windows tools write .prj in UTF-16, whose bytes read as UTF-8 split every unit word with NULs
    and so passed every check). A file with no BOM is read as UTF-8; NUL bytes left after decoding
    (a BOM-less UTF-16 / UTF-32 file) raise, rather than run as a grid with no readable unit."""
    import codecs
    with open(path, "rb") as f:
        raw = f.read()
    if raw[:4] in (codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE):
        enc = "utf-32"                                   # the codec strips the BOM and picks the byte order
    elif raw[:2] in (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE):
        enc = "utf-16"
    elif raw[:3] == codecs.BOM_UTF8:
        enc = "utf-8-sig"
    else:
        enc = "utf-8"
    text = raw.decode(enc, errors="replace").strip()
    if "\x00" in text:
        raise ValueError(
            "crs file '{}' has NUL bytes: it may be UTF-16 or UTF-32 with no byte-order mark. Save "
            "it as UTF-8, or as UTF-16 with a byte-order mark.".format(path))
    return text


def parse_crs(value, base_dir="."):
    """Crs from a case's crs value: 'EPSG:26914', '26914', 'ESRI:102003' (Boann 14.1.0), WKT
    text or a path to a WKT file."""
    if value is None or value is True:
        return Crs()
    s = str(value).strip()
    if not s:
        return Crs()
    m = _EPSG_RE.match(s)
    if m:
        code = int(m.group(2))
        if (m.group(1) or "").upper() == "ESRI":
            from .crs_units import ESRI_NOT_EPSG, esri_code
            if code in ESRI_NOT_EPSG:
                raise ValueError(
                    "crs '{0}': ESRI:{1} ({2}) is another system than EPSG:{1}, which Boann reads "
                    "a bare {1} as: give the system's WKT as a .prj".format(
                        s, code, ESRI_NOT_EPSG[code]))
            if code >= 900000:
                raise ValueError("crs '{}': ESRI has no code from 900000 up: give the system's "
                                 "WKT as a .prj".format(s))
            if not esri_code(code):
                raise ValueError(
                    "crs '{}': below 37000 Boann reads a code as EPSG's (an ArcGIS WKID there is "
                    "the EPSG code of the same system), and ESRI's own codes there are the few "
                    "EPSG has no system for: give crs EPSG:{} if that is the system, or its WKT "
                    "as a .prj".format(s, code))
        return Crs(epsg=code, source="crs key")
    path = s if os.path.isabs(s) else os.path.join(base_dir, s)
    if os.path.isfile(path):
        wkt = _read_crs_text(path)
        return Crs(epsg=_wkt_epsg(wkt), wkt=wkt, source=path)
    if "[" in s:
        return Crs(epsg=_wkt_epsg(s), wkt=s, source="crs key")
    raise ValueError("crs '{}' is not an EPSG code, WKT or a file".format(s))


def case_crs(par, par_dir):
    """The case's Crs: its crs key, else a .prj beside the DEM, else an empty Crs."""
    if par.get("crs") not in (None, True, ""):
        return parse_crs(par.get("crs"), par_dir)
    prj = _dem_prj(par, par_dir)
    return parse_crs(prj, par_dir) if prj else Crs()


def _dem_prj(par, par_dir):
    """The .prj beside the case's DEM, or None."""
    dem = par.get("demfile")
    if dem:
        dem = dem if os.path.isabs(dem) else os.path.join(par_dir, dem)
        for prj in (os.path.splitext(dem)[0] + ".prj", dem + ".prj"):
            if os.path.isfile(prj):
                return prj
    return None


# -- GeoTIFF ---------------------------------------------------------------------------------

_SHORT, _ASCII, _LONG, _DOUBLE, _LONG8 = 3, 2, 4, 12, 16
_TYPE_FMT = {_SHORT: "H", _LONG: "I", _DOUBLE: "d", _LONG8: "Q", _ASCII: "s"}
_TYPE_SIZE = {_SHORT: 2, _LONG: 4, _DOUBLE: 8, _LONG8: 8, _ASCII: 1}


def _geokeys(crs):
    """GeoKeyDirectory (list of shorts) and GeoAsciiParams text for a Crs."""
    keys = [(1025, 0, 1, 1)]                                   # raster is pixel-is-area
    ascii_params = ""
    # a GeoKey holds an EPSG code below 32767 (a SHORT); an ESRI code (ESRI:102003) or one above
    # is user-defined, so a case on one no longer fails writing its first GeoTIFF (Boann 14.1.0)
    if crs and crs.in_geokey:
        if crs.geographic:
            keys += [(1024, 0, 1, 2), (2048, 0, 1, crs.epsg)]
        else:
            keys += [(1024, 0, 1, 1), (3072, 0, 1, crs.epsg)]
    elif crs and (crs.wkt or crs.epsg):
        # a CRS with no EPSG code a GeoKey holds: user-defined, its WKT carried as the citation
        # GIS readers take an ESRI-style WKT from (with no WKT, the code's name)
        cit = ("ESRI PE String = " + " ".join(crs.wkt.split()) if crs.wkt else crs.label()) + "|"
        if crs.geographic:
            keys += [(1024, 0, 1, 2), (2048, 0, 1, 32767), (2049, 34737, len(cit), 0)]
        else:
            keys += [(1024, 0, 1, 1), (3072, 0, 1, 32767), (3073, 34737, len(cit), 0)]
        ascii_params = cit
    keys.sort()
    head = [1, 1, 0, len(keys)]
    flat = head + [v for k in keys for v in k]
    return flat, ascii_params


def _gdal_metadata(units=None, description=None, extra=None):
    items = []
    if units:
        items.append('<Item name="units" sample="0" role="unittype">{}</Item>'.format(units))
    if description:
        items.append('<Item name="DESCRIPTION" sample="0" role="description">{}</Item>'
                     .format(_xml(description)))
    for k, v in sorted((extra or {}).items()):
        items.append('<Item name="{}">{}</Item>'.format(_xml(k), _xml(v)))
    return "<GDALMetadata>" + "".join(items) + "</GDALMetadata>" if items else ""


def _xml(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace('"', "&quot;"))


def write_geotiff(path, a, xll, yll, dx, crs=None, nodata=NODATA, units=None, description=None,
                  metadata=None, level=6):
    """Write grid `a` (row 0 = north) as a tiled, deflate-compressed float32 GeoTIFF whose lower
    left corner is (xll, yll) and cell size dx. Values that are not finite become `nodata`."""
    a = np.asarray(a, np.float64)
    ny, nx = a.shape
    a = np.where(np.isfinite(a), a, nodata).astype("<f4")
    tx, ty = -(-nx // TILE), -(-ny // TILE)
    tiles = []
    pad = np.full((TILE, TILE), nodata, "<f4")
    for r in range(ty):
        for c in range(tx):
            block = a[r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE]
            if block.shape != (TILE, TILE):
                p = pad.copy()
                p[:block.shape[0], :block.shape[1]] = block
                block = p
            tiles.append(zlib.compress(np.ascontiguousarray(block).tobytes(), level))
    keys, geo_ascii = _geokeys(crs)
    ytop = yll + ny * dx
    tags = [
        (256, _LONG, [nx]), (257, _LONG, [ny]), (258, _SHORT, [32]), (259, _SHORT, [8]),
        (262, _SHORT, [1]), (277, _SHORT, [1]), (284, _SHORT, [1]),
        (322, _SHORT, [TILE]), (323, _SHORT, [TILE]),
        (324, None, None), (325, None, None), (339, _SHORT, [3]),
        (33550, _DOUBLE, [float(dx), float(dx), 0.0]),
        (33922, _DOUBLE, [0.0, 0.0, 0.0, float(xll), float(ytop), 0.0]),
        (34735, _SHORT, keys),
    ]
    if geo_ascii:
        tags.append((34737, _ASCII, geo_ascii))
    md = _gdal_metadata(units, description, metadata)
    if md:
        tags.append((42112, _ASCII, md))
    tags.append((42113, _ASCII, "{:g}".format(nodata)))
    total = sum(len(t) for t in tiles)
    big = total + 65536 + 16 * len(tiles) > 0xFFFFFF00
    _write_tiff(path, tags, tiles, big)
    return path


def _write_tiff(path, tags, tiles, big):
    end = "<"
    if big:
        hdr_len, cnt_fmt, ent_len, off_fmt, off_type = 16, "Q", 20, "Q", _LONG8
    else:
        hdr_len, cnt_fmt, ent_len, off_fmt, off_type = 8, "H", 12, "I", _LONG
    inline = 8 if big else 4
    n = len(tags)
    ifd_len = struct.calcsize(end + cnt_fmt) + n * ent_len + struct.calcsize(end + off_fmt)
    # out-of-line values follow the IFD, then the tiles
    entries = []
    for tag, typ, val in tags:
        if tag in (324, 325):
            typ, val = off_type, [0] * len(tiles)
        if typ == _ASCII:
            raw = val.encode("latin-1", "replace") + b"\0"
            count = len(raw)
        else:
            raw = struct.pack(end + _TYPE_FMT[typ] * len(val), *val)
            count = len(val)
        entries.append([tag, typ, count, raw])
    pos = hdr_len + ifd_len
    extra = []
    for e in entries:
        if len(e[3]) > inline:
            if pos % 2:
                pos += 1
                extra.append(b"\0")
            e.append(pos)
            extra.append(e[3])
            pos += len(e[3])
        else:
            e.append(None)
    if pos % 2:
        pos += 1
        extra.append(b"\0")
    offsets, counts = [], []
    for t in tiles:
        offsets.append(pos)
        counts.append(len(t))
        pos += len(t)
    # fill the tile offset / count arrays now their positions are known
    out_extra = []
    for e in entries:
        if e[0] in (324, 325):
            vals = offsets if e[0] == 324 else counts
            e[3] = struct.pack(end + _TYPE_FMT[e[1]] * len(vals), *vals)
    for e in entries:
        if e[4] is not None:
            out_extra.append((e[4], e[3]))
    with open(path, "wb") as f:
        if big:
            f.write(struct.pack(end + "2sHHHQ", b"II", 43, 8, 0, hdr_len))
        else:
            f.write(struct.pack(end + "2sHI", b"II", 42, hdr_len))
        f.write(struct.pack(end + cnt_fmt, n))
        for tag, typ, count, raw, off in entries:
            if off is None:
                val = raw + b"\0" * (inline - len(raw))
            else:
                val = struct.pack(end + off_fmt, off)
            f.write(struct.pack(end + "HH" + ("Q" if big else "I"), tag, typ, count) + val)
        f.write(struct.pack(end + off_fmt, 0))
        for off, raw in out_extra:
            if f.tell() < off:
                f.write(b"\0" * (off - f.tell()))
            f.write(raw)
        if offsets and f.tell() < offsets[0]:
            f.write(b"\0" * (offsets[0] - f.tell()))
        for t in tiles:
            f.write(t)


# -- NetCDF ----------------------------------------------------------------------------------

_NC_CHAR, _NC_INT, _NC_FLOAT, _NC_DOUBLE = 2, 4, 5, 6
_NC_DIM, _NC_VAR, _NC_ATT = 10, 11, 12
_NC_NP = {_NC_INT: ">i4", _NC_FLOAT: ">f4", _NC_DOUBLE: ">f8"}


def _pad4(b):
    return b + b"\0" * (-len(b) % 4)


def _nc_name(s):
    b = s.encode("utf-8")
    return struct.pack(">i", len(b)) + _pad4(b)


def _nc_atts(atts):
    if not atts:
        return struct.pack(">ii", 0, 0)
    out = struct.pack(">ii", _NC_ATT, len(atts))
    for name, val in atts:
        out += _nc_name(name)
        if isinstance(val, str):
            b = val.encode("utf-8")
            out += struct.pack(">ii", _NC_CHAR, len(b)) + _pad4(b)
        else:
            typ, vals = val
            arr = np.asarray(vals, _NC_NP[typ]).ravel()
            out += struct.pack(">ii", typ, arr.size) + _pad4(arr.tobytes())
    return out


def _crc(f, left):
    """The checksum of the next `left` bytes of the file f."""
    crc = 0
    while left:
        b = f.read(min(left, 1 << 20))
        if not b:
            break
        crc, left = zlib.crc32(b, crc), left - len(b)
    return crc


class NetcdfFrames(object):
    """A CF-1.8 NetCDF (classic format, 64-bit offsets) on the grid (ny, nx) written as the run
    goes: ``add(t, {name: grid})`` appends a time frame of every frame variable, ``close(fixed)``
    writes the fixed grids (peak depth and the like) and the frame count.

    frame_vars / fixed_vars: [(name, units, long_name, standard_name or None)]. resume: the
    frames of an earlier session the file at path must hold, and sums their checksums (the earlier
    session's `sums`); 0 starts a new file, made at the first frame, so a run that stops before it
    leaves the file of an earlier run."""

    def __init__(self, path, nx, ny, xll, yll, dx, crs=None, frame_vars=(), fixed_vars=(),
                 title="Boann results", history=None, resume=False, sums=None):
        self.path = path
        self.nx, self.ny = int(nx), int(ny)
        self.frame_vars = [v[0] for v in frame_vars]
        self.fixed_vars = [v[0] for v in fixed_vars]
        self.nrec = 0
        self.sums = []             # each frame's CRC-32: whose frames a resume finds
        self._new = None           # the header and variables of a file still to be made
        self.resumed = False       # True once this file carries frames from an earlier session
        crs = crs or Crs()
        x = xll + (np.arange(nx) + 0.5) * dx
        y = yll + ny * dx - (np.arange(ny) + 0.5) * dx
        gm = []
        wkt = crs.wkt or builtin_wkt(crs.epsg)
        self.has_wkt = bool(wkt)
        if wkt:
            gm += [("crs_wkt", wkt), ("spatial_ref", wkt)]
        if crs.epsg:
            gm += [("epsg_code", crs.label())]
        gm += [("GeoTransform", "{!r} {!r} 0 {!r} 0 {!r}".format(
            float(xll), float(dx), float(yll + ny * dx), -float(dx)))]
        grid_atts = [("_FillValue", (_NC_FLOAT, [NODATA])), ("grid_mapping", "crs")]
        dims = [("time", 0), ("y", self.ny), ("x", self.nx)]
        # (name, dimids, atts, type, data for fixed 1-D vars)
        vars_ = [
            ("x", [2], [("standard_name", "projection_x_coordinate" if not crs.geographic
                         else "longitude"), ("long_name", "x of the cell centre"),
                        ("units", "degrees_east" if crs.geographic else "m")], _NC_DOUBLE, x),
            ("y", [1], [("standard_name", "projection_y_coordinate" if not crs.geographic
                         else "latitude"), ("long_name", "y of the cell centre"),
                        ("units", "degrees_north" if crs.geographic else "m")], _NC_DOUBLE, y),
            ("crs", [], gm, _NC_INT, np.zeros(1)),
        ]
        for name, units, long_name, std in fixed_vars:
            atts = [("long_name", long_name), ("units", units)]
            if std:
                atts.append(("standard_name", std))
            vars_.append((name, [1, 2], atts + grid_atts, _NC_FLOAT, None))
        rec = [("time", [0], [("standard_name", "time"), ("long_name", "time since the start "
                               "of the run"), ("units", "seconds since 1970-01-01 00:00:00"),
                              ("calendar", "standard"), ("axis", "T")], _NC_DOUBLE, None)]
        for name, units, long_name, std in frame_vars:
            atts = [("long_name", long_name), ("units", units)]
            if std:
                atts.append(("standard_name", std))
            rec.append((name, [0, 1, 2], atts + grid_atts, _NC_FLOAT, None))
        gatts = [("Conventions", "CF-1.8"), ("title", title), ("source", "Boann"),
                 ("history", history or datetime.datetime.utcnow().strftime(
                     "%Y-%m-%dT%H:%M:%SZ created"))]
        cell = self.ny * self.nx
        sizes = {}
        for v in vars_:
            n = {(): 1, (2,): self.nx, (1,): self.ny, (1, 2): cell}[tuple(v[1])]
            sizes[v[0]] = len(_pad4(b"\0" * (n * (8 if v[3] == _NC_DOUBLE else 4))))
        for v in rec:
            n = 1 if v[0] == "time" else cell
            sizes[v[0]] = len(_pad4(b"\0" * (n * (8 if v[3] == _NC_DOUBLE else 4))))
        for name, s in sizes.items():
            if s > 0xFFFFFFFC:
                raise ValueError("grid too large for one NetCDF variable ({} bytes)".format(s))
        self.recsize = sum(sizes[v[0]] for v in rec)

        def header(begins):
            h = b"CDF\x02" + struct.pack(">i", 0)
            h += struct.pack(">ii", _NC_DIM, len(dims))
            for name, n in dims:
                h += _nc_name(name) + struct.pack(">i", n)
            h += _nc_atts(gatts)
            allv = vars_ + rec
            h += struct.pack(">ii", _NC_VAR, len(allv))
            for v in allv:
                h += _nc_name(v[0]) + struct.pack(">i", len(v[1]))
                h += b"".join(struct.pack(">i", d) for d in v[1])
                h += _nc_atts(v[2]) + struct.pack(">iiq", v[3], sizes[v[0]], begins.get(v[0], 0))
            return h

        hlen = len(header({}))
        begins, pos = {}, hlen
        for v in vars_:
            begins[v[0]] = pos
            pos += sizes[v[0]]
        rec_start = pos
        for v in rec:
            begins[v[0]] = pos
            pos += sizes[v[0]]
        self.begins = begins
        self.rec_start = rec_start
        self.rec_vars = [v[0] for v in rec]
        if resume:
            # a run resumed from a restart file that counts these frames: keep them (unfinish
            # goes on after them; later frames are overwritten)
            self.sums = self._must_hold(header(begins), int(resume), sums)
            self.f = open(path, "r+b")
            self.f.seek(rec_start)
            self.resumed = True
            return
        self.f = None
        self._new = (header(begins), vars_)

    def _create(self):
        """Make the new file, unless it is there already."""
        if self._new is None:
            return
        (head, vars_), self._new = self._new, None
        self.f = open(self.path, "wb")
        self.f.write(head)
        for v in vars_:
            if v[4] is not None:
                self.f.write(_pad4(np.asarray(v[4], _NC_NP[v[3]]).tobytes()))
            else:                       # no data until close(), not a dry result
                self.f.write(np.full(self.ny * self.nx, NODATA, ">f4").tobytes())
        self.f.truncate(self.rec_start)

    def unfinish(self):
        """Go on after the resumed frames, the file reading as unfinished again until close()."""
        if not self.resumed:
            return                      # a new file: the restart file counts no frames
        self.nrec = len(self.sums)
        self.f.seek(4)
        self.f.write(struct.pack(">i", 0))
        for name in self.fixed_vars:
            self.f.seek(self.begins[name])
            self.f.write(np.full(self.ny * self.nx, NODATA, ">f4").tobytes())

    def _must_hold(self, head, n, sums):
        """The checksums of the file's first n frames. Stops, the file untouched, unless it holds n
        whole frames laid out as this run's (head), and, given sums, the very frames of those."""
        from .restart import RestartError
        if not os.path.isfile(self.path):
            why = "is not there"
        else:
            held = max(0, os.path.getsize(self.path) - self.rec_start) // self.recsize
            with open(self.path, "rb") as f:
                was = f.read(len(head))
                f.seek(self.rec_start)
                has = [_crc(f, self.recsize) for _ in range(n)] if held >= n else []
            plain = [re.sub(rb"[-0-9T:]{19}Z created", b"", b[8:]) for b in (was, head)]
            if len(was) == len(head) and plain[0] != plain[1]:
                why = "is not laid out as this run's (another grid, coordinate system or version)"
            elif held < n:
                why = "holds {}".format(held)
            elif sums is not None and has != list(sums):
                why = "holds the frames of another run"
            else:
                return has
        raise RestartError(
            "the restart file counts {} NetCDF frames but {} {}: put the run's file back there, "
            "resume without the NetCDF product (--outputs), or run the case from the start"
            .format(n, self.path, why))

    def add(self, t, grids):
        """Append one time frame; `grids` maps each frame variable to an (ny, nx) grid."""
        self._create()
        self.f.seek(self.rec_start + self.nrec * self.recsize)
        b = np.asarray([t], ">f8").tobytes()
        self.f.write(b)
        crc = zlib.crc32(b)
        for name in self.frame_vars:
            a = np.asarray(grids[name], np.float64)
            b = np.where(np.isfinite(a), a, NODATA).astype(">f4").tobytes()
            self.f.write(b)
            crc = zlib.crc32(b, crc)
        self.nrec += 1
        self.sums.append(crc)

    def tail(self):
        """[place, bytes, checksum] of the last frame written, by which a later session knows the
        file for its own run's (own_unfinished_nc); None before the first frame."""
        n = len(self.sums)
        return [self.rec_start + (n - 1) * self.recsize, self.recsize, self.sums[-1]] if n else None

    def close(self, fixed=None):
        self._create()                  # a run without a frame still gets its file
        if self.f is None:
            return
        for name in self.fixed_vars:
            a = (fixed or {}).get(name)
            if a is None:
                a = np.full((self.ny, self.nx), NODATA)
            a = np.asarray(a, np.float64)
            self.f.seek(self.begins[name])
            self.f.write(np.where(np.isfinite(a), a, NODATA).astype(">f4").tobytes())
        self.f.truncate(self.rec_start + self.nrec * self.recsize)
        self.f.seek(4)
        self.f.write(struct.pack(">i", self.nrec))
        self.f.close()
        self.f = None


# -- mass balance as CSV ---------------------------------------------------------------------

# The keys that make up a run's water budget: the water the run started with or Boann put in. Return flow
# (return_frac) counts since 16.0.0: where all the rain soaked in it was the only water there, and a correct
# run warned of a volume error of millions of per cent.
# start_volume_m3 is the NIT engine's name for initial_volume_m3; an engine reports one or the
# other, never both, so summing both is safe.
WATER_BUDGET_KEYS = ("initial_volume_m3", "start_volume_m3", "injected_m3", "return_m3")
RAIN_ERROR = 0.05        # a volume error over this share of the rain, or of the inflow, is named
                         # (manifest_warnings)


def water_budget_m3(stats):
    """The water a run held, in m3: the denominator of every "per cent of the water" gate Boann
    applies to a statistics dict (the clipped-water warning, the run.json mass balance, the
    ensemble member-drop test, and the ">1% volume error" one of a built-in solver). Water that
    left at an edge or a point level counts: injected_m3 is not less for it. An abstraction (a negative
    QVAR) is booked as less inflow.

    rain_m3 is deliberately NOT added. Every engine that can take rain already folds it into
    injected_m3 -- acc9 and accq add tot["rain"] to it by name, fv and fvq add out["vrain"] to
    vin, nit's tot["vin"] carries the rain and its own qin column subtracts it out again -- so
    adding rain_m3 here would double the denominator of a rain-driven deck and halve every error
    per cent measured against it. That is the understating direction: a run at the warning
    threshold would report half its error and stay silent (Boann 14.14.1). rain_m3 stays in the
    run record as its own figure; it is just not part of the budget.
    """
    return sum(float(stats.get(k) or 0.0) for k in WATER_BUDGET_KEYS)


MASS_CSV_HEADER = ("time_s,time_step_s,min_time_step_s,steps,wet_area_m2,volume_m3,"
                   "inflow_m3s,outflow_m3s,volume_error_m3,rain_m3s,inflow_total_m3,"
                   "outflow_total_m3,rain_total_m3,cumulative_error_m3,cumulative_error_pct")


def read_mass(path):
    """Rows of an engine .mass file as float arrays (header line skipped). Columns: 0 time (s),
    1 last step (s), 2 smallest step (s), 3 steps, 4 wet area (m2), 5 volume (m3), 6 inflow
    (m3/s), 7 unused, 8 outflow (m3/s), 9 unused, 10 volume error over the interval (m3),
    11 rain added since the start, a running total (m3) - not a rate."""
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        next(f, None)
        for line in f:
            p = line.split()
            if len(p) >= 12:
                try:
                    rows.append([float(v) for v in p[:12]])
                except ValueError:
                    continue
    return np.asarray(rows, np.float64).reshape(-1, 12)


def _mass_series(m, initial_volume=None, total=None):
    """Running totals of a read_mass array: a dict of per-row arrays plus the cumulative volume
    error as a per cent of the water the run has held (initial volume + inflow + rain). Shared by
    mass_csv (which also writes the CSV) and mass_balance_pct (which only wants the final figure).
    total: (volume error, water held) of the whole run as the engine counted them, in m3: then every
    row's error is a per cent of that water. The log cannot tell the water: it holds the inflow at
    each row's instant, so a flood between two rows was none; and its errors are rounded to 0.1 l."""
    t = m[:, 0]
    vol = m[:, 5]
    qin, qout, verr = m[:, 6], m[:, 8], m[:, 10]
    vrain = m[:, 11]          # already a running total (m3); summing it again counted it many times
    tp = np.concatenate([[0.0], t[:-1]])
    span = np.maximum(t - tp, 0.0)
    vin = np.cumsum(qin * span)
    vout = np.cumsum(qout * span)
    rain = np.diff(vrain, prepend=0.0) / np.where(span > 0.0, span, 1.0)   # the interval's mean rate
    cum = np.cumsum(verr)
    # With no starting volume given (a foreign .mass log, an external solver), infer it from the
    # first row. That equation carries no run-on or return-flow term, so on a log that has them it
    # comes out negative -- which is impossible for a volume, and shrinks `held` below the water
    # actually logged, inflating the error per cent (Boann 14.14.1: a correct run-on run reported
    # -100%). Clamp it at zero: `held` then falls back to the inflow and rain the log itself
    # records, and the clamp can only make the denominator smaller than the truth, never larger,
    # so it cannot quieten a real error.
    v0 = float(initial_volume) if initial_volume is not None else (
        max(0.0, float(vol[0] - verr[0] - (vin[0] + vrain[0] - vout[0]))) if len(vol) else 0.0)
    held = np.maximum(v0 + vin + vrain, 1e-9)
    if total and len(cum):
        cum[-1], held = total[0], np.full(len(cum), total[1])
    pct = 100.0 * cum / held
    return {"t": t, "vol": vol, "qin": qin, "qout": qout, "verr": verr, "vrain": vrain,
            "vin": vin, "vout": vout, "rain": rain, "cum": cum, "pct": pct}


def mass_balance_pct(mass_path, initial_volume=None, total=None):
    """Final cumulative volume error (per cent) of a .mass log -- the same figure mass_csv's last
    row reports -- without writing a CSV, or None when the log holds no usable samples. Lets a run
    check its water balance even when CSV output was not requested (Boann 14.13.2): the balance of
    a .mass log used to be evaluated only while writing the CSV, so --outputs none/asc could leave
    a diverged run (large or non-finite balance error) unflagged in run.json."""
    m = read_mass(mass_path)
    if not len(m):
        return None
    return float(_mass_series(m, initial_volume, total)["pct"][-1])


def mass_csv(mass_path, csv_path, initial_volume=None, total=None):
    """Write the .mass file as CSV with headers, running totals and the cumulative volume error
    as a per cent of the water the run has held (initial volume + inflow + rain). Returns
    the final cumulative error in per cent (None for an empty file)."""
    m = read_mass(mass_path)
    s = _mass_series(m, initial_volume, total)
    t = s["t"]
    with open(csv_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(MASS_CSV_HEADER + "\n")
        for k in range(len(t)):
            f.write("{:.3f},{:.6g},{:.6g},{:d},{:.1f},{:.3f},{:.6g},{:.6g},{:.6g},{:.6g},"
                    "{:.3f},{:.3f},{:.3f},{:.6g},{:.5f}\n".format(
                        t[k], m[k, 1], m[k, 2], int(m[k, 3]), m[k, 4], s["vol"][k], s["qin"][k],
                        s["qout"][k], s["verr"][k], s["rain"][k], s["vin"][k], s["vout"][k],
                        s["vrain"][k], s["cum"][k], s["pct"][k]))
    return float(s["pct"][-1]) if len(t) else None


# -- polygons --------------------------------------------------------------------------------

def _ring_area(r):
    x, y = r[:, 0], r[:, 1]
    return 0.5 * float(np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1]))


def _simplify(ring):
    """Drop vertices on a straight run (the ring is closed: first == last)."""
    p = ring[:-1]
    prv = np.roll(p, 1, axis=0)
    nxt = np.roll(p, -1, axis=0)
    keep = ~(((prv[:, 0] == p[:, 0]) & (p[:, 0] == nxt[:, 0])) |
             ((prv[:, 1] == p[:, 1]) & (p[:, 1] == nxt[:, 1])))
    q = p[keep]
    return np.vstack([q, q[:1]])


def _inside(px, py, ring):
    x, y = ring[:-1, 0], ring[:-1, 1]
    x2, y2 = ring[1:, 0], ring[1:, 1]
    c = ((y > py) != (y2 > py)) & (px < (x2 - x) * (py - y) / np.where(y2 != y, y2 - y, 1.0) + x)
    return bool(np.count_nonzero(c) % 2)


def _split_loops(ring):
    """Closed vertex list (first == last) -> closed loops that each visit a vertex once."""
    loops, path, where = [], [], {}
    for v in ring[:-1] + [ring[0]] if ring[0] == ring[-1] else ring:
        if v in where:
            i = where[v]
            loop = path[i:] + [v]
            for u in path[i + 1:]:
                where.pop(u, None)
            del path[i + 1:]
            if len(loop) > 3:
                loops.append(loop)
        else:
            where[v] = len(path)
            path.append(v)
    return loops


def polygonize(mask, xll, yll, dx):
    """Polygons covering the True cells of `mask` (row 0 = north), each a list of closed rings
    [outer (counter-clockwise), holes (clockwise)...] of (x, y) map coordinates. Cells that
    touch only at a corner are separate polygons."""
    m = np.pad(np.asarray(mask, bool), 1)
    ny, nx = m.shape[0] - 2, m.shape[1] - 2
    inner = m[1:-1, 1:-1]
    # boundary edges in corner-index space (i = column line 0..nx, j = row line 0..ny, j down),
    # directed so the inside is on the left in map (y-up) coordinates
    edges = []
    r, c = np.nonzero(inner & ~m[:-2, 1:-1])        # top side open
    edges.append(np.stack([c + 1, r, c, r], 1))
    r, c = np.nonzero(inner & ~m[2:, 1:-1])         # bottom
    edges.append(np.stack([c, r + 1, c + 1, r + 1], 1))
    r, c = np.nonzero(inner & ~m[1:-1, :-2])        # left
    edges.append(np.stack([c, r, c, r + 1], 1))
    r, c = np.nonzero(inner & ~m[1:-1, 2:])         # right
    edges.append(np.stack([c + 1, r + 1, c + 1, r], 1))
    e = np.concatenate(edges).astype(np.int64)
    if not len(e):
        return []
    w = nx + 1
    start = e[:, 1] * w + e[:, 0]
    stop = e[:, 3] * w + e[:, 2]
    order = np.argsort(start, kind="stable")
    s_sorted = start[order]
    used = np.zeros(len(e), bool)

    def out_edges(v):
        lo = np.searchsorted(s_sorted, v, "left")
        hi = np.searchsorted(s_sorted, v, "right")
        return [k for k in order[lo:hi] if not used[k]]

    rings = []
    for k0 in range(len(e)):
        if used[k0]:
            continue
        ring = [start[k0]]
        k = k0
        while True:
            used[k] = True
            v = stop[k]
            ring.append(v)
            if v == start[k0]:
                break
            cand = out_edges(v)
            if not cand:
                break
            if len(cand) > 1:
                # a corner where two regions touch: turn right, so each region keeps its own ring
                din = (e[k, 2] - e[k, 0], e[k, 3] - e[k, 1])
                best = None
                for kk in cand:
                    dout = (e[kk, 2] - e[kk, 0], e[kk, 3] - e[kk, 1])
                    # corner space has j down: a right turn in map space is a left turn here
                    cross = din[0] * dout[1] - din[1] * dout[0]
                    if best is None or cross < best[0]:
                        best = (cross, kk)
                k = best[1]
            else:
                k = cand[0]
        # a ring that passes a corner twice (two cells touching only at that corner) is split
        # there into simple loops: an outer ring and a hole, or two holes, that touch at a point
        for loop in _split_loops(ring):
            lp = np.asarray(loop, np.int64)
            xy = np.stack([xll + (lp % w) * dx, yll + (ny - lp // w) * dx], 1).astype(np.float64)
            rings.append(_simplify(xy))
    outers, holes = [], []
    for rg in rings:
        (outers if _ring_area(rg) > 0 else holes).append(rg)
    polys = [[o] for o in outers]
    areas = [_ring_area(o) for o in outers]
    boxes = [(o[:, 0].min(), o[:, 0].max(), o[:, 1].min(), o[:, 1].max()) for o in outers]
    for h in holes:
        # a point a quarter cell to the left of the hole's first edge lies in a True cell
        (x0, y0), (x1, y1) = h[0], h[1]
        L = math.hypot(x1 - x0, y1 - y0) or 1.0
        px = 0.5 * (x0 + x1) - 0.25 * dx * (y1 - y0) / L
        py = 0.5 * (y0 + y1) + 0.25 * dx * (x1 - x0) / L
        best = None
        for i, o in enumerate(outers):
            b = boxes[i]
            if not (b[0] <= px <= b[1] and b[2] <= py <= b[3]):
                continue
            if (best is None or areas[i] < areas[best]) and _inside(px, py, o):
                best = i
        if best is not None:
            polys[best].append(h)
    return polys


def class_polygons(grid, edges, valid=None, open_top=True):
    """[(lo, hi, mask)] for each class lo <= value < hi of `edges` (the last class open-ended
    when open_top)."""
    g = np.asarray(grid, np.float64)
    ok = np.isfinite(g) & (g != NODATA)
    if valid is not None:
        ok &= valid
    out = []
    edges = list(edges)
    for i, lo in enumerate(edges):
        hi = edges[i + 1] if i + 1 < len(edges) else (math.inf if open_top else None)
        if hi is None:
            break
        out.append((lo, hi, ok & (g >= lo) & (g < hi)))
    return out


def write_geojson(path, features, crs=None, name=None, ndigits=3):
    """features: [(properties dict, polygons from polygonize)]. Coordinates are in the case's
    own coordinate system, named in the file's crs member."""
    fc = {"type": "FeatureCollection"}
    if name:
        fc["name"] = name
    if crs and crs.epsg:
        fc["crs"] = {"type": "name",
                     "properties": {"name": "urn:ogc:def:crs:{}::{}".format(crs.authority,
                                                                            crs.epsg)}}
    feats = []
    for props, polys in features:
        if not polys:
            continue
        coords = [[np.round(r, ndigits).tolist() for r in p] for p in polys]
        feats.append({"type": "Feature", "properties": props,
                      "geometry": {"type": "MultiPolygon", "coordinates": coords}})
    fc["features"] = feats
    with open(path, "w", encoding="utf-8") as f:
        json.dump(fc, f, separators=(",", ":"))
    return len(feats)


# -- run manifest ----------------------------------------------------------------------------

def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def run_files(root):
    """{name: (mtime, size)} of the files a run writes under this result name (another name's, as
    run_2_results.nc beside run, are not among them), to tell later which a run left as they
    were. A file whose clock is too coarse to show that (whole seconds, and new) is left out."""
    folder, name = os.path.split(root)
    out = {}
    for n in os.listdir(folder) if os.path.isdir(folder) else ():
        if n.startswith(name) and _RUN_FILE.fullmatch(n, len(name)):
            try:
                s = os.stat(os.path.join(folder, n))
            except OSError:
                continue
            if s.st_mtime_ns % 10 ** 9 or abs(time.time() - s.st_mtime) > 3.0:
                out[n] = (s.st_mtime_ns, s.st_size)
    return out


def left_over(root, earlier):
    """The names in `earlier` (run_files before a run) that nothing has written since."""
    now = run_files(root) if earlier else {}
    return {n for n, was in (earlier or {}).items() if now.get(n) == was}


def snapshot_ranges(names):
    """Depth snapshots as text, those with numbers in a row as one entry."""
    number, rows = (lambda n: int(n[:-3].rpartition("-")[2])), []
    for n in sorted(names, key=number):
        if rows and number(n) == number(rows[-1][-1]) + 1:
            rows[-1].append(n)
        else:
            rows.append([n])
    return ", ".join(r[0] if len(r) == 1 else "{} to {} ({} snapshots)".format(
        r[0], r[-1], len(r)) for r in rows)


def left_over_warning(names):
    """The warning on files of an earlier run (left_over)."""
    wd = [n for n in names if n.endswith(".wd")]
    said = sorted(n for n in names if not n.endswith(".wd"))
    if wd:
        said.append(snapshot_ranges(wd))
    return ("the results folder holds output file(s) this run did not write ({}): they are left "
            "over from an earlier run and are not this result -- clear the folder before a run, "
            "or give the run a resroot of its own".format(", ".join(said)))


def own_unfinished_nc(path, tail):
    """True for a NetCDF with no time step counted that holds the frame of tail (NetcdfFrames.tail):
    that run's own, not finished. One of an engine without frames counts none either."""
    try:
        with open(path, "rb") as f:
            if f.read(8)[4:] != b"\0\0\0\0":
                return False
            f.seek(tail[0])
            return _crc(f, tail[1]) == tail[2]
    except OSError:
        return False


def _same_runs_files(run_json, run_sha, crs, names):
    """{path: the time it begins at, None for a whole one} of those files among names that run_json,
    the record of a finished run, lists: the same run's (run_sha, restart.Checkpoints.stats), as it
    wrote them, in this coordinate system (a .prj is not part of run_sha). A resume with fewer
    products leaves them as they are."""
    try:
        with open(run_json, encoding="utf-8") as f:
            was = json.load(f)
        if was.get("run_sha256") != run_sha:
            return {}
        same_crs = all(was["crs"][k] == v for k, v in crs.as_dict().items() if k != "source")
        out = {}
        for e in was["outputs"]:
            p = os.path.join(os.path.dirname(run_json), re.split(r"[\\/]", e["path"])[-1])
            if os.path.basename(p) in names and (same_crs or p.endswith(".csv")) and \
                    sha256(p) == e["sha256"]:
                out[p] = e.get("begins_s")
        return out
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def _begins_warnings(begins):
    """The warnings on an earlier session's files that miss the time before its restart. begins:
    {path: s}, from run.json (tracker.py warns of this session's own)."""
    return ["output file(s) an earlier session of this run wrote ({}) hold no samples from before "
            "{:g} s, where it was resumed: the run before it was not asked for them. Arrivals before "
            "read as that time, durations are too short, earlier frames and rows are missing. Run the "
            "case from the start for whole ones".format(", ".join(sorted(
                os.path.basename(p) for p in begins if begins[p] == t)), t)
            for t in sorted(set(begins.values()))]


def _file_entry(path, key=None):
    e = {"path": path, "bytes": os.path.getsize(path), "sha256": sha256(path)}
    if key:
        e = dict({"key": key}, **e)
    return e


def inner_files(key, path):
    """{name: path} of the files the input file at path, of deck word key, names in turn, there or
    not."""
    if key not in INNER_FILES:
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            spec = json.load(f)
    except ValueError:
        return {}                       # its reader stops the run
    return {n: os.path.join(os.path.dirname(path), spec[n]) for n in INNER_FILES[key]
            if isinstance(spec.get(n), str) and spec[n]} if isinstance(spec, dict) else {}


def input_files(par_path, par, done=()):
    """[{key, path, bytes, sha256}] of the case file, every input file it names, the files those
    name (key "reservoirfile inflow") and, without a crs key, the .prj beside the DEM. Files
    in done, such a list, are left out."""
    base = os.path.dirname(os.path.abspath(par_path))
    out = []
    done = {e["path"] for e in done}

    def add(path, key):
        if path not in done:
            out.append(_file_entry(path, key))
    add(os.path.abspath(par_path), "case")
    for k in INPUT_KEYS:
        v = par.get(k)
        if not v or v is True:
            continue
        p = v if os.path.isabs(v) else os.path.join(base, v)
        if not os.path.isfile(p):
            continue
        add(p, k)
        for name, q in inner_files(k, p).items():
            if os.path.isfile(q):
                add(q, k + " " + name)
    prj = None if par.get("crs") not in (None, True, "") else _dem_prj(par, base)
    if prj:
        add(prj, "prj")
    return out


def manifest_warnings(stats, mass_pct, crs, tif=False, geojson=False):
    w = []
    # A diverged run yields mass_pct = NaN, and abs(NaN) > 1.0 is False, so the ">1% volume error"
    # gate below would stay silent exactly for the most broken runs (Boann audit M5). Flag a
    # non-finite mass balance loudly instead of letting it pass.
    if mass_pct is not None and not math.isfinite(mass_pct):
        w.append("the mass balance is not a finite number (the run diverged): the result is not "
                 "usable")
    elif mass_pct is not None and abs(mass_pct) > 1.0:
        w.append("cumulative volume error {:.2f}% is over 1%".format(mass_pct))
    held = water_budget_m3(stats)
    # against the rain too (15.0.0): a day's rain lost whole on a deep reservoir is a small part of all
    # the water it holds, and its level is then what the run got wrong. An error under 0.01 % of the
    # water, 2 mm on 20 m, is not named; where the rain is most of the water, the warning above does it.
    # With losses the share is of all the rain that fell: the little they leave is no measure of a
    # solver's ordinary error, and where they leave under 0.01 % of the water none of it is the rain's
    net = float(stats.get("rain_m3") or 0.0)
    rain = max(net, float(stats.get("rain_gross_m3") or 0.0))
    err = float(stats.get("mass_error_m3") or 0.0) if 1e-4 * held < net < 0.5 * held else 0.0
    edge = float(stats.get("outflow_rounding_m3") or 0.0)      # what the outflow's booking can be off by
    if abs(err) > max(RAIN_ERROR * rain, 1e-4 * held, edge):
        w.append("the grid holds {:.4g} m3 {} than the run's inflow, outflow and rain account for, {:.0f}% of "
                 "the {:.4g} m3 of rain that fell: levels and depths can be too {}".format(
                     abs(err), "less" if err < 0.0 else "more", 100.0 * abs(err) / rain, rain,
                     "low" if err < 0.0 else "high"))
    else:
        # and against the inflow (16.0.0): the finite-volume solvers can lose a small one whole in deep water
        # where no rain falls. By the same yardsticks, and over what the outflow's booking can be off by
        flow = float(stats.get("injected_m3") or 0.0) - net
        err = float(stats.get("mass_error_m3") or 0.0) if 1e-4 * held < flow < 0.5 * held else 0.0
        if abs(err) > max(RAIN_ERROR * (flow + rain), 1e-4 * held, edge):
            w.append("the grid holds {:.4g} m3 {} than the run's inflow and outflow account for, {:.0f}% of the "
                     "{:.4g} m3 that flowed in: levels and depths can be too {}{}".format(
                         abs(err), "less" if err < 0.0 else "more", 100.0 * abs(err) / flow, flow,
                         "low" if err < 0.0 else "high",
                         ". In single precision (float32) this solver can round a small inflow into deep water "
                         "away, or up: use acc, or --precision double"
                         if (stats.get("scheme"), stats.get("precision")) == ("nit", "float32") or
                         stats.get("precision") != "float64" and
                         stats.get("scheme") in ("fv", "fv2", "fv2h", "dg2", "fvq") else ""))
    clip = float(stats.get("clipped_m3") or 0.0)
    if held > 0 and not math.isfinite(clip):
        w.append("the clipped-water total is not a finite number (the run diverged)")
    elif held > 0 and clip > 0.001 * held:
        w.append("{:.3g} m3 of negative depth was clipped ({:.2f}% of the water)".format(
            clip, 100.0 * clip / held))
    w.extend(stats.get("resume_warnings") or ())     # tracker.py: products that miss the first run
    w.extend(stats.get("snapshot_warnings") or ())   # restart.py: snapshots gone or another run's
    skipped, sim = stats.get("skipped_s") or 0.0, stats.get("sim_time_s") or 0.0
    share = stats.get("skipped_share") or 0.0          # of the water: a surge is short in a long run
    if skipped > 0.001 * sim > 0 or share > 0.001:
        w.append("{:.3g} s of the simulated time ({:.2g}%) was passed over, with {:.3g} m3 of inflow "
                 "and rain ({:.2g}% of the run's): the solver leaves up to 2 ms unrun before each "
                 "event, here of {}. Use longer intervals".format(
                     skipped, 100.0 * skipped / sim if sim > 0 else 0.0,
                     stats.get("skipped_m3") or 0.0, 100.0 * share,
                     " and ".join(stats.get("skipped_at") or ()) or "its intervals"))
    # the FV solvers' inflow and rain against their series' exact integrals (fvdeck.Tally)
    for what, (took, exact, size) in (stats.get("series_m3") or {}).items():
        if abs(took - exact) > max(0.01 * size, 1e-4 * held):
            w.append("the run took {:.4g} m3 of {} where the deck's series hold {:.4g} m3 ({:+.1f}%): "
                     "this solver reads a series once a time step, at the step's {}. Use a smaller "
                     "initial_tstep, and write a sudden change as two entries at one time".format(
                         took, what, exact, 100.0 * (took - exact) / size,
                         "end" if stats.get("scheme") == "subfv" else "start"))
    if not crs:
        w.append("no coordinate system: set crs in the case (e.g. crs EPSG:26914) or put a .prj "
                 "beside the DEM; outputs carry map coordinates only")
    elif tif and not crs.in_geokey:
        # Boann 14.1.0: a GeoKey holds only an EPSG code below 32767; the user-defined key a
        # GeoTIFF gets for any other system (an ESRI code, a WKT with no such code) names it, and
        # GDAL 3.8 reads that as a local system with no georeference (#653)
        if crs.wkt:
            w.append("the GeoTIFFs carry the coordinate system (a WKT with no EPSG code a GeoKey "
                     "holds) only as text in a user-defined GeoKey, and GDAL reads them as a "
                     "local system with no georeference: assign it to them before use (for "
                     "example gdal_edit.py -a_srs <the .prj> <the .tif>)")
        else:
            w.append("the GeoTIFFs name {0} in a user-defined GeoKey (a GeoKey holds only an "
                     "EPSG code below 32767) but carry none of its parameters, and GDAL reads "
                     "them as a local system with no georeference: assign it to them before use "
                     "(for example gdal_edit.py -a_srs {0} <the .tif>){1}".format(
                         crs.label(), "; the GeoJSON files name it" if geojson else ""))
    assumed = [k for k in ("z_units", "xy_units") if "assumed" in str(stats.get(k) or "")]
    if assumed:
        # Boann 14.1.0: deckio.resolve_units' undeclared units, kept in the record (run.json's
        # units) and named here, not only in a Python warning at the run
        w.append("the deck declares no {0}: Boann read the grid as metres, unverified (it does "
                 "not check a grid's unit from its values, and a grid in feet read as metres "
                 "gives depths about 3.28 times too deep); once the grid is known to be in "
                 "metres, set {1} in the deck ([domain] in a TOML case)".format(
                     " or ".join(assumed), " and ".join(k + " metres" for k in assumed)))
    bl = stats.get("breaklines")
    if isinstance(bl, dict):                  # breakline.load's unit warnings (Boann 14.1.0)
        w.extend(str(m) for m in bl.get("warnings") or ())
    # structure.load's; the breaklinedem's datum warning is the breaklines' too: said once
    w.extend(m for m in stats.get("structure_warnings") or () if m not in w)
    # culvert.py: links whose cells had too little water
    w.extend(stats.get("culvert_warnings") or ())
    w.extend(stats.get("reservoir_warnings") or ())  # reservoir.py: a pool its storage table does not cover
    # Boann 14.13.1: the external-solver trust warnings cli.run records when a plugin's result
    # cannot be vouched for (no stats, no mass balance, or a non-finite/negative peak-depth grid).
    ext = stats.get("external_unverified")
    if ext:
        w.extend(str(m) for m in ext)
    # Boann 14.14.1: on a quadtree leaf run-on pours the leaf's one water level into its fine
    # beds and soaks each at its own pour depth. That soaks LESS than the uniform grid only while
    # the leaf's remaining capacity is one number; where the soil the deck gives it differs inside
    # the leaf, or only some of its cells take run-on at all, the pour can land the water on the
    # cells that drink fastest and the leaf soaks MORE, so peak depths come out lower than a
    # uniform-grid run of the same deck. Say so: a quadtree run-on result is not conservative
    # against the uniform engine by construction (losses.runon_subgrid records the count).
    rs = stats.get("runon_subgrid")
    if isinstance(rs, dict) and rs.get("varying_groups"):
        w.append("run-on did not soak uniformly under {} of the {} coarse leaves it soaked "
                 "({} fine cells): the soil the deck gives those leaves is not one soil inside "
                 "the leaf (ga_ks, ga_psi x ga_dtheta or, on frozen ground, frozen_cap), or only "
                 "some of their cells were dry at the start and the rest hold poured water they "
                 "cannot soak. There the one-level-per-leaf pour can soak MORE than the uniform "
                 "grid would, so these peak depths may be LOWER than the same deck on a uniform "
                 "grid -- check against a uniform-grid run (solver acc or fv), or keep those "
                 "leaves fine (lower qt_tol)".format(
                     rs["varying_groups"], rs.get("coarse_groups"),
                     rs.get("cells_in_varying_groups")))
    # Boann 14.13.3: a level trigger that never fired leaves the embankment uncut, so the run is
    # a no-breach run. Every engine records it in stats (ACC/ACCQ under breach_trigger, the
    # finite-volume solvers under breach); say so here, not only in a console line.
    for key in ("breach_trigger", "breach"):
        bt = stats.get(key)
        if isinstance(bt, dict) and "trigger_level_m" in bt and bt.get("triggered_at_s") is None:
            peak = bt.get("peak_checked_level_m")
            w.append("the breach's level trigger (trigger_level_m {:g} m, held {:g} s) never fired, "
                     "so the breach was NOT cut and this run has no breach; the highest water "
                     "level it checked was {} (check the trigger level, its datum and units)"
                     .format(bt["trigger_level_m"], bt.get("trigger_duration_s") or 0.0,
                             "none (no wet cell at the breach or, with rain on "
                             "the grid, none joined to standing water)" if peak is None
                             else "{:.3f} m".format(peak)))
            break
    return w


# -- the post-run pass -----------------------------------------------------------------------

READ_AT_ONCE = 1 << 22             # bytes of a result grid's text turned into numbers at a time


def _grid_values(f, hdr):
    """The numbers of an ASCII grid's body, f standing just past its header, as one float64 array.
    The text is read READ_AT_ONCE bytes at a time into the array the header sizes (Boann 17.1.1):
    the whole body split into Python numbers at once took about nine times the grid's own memory,
    which a 2 m grid of a long valley does not have. The values are the same; a body that does not
    hold the header's count is read whole, as before, and the caller reports it."""
    start = f.tell()
    try:
        n = int(hdr["nrows"]) * int(hdr["ncols"])
        size = os.fstat(f.fileno()).st_size - start
    except (KeyError, ValueError, OverflowError, OSError):
        n = size = 0
    if 0 < n <= (size + 1) // 2:
        a = np.empty(n, np.float64)
        k, carry = 0, b""
        while k <= n:
            chunk = f.read(READ_AT_ONCE)
            words = (carry + chunk).split()
            carry = b""
            if chunk and not chunk[-1:].isspace() and words:
                carry = words.pop()                       # a number cut by the end of the chunk
            if k + len(words) > n:
                k = n + 1                                 # too many: the whole-body read says how many
                break
            a[k:k + len(words)] = np.array(words, np.float64)
            k += len(words)
            if not chunk:
                break
        if k == n:
            return a
        del a
        f.seek(start)
    return np.array(f.read().split(), np.float64)


def read_grid_raw(path):
    """(grid, xll, yll, dx, nodata) of an ASCII result grid: the values exactly as written (no
    NODATA -> NaN folding) plus the declared nodata_value. read_grid folds both a declared-NODATA
    cell and a value the solver actually wrote as non-finite to NaN, so they cannot be told apart
    afterwards; a caller that must distinguish a genuine divergence from an ordinary nodata border
    (e.g. the external-solver grid check) reads the raw grid and masks the declared nodata itself."""
    hdr = {}
    with open(path, "rb") as f:
        for _ in range(6):
            pos = f.tell()
            parts = f.readline().split()
            if len(parts) != 2 or parts[0][:1].isdigit() or parts[0][:1] in (b"-", b"."):
                f.seek(pos)
                break
            hdr[parts[0].decode().lower()] = float(parts[1])
        a = _grid_values(f, hdr)
    ny, nx = int(hdr["nrows"]), int(hdr["ncols"])
    dx = hdr["cellsize"]
    if a.size != ny * nx:
        raise ValueError("{}: {} values for {} x {}".format(path, a.size, ny, nx))
    a = a.reshape(ny, nx)
    nd = hdr.get("nodata_value", NODATA)
    xll = hdr.get("xllcorner", hdr.get("xllcenter", 0.0) - 0.5 * dx)
    yll = hdr.get("yllcorner", hdr.get("yllcenter", 0.0) - 0.5 * dx)
    return a, xll, yll, dx, nd


def read_grid(path):
    """(grid, xll, yll, dx) of an ASCII result grid, NODATA as NaN (fast text parse)."""
    a, xll, yll, dx, nd = read_grid_raw(path)
    a[a == nd] = np.nan
    return a, xll, yll, dx


def parse_list(value, default):
    if value in (None, True, ""):
        return tuple(default)
    return tuple(float(v) for v in re.split(r"[\s,;]+", str(value).strip()) if v)


def products_wanted(par, override=None):
    v = override if override is not None else par.get("outputs")
    if v in (None, True, ""):
        return set(DEFAULT_PRODUCTS)
    words = {w.lower() for w in re.split(r"[\s,;]+", str(v).strip()) if w}
    if "all" in words:
        return set(ALL_PRODUCTS)
    if "none" in words:
        return set()
    bad = words - set(ALL_PRODUCTS) - {"asc"}
    if bad:
        raise ValueError("unknown output kind(s): {} (choose from {}, all, none)".format(
            ", ".join(sorted(bad)), ", ".join(ALL_PRODUCTS)))
    return words & set(ALL_PRODUCTS)


def post_run(par_path, stats, solver=None, products=None, command=None, started=None,
             log=None, earlier=None):
    """Write the standalone products of a finished run beside its result grids and return
    run.json's dict. `products` overrides the case's outputs key. earlier: run_files from before
    the run, so that what an earlier run left there is named, not taken for this run's."""
    from .deckio import read_par
    say = log or (lambda m: None)
    par = read_par(par_path)
    base = os.path.dirname(os.path.abspath(par_path))
    rdir = os.path.join(base, str(par.get("dirroot", "results")))
    root = os.path.join(rdir, str(par.get("resroot", "run")))
    crs = case_crs(par, base)
    want = products_wanted(par, products)
    written = []
    grids = {}
    grid_errors = []
    old = left_over(root, earlier)

    def made(ext):
        return os.path.isfile(root + ext) and os.path.basename(root) + ext not in old
    # Boann 17.1.1: the grids are held only for a product made from them; with none asked for each
    # is still read, so that a grid that cannot be is named in run.json, and then let go
    keep = bool(want & {"tif", "nc", "geojson"})
    for ext, name, units, desc in GRIDS:
        p = root + ext
        if made(ext):
            try:
                grids[ext] = read_grid(p)
                if not keep:
                    del grids[ext]                   # read to see that it can be: nothing uses it
            except (OSError, ValueError, KeyError) as e:
                # Boann 14.13.2: a corrupt or truncated result grid must not crash post-processing
                # (which would lose run.json and every warning with it). Skip its conversions, keep
                # the raw file, and record the failure loudly in run.json instead.
                grid_errors.append("could not read the {} grid ({}): it is kept as written but "
                                   "not converted or checked".format(ext, e))
                continue
            if "tif" in want:
                a, xll, yll, dx = grids[ext]
                out = "{}_{}.tif".format(root, name)
                write_geotiff(out, a, xll, yll, dx, crs, units=units, description=desc)
                written.append(out)
    if "tif" in want and ".max" in grids and ".maxVc" in grids:
        # Boann 13.4.0: ARR 2019 hazard class H1-H6 (hazard.py) from the peak grids
        from .hazard import arr_classes
        a, xll, yll, dx = grids[".max"]
        dv = grids[".maxDV"][0] if ".maxDV" in grids else None
        if grids[".maxVc"][0].shape == a.shape and (dv is None or dv.shape == a.shape):
            cls = arr_classes(a, grids[".maxVc"][0], dv).astype(np.float64)
            out = "{}_hazard_arr.tif".format(root)
            write_geotiff(out, np.where(np.isfinite(a), cls, np.nan), xll, yll, dx, crs,
                          units="1", description="ARR 2019 hazard class (0 dry, 1-6 = H1-H6)")
            written.append(out)
    if "nc" in want and grids and not stats.get("netcdf_path"):
        # the peak grids in one NetCDF (an engine that streams time frames writes its own)
        first = next(iter(grids.values()))
        shape = first[0].shape
        fixed = [(ext, name, units, desc) for ext, name, units, desc in GRIDS
                 if ext in grids and grids[ext][0].shape == shape]
        a0, xll, yll, dx = first
        out = root + "_results.nc"
        nc = NetcdfFrames(out, shape[1], shape[0], xll, yll, dx, crs,
                          fixed_vars=[(n, u, d, None) for _e, n, u, d in fixed])
        nc.close({n: grids[e][0] for e, n, _u, _d in fixed})
        written.append(out)
    mass_pct = None
    if made(".mass"):
        v0 = stats.get("initial_volume_m3", stats.get("start_volume_m3"))
        # Boann 14.13.2: evaluate the log's water balance whatever the requested products, so a
        # bad balance is flagged even under --outputs none/asc. It used to be read only while
        # writing the CSV, which hid a diverged run (large or non-finite error) that wrote a
        # .mass log but returned no mass_error_m3 statistic (e.g. an external solver).
        held = water_budget_m3(stats)
        total = None
        if solver != "external" and held > 0 and stats.get("mass_error_m3") is not None:
            total = float(stats["mass_error_m3"]), held
        mass_pct = mass_balance_pct(root + ".mass", v0, total)
        if "csv" in want:
            mass_csv(root + ".mass", root + "_mass.csv", v0, total)
            written.append(root + "_mass.csv")
    if mass_pct is None:
        held = water_budget_m3(stats)
        if held > 0 and stats.get("mass_error_m3") is not None:
            mass_pct = 100.0 * float(stats["mass_error_m3"]) / held
    if "geojson" in want and ".max" in grids:
        a, xll, yll, dx = grids[".max"]
        depths = parse_list(par.get("extent_depths"), DEFAULT_EXTENT_DEPTHS)
        feats = []
        for lo, hi, m in class_polygons(a, depths):
            feats.append(({"depth_from_m": lo, "depth_to_m": None if math.isinf(hi) else hi,
                           "area_m2": float(m.sum()) * dx * dx}, polygonize(m, xll, yll, dx)))
        out = root + "_extent.geojson"
        write_geojson(out, feats, crs, "peak_depth_classes")
        written.append(out)
        if ".inittm" in grids:
            a, xll, yll, dx = grids[".inittm"]
            bands = (0.0,) + parse_list(par.get("arrival_bands"), DEFAULT_ARRIVAL_BANDS)
            feats = []
            for lo, hi, m in class_polygons(a, bands):
                feats.append(({"arrival_from_h": lo, "arrival_to_h": None if math.isinf(hi)
                               else hi, "area_m2": float(m.sum()) * dx * dx},
                              polygonize(m, xll, yll, dx)))
            out = root + "_arrival.geojson"
            write_geojson(out, feats, crs, "arrival_time_bands")
            written.append(out)
    for extra in stats.get("outputs_written") or ():
        if os.path.isfile(extra) and extra not in written:
            written.append(extra)
    now = datetime.datetime.utcnow().replace(microsecond=0)
    held = water_budget_m3(stats)
    inputs = stats.get("inputs_sha256") or input_files(par_path, par)
    if stats.get("case_deck"):
        inputs = inputs + input_files(stats["case_deck"], read_par(stats["case_deck"]), inputs)
    left = left_over(root, earlier)                 # again: the products are written now
    # an input kept there (a startfile snapshot) is no surprise
    left -= {os.path.basename(e["path"]) for e in inputs
             if os.path.realpath(os.path.dirname(e["path"])) ==
             os.path.realpath(os.path.dirname(os.path.abspath(root)))}
    if solver == "external":                        # cli.run has named the engine files
        left -= {os.path.basename(root) + ext for ext in EXTERNAL_RESULT_EXTS}
    same = {}
    if left and stats.get("resumed_from") and stats.get("run_sha256"):  # it may have finished before
        same = _same_runs_files(root + "_run.json", stats["run_sha256"], crs, left)
        left -= {os.path.basename(p) for p in same}
        written += [p for p in same if p not in written]
    late = {p: t for p, t in same.items() if t is not None}
    begins = dict(stats.get("outputs_begin_s") or {}, **late)
    run = {
        "boann_version": stats.get("boann_version"),
        "solver": solver or stats.get("solver"),
        "engine": stats.get("engine"), "engine_version": stats.get("version"),
        "backend": stats.get("backend"), "device": stats.get("device"),
        "precision": stats.get("precision"),
        "command": command,
        "started_utc": started, "finished_utc": now.isoformat() + "Z",
        "wall_s": stats.get("wall_s"), "sim_time_s": stats.get("sim_time_s"),
        "steps": stats.get("steps"), "cells": stats.get("cells"),
        "crs": crs.as_dict(),
        "units": {"z": stats.get("z_units"), "xy": stats.get("xy_units")},
        "case": os.path.abspath(par_path),
        "run_sha256": stats.get("run_sha256"),      # one run, however often resumed (restart.py)
        "settings": {k: (v if v is not True else True) for k, v in sorted(par.items())},
        "inputs": inputs,
        "mass_balance": {
            # (NIT calls it start_volume_m3: null here up to 16.2.0)
            "initial_volume_m3": stats.get("initial_volume_m3", stats.get("start_volume_m3")),
            "final_volume_m3": stats.get("final_volume_m3"),
            "inflow_m3": stats.get("injected_m3"), "outflow_m3": stats.get("outflow_m3"),
            "rain_m3": stats.get("rain_m3"), "clipped_m3": stats.get("clipped_m3"),
            "error_m3": stats.get("mass_error_m3"),
            "error_pct": (100.0 * float(stats["mass_error_m3"]) / held
                          if held > 0 and stats.get("mass_error_m3") is not None else None),
            "cumulative_error_pct_mass_log": mass_pct,
        },
        "warnings": manifest_warnings(
            stats, mass_pct, crs, tif="tif" in want or any(p.endswith(".tif") for p in same),
            geojson="geojson" in want or any(p.endswith(".geojson") for p in same)) +
        _begins_warnings(late),
    }
    # Boann 14.16.0: the deck's words this run did not use (deckwords.py)
    run["warnings"] = list(run["warnings"]) + deckwords.unread(par, solver or stats.get("solver"))
    if grid_errors:
        run["warnings"] = list(run["warnings"]) + grid_errors
    if stats.get("reservoir_passes_max", 1) > 1 and deckwords.wants(par, "restartint") and \
            stats.get("reservoir_tailwater") == "grid":
        run["warnings"] = list(run["warnings"]) + [
            "the deck's restartint is of no use here: a run whose reservoir has tailwater \"grid\" "
            "is made in several passes and cannot go on from a restart file"]
    if left:
        run["warnings"] = list(run["warnings"]) + [left_over_warning(left)]
    if stats.get("losses"):
        run["losses"] = dict(stats["losses"])
        for k in ("rain_gross_m3", "loss_m3", "runon_m3", "melt_m3", "runon_subgrid"):
            if stats.get(k) is not None:
                run["losses"][k] = stats[k]
    if stats.get("reservoir_mode"):
        run["reservoir"] = {k[len("reservoir_"):]: v for k, v in stats.items()
                            if k.startswith("reservoir_")}
    if stats.get("samples"):
        run["sampling"] = {"sampleint_s": stats.get("sample_interval_s"),
                           "samples": stats.get("samples"),
                           "largest_gap_s": stats.get("sample_gap_max_s")}
    if made(".mass"):
        m = read_mass(root + ".mass")
        if len(m):
            k = int(np.argmin(m[:, 2]))
            run["min_time_step_s"] = float(m[k, 2])
            run["min_time_step_at_s"] = float(m[k, 0])
    engine_files = [root + ext for ext in (".max", ".maxVc", ".maxDV", ".inittm", ".maxtm",
                                           ".mxe", ".mass", ".discharge", ".bed", ".pool",
                                           ".coarse.max", ".coarse.inittm", ".infil", ".swe")
                    if made(ext)]
    # begins_s: a product that misses the time before (a later session warns of it from here)
    run["outputs"] = [dict(_file_entry(p), **({"begins_s": begins[p]} if p in begins else {}))
                      for p in engine_files + written]
    out = root + "_run.json"
    # an external solver that wrote nothing may not have made the folder: run.json and its
    # warnings are then all there is of the run (16.2.1: "No such file or directory")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(run, f, indent=1, default=str)
    for wmsg in run["warnings"]:
        say("warning: " + wmsg)
    run["_path"] = out
    return run
