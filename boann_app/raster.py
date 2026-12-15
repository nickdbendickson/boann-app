"""Grids for the app: read a DEM (ESRI ASCII grid or GeoTIFF), clip and resample it, write
ESRI ASCII, and draw grids as PNG pictures (hillshade, colour ramps). numpy and the standard
library only, so the app needs nothing Boann itself does not.

A grid is a Grid: z (rows north to south), xll / yll (lower-left corner), dx (square cells),
nodata (NaN inside z), epsg (or None) and units ("m", "ft" international foot, "ftUS" US survey
foot, "deg", or None when unknown).
"""
import math
import os
import struct
import zlib

import numpy as np

NODATA = -9999.0


class RasterError(ValueError):
    pass


class Grid(object):
    def __init__(self, z, xll, yll, dx, epsg=None, units=None, geographic=False):
        self.z = np.asarray(z, dtype=np.float64)
        self.xll, self.yll, self.dx = float(xll), float(yll), float(dx)
        self.epsg = epsg
        self.units = units
        self.geographic = bool(geographic)
        self.wkt = None

    @property
    def ny(self):
        return self.z.shape[0]

    @property
    def nx(self):
        return self.z.shape[1]

    @property
    def bounds(self):
        """(xmin, ymin, xmax, ymax)."""
        return (self.xll, self.yll, self.xll + self.nx * self.dx, self.yll + self.ny * self.dx)

    def cell_of(self, x, y):
        """(row, col) of the cell holding map point (x, y), or None outside the grid."""
        c = int(math.floor((x - self.xll) / self.dx))
        r = int(math.floor((self.yll + self.ny * self.dx - y) / self.dx))
        if 0 <= r < self.ny and 0 <= c < self.nx:
            return r, c
        return None

    def value_at(self, x, y):
        rc = self.cell_of(x, y)
        return None if rc is None else float(self.z[rc])


# ------------------------------------------------------------------ ESRI ASCII

def read_asc(path):
    hdr = {}
    with open(path) as f:
        for _ in range(6):
            pos = f.tell()
            parts = f.readline().split()
            if len(parts) != 2 or parts[0][0].isdigit() or parts[0][0] in "-.":
                f.seek(pos)
                break
            hdr[parts[0].lower()] = float(parts[1])
        try:
            data = np.loadtxt(f, ndmin=2)
        except ValueError as e:
            raise RasterError("{}: not a readable ASCII grid ({})".format(path, e))
    try:
        ny, nx, dx = int(hdr["nrows"]), int(hdr["ncols"]), float(hdr["cellsize"])
    except KeyError as e:
        raise RasterError("{}: the ASCII grid header has no {}".format(path, e))
    if data.size != ny * nx:
        raise RasterError("{}: holds {:,} values but the header says {:,} x {:,}".format(
            path, data.size, ny, nx))
    xll = hdr.get("xllcorner", hdr.get("xllcenter", 0.0) - 0.5 * dx)
    yll = hdr.get("yllcorner", hdr.get("yllcenter", 0.0) - 0.5 * dx)
    z = data.reshape(ny, nx).astype(np.float64)
    nd = hdr.get("nodata_value", NODATA)
    z[(z == nd) | ~np.isfinite(z)] = np.nan
    epsg, units, geo = _prj_beside(path)
    g = Grid(z, xll, yll, dx, epsg, units, geo)
    g.wkt = _prj_text(path)
    return g


def write_asc(path, g, fmt="%.3f"):
    z = np.where(np.isfinite(g.z), g.z, NODATA)
    with open(path, "w") as f:
        f.write("ncols {}\nnrows {}\nxllcorner {:.6f}\nyllcorner {:.6f}\ncellsize {:.6f}\n"
                "NODATA_value {}\n".format(g.nx, g.ny, g.xll, g.yll, g.dx, NODATA))
        np.savetxt(f, z, fmt=fmt)


def _prj_text(path):
    base = os.path.splitext(path)[0]
    for cand in (base + ".prj", path + ".prj"):
        if os.path.isfile(cand):
            with open(cand, encoding="utf-8", errors="replace") as f:
                return f.read()
    return None


def _prj_beside(path):
    """(epsg, units, geographic) from a .prj next to an ASCII grid, as far as the WKT says."""
    base = os.path.splitext(path)[0]
    for cand in (base + ".prj", path + ".prj"):
        if os.path.isfile(cand):
            with open(cand, encoding="utf-8", errors="replace") as f:
                return wkt_info(f.read())
    return None, None, False


def wkt_info(wkt):
    import re
    epsg = None
    m = re.findall(r'AUTHORITY\["EPSG",\s*"?(\d+)"?\]', wkt) or re.findall(r'ID\["EPSG",\s*(\d+)\]', wkt)
    if m:
        epsg = int(m[-1])
    up = wkt.upper()
    geographic = up.lstrip().startswith(("GEOGCS", "GEOGCRS", "GEODCRS"))
    units = None
    if "US SURVEY FOOT" in up or "FOOT_US" in up or "US_SURVEY_FOOT" in up or "FOOT (US" in up:
        units = "ftUS"
    elif "FOOT" in up or "FEET" in up:
        units = "ft"
    elif "METRE" in up or "METER" in up:
        units = "m"
    if geographic:
        units = "deg"
    return epsg, units, geographic


# ------------------------------------------------------------------ GeoTIFF

_TYPES = {1: ("B", 1), 2: ("s", 1), 3: ("H", 2), 4: ("I", 4), 5: ("II", 8), 6: ("b", 1),
          7: ("B", 1), 8: ("h", 2), 9: ("i", 4), 10: ("ii", 8), 11: ("f", 4), 12: ("d", 8),
          16: ("Q", 8), 17: ("q", 8), 18: ("Q", 8)}


def _first(v, default):
    """The first element of a tag's value list, or default for a missing/empty tag."""
    return v[0] if isinstance(v, list) and v else default


def _inflate(data, limit):
    """zlib-inflate at most `limit` bytes (so a deflate bomb cannot exhaust memory)."""
    try:
        return zlib.decompressobj().decompress(bytes(data), limit)
    except zlib.error as ex:
        raise RasterError("corrupt deflate data in the GeoTIFF ({})".format(ex))


def _lzw_decode(data, limit=None):
    """TIFF LZW (MSB-first codes, early change). The string table is capped at 4096 entries
    (12-bit codes) per the TIFF spec, and decoding stops once `limit` output bytes are produced,
    so a crafted stream cannot grow the table or the output without bound."""
    out = bytearray()
    table = [bytes([i]) for i in range(256)] + [b"", b""]
    bitpos, nbits, prev = 0, 9, None
    total = len(data) * 8
    while bitpos + nbits <= total:
        byte = bitpos >> 3
        chunk = int.from_bytes(data[byte:byte + 4].ljust(4, b"\0"), "big")
        code = (chunk >> (32 - nbits - (bitpos & 7))) & ((1 << nbits) - 1)
        bitpos += nbits
        if code == 256:                             # ClearCode: reset the table
            table = table[:258]
            nbits, prev = 9, None
            continue
        if code == 257:                             # EndOfInformation
            break
        if prev is None:                            # first code after a clear: must be a literal
            if code >= len(table):
                raise RasterError("corrupt LZW data in the GeoTIFF")
            entry = table[code]
        elif code < len(table):
            entry = table[code]
            if len(table) < 4096:
                table.append(prev + entry[:1])
        elif code == len(table):
            entry = prev + prev[:1]
            if len(table) < 4096:
                table.append(entry)
        else:
            raise RasterError("corrupt LZW data in the GeoTIFF")
        out += entry
        prev = entry
        if limit is not None and len(out) >= limit:
            break
        n = len(table)
        if n >= 511 and n < 1023:
            nbits = 10
        elif n >= 1023 and n < 2047:
            nbits = 11
        elif n >= 2047:
            nbits = 12
    return bytes(out)


def read_geotiff(path, max_cells=150_000_000):
    """A single-band GeoTIFF: strips or tiles; no compression, deflate or LZW; predictor 1/2/3;
    8-64-bit integers or 32/64-bit floats; classic TIFF or BigTIFF; north-up only."""
    with open(path, "rb") as f:
        buf = f.read()
    if buf[:2] == b"II":
        e = "<"
    elif buf[:2] == b"MM":
        e = ">"
    else:
        raise RasterError("{}: not a TIFF file".format(path))
    if len(buf) < 8:
        raise RasterError("{}: the TIFF is truncated".format(os.path.basename(path)))
    magic = struct.unpack(e + "H", buf[2:4])[0]
    big = magic == 43
    if magic not in (42, 43):
        raise RasterError("{}: not a TIFF file".format(path))
    hsize = 16 if big else 8
    if len(buf) < hsize:
        raise RasterError("{}: the TIFF is truncated".format(os.path.basename(path)))
    off = struct.unpack(e + "Q", buf[8:16])[0] if big else struct.unpack(e + "I", buf[4:8])[0]
    nsize = 8 if big else 2
    if off < hsize or off + nsize > len(buf):
        raise RasterError("{}: the TIFF's directory offset is out of range".format(
            os.path.basename(path)))
    n = struct.unpack(e + ("Q" if big else "H"), buf[off:off + nsize])[0]
    p = off + nsize
    esize = 20 if big else 12
    if n <= 0 or p + n * esize > len(buf):
        raise RasterError("{}: the TIFF directory is truncated".format(os.path.basename(path)))
    tags = {}
    for i in range(n):
        ent = buf[p + i * esize:p + (i + 1) * esize]
        if big:
            tag, typ, cnt = struct.unpack(e + "HHQ", ent[:12])
            val = ent[12:20]
            inline = 8
        else:
            tag, typ, cnt = struct.unpack(e + "HHI", ent[:8])
            val = ent[8:12]
            inline = 4
        if typ not in _TYPES:
            continue
        fmt, size = _TYPES[typ]
        nbytes = size * cnt
        if nbytes > len(buf):               # a count that runs past the file: ignore the tag
            continue
        if nbytes > inline:
            o = struct.unpack(e + ("Q" if big else "I"), val[:8 if big else 4])[0]
            raw = buf[o:o + nbytes]
            if len(raw) < nbytes:           # value offset past end of file: ignore the tag
                continue
        else:
            raw = val[:nbytes]
        if typ == 2:
            tags[tag] = raw.rstrip(b"\0").decode("latin-1")
        else:
            tags[tag] = list(struct.unpack(e + fmt * cnt, raw))

    def _need_tag(tag, what):
        v = tags.get(tag)
        if not isinstance(v, list) or not v:
            raise RasterError("{}: the TIFF has no {}".format(os.path.basename(path), what))
        return v[0]

    width = _need_tag(256, "image width")
    height = _need_tag(257, "image height")
    if not (isinstance(width, int) and isinstance(height, int) and width > 0 and height > 0):
        raise RasterError("{}: the TIFF has a bad image size ({} x {})".format(
            os.path.basename(path), width, height))
    if width * height > max_cells:
        raise RasterError("{}: {:,} x {:,} cells is too large for the app; clip the DEM to the "
                          "study area first".format(os.path.basename(path), width, height))
    spp = _first(tags.get(277), 1)
    bps = _first(tags.get(258), 32)
    fmt_code = _first(tags.get(339), 1)
    comp = _first(tags.get(259), 1)
    pred = _first(tags.get(317), 1)
    planar = _first(tags.get(284), 1)
    if comp not in (1, 5, 8, 32946):
        raise RasterError("{}: compression {} is not supported (use none, LZW or deflate)".format(
            path, comp))
    kind = {1: "u", 2: "i", 3: "f"}.get(fmt_code)
    if kind is None:
        raise RasterError("{}: sample format {} is not supported".format(path, fmt_code))
    if not isinstance(bps, int) or bps not in (8, 16, 32, 64) or (kind == "f" and bps < 32):
        raise RasterError("{}: {}-bit samples are not supported".format(
            os.path.basename(path), bps))
    if not isinstance(spp, int) or not (1 <= spp <= 16):
        raise RasterError("{}: {} samples per pixel is not supported".format(
            os.path.basename(path), spp))
    dtype = np.dtype("{}{}{}".format(e, kind, bps // 8))
    if spp != 1 and planar != 2:
        bands_inline = spp
    else:
        bands_inline = 1
    tiled = 322 in tags
    if tiled:
        tw = _first(tags.get(322), 0)
        th = _first(tags.get(323), 0)
        offs, counts = tags.get(324), tags.get(325)
    else:
        tw = width
        # RowsPerStrip may be set larger than the image (one strip for everything); clamp it
        th = min(_first(tags.get(278), height), height)
        offs, counts = tags.get(273), tags.get(279)
    if not (isinstance(tw, int) and isinstance(th, int) and tw > 0 and th > 0):
        raise RasterError("{}: the TIFF has a bad tile or strip size".format(
            os.path.basename(path)))
    if tw * th > max_cells:
        raise RasterError("{}: a single {:,} x {:,} tile is too large for the app".format(
            os.path.basename(path), tw, th))
    across = (width + tw - 1) // tw
    down = (height + th - 1) // th
    ntiles = across * down if tiled else down
    if not (isinstance(offs, list) and isinstance(counts, list)) or \
            len(offs) < ntiles or len(counts) < ntiles:
        raise RasterError("{}: the TIFF's strip or tile table is missing or too short".format(
            os.path.basename(path)))

    def decode(i, rows, cols):
        if rows * cols * bands_inline > max_cells:
            raise RasterError("{}: a strip or tile is too large for the app".format(
                os.path.basename(path)))
        start, length = offs[i], counts[i]
        if not isinstance(start, int) or not isinstance(length, int) or start < 0 or length < 0:
            raise RasterError("{}: the TIFF has a bad strip or tile offset".format(
                os.path.basename(path)))
        raw = buf[start:start + length]
        need = rows * cols * bands_inline * dtype.itemsize
        if comp in (8, 32946):
            raw = _inflate(raw, need)
        elif comp == 5:
            raw = _lzw_decode(raw, need)
        if len(raw) < need:
            # a cut-short strip or tile: padding it would read the missing ground as 0 m
            raise RasterError("{}: strip or tile {} is truncated ({:,} of {:,} bytes); the file "
                              "is incomplete, download or copy it again".format(
                                  os.path.basename(path), i, len(raw), need))
        raw = bytes(raw[:need])
        if pred == 3:
            # floating-point predictor: each row holds the samples' bytes as planes, most
            # significant first, byte-differenced along the row
            b = np.frombuffer(raw, dtype=np.uint8).reshape(rows, -1)
            b = np.cumsum(b, axis=1, dtype=np.uint8).reshape(
                rows, dtype.itemsize, cols * bands_inline)
            a = np.ascontiguousarray(b.transpose(0, 2, 1)).view(
                np.dtype(">f{}".format(dtype.itemsize)))
            a = a.reshape(rows, cols * bands_inline).astype(np.float64)
        else:
            a = np.frombuffer(raw, dtype=dtype).reshape(rows, cols * bands_inline)
            if pred == 2:
                a = np.cumsum(a.reshape(rows, cols, bands_inline), axis=1,
                              dtype=dtype).reshape(rows, -1)
            a = a.astype(np.float64)
        return a.reshape(rows, cols, bands_inline)[:, :, 0]

    z = np.empty((height, width), dtype=np.float64)
    if tiled:
        for ty in range(down):
            for tx in range(across):
                t = decode(ty * across + tx, th, tw)
                r0, c0 = ty * th, tx * tw
                r1, c1 = min(r0 + th, height), min(c0 + tw, width)
                z[r0:r1, c0:c1] = t[:r1 - r0, :c1 - c0]
    else:
        for s in range(down):
            r0 = s * th
            rows = min(th, height - r0)
            z[r0:r0 + rows] = decode(s, rows, width)
    nd = tags.get(42113)
    if nd:
        try:
            ndv = float(nd.strip())
            z[z == ndv] = np.nan
        except ValueError:
            pass
    z[~np.isfinite(z)] = np.nan
    if 34264 in tags and (33922 not in tags or 33550 not in tags):
        m = tags[34264]                             # ModelTransformation, north-up only
        if len(m) < 8 or abs(m[1]) > 1e-12 or abs(m[4]) > 1e-12:
            raise RasterError("{}: rotated GeoTIFFs are not supported".format(path))
        sx, sy = m[0], -m[5]
        tp = [0.0, 0.0, 0.0, m[3], m[7], 0.0]
    elif 33922 in tags and 33550 in tags:
        ps, tp = tags[33550], tags[33922]
        if not (isinstance(ps, list) and len(ps) >= 2 and isinstance(tp, list) and len(tp) >= 5):
            raise RasterError("{}: the TIFF's georeferencing tags are malformed".format(
                os.path.basename(path)))
        sx, sy = ps[0], ps[1]
    else:
        raise RasterError("{}: the TIFF has no georeferencing (not a GeoTIFF)".format(path))
    pixel_is_point = False
    epsg, units, geo = None, None, False
    if 34735 in tags:
        keys = tags[34735]
        count = keys[3] if isinstance(keys, list) and len(keys) >= 4 else 0
        # a short or garbled key directory is ignored (epsg/units just stay unknown), not fatal
        if isinstance(count, int) and 0 < count and len(keys) >= 4 * (count + 1):
            for k in range(1, count + 1):
                kid, loc, _cnt, v = keys[4 * k:4 * k + 4]
                if loc != 0:
                    continue
                if kid == 1025:
                    pixel_is_point = v == 2
                elif kid == 1024:
                    geo = v == 2
                elif kid == 3072 and 1024 <= v < 32767:
                    epsg = v
                elif kid == 2048 and epsg is None and 1024 <= v < 32767 and geo:
                    epsg = v
                elif kid == 3076:
                    units = {9001: "m", 9002: "ft", 9003: "ftUS"}.get(v, units)
    if geo:
        units = "deg"
    if abs(abs(sx) - abs(sy)) > 1e-6 * abs(sx):
        if geo:
            raise RasterError("{}: the DEM is in latitude/longitude degrees; reproject it to a "
                              "system in metres (for example UTM) first".format(
                                  os.path.basename(path)))
        raise RasterError("{}: cells are {:g} x {:g}; the app needs square cells".format(
            os.path.basename(path), sx, sy))
    x0 = tp[3] - tp[0] * sx
    y0 = tp[4] + tp[1] * sy
    if pixel_is_point:
        x0 -= 0.5 * sx
        y0 += 0.5 * sy
    yll = y0 - height * sy
    return Grid(z, x0, yll, sx, epsg, units, geo)


def write_geotiff(path, g, nodata=NODATA):
    """g as a float32 GeoTIFF (deflate, one strip per 64 rows) with its EPSG code, so QGIS,
    GDAL and Boann read it where it belongs."""
    z = np.where(np.isfinite(g.z), g.z, nodata).astype("<f4")
    ny, nx = z.shape
    rps = 64
    strips = [zlib.compress(z[r:r + rps].tobytes(), 6) for r in range(0, ny, rps)]
    geo = g.geographic or g.units == "deg"
    keys = [1, 1, 0, 0]
    entries = [(1024, 2 if geo else 1), (1025, 1)]
    if g.epsg:
        entries.append((2048 if geo else 3072, int(g.epsg)))
    for kid, v in entries:
        keys += [kid, 0, 1, v]
    keys[3] = len(entries)
    nd = "{:g}".format(nodata).encode() + b"\0"
    # tags: (tag, type, values); type 3 SHORT, 4 LONG, 12 DOUBLE, 2 ASCII
    tags = [(256, 4, [nx]), (257, 4, [ny]), (258, 3, [32]), (259, 3, [8]), (262, 3, [1]),
            (273, 4, [0] * len(strips)), (277, 3, [1]), (278, 4, [rps]),
            (279, 4, [len(b) for b in strips]), (284, 3, [1]), (339, 3, [3]),
            (33550, 12, [g.dx, g.dx, 0.0]),
            (33922, 12, [0.0, 0.0, 0.0, g.xll, g.yll + ny * g.dx, 0.0]),
            (34735, 3, keys), (42113, 2, nd)]
    size = {2: 1, 3: 2, 4: 4, 12: 8}
    fmt = {3: "H", 4: "I", 12: "d"}
    n = len(tags)
    ifd_len = 2 + 12 * n + 4
    extra_at = 8 + ifd_len
    blobs, layout = [], {}
    cur = extra_at
    for tag, typ, vals in tags:
        nbytes = size[typ] * len(vals)
        if nbytes > 4:
            layout[tag] = cur
            cur += nbytes + (nbytes & 1)
    data_at = cur
    offs, o = [], data_at
    for b in strips:
        offs.append(o)
        o += len(b)
    tags[5] = (273, 4, offs)
    out = bytearray(b"II*\0" + struct.pack("<I", 8) + struct.pack("<H", n))
    for tag, typ, vals in tags:
        cnt = len(vals)
        raw = vals if typ == 2 else struct.pack("<" + fmt[typ] * cnt, *vals)
        if len(raw) > 4:
            out += struct.pack("<HHII", tag, typ, cnt, layout[tag])
            blobs.append(raw + (b"\0" if len(raw) & 1 else b""))
        else:
            out += struct.pack("<HHI", tag, typ, cnt) + raw.ljust(4, b"\0")
    out += struct.pack("<I", 0)
    for b in blobs:
        out += b
    assert len(out) == data_at
    for b in strips:
        out += b
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        f.write(out)
    os.replace(tmp, path)


def read_dem(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".tif", ".tiff"):
        g = read_geotiff(path)
    elif ext in (".asc", ".txt"):
        g = read_asc(path)
    else:
        raise RasterError("{}: the DEM must be a GeoTIFF (.tif) or an ASCII grid (.asc)".format(
            os.path.basename(path)))
    if g.units is None and g.epsg:
        g.units = epsg_units(g.epsg)
    return g


UNIT_TO_M = {"m": 1.0, "ft": 0.3048, "ftUS": 1200.0 / 3937.0}


def to_metres(units):
    """Metres in one of the units (1 for metres or unknown)."""
    return UNIT_TO_M.get(units, 1.0)


def is_feet(units):
    return units in ("ft", "ftUS")


# NAD83 State Plane zones legislated in international feet (North Dakota among them); the
# rest of 2222-2289 are US survey feet
INTL_FEET = (2222, 2223, 2224, 2251, 2252, 2253, 2256, 2265, 2266, 2269, 2270, 2273, 2280, 2281,
             2282, 3361)


def epsg_units(epsg):
    """Units of common projected systems (the ones a US user brings); None when not known."""
    if epsg is None:
        return None
    if 26901 <= epsg <= 26923 or 32601 <= epsg <= 32660 or 32701 <= epsg <= 32760 \
            or 6330 <= epsg <= 6350 or epsg in (3857, 5070, 6350, 3338, 2163):
        return "m"
    if epsg in INTL_FEET:
        return "ft"
    if epsg in (3360, 3362, 3364):
        return "m"
    if 2222 <= epsg <= 2289 or 3359 <= epsg <= 3364:
        return "ftUS"
    if epsg in (4326, 4269, 4267, 6318):
        return "deg"
    return None


# ------------------------------------------------------------------ clip / resample

def clip(g, xmin, ymin, xmax, ymax):
    """The cells of g that fall inside the box (snapped outward to g's cells)."""
    c0 = max(0, int(math.floor((xmin - g.xll) / g.dx)))
    c1 = min(g.nx, int(math.ceil((xmax - g.xll) / g.dx)))
    top = g.yll + g.ny * g.dx
    r0 = max(0, int(math.floor((top - ymax) / g.dx)))
    r1 = min(g.ny, int(math.ceil((top - ymin) / g.dx)))
    if c1 - c0 < 2 or r1 - r0 < 2:
        raise RasterError("the study area holds fewer than 2 x 2 DEM cells")
    return Grid(g.z[r0:r1, c0:c1].copy(), g.xll + c0 * g.dx, top - r1 * g.dx, g.dx, g.epsg,
                g.units, g.geographic)


def resample(g, dx):
    """g on cells of size dx: block mean (ignoring nodata) when dx is a whole multiple of g's
    cell, else bilinear at the new cell centres."""
    dx = float(dx)
    if abs(dx - g.dx) < 1e-9 * dx:
        return Grid(g.z.copy(), g.xll, g.yll, g.dx, g.epsg, g.units, g.geographic)
    f = dx / g.dx
    if abs(f - round(f)) < 1e-6 and round(f) >= 2:
        k = int(round(f))
        ny, nx = g.ny // k, g.nx // k
        if ny < 2 or nx < 2:
            raise RasterError("cells of {} are too large for this study area".format(dx))
        top = g.yll + g.ny * g.dx
        b = g.z[:ny * k, :nx * k].reshape(ny, k, nx, k)
        ok = np.isfinite(b)
        cnt = ok.sum(axis=(1, 3))
        s = np.where(ok, b, 0.0).sum(axis=(1, 3))
        with np.errstate(invalid="ignore", divide="ignore"):
            z = np.where(cnt * 2 >= k * k, s / np.maximum(cnt, 1), np.nan)
        return Grid(z, g.xll, top - ny * dx, dx, g.epsg, g.units, g.geographic)
    xmin, ymin, xmax, ymax = g.bounds
    nx = int(math.floor((xmax - xmin) / dx + 1e-4))
    ny = int(math.floor((ymax - ymin) / dx + 1e-4))
    if ny < 2 or nx < 2:
        raise RasterError("cells of {} are too large for this study area".format(dx))
    top = ymax
    xc = xmin + (np.arange(nx) + 0.5) * dx
    yc = top - (np.arange(ny) + 0.5) * dx
    fc = (xc - g.xll) / g.dx - 0.5
    fr = (top - yc) / g.dx - 0.5
    c0 = np.clip(np.floor(fc).astype(int), 0, g.nx - 2)
    r0 = np.clip(np.floor(fr).astype(int), 0, g.ny - 2)
    tx = np.clip(fc - c0, 0.0, 1.0)[None, :]
    ty = np.clip(fr - r0, 0.0, 1.0)[:, None]
    R, C = r0[:, None], c0[None, :]
    z00, z01 = g.z[R, C], g.z[R, C + 1]
    z10, z11 = g.z[R + 1, C], g.z[R + 1, C + 1]
    z = (z00 * (1 - tx) * (1 - ty) + z01 * tx * (1 - ty) + z10 * (1 - tx) * ty + z11 * tx * ty)
    return Grid(z, xmin, top - ny * dx, dx, g.epsg, g.units, g.geographic)


def decimate(z, max_side):
    """z thinned (nearest) so neither side passes max_side; for pictures and the map."""
    step = max(1, int(math.ceil(max(z.shape) / float(max_side))))
    return z[::step, ::step], step


# ------------------------------------------------------------------ pictures

def hillshade(z, dx, azimuth=315.0, altitude=45.0, zfactor=1.0):
    zz = np.where(np.isfinite(z), z, np.nanmean(z) if np.isfinite(z).any() else 0.0)
    gy, gx = np.gradient(zz * zfactor, dx)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    az = math.radians(360.0 - azimuth + 90.0)
    alt = math.radians(altitude)
    hs = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    return np.clip(hs, 0, 1)


RAMPS = {
    # light to dark blue: depth
    "depth": [(0.0, (198, 233, 250)), (0.3, (107, 174, 214)), (0.6, (49, 130, 189)),
              (1.0, (8, 48, 107))],
    # yellow to red: speed and hazard
    "speed": [(0.0, (255, 245, 180)), (0.4, (254, 178, 76)), (0.7, (240, 59, 32)),
              (1.0, (128, 0, 38))],
    # red (early) to light (late): arrival
    "arrival": [(0.0, (165, 0, 38)), (0.35, (244, 109, 67)), (0.7, (254, 224, 144)),
                (1.0, (224, 243, 248))],
    "terrain": [(0.0, (60, 110, 60)), (0.35, (150, 170, 90)), (0.7, (190, 160, 110)),
                (1.0, (245, 240, 230))],
}


def colourise(v, ramp, vmin, vmax):
    """RGB uint8 of v through a ramp; NaN stays (0, 0, 0)."""
    stops = RAMPS[ramp]
    t = np.clip((v - vmin) / max(vmax - vmin, 1e-12), 0.0, 1.0)
    t = np.where(np.isfinite(t), t, 0.0)
    out = np.zeros(v.shape + (3,), dtype=np.float64)
    xs = [s[0] for s in stops]
    for ch in range(3):
        out[..., ch] = np.interp(t, xs, [s[1][ch] for s in stops])
    return out.astype(np.uint8)


def png_bytes(rgba):
    """PNG bytes of an (h, w, 4) or (h, w, 3) uint8 array."""
    a = np.ascontiguousarray(rgba, dtype=np.uint8)
    h, w, c = a.shape
    colour = {3: 2, 4: 6}[c]
    raw = b"".join(b"\0" + a[r].tobytes() for r in range(h))

    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, colour, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def terrain_png(g, max_side=1600):
    z, step = decimate(g.z, max_side)
    hs = hillshade(z, g.dx * step, zfactor=1.0)
    fin = np.isfinite(z)
    if fin.any():
        lo, hi = np.nanpercentile(z, 2), np.nanpercentile(z, 98)
    else:
        lo, hi = 0.0, 1.0
    rgb = colourise(z, "terrain", lo, hi).astype(np.float64)
    rgb = rgb * (0.45 + 0.55 * hs[..., None])
    rgba = np.zeros(z.shape + (4,), dtype=np.uint8)
    rgba[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    rgba[..., 3] = np.where(fin, 255, 0)
    return png_bytes(rgba)


def layer_png(v, ramp, vmin, vmax, threshold=None, max_side=1600):
    """A result grid as a see-through PNG: cells under threshold (or NaN) are clear."""
    v, _step = decimate(v, max_side)
    rgba = np.zeros(v.shape + (4,), dtype=np.uint8)
    rgba[..., :3] = colourise(v, ramp, vmin, vmax)
    show = np.isfinite(v)
    if threshold is not None:
        show &= v >= threshold
    rgba[..., 3] = np.where(show, 220, 0)
    return png_bytes(rgba)


# ------------------------------------------------------------------ reframing outputs

def scale_grid(g, k, zk=1.0):
    """g with its coordinates times k and its heights times zk (feet to metres and back)."""
    return Grid(g.z * zk, g.xll * k, g.yll * k, g.dx * k, g.epsg, g.units, g.geographic)


def patch_geotiff_frame(path, k):
    """Divide a GeoTIFF's pixel size and tie point by k in place (a model run in metres put
    back on a DEM's feet). Only the first image's ModelPixelScale / ModelTiepoint change."""
    with open(path, "r+b") as f:
        head = f.read(16)
        e = "<" if head[:2] == b"II" else ">"
        big = struct.unpack(e + "H", head[2:4])[0] == 43
        off = struct.unpack(e + "Q", head[8:16])[0] if big else struct.unpack(e + "I", head[4:8])[0]
        f.seek(off)
        n = struct.unpack(e + ("Q" if big else "H"), f.read(8 if big else 2))[0]
        esize = 20 if big else 12
        entries = f.read(n * esize)
        done = set()
        for i in range(n):
            ent = entries[i * esize:(i + 1) * esize]
            if big:
                tag, typ, cnt = struct.unpack(e + "HHQ", ent[:12])
                where = struct.unpack(e + "Q", ent[12:20])[0]
            else:
                tag, typ, cnt = struct.unpack(e + "HHI", ent[:8])
                where = struct.unpack(e + "I", ent[8:12])[0]
            if tag not in (33550, 33922) or typ != 12:
                continue
            f.seek(where)
            vals = list(struct.unpack(e + "d" * cnt, f.read(8 * cnt)))
            if tag == 33550:
                vals[0] /= k
                vals[1] /= k
            else:
                for j in range(0, cnt, 6):
                    vals[j + 3] /= k
                    vals[j + 4] /= k
            f.seek(where)
            f.write(struct.pack(e + "d" * cnt, *vals))
            done.add(tag)
    return done == {33550, 33922}


def reframe_asc(path, k):
    """An ESRI ASCII grid's corner and cell size divided by k (values unchanged)."""
    with open(path) as f:
        lines = f.readlines()
    for i in range(min(6, len(lines))):
        p = lines[i].split()
        if len(p) == 2 and p[0].lower() in ("xllcorner", "yllcorner", "xllcenter", "yllcenter",
                                            "cellsize"):
            lines[i] = "{} {:.6f}\n".format(p[0], float(p[1]) / k)
    with open(path + ".tmp", "w") as f:
        f.writelines(lines)
    os.replace(path + ".tmp", path)


def reframe_geojson(path, k):
    import json

    def walk(c):
        if isinstance(c, list) and c and isinstance(c[0], (int, float)):
            return [round(c[0] / k, 3), round(c[1] / k, 3)] + list(c[2:])
        if isinstance(c, list):
            return [walk(x) for x in c]
        return c

    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    for ft in d.get("features", []):
        geom = ft.get("geometry") or {}
        if "coordinates" in geom:
            geom["coordinates"] = walk(geom["coordinates"])
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(d, f)
    os.replace(path + ".tmp", path)
