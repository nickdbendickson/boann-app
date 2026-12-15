"""A basemap under the flood: USGS The National Map tiles (topographic or aerial imagery, public
domain), placed in the DEM's own coordinate system.

The map is drawn in the DEM's projected coordinates, and web tiles are in Web Mercator, so each
tile's corners are projected into the DEM's system and the page draws the tile as that
parallelogram (exact enough at tile size). Projections built in: UTM (NAD83 and WGS 84 zones),
the North Dakota State Plane zones (metres and US feet), US Albers (5070), Web Mercator, and
Transverse Mercator / Lambert conformal conic / Albers from a .prj's WKT. With pyproj installed,
any EPSG code works.

Tiles are fetched by this computer (not the page), kept in ~/.boann-app/tiles, and reused
offline.
"""
import ipaddress
import math
import os
import re
import threading
import urllib.parse
import urllib.request

import numpy as np

from .version import APP_VERSION


def _redirect_ok(url):
    """A redirect target is allowed only when it is HTTPS and not an IP literal in a private,
    loopback or link-local range (so a redirect can't be bent toward cloud metadata, localhost or
    the LAN, nor downgraded to http:/file:/ftp:)."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "https":
        return False
    host = parts.hostname or ""
    try:
        return ipaddress.ip_address(host).is_global   # an IP literal: only public addresses
    except ValueError:
        return True                                   # a name: resolved and TLS-verified on fetch


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _redirect_ok(newurl):
            return None                               # refuse: the 3xx becomes the final response
        return urllib.request.HTTPRedirectHandler.redirect_request(
            self, req, fp, code, msg, headers, newurl)


_opener = None
_opener_lock = threading.Lock()


def safe_urlopen(req, timeout=None):
    """urlopen that follows redirects only to public HTTPS hosts (see _redirect_ok)."""
    global _opener
    with _opener_lock:
        if _opener is None:
            _opener = urllib.request.build_opener(_SafeRedirect())
    return _opener.open(req, timeout=timeout)

SOURCES = {
    "topo": ("https://basemap.nationalmap.gov/arcgis/rest/services/USGSTopo/MapServer/tile/"
             "{z}/{y}/{x}", "USGS The National Map: topographic"),
    "imagery": ("https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer/"
                "tile/{z}/{y}/{x}", "USGS The National Map: imagery"),
}
MAX_ZOOM = 16
FT = 0.3048                      # North Dakota's State Plane feet are international feet

# GRS 80 (NAD83; WGS 84 differs by under a millimetre in these formulas)
A = 6378137.0
F = 1 / 298.257222101
E2 = F * (2 - F)
E = math.sqrt(E2)


class ProjectionError(ValueError):
    pass


# ------------------------------------------------------------------ projections

class TM(object):
    """Transverse Mercator (Snyder 1987, ch. 8, the USGS series)."""

    def __init__(self, lat0, lon0, k0, fe, fn, unit=1.0):
        self.lat0, self.lon0, self.k0 = np.radians(lat0), np.radians(lon0), k0
        self.fe, self.fn, self.unit = fe, fn, unit
        self.ep2 = E2 / (1 - E2)
        self.m0 = self._m(self.lat0)

    @staticmethod
    def _m(phi):
        e4, e6 = E2 * E2, E2 * E2 * E2
        return A * ((1 - E2 / 4 - 3 * e4 / 64 - 5 * e6 / 256) * phi
                    - (3 * E2 / 8 + 3 * e4 / 32 + 45 * e6 / 1024) * np.sin(2 * phi)
                    + (15 * e4 / 256 + 45 * e6 / 1024) * np.sin(4 * phi)
                    - (35 * e6 / 3072) * np.sin(6 * phi))

    def forward(self, lon, lat):
        phi, lam = np.radians(lat), np.radians(lon)
        n = A / np.sqrt(1 - E2 * np.sin(phi) ** 2)
        t = np.tan(phi) ** 2
        c = self.ep2 * np.cos(phi) ** 2
        a = (lam - self.lon0) * np.cos(phi)
        m = self._m(phi)
        x = self.k0 * n * (a + (1 - t + c) * a ** 3 / 6
                           + (5 - 18 * t + t * t + 72 * c - 58 * self.ep2) * a ** 5 / 120)
        y = self.k0 * (m - self.m0 + n * np.tan(phi) * (
            a * a / 2 + (5 - t + 9 * c + 4 * c * c) * a ** 4 / 24
            + (61 - 58 * t + t * t + 600 * c - 330 * self.ep2) * a ** 6 / 720))
        return (x + self.fe) / self.unit, (y + self.fn) / self.unit

    def inverse(self, x, y):
        x, y = x * self.unit - self.fe, y * self.unit - self.fn
        m = self.m0 + y / self.k0
        mu = m / (A * (1 - E2 / 4 - 3 * E2 * E2 / 64 - 5 * E2 ** 3 / 256))
        e1 = (1 - np.sqrt(1 - E2)) / (1 + np.sqrt(1 - E2))
        phi1 = (mu + (3 * e1 / 2 - 27 * e1 ** 3 / 32) * np.sin(2 * mu)
                + (21 * e1 ** 2 / 16 - 55 * e1 ** 4 / 32) * np.sin(4 * mu)
                + (151 * e1 ** 3 / 96) * np.sin(6 * mu) + (1097 * e1 ** 4 / 512) * np.sin(8 * mu))
        c1 = self.ep2 * np.cos(phi1) ** 2
        t1 = np.tan(phi1) ** 2
        n1 = A / np.sqrt(1 - E2 * np.sin(phi1) ** 2)
        r1 = A * (1 - E2) / (1 - E2 * np.sin(phi1) ** 2) ** 1.5
        d = x / (n1 * self.k0)
        lat = phi1 - (n1 * np.tan(phi1) / r1) * (
            d * d / 2 - (5 + 3 * t1 + 10 * c1 - 4 * c1 * c1 - 9 * self.ep2) * d ** 4 / 24
            + (61 + 90 * t1 + 298 * c1 + 45 * t1 * t1 - 252 * self.ep2 - 3 * c1 * c1) * d ** 6 / 720)
        lon = self.lon0 + (d - (1 + 2 * t1 + c1) * d ** 3 / 6
                           + (5 - 2 * c1 + 28 * t1 - 3 * c1 * c1 + 8 * self.ep2 + 24 * t1 * t1)
                           * d ** 5 / 120) / np.cos(phi1)
        return np.degrees(lon), np.degrees(lat)


def _tsfn(phi):
    s = E * np.sin(phi)
    return np.tan(np.pi / 4 - phi / 2) / ((1 - s) / (1 + s)) ** (E / 2)


def _msfn(phi):
    return np.cos(phi) / np.sqrt(1 - E2 * np.sin(phi) ** 2)


class LCC(object):
    """Lambert conformal conic, two standard parallels (Snyder 1987, ch. 15)."""

    def __init__(self, lat1, lat2, lat0, lon0, fe, fn, unit=1.0):
        p1, p2, p0 = np.radians(lat1), np.radians(lat2), np.radians(lat0)
        self.lon0 = np.radians(lon0)
        m1, m2 = _msfn(p1), _msfn(p2)
        t1, t2, t0 = _tsfn(p1), _tsfn(p2), _tsfn(p0)
        self.n = (np.log(m1) - np.log(m2)) / (np.log(t1) - np.log(t2)) if lat1 != lat2 \
            else np.sin(p1)
        self.f = m1 / (self.n * t1 ** self.n)
        self.r0 = A * self.f * t0 ** self.n
        self.fe, self.fn, self.unit = fe, fn, unit

    def forward(self, lon, lat):
        r = A * self.f * _tsfn(np.radians(lat)) ** self.n
        th = self.n * (np.radians(lon) - self.lon0)
        return ((r * np.sin(th) + self.fe) / self.unit,
                (self.r0 - r * np.cos(th) + self.fn) / self.unit)

    def inverse(self, x, y):
        x, y = x * self.unit - self.fe, self.r0 - (y * self.unit - self.fn)
        r = np.copysign(np.hypot(x, y), self.n)
        th = np.arctan2(x * np.copysign(1, self.n), y * np.copysign(1, self.n))
        t = (r / (A * self.f)) ** (1 / self.n)
        phi = np.pi / 2 - 2 * np.arctan(t)
        for _ in range(15):
            s = E * np.sin(phi)
            phi = np.pi / 2 - 2 * np.arctan(t * ((1 - s) / (1 + s)) ** (E / 2))
        return np.degrees(th / self.n + self.lon0), np.degrees(phi)


class Albers(object):
    """Albers equal-area conic (Snyder 1987, ch. 14)."""

    def __init__(self, lat1, lat2, lat0, lon0, fe, fn, unit=1.0):
        p1, p2, p0 = map(np.radians, (lat1, lat2, lat0))
        self.lon0 = np.radians(lon0)
        m1, m2 = _msfn(p1), _msfn(p2)
        q1, q2, q0 = self._q(p1), self._q(p2), self._q(p0)
        self.n = (m1 * m1 - m2 * m2) / (q2 - q1)
        self.c = m1 * m1 + self.n * q1
        self.r0 = A * np.sqrt(self.c - self.n * q0) / self.n
        self.fe, self.fn, self.unit = fe, fn, unit

    @staticmethod
    def _q(phi):
        s = np.sin(phi)
        return (1 - E2) * (s / (1 - E2 * s * s) - np.log((1 - E * s) / (1 + E * s)) / (2 * E))

    def forward(self, lon, lat):
        r = A * np.sqrt(self.c - self.n * self._q(np.radians(lat))) / self.n
        th = self.n * (np.radians(lon) - self.lon0)
        return ((r * np.sin(th) + self.fe) / self.unit,
                (self.r0 - r * np.cos(th) + self.fn) / self.unit)

    def inverse(self, x, y):
        x, y = x * self.unit - self.fe, self.r0 - (y * self.unit - self.fn)
        r = np.hypot(x, y)
        th = np.arctan2(x, y)
        q = (self.c - (r * self.n / A) ** 2) / self.n
        phi = np.arcsin(np.clip(q / 2, -1.0, 1.0))
        for _ in range(25):
            s = np.sin(phi)
            phi += ((1 - E2 * s * s) ** 2 / (2 * np.cos(phi))) * (
                q / (1 - E2) - s / (1 - E2 * s * s) + np.log((1 - E * s) / (1 + E * s)) / (2 * E))
        return np.degrees(th / self.n + self.lon0), np.degrees(phi)


class WebMercator(object):
    def forward(self, lon, lat):
        return (np.radians(lon) * 6378137.0,
                np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)) * 6378137.0)

    def inverse(self, x, y):
        return (np.degrees(x / 6378137.0),
                np.degrees(2 * np.arctan(np.exp(y / 6378137.0)) - np.pi / 2))


ND_NORTH = (48 + 44 / 60.0, 47 + 26 / 60.0, 47.0, -100.5, 600000.0, 0.0)
ND_SOUTH = (47 + 29 / 60.0, 46 + 11 / 60.0, 45 + 40 / 60.0, -100.5, 600000.0, 0.0)


def from_epsg(epsg):
    """A projection for an EPSG code, or None when it is not one this module knows."""
    if epsg is None:
        return None
    if 26901 <= epsg <= 26923 or 32601 <= epsg <= 32660:
        zone = epsg % 100
        return TM(0.0, -183.0 + 6 * zone, 0.9996, 500000.0, 0.0)
    if 32701 <= epsg <= 32760:
        return TM(0.0, -183.0 + 6 * (epsg % 100), 0.9996, 500000.0, 10000000.0)
    if epsg in (2265, 32120):
        return LCC(*ND_NORTH, unit=FT if epsg == 2265 else 1.0)
    if epsg in (2266, 32121):
        return LCC(*ND_SOUTH, unit=FT if epsg == 2266 else 1.0)
    if epsg == 5070:
        return Albers(29.5, 45.5, 23.0, -96.0, 0.0, 0.0)
    if epsg in (3857, 900913):
        return WebMercator()
    return None


def _wkt_params(wkt):
    out = {}
    for name, val in re.findall(r'PARAMETER\["([^"]+)",\s*([-0-9.eE+]+)', wkt):
        out[name.lower().replace(" ", "_")] = float(val)
    return out


def from_wkt(wkt):
    """A projection from WKT 1 (an ESRI or GDAL .prj) with TM, LCC 2SP or Albers."""
    if not wkt:
        return None
    up = wkt.upper()
    p = _wkt_params(wkt)
    m = re.findall(r'UNIT\["[^"]*",\s*([0-9.eE+-]+)', wkt)
    unit = float(m[-1]) if m else 1.0

    def g(*names, default=0.0):
        for n in names:
            if n in p:
                return p[n]
        return default

    fe = g("false_easting") * unit
    fn = g("false_northing") * unit
    lat0 = g("latitude_of_origin", "latitude_of_center", "central_parallel")
    lon0 = g("central_meridian", "longitude_of_center")
    if "TRANSVERSE_MERCATOR" in up:
        return TM(lat0, lon0, g("scale_factor", default=1.0), fe, fn, unit)
    if "LAMBERT_CONFORMAL_CONIC" in up:
        if "standard_parallel_2" in p:
            return LCC(g("standard_parallel_1"), g("standard_parallel_2"), lat0, lon0, fe, fn, unit)
        return None
    if "ALBERS" in up:
        return Albers(g("standard_parallel_1"), g("standard_parallel_2"), lat0, lon0, fe, fn,
                      unit)
    return None


class _PyProj(object):
    def __init__(self, epsg):
        from pyproj import Transformer          # optional
        self.fwd = Transformer.from_crs(4326, epsg, always_xy=True)
        self.inv = Transformer.from_crs(epsg, 4326, always_xy=True)

    def forward(self, lon, lat):
        return self.fwd.transform(lon, lat)

    def inverse(self, x, y):
        return self.inv.transform(x, y)


def projection_for(epsg=None, wkt=None):
    p = from_epsg(epsg) or from_wkt(wkt)
    if p is None and epsg:
        try:
            p = _PyProj(epsg)
        except Exception:
            p = None
    return p


# ------------------------------------------------------------------ tiles

def _merc_tile(lon, lat, z):
    n = 2 ** z
    x = (lon + 180.0) / 360.0 * n
    lr = math.radians(max(-85.05, min(85.05, lat)))
    y = (1 - math.log(math.tan(lr) + 1 / math.cos(lr)) / math.pi) / 2 * n
    return x, y


def _tile_lonlat(x, y, z):
    n = 2 ** z
    lon = x / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
    return lon, lat


def tiles_for(proj, bounds, metres_per_pixel, unit_m=1.0, max_tiles=150):
    """The tiles covering bounds (xmin, ymin, xmax, ymax in the DEM's units) at about the given
    ground size of a screen pixel: [{z, x, y, p0, p1, p2}] with p0 / p1 / p2 the tile's top-left,
    top-right and bottom-left corners in the DEM's coordinates."""
    xmin, ymin, xmax, ymax = bounds
    corners = [proj.inverse(x, y) for x in (xmin, xmax, (xmin + xmax) / 2)
               for y in (ymin, ymax, (ymin + ymax) / 2)]
    lons = [c[0] for c in corners]
    lats = [c[1] for c in corners]
    lat_c = sum(lats) / len(lats)
    if not all(math.isfinite(v) for v in lons + lats) or abs(lat_c) > 85:
        raise ProjectionError("the map's corners do not project to the globe")
    z = int(round(math.log2(156543.03 * math.cos(math.radians(lat_c)) / max(metres_per_pixel,
                                                                               0.05))))
    z = max(3, min(MAX_ZOOM, z))
    while True:
        x0, y0 = _merc_tile(min(lons), max(lats), z)
        x1, y1 = _merc_tile(max(lons), min(lats), z)
        nx, ny = int(math.floor(x1)) - int(math.floor(x0)) + 1, int(math.floor(y1)) - int(
            math.floor(y0)) + 1
        if nx * ny <= max_tiles or z <= 3:
            break
        z -= 1
    out = []
    for ty in range(int(math.floor(y0)), int(math.floor(y1)) + 1):
        for tx in range(int(math.floor(x0)), int(math.floor(x1)) + 1):
            if not (0 <= ty < 2 ** z):
                continue
            pts = []
            for dx, dy in ((0, 0), (1, 0), (0, 1)):
                lon, lat = _tile_lonlat(tx + dx, ty + dy, z)
                pts.append(proj.forward(lon, lat))
            out.append({"z": z, "x": tx % (2 ** z), "y": ty, "p0": pts[0], "p1": pts[1],
                        "p2": pts[2]})
    return out


_fetch_lock = threading.Semaphore(6)

# the same services' export: one picture of a box, drawn by the server in the DEM's own
# coordinate system (so the app needs no image decoder and no reprojection of its own)
EXPORT = "https://basemap.nationalmap.gov/arcgis/rest/services/{}/MapServer/export"
EXPORT_SERVICE = {"topo": "USGSTopo", "imagery": "USGSImageryOnly"}
EXPORT_MAX = 4000                 # pixels a side the services draw


def png_info(data):
    """(width, height, bit depth, colour type, interlace) of PNG bytes, or None."""
    if not data or data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        return None
    import struct
    w, h, bd, ct, _cm, _fm, il = struct.unpack(">IIBBBBB", data[16:29])
    return w, h, bd, ct, il


def png_idat(data):
    """The PNG's image data (its IDAT chunks joined): a zlib stream with PNG row filters, which
    a PDF reads as is (FlateDecode with /Predictor 15)."""
    import struct
    out, i = bytearray(), 8
    while i + 8 <= len(data):
        n = struct.unpack(">I", data[i:i + 4])[0]
        tag = data[i + 4:i + 8]
        if tag == b"IDAT":
            out += data[i + 8:i + 8 + n]
        if tag == b"IEND":
            break
        i += 12 + n
    return bytes(out)


def export_image(source, bounds, width, height, epsg=None, wkt=None, timeout=60):
    """PNG bytes (8-bit RGB, not interlaced) of the basemap over bounds (xmin, ymin, xmax, ymax
    in the DEM's coordinates), width x height pixels, drawn in the DEM's coordinate system; None
    when it cannot be had (offline, outside the US, no coordinate system)."""
    import hashlib
    import json
    import urllib.parse
    if source not in EXPORT_SERVICE or not (epsg or wkt):
        return None
    width, height = int(width), int(height)
    if not (1 <= width <= EXPORT_MAX and 1 <= height <= EXPORT_MAX):
        return None
    sr = str(int(epsg)) if epsg else json.dumps({"wkt": wkt})
    q = urllib.parse.urlencode({
        "bbox": ",".join("{:.3f}".format(v) for v in bounds), "bboxSR": sr, "imageSR": sr,
        "size": "{},{}".format(width, height), "format": "png24", "transparent": "false",
        "f": "image"})
    url = EXPORT.format(EXPORT_SERVICE[source]) + "?" + q
    path = os.path.join(os.path.dirname(tile_cache()), "exports",
                        hashlib.sha256(url.encode()).hexdigest()[:32] + ".png")
    if os.path.isfile(path):
        with open(path, "rb") as f:
            data = f.read()
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "boann-app/" + APP_VERSION})
        try:
            with safe_urlopen(req, timeout=timeout) as r:
                if r.status != 200:
                    return None
                data = r.read(64 << 20)
        except (OSError, ValueError):
            return None
    info = png_info(data)
    if info is None or info[:2] != (width, height) or info[2] != 8 or info[3] != 2 or info[4]:
        return None
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".part", "wb") as f:
            f.write(data)
        os.replace(path + ".part", path)
    except OSError:
        pass
    return data


def tile_cache():
    return os.path.join(os.path.expanduser("~"), ".boann-app", "tiles")


def get_tile(source, z, x, y, timeout=12):
    """The tile's bytes (JPEG or PNG), from the cache or fetched; None when it cannot be had."""
    if source not in SOURCES or not (0 <= z <= MAX_ZOOM and 0 <= x < 2 ** z and 0 <= y < 2 ** z):
        return None
    path = os.path.join(tile_cache(), source, str(z), str(x), "{}.img".format(y))
    if os.path.isfile(path):
        with open(path, "rb") as f:
            return f.read()
    url = SOURCES[source][0].format(z=z, x=x, y=y)
    req = urllib.request.Request(url, headers={"User-Agent": "boann-app/" + APP_VERSION})
    try:
        with _fetch_lock:
            with safe_urlopen(req, timeout=timeout) as r:
                if r.status != 200:
                    return None
                data = r.read(4 << 20)
    except (OSError, ValueError):
        return None
    if not (data[:3] == b"\xff\xd8\xff" or data[:8] == b"\x89PNG\r\n\x1a\n"):
        return None
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".part", "wb") as f:
            f.write(data)
        os.replace(path + ".part", path)
    except OSError:
        pass
    return data
