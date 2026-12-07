"""Inputs fetched from public US services for a study area:

* a DEM from USGS 3DEP (the 3DEPElevation ImageServer's exportImage: the best lidar where it
  exists, else 1/3 arc-second), cut to a square around a point, in the NAD83 UTM zone the point
  is in, written as a GeoTIFF the study then uses like any other DEM;
* land cover from the USGS / MRLC National Land Cover Database (NLCD 2021, CONUS, 30 m, by the
  MRLC GeoServer's WCS), turned into a Manning's n grid on the model's cells with a table the
  person can edit.

Both services are public US government data. Only the area's coordinates are sent.
"""
import math
import os
import tempfile
import urllib.parse
import urllib.request

import numpy as np

from . import basemap, raster
from .version import APP_VERSION

DEM_URL = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage"
NLCD_URL = "https://www.mrlc.gov/geoserver/mrlc_download/wcs"
NLCD_COVERAGE = "mrlc_download__NLCD_2021_Land_Cover_L48"
MAX_SIDE = 4000            # pixels per request (the service allows 8000)
MAX_DEM_CELLS = 50_000_000
AGENT = {"User-Agent": "boann-app/" + APP_VERSION}

# NLCD class -> (name, Manning's n). Typical starting values for 2-D overland flow; the person
# can change any of them for a study.
NLCD = {
    11: ("Open water", 0.035), 12: ("Perennial ice/snow", 0.03),
    21: ("Developed, open space", 0.04), 22: ("Developed, low intensity", 0.08),
    23: ("Developed, medium intensity", 0.12), 24: ("Developed, high intensity", 0.15),
    31: ("Barren land", 0.03), 41: ("Deciduous forest", 0.12), 42: ("Evergreen forest", 0.12),
    43: ("Mixed forest", 0.12), 51: ("Dwarf scrub", 0.05), 52: ("Shrub/scrub", 0.08),
    71: ("Grassland/herbaceous", 0.045), 72: ("Sedge/herbaceous", 0.045),
    81: ("Pasture/hay", 0.045), 82: ("Cultivated crops", 0.04),
    90: ("Woody wetlands", 0.10), 95: ("Emergent herbaceous wetlands", 0.07),
}


class FetchError(ValueError):
    pass


def _get(url, params, timeout=120):
    full = url + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(full, headers=AGENT)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read(1 << 30)
            ctype = r.headers.get("Content-Type", "")
    except OSError as e:
        raise FetchError("could not reach {} ({}); check the internet connection".format(
            urllib.parse.urlsplit(url).netloc, e))
    if not data.startswith((b"II*\0", b"MM\0*")):
        text = data[:300].decode("utf-8", "replace")
        raise FetchError("{} did not send a GeoTIFF ({}): {}".format(
            urllib.parse.urlsplit(url).netloc, ctype, text))
    return data


def _tif(data):
    fd, tmp = tempfile.mkstemp(suffix=".tif")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        return raster.read_geotiff(tmp)
    finally:
        os.remove(tmp)


def utm_epsg(lon, lat):
    """NAD83 / UTM (269zz) for zones 1-23 (North America), else WGS 84 / UTM."""
    zone = int(math.floor((lon + 180.0) / 6.0)) + 1
    zone = max(1, min(60, zone))
    if lat >= 0 and zone <= 23:
        return 26900 + zone
    return (32600 if lat >= 0 else 32700) + zone


def dem_3dep(lon, lat, size_km, cell_m, out_path, say=None):
    """A size_km x size_km DEM centred on (lon, lat), cell_m cells, from USGS 3DEP; written to
    out_path (GeoTIFF). Returns the Grid."""
    lon, lat, size_km, cell_m = float(lon), float(lat), float(size_km), float(cell_m)
    if not (-180 <= lon <= 180 and -90 <= lat <= 90):
        raise FetchError("latitude and longitude are out of range")
    if not (0.1 <= size_km <= 200):
        raise FetchError("the area should be 0.1 to 200 km across")
    if cell_m < 1.0:
        raise FetchError("3DEP's finest cells are 1 m")
    n = int(math.ceil(size_km * 1000.0 / cell_m))
    if n * n > MAX_DEM_CELLS:
        raise FetchError("{0:,} x {0:,} cells is too many; use larger cells or a smaller area "
                         "(at most about {1:,.0f} km across at {2:g} m)".format(
                             n, math.sqrt(MAX_DEM_CELLS) * cell_m / 1000.0, cell_m))
    epsg = utm_epsg(lon, lat)
    proj = basemap.from_epsg(epsg)
    cx, cy = proj.forward(lon, lat)
    half = n * cell_m / 2.0
    x0 = math.floor((cx - half) / cell_m) * cell_m
    ytop = math.floor((cy + half) / cell_m) * cell_m
    z = np.full((n, n), np.nan)
    tiles = [(r, c) for r in range(0, n, MAX_SIDE) for c in range(0, n, MAX_SIDE)]
    for k, (r, c) in enumerate(tiles):
        h, w = min(MAX_SIDE, n - r), min(MAX_SIDE, n - c)
        bx0 = x0 + c * cell_m
        by1 = ytop - r * cell_m
        box = (bx0, by1 - h * cell_m, bx0 + w * cell_m, by1)
        if say:
            say("Downloading DEM part {} of {}".format(k + 1, len(tiles)))
        data = _get(DEM_URL, {
            "bbox": ",".join("{:.3f}".format(v) for v in box), "bboxSR": epsg, "imageSR": epsg,
            "size": "{},{}".format(w, h), "format": "tiff", "pixelType": "F32",
            "noData": "-999999", "noDataInterpretation": "esriNoDataMatchAny",
            "interpolation": "RSP_BilinearInterpolation", "f": "image"})
        g = _tif(data)
        part = g.z
        if part.shape != (h, w):
            raise FetchError("3DEP sent {} cells, not the {} asked for".format(part.shape, (h, w)))
        part = np.where(part < -1000, np.nan, part)
        z[r:r + h, c:c + w] = part
    if not np.isfinite(z).any():
        raise FetchError("3DEP has no elevation data there")
    g = raster.Grid(z, x0, ytop - n * cell_m, cell_m, epsg, "m", False)
    raster.write_geotiff(out_path, g)
    return g


# ------------------------------------------------------------------ land cover

def _cell_lonlat(g, proj, step=1):
    """lon, lat of g's cell centres (every step-th cell), as 2-D arrays."""
    xs = g.xll + (np.arange(0, g.nx, step) + 0.5) * g.dx
    ys = g.yll + g.ny * g.dx - (np.arange(0, g.ny, step) + 0.5) * g.dx
    X, Y = np.meshgrid(xs, ys)
    lon, lat = proj.inverse(X, Y)
    return np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)


def nlcd_classes(g, epsg, wkt=None, unit_m=1.0):
    """NLCD class of every cell of g (g in its own coordinates; unit_m metres per unit), as a
    uint8 array (0 = no data)."""
    proj = basemap.projection_for(epsg, wkt)
    if proj is None:
        raise FetchError("land cover needs the DEM's coordinate system (EPSG code or .prj)")
    alb = basemap.from_epsg(5070)
    # project in blocks of rows: the whole grid at once can be large
    out = np.zeros((g.ny, g.nx), dtype=np.uint8)
    corners_lon, corners_lat = [], []
    for x in (g.xll, g.xll + g.nx * g.dx):
        for y in (g.yll, g.yll + g.ny * g.dx):
            lo, la = proj.inverse(x, y)
            corners_lon.append(lo)
            corners_lat.append(la)
    ax, ay = alb.forward(np.array(corners_lon), np.array(corners_lat))
    pad = 120.0
    bx0, bx1 = float(np.min(ax)) - pad, float(np.max(ax)) + pad
    by0, by1 = float(np.min(ay)) - pad, float(np.max(ay)) + pad
    if not (-2493045 <= bx0 and bx1 <= 2342655 and 177285 <= by0 and by1 <= 3310005):
        raise FetchError("NLCD land cover is only available inside the lower 48 states")
    if (bx1 - bx0) * (by1 - by0) / 900.0 > 60e6:
        raise FetchError("the area is too large for a land-cover download")
    data = _get_wcs(bx0, by0, bx1, by1)
    lc = _tif(data)
    top = lc.yll + lc.ny * lc.dx
    rows = max(1, 2_000_000 // max(g.nx, 1))
    for r0 in range(0, g.ny, rows):
        r1 = min(g.ny, r0 + rows)
        sub = raster.Grid(np.zeros((r1 - r0, g.nx)), g.xll, g.yll + (g.ny - r1) * g.dx, g.dx)
        lon, lat = _cell_lonlat(sub, proj)
        X, Y = alb.forward(lon, lat)
        X, Y = np.asarray(X), np.asarray(Y)
        c = np.floor((X - lc.xll) / lc.dx).astype(int)
        r = np.floor((top - Y) / lc.dx).astype(int)
        ok = (c >= 0) & (c < lc.nx) & (r >= 0) & (r < lc.ny)
        v = np.zeros(X.shape)
        v[ok] = lc.z[r[ok], c[ok]]
        out[r0:r1] = np.where(np.isfinite(v), v, 0).astype(np.uint8)
    return out


def _get_wcs(x0, y0, x1, y1):
    # WCS 2.0 wants the subset parameter twice, so build the query by hand
    q = [("service", "WCS"), ("version", "2.0.1"), ("request", "GetCoverage"),
         ("coverageId", NLCD_COVERAGE), ("format", "image/geotiff"),
         ("subset", "X({:.0f},{:.0f})".format(x0, x1)),
         ("subset", "Y({:.0f},{:.0f})".format(y0, y1))]
    url = NLCD_URL + "?" + urllib.parse.urlencode(q)
    req = urllib.request.Request(url, headers=AGENT)
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            data = r.read(1 << 30)
    except OSError as e:
        raise FetchError("could not reach the land-cover service www.mrlc.gov ({}); check the "
                         "internet connection".format(e))
    if not data.startswith((b"II*\0", b"MM\0*")):
        raise FetchError("the land-cover service did not send a GeoTIFF: {}".format(
            data[:300].decode("utf-8", "replace")))
    return data


def n_grid(classes, table, default_n):
    """Manning's n for each cell from its class (table: {class: n}); default_n where the class
    is missing or not in the table."""
    lut = np.full(256, float(default_n))
    for k, v in table.items():
        lut[int(k)] = float(v)
    return lut[classes]


def default_table():
    return {str(k): v[1] for k, v in NLCD.items()}
