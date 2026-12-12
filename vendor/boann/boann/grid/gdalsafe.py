"""GDAL calls that behave the same whether GDAL's Python exceptions are switched on or off.

`gdal.UseExceptions()` is process-wide in the GDAL bindings QGIS ships: a plugin that calls it
at import time changes GDAL for its host and every other plugin (code written for the default mode
checks `if ds is None` and then meets an exception instead). BoannGrid therefore never changes the
mode; it calls GDAL through these helpers (BoannGrid's own copy, so Boann imports nothing from
outside its package), which raise
RuntimeError - the exception type GDAL's exception mode raises - with GDAL's own message when
GDAL returns nothing, so `except RuntimeError` handlers work in both modes.

osgeo is imported only when a helper is called (Boann stays importable without GDAL).
"""


def last_error(gdal=None):
    """GDAL's last error message, '' when there is none (never raises)."""
    try:
        if gdal is None:
            from osgeo import gdal
        return (gdal.GetLastErrorMsg() or "").strip()
    except Exception:                                            # noqa
        return ""


def checked(result, what, gdal=None):
    """`result` of a GDAL call (Open, Warp, Translate, BuildVRT, Create, ...); RuntimeError
    "<what> failed: <GDAL message>" when it is None."""
    if result is None:
        msg = last_error(gdal)
        raise RuntimeError("{} failed{}".format(what, ": " + msg if msg else ""))
    return result


def _failed(what, gdal, msg=""):
    msg = (msg or "").strip() or last_error(gdal)
    return RuntimeError("{} failed{}".format(what, ": " + msg if msg else ""))


# GDAL's utility functions (gdal.Warp and the like) report failure by returning None. When one
# recovers from a failure along the way (a broken mask sidecar, say), exception mode clears it on
# success, while the default mode leaves it in GDAL's error state; `call` ignores that state for
# them, as exception mode does.
_UTILITIES = frozenset((
    "Info", "VectorInfo", "MultiDimInfo", "Translate", "Warp", "VectorTranslate", "DEMProcessing",
    "Nearblack", "Grid", "Rasterize", "Footprint", "BuildVRT", "TileIndex", "MultiDimTranslate"))


def _utility(fn):
    return (getattr(fn, "__module__", None) == "osgeo.gdal"
            and getattr(fn, "__name__", None) in _UTILITIES)


def call(what, fn, *args, **kw):
    """fn(*args, **kw): a GDAL / OGR / OSR call that returns a dataset, a geometry, an array, a
    flag or an error code (Warp, Create, ReadAsArray, WriteArray, SetGeoTransform, ImportFromWkt,
    Transform, Intersects, ...). The same in both modes: RuntimeError "<what> failed: <GDAL
    message>" when the call raises (exception mode), or returns None or a non-zero error code
    (CE_None and OGRERR_NONE are 0), or leaves a failure in GDAL's error state, as exception mode
    raises then (not for gdal.Warp and GDAL's other utility functions: exception mode clears a
    failure they recovered from). What a failed call returned is let go of before the error is
    raised, so a dataset it opened is closed. Boann 14.1.0."""
    from osgeo import gdal
    gdal.ErrorReset()
    try:
        r = fn(*args, **kw)
    except RuntimeError as e:
        raise _failed(what, gdal, str(e)) from None
    if r is None or (type(r) is int and r != 0) or (
            not _utility(fn) and gdal.GetLastErrorType() >= gdal.CE_Failure):
        err = _failed(what, gdal)
        r = None                    # close it now; the raised error's traceback keeps this frame
        raise err
    return r


def features(layer, what):
    """The features of an OGR layer, from its first; RuntimeError "<what> failed: ..." when one
    cannot be read, in both modes. In the default mode GDAL 3.8 gives the features of a cut-short
    shapefile with no geometry: the read error is only printed and left in its error state."""
    from osgeo import gdal
    layer.ResetReading()
    while True:
        gdal.ErrorReset()
        try:
            f = layer.GetNextFeature()
        except RuntimeError as e:
            raise _failed(what, gdal, str(e)) from None
        if gdal.GetLastErrorType() >= gdal.CE_Failure:
            raise _failed(what, gdal)
        if f is None:
            return
        yield f


def create(driver, path, *args, **kw):
    """driver.Create(path, ...), or RuntimeError "creating <path> failed: ...". Create replaces
    a file already at `path`; when that file is a GeoTIFF cut short (by a full disk, say), GDAL
    3.8 instead raises, with no message, in exception mode, and in the default mode gives a
    dataset with a failure in its error state. Then the file is removed and Create tried once
    more, as it is replaced in the default mode. No dataset of the first try is open at the
    removal (Windows cannot remove an open file). `path` may be path-like."""
    import os
    path = os.fspath(path)                  # GDAL before 3.8 takes only str
    what = "creating {}".format(path)
    first = None
    try:
        return call(what, driver.Create, path, *args, **kw)
    except RuntimeError as e:
        if not os.path.isfile(path):
            raise
        first = str(e)                      # the message only: the error holds call's frame
    try:
        os.remove(path)
    except OSError:
        raise RuntimeError(first) from None
    return call(what, driver.Create, path, *args, **kw)


def band(ds, path, i=1):
    """ds.GetRasterBand(i), or RuntimeError naming `path`. A file GDAL opens with no bands (a
    GeoPackage or netCDF of several rasters) gives None in both modes, with no GDAL error."""
    b = ds.GetRasterBand(i) if ds.RasterCount >= i else None
    if b is None:
        subs = [s[0] for s in (ds.GetSubDatasets() or [])]
        raise RuntimeError("reading {} failed: it has no raster band {}{}".format(
            path, i, "; give one of its rasters instead: " + ", ".join(subs[:4]) if subs else ""))
    return b


def close(ds, what):
    """Close a dataset that was written to, RuntimeError "<what> failed: ..." when its final
    flush fails (a full disk), in both modes. GDAL 3.8+: Dataset.Close, which can also report the
    failure only in GDAL's error state, and closes the dataset either way; before 3.8 (no Close),
    FlushCache, which leaves the failure there, and the dataset closes when Python drops it.
    Drop band references first."""
    from osgeo import gdal
    gdal.ErrorReset()
    try:
        if hasattr(ds, "Close"):
            err = ds.Close()
        else:
            ds.FlushCache()
            err = 0
    except RuntimeError as e:
        # GDAL 3.8 to 3.10: Close freed the dataset, then raised before the wrapper let go of it,
        # so dropping the wrapper would free it again (a crash). Let go of it here.
        if hasattr(ds, "Close") and getattr(ds, "this", None) is not None:
            ds.thisown = 0
            ds.this = None
        raise RuntimeError("{} failed: {}".format(what, e)) from None
    if err or gdal.GetLastErrorType() >= gdal.CE_Failure:
        msg = last_error(gdal)
        raise RuntimeError("{} failed{}".format(what, ": " + msg if msg else ""))


def reads_back(path, expected, what, i=1):
    """After close: RuntimeError "<what> failed: ..." unless band i of `path` reads back equal to
    `expected`, the array written (NaN equal to NaN). GDAL can lose a write error: with GDAL 3.8,
    a disk that fills while the last compressed tiles are flushed leaves the file cut short and
    unreadable, while Close reports success and GDAL's error state is empty."""
    import numpy as np
    import os
    path = os.fspath(path)
    try:
        ds = open_raster(path)              # held while its band is read
        got = call(what, band(ds, path, i).ReadAsArray)
    except RuntimeError as e:
        raise RuntimeError("{} failed: the file does not read back ({})".format(what, e)) from None
    ds = None
    exp = np.asarray(expected)
    if got.shape != exp.shape or not np.array_equal(got, exp, equal_nan=exp.dtype.kind == "f"):
        raise RuntimeError("{} failed: the file does not read back as written".format(what))


def abandon(ds):
    """Close a dataset whose writing has already failed, quietly: the error being raised is the
    one to report. GDAL 3.8+ closes it now and lets go of the file; otherwise Python would close
    it when it drops the dataset, and in exception mode print a second error as it does. Before
    3.8 it is closed when Python drops it, so the caller drops it too. Never raises; drop band
    references first."""
    try:
        close(ds, "closing")
    except Exception:                                            # noqa
        pass


def open_raster(path, update=False):
    """gdal.Open(path) (read-only, or update), or RuntimeError naming the file. `path` may be
    path-like (GDAL before 3.8 takes only str)."""
    import os
    from osgeo import gdal
    path = os.fspath(path)
    mode = gdal.GA_Update if update else gdal.GA_ReadOnly
    try:
        ds = gdal.Open(path, mode)
    except RuntimeError as e:                    # exception mode: add the file name
        raise RuntimeError("GDAL cannot open {}: {}".format(path, e)) from None
    return checked(ds, "GDAL cannot open {} - opening".format(path), gdal)


def open_vector(path, update=False):
    """ogr.Open(path), or RuntimeError naming the file. `path` may be path-like."""
    import os
    from osgeo import ogr
    path = os.fspath(path)
    try:
        ds = ogr.Open(path, 1 if update else 0)
    except RuntimeError as e:
        raise RuntimeError("OGR cannot open {}: {}".format(path, e)) from None
    if ds is None:
        raise RuntimeError("OGR cannot open {}{}".format(path, ": " + last_error() if last_error() else ""))
    return ds
