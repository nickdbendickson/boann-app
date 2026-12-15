"""The app's local web server: the page in web/ and a small JSON API over study.py, checks.py,
engine.py and results.py. It listens on 127.0.0.1 only, and every API call must carry the
session cookie the opening link set (SameSite=Strict), so no other web page can drive it.
"""
import http.cookies
import json
import mimetypes
import os
import re
import secrets
import shutil
import threading
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import basemap, checks, engine, fetch, raster, report, results, watershed
from .study import PRESETS, Study, StudyError, breach_series, safe_name
from .version import APP_VERSION

WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
ID = re.compile(r"^[A-Za-z0-9_-]{1,60}$")
FILE = re.compile(r"^[A-Za-z0-9_.-]{1,120}$")
MAX_DEM_BYTES = 2 << 30          # 2 GiB: well above any 150M-cell DEM, caps a disk-fill upload


class App(object):
    def __init__(self, workspace):
        self.workspace = os.path.abspath(workspace)
        os.makedirs(self.workspace, exist_ok=True)
        self.token = secrets.token_urlsafe(24)
        self.runs = {}
        self.lock = threading.Lock()
        self._studies = {}

    def study(self, sid):
        if not ID.match(sid or ""):
            raise StudyError("bad study id")
        folder = os.path.join(self.workspace, sid)
        if not os.path.isfile(os.path.join(folder, "study.json")):
            raise LookupError("no such study")
        s = self._studies.get(sid)
        if s is None:
            s = self._studies[sid] = Study(folder)
        return s

    def list_studies(self):
        out = []
        for n in sorted(os.listdir(self.workspace)):
            p = os.path.join(self.workspace, n, "study.json")
            if ID.match(n) and os.path.isfile(p):
                try:
                    with open(p, encoding="utf-8") as f:
                        cfg = json.load(f)
                except (OSError, ValueError):
                    continue
                has = results.has_results(os.path.join(self.workspace, n, "model", "results"))
                out.append({"id": n, "name": cfg.get("name", n), "results": has,
                            "modified": os.path.getmtime(p)})
        out.sort(key=lambda s: -s["modified"])
        return out

    def new_study(self, name):
        base = safe_name(name, "study").lower()
        sid, k = base, 1
        while os.path.exists(os.path.join(self.workspace, sid)):
            k += 1
            sid = "{}-{}".format(base, k)
        s = Study(os.path.join(self.workspace, sid))
        s.cfg["name"] = str(name or sid)[:120]
        s.save()
        self._studies[sid] = s
        return sid

    def dem_info(self, s):
        if not s.cfg.get("dem"):
            return None
        try:
            g = s.source_dem()
        except (StudyError, raster.RasterError, OSError) as e:
            return {"error": str(e)}
        return {"file": os.path.basename(s.cfg["dem"]), "bounds": list(g.bounds), "dx": g.dx,
                "rows": g.ny, "cols": g.nx, "epsg": g.epsg, "units": g.units}

    def study_json(self, sid):
        s = self.study(sid)
        run = self.runs.get(sid)
        dem = self.dem_info(s)
        ok = bool(s.cfg.get("dem")) and not (dem or {}).get("error")
        return {"id": sid, "cfg": s.cfg, "dem": dem, "solver": s.solver,
                "cell": s.cell if ok else None,
                "dem_cell": s.dem_cell if ok else None,
                "subgrid_r": s.subgrid_r if ok else None,
                "presets": PRESETS, "nlcd": {str(k): v for k, v in fetch.NLCD.items()},
                "running": bool(run and run.state in ("running", "starting",
                                                                          "cancelling"))}

    def start_run(self, sid):
        with self.lock:
            for other, r in self.runs.items():
                if r.state in ("running", "starting", "cancelling"):
                    raise StudyError("a run is already going (study {}); wait or cancel it"
                                     .format(other))
            s = self.study(sid)
            findings, summary = checks.run_checks(s)
            stop = checks.blocking(findings)
            if stop:
                raise StudyError("fix these first: " + " ".join(stop))
            s.clear_results()
            case = s.write_model()
            self.runs[sid] = engine.Run(case, s.engine_solver, summary.get("cells"),
                                        on_done=lambda: _finish(s),
                                        ensemble=s.cfg.get("ensemble"))
            return self.runs[sid].status()


def _finish(s):
    """After a run: outputs back on a feet DEM's grid, then the PDF report (a report that fails
    is reported in the log, not as a failed run)."""
    s.reframe_results()
    try:
        results.write_hazard_tif(s)
    except Exception as e:
        import sys
        print("the hazard class grid could not be written: {}".format(e), file=sys.stderr)
    try:
        report.write(s)
    except Exception as e:
        import sys
        print("the report could not be written: {}".format(e), file=sys.stderr)


def _json_default(o):
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
    except ImportError:
        pass
    return str(o)


class Handler(BaseHTTPRequestHandler):
    app = None
    server_version = "BoannApp/" + APP_VERSION

    def log_message(self, fmt, *args):         # quiet
        pass

    # ------------------------------------------------------------ plumbing

    def _send(self, code, body, ctype="application/json", headers=None):
        if not isinstance(body, (bytes, bytearray)):
            body = json.dumps(body, default=_json_default).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if "Cache-Control" not in (headers or {}):
            self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; "
                         "style-src 'self' 'unsafe-inline'")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _host_ok(self):
        host = (self.headers.get("Host") or "").split(":")[0]
        return host in ("127.0.0.1", "localhost")

    def _authed(self):
        c = http.cookies.SimpleCookie(self.headers.get("Cookie") or "")
        m = c.get(self._cookie_name())
        return bool(m) and secrets.compare_digest(m.value, self.app.token)

    def _cookie_name(self):
        # cookies are shared by every port of a host: one name per app instance's port
        return "boann_app_{}".format(self.server.server_address[1])

    def _body_json(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > 5_000_000:
            raise StudyError("request too large")
        raw = self.rfile.read(n) if n else b"{}"
        try:
            return json.loads(raw.decode("utf-8") or "{}")
        except ValueError:
            raise StudyError("the request is not JSON")

    def _route(self, method):
        if not self._host_ok():
            return self._send(403, {"error": "forbidden host"})
        url = urllib.parse.urlsplit(self.path)
        path = url.path
        q = dict(urllib.parse.parse_qsl(url.query))
        if method == "GET" and not path.startswith("/api/"):
            if path == "/":
                hdr = {}
                if q.get("t") and secrets.compare_digest(q["t"], self.app.token):
                    hdr["Set-Cookie"] = ("{}={}; HttpOnly; SameSite=Strict; Path=/"
                                         .format(self._cookie_name(), self.app.token))
                    # drop the token from the address bar
                    return self._send(302, b"", "text/plain", dict(hdr, Location="/"))
                if not self._authed():
                    return self._send(403, b"Open the app from the link boann-app printed.",
                                      "text/plain")
                return self._static("index.html")
            return self._static(path.lstrip("/"))
        if not self._authed():
            return self._send(403, {"error": "not signed in; open the link boann-app printed"})
        try:
            return self._api(method, path, q)
        except LookupError as e:
            return self._send(404, {"error": str(e)})
        except (StudyError, raster.RasterError, ValueError) as e:
            return self._send(400, {"error": str(e)})
        except Exception:                       # report, keep serving
            import traceback
            traceback.print_exc()                # the detail (and any paths) goes to the terminal
            return self._send(500, {"error": "something went wrong; see the terminal running "
                                              "boann-app for the details"})

    def _static(self, rel):
        if not FILE.match(os.path.basename(rel)) or ".." in rel:
            return self._send(404, b"not found", "text/plain")
        p = os.path.join(WEB, rel)
        if not os.path.isfile(p):
            return self._send(404, b"not found", "text/plain")
        with open(p, "rb") as f:
            body = f.read()
        ctype = mimetypes.guess_type(p)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype.endswith("javascript"):
            ctype += "; charset=utf-8"
        return self._send(200, body, ctype)

    def do_GET(self):
        self._route("GET")

    def do_POST(self):
        self._route("POST")

    # ------------------------------------------------------------ the API

    def _api(self, method, path, q):
        a = self.app
        parts = [urllib.parse.unquote(p) for p in path.split("/")[2:]]
        if parts == ["info"] and method == "GET":
            d = engine.info()
            d["app"] = APP_VERSION
            d["workspace"] = a.workspace
            return self._send(200, d)
        if parts == ["breach"] and method == "POST":
            b = self._body_json()
            return self._send(200, {"series": breach_series(b.get("peak"), b.get("tp"),
                                                            b.get("duration"),
                                                            b.get("base", 0.0))})
        if len(parts) == 5 and parts[0] == "tile":
            try:
                z, x, y = int(parts[2]), int(parts[3]), int(parts[4])
            except ValueError:
                raise LookupError("no such tile")
            data = basemap.get_tile(parts[1], z, x, y)
            if data is None:
                raise LookupError("tile not available (offline?)")
            return self._send(200, data, "image/png" if data[:4] == b"\x89PNG" else "image/jpeg",
                              {"Cache-Control": "max-age=86400"})
        if parts == ["studies"]:
            if method == "GET":
                return self._send(200, a.list_studies())
            b = self._body_json()
            return self._send(200, {"id": a.new_study(b.get("name") or "New study")})
        if len(parts) < 2 or parts[0] != "study":
            raise LookupError("no such API call")
        sid, rest = parts[1], parts[2:]
        s = a.study(sid)
        if not rest:
            if method == "POST":
                if a.runs.get(sid) and a.runs[sid].state == "running":
                    raise StudyError("the study is running; cancel the run to change it")
                body = self._body_json()
                with s.lock:                        # changes from the page apply one at a time
                    s.update(body)
                    s.save()
            return self._send(200, a.study_json(sid))
        what = rest[0]
        if what == "dem" and method == "POST":
            return self._dem(s, sid)
        if what == "dem3dep" and method == "POST":
            return self._dem3dep(s, sid)
        if what == "watershed" and method == "POST":
            b = self._body_json()
            if b.get("clear"):
                with s.lock:
                    s.cfg["watershed"] = None
                    s.save()
                return self._send(200, a.study_json(sid))
            return self._send(200, self._watershed(s, sid, float(b["x"]), float(b["y"])))
        if what == "watershed.png":
            p = os.path.join(s.folder, "inputs", "watershed.npz")
            if not os.path.isfile(p):
                raise LookupError("no watershed yet")
            with np_load(p) as d:
                m = d["mask"]
            rgba = _mask_rgba(m)
            return self._send(200, raster.png_bytes(rgba), "image/png")
        if what == "mesh" and method == "POST":
            if not s.quadtree:
                raise StudyError("set the grid to quadtree first")
            with s.lock:
                s.cfg["mesh_levels"] = None       # preview rebuilds from the ground
                s.save()
            case = s.write_model()
            try:
                st = engine.mesh_preview(case)
            except RuntimeError as e:
                raise StudyError(str(e))
            p = os.path.join(s.model, "results", "run_blocks.asc")
            g = raster.read_asc(p)
            k = s.k
            st["bounds"] = [g.xll / k, g.yll / k, (g.xll + g.nx * g.dx) / k,
                            (g.yll + g.ny * g.dx) / k]
            st["tol"] = s.cfg["mesh_tol"]
            with s.lock:
                s.cfg["mesh_preview"] = st
                s.save()
            return self._send(200, a.study_json(sid))
        if what == "blocks" and method == "POST":
            if not s.quadtree:
                raise StudyError("set the grid to quadtree first")
            b = self._body_json()
            if b.get("clear"):
                s.clear_blocks()
            else:
                try:
                    row, col = int(b["row"]), int(b["col"])
                except (KeyError, TypeError, ValueError):
                    raise StudyError("give the tile's row and column")
                s.edit_block(row, col)
            return self._send(200, a.study_json(sid))
        if what == "blocks.png":
            p = os.path.join(s.model, "results", "run_blocks.asc")
            if not os.path.isfile(p):
                raise LookupError("no grid preview yet")
            stored = s.cfg.get("mesh_levels") or {}
            return self._send(200, raster.png_bytes(_blocks_rgba(
                raster.read_asc(p).z, stored.get("finest"))), "image/png")
        if what == "landcover" and method == "POST":
            classes = s.landcover_classes()
            vals, counts = _unique(classes)
            table = s.n_table()
            rows = [{"class": int(v), "name": fetch.NLCD.get(int(v), ("No data", None))[0],
                     "share": float(n) / classes.size, "n": table.get(int(v))}
                    for v, n in zip(vals, counts)]
            rows.sort(key=lambda r: -r["share"])
            return self._send(200, {"classes": rows})
        if what == "terrain.png":
            g = s.source_dem()
            return self._send(200, raster.terrain_png(g), "image/png")
        if what == "basemap":
            src = q.get("src", "topo")
            if src not in basemap.SOURCES:
                raise StudyError("unknown basemap")
            g = s.source_dem()
            proj = basemap.projection_for(g.epsg, g.wkt)
            if proj is None:
                return self._send(200, {"tiles": [], "error": "No basemap for this DEM's "
                                        "coordinate system ({}); the hillshade is shown.".format(
                                            "EPSG:{}".format(g.epsg) if g.epsg else "none given")})
            box = [float(q[k]) for k in ("x0", "y0", "x1", "y1")]
            mpp = float(q.get("mpp", 10.0))
            try:
                tiles = basemap.tiles_for(proj, box, mpp)
            except basemap.ProjectionError as e:
                return self._send(200, {"tiles": [], "error": str(e)})
            return self._send(200, {"tiles": tiles, "attribution": basemap.SOURCES[src][1],
                                    "src": src})
        if what == "checks":
            findings, summary = checks.run_checks(s)
            return self._send(200, {"findings": [{"level": l, "text": t} for l, t in findings],
                                    "summary": summary})
        if what == "run":
            if method == "POST":
                return self._send(200, a.start_run(sid))
            r = a.runs.get(sid)
            return self._send(200, r.status() if r else {"state": "idle"})
        if what == "cancel" and method == "POST":
            r = a.runs.get(sid)
            if r:
                r.cancel()
            return self._send(200, r.status() if r else {"state": "idle"})
        if what == "case.toml":
            p = os.path.join(s.model, "case.toml")
            if not os.path.isfile(p):
                case = s.write_model()
                p = case
            with open(p, "rb") as f:
                return self._send(200, f.read(), "text/plain; charset=utf-8")
        if what == "results":
            return self._send(200, {"layers": results.available(s), "mass": results.mass(s),
                                    "record": results.record(s), "files": results.files(s),
                                    "gauges": results.gauges(s), "folder": s.folder})
        if what == "report.pdf":
            out = report.write(s)
            with open(out, "rb") as f:
                return self._send(200, f.read(), "application/pdf", {
                    "Content-Disposition": 'inline; filename="{}_report.pdf"'.format(sid)})
        if what == "layer" and len(rest) == 2:
            key = rest[1].replace(".png", "")
            return self._send(200, results.layer_png(s, key), "image/png")
        if what == "value":
            return self._send(200, results.value_at(s, float(q["x"]), float(q["y"])))
        if what == "file" and len(rest) == 2 and FILE.match(rest[1]):
            p = os.path.join(results.results_dir(s), rest[1])
            if not os.path.isfile(p):
                p = os.path.join(results.results_dir(s), "ensemble", rest[1])
            if not os.path.isfile(p):
                raise LookupError("no such file")
            with open(p, "rb") as f:
                body = f.read()
            return self._send(200, body, "application/octet-stream",
                              {"Content-Disposition": 'attachment; filename="{}"'.format(rest[1])})
        raise LookupError("no such API call")

    def _dem3dep(self, s, sid):
        """A DEM downloaded from USGS 3DEP around a point ({lat, lon, size_km, cell})."""
        b = self._body_json()
        try:
            lat, lon = float(b["lat"]), float(b["lon"])
            size_km, cell = float(b.get("size_km", 5)), float(b.get("cell", 3))
        except (KeyError, TypeError, ValueError):
            raise StudyError("give the latitude, longitude, area size (km) and cell size (m)")
        inputs = os.path.join(s.folder, "inputs")
        os.makedirs(inputs, exist_ok=True)
        name = "3dep_{:.5f}_{:.5f}_{:g}km_{:g}m.tif".format(lat, lon, size_km, cell).replace(
            "-", "m")
        target = os.path.join(inputs, name)
        try:
            fetch.dem_3dep(lon, lat, size_km, cell, target)
        except fetch.FetchError as e:
            raise StudyError(str(e))
        with s.lock:                                # one writer: don't race a field edit mid-swap
            old = dict(s.cfg)
            s.update({"dem": target, "area": None, "inflows": [], "gauges": [], "watershed": None,
                      "culverts": [], "bridges": [], "structures": [],
                      "dem_source": "USGS 3DEP ({:g} m), {:.5f}, {:.5f}, {:g} km square, "
                                    "downloaded {}".format(cell, lat, lon, size_km,
                                                           time.strftime("%Y-%m-%d"))})
            try:
                s.source_dem()
            except (raster.RasterError, StudyError, OSError) as e:
                s.cfg = old
                raise StudyError(str(e))
            s.save()
        return self._send(200, self.app.study_json(sid))

    def _watershed(self, s, sid, x, y):
        g = s.source_dem()
        try:
            r = watershed.find(g, x, y, s.k)
        except watershed.WatershedError as e:
            raise StudyError(str(e))
        t = r["grid"]
        inputs = os.path.join(s.folder, "inputs")
        os.makedirs(inputs, exist_ok=True)
        import numpy as np
        np.savez_compressed(os.path.join(inputs, "watershed.npz"), mask=r["mask"])
        info = {"outlet": r["outlet"], "area_km2": round(r["area_km2"], 4), "bbox": r["bbox"],
                "touches_edge": r["touches_edge"], "bounds": list(t.bounds)}
        with s.lock:
            s.cfg["watershed"] = info
            s.save()
        out = self.app.study_json(sid)
        return out

    def _dem(self, s, sid):
        """A DEM by upload (the file's bytes, name in X-Filename) or by path ({"path": ...})."""
        ctype = self.headers.get("Content-Type") or ""
        if ctype.startswith("application/json"):
            p = self._body_json().get("path") or ""
            p = os.path.abspath(os.path.expanduser(p.strip().strip('"')))
            if not os.path.isfile(p):
                raise StudyError("no file at {}".format(p))
            target = p
        else:
            name = os.path.basename(urllib.parse.unquote(self.headers.get("X-Filename") or ""))
            stem, ext = os.path.splitext(name)
            ext = ext.lower()
            if ext not in (".tif", ".tiff", ".asc", ".prj"):
                raise StudyError("the DEM must be a .tif or .asc file")
            inputs = os.path.join(s.folder, "inputs")
            os.makedirs(inputs, exist_ok=True)
            target = os.path.join(inputs, safe_name(stem, "dem") + ext)
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_DEM_BYTES:
                raise StudyError("the DEM upload is too large ({:,} MB; the limit is {:,} MB); "
                                 "clip the DEM first".format(n >> 20, MAX_DEM_BYTES >> 20))
            with open(target + ".part", "wb") as f:
                left = n
                while left > 0:
                    chunk = self.rfile.read(min(left, 1 << 20))
                    if not chunk:
                        break
                    f.write(chunk)
                    left -= len(chunk)
            os.replace(target + ".part", target)
            if ext == ".prj":                       # a .prj beside an uploaded .asc
                return self._send(200, a_json(self.app, sid))
        with s.lock:                                # one writer: don't race a field edit mid-swap
            old = dict(s.cfg)
            s.update({"dem": target, "area": None, "inflows": [], "gauges": [], "watershed": None,
                      "culverts": [], "bridges": [], "structures": [], "dem_source": None})
            try:
                s.source_dem()                      # read (and cache) it now: refuse a bad file
            except (raster.RasterError, StudyError, OSError) as e:
                s.cfg = old
                raise StudyError(str(e))
            s.save()
        return self._send(200, self.app.study_json(sid))


def np_load(p):
    import numpy as np
    return np.load(p, allow_pickle=False)


def _unique(a):
    import numpy as np
    return np.unique(a, return_counts=True)


BLOCK_COLOURS = ((1, (0, 0, 0, 0)), (2, (253, 212, 158, 150)), (4, (239, 101, 72, 160)),
                 (8, (127, 0, 0, 170)))


def _blocks_rgba(z, finest=None):
    """The block map (cell size per tile) as colours: finest clear, 2x / 4x / 8x warmer.

    finest is the original fine cell, kept on a hand edit. The smallest size still on the
    map is wrong once every tile has been coarsened: those tiles would all draw as finest.
    """
    import numpy as np
    fin = z[np.isfinite(z)]
    if finest in (None, ""):
        finest = float(fin.min()) if fin.size else 1.0
    else:
        finest = float(finest)
    if not finest > 0:
        finest = float(fin.min()) if fin.size else 1.0
    rgba = np.zeros(z.shape + (4,), dtype=np.uint8)
    ratio = np.where(np.isfinite(z), np.round(z / finest), 0)
    for r, col in BLOCK_COLOURS:
        rgba[ratio == r] = col
    return rgba


def _mask_rgba(m):
    import numpy as np
    m, _ = raster.decimate(m, 1600)
    rgba = np.zeros(m.shape + (4,), dtype=np.uint8)
    rgba[m] = (124, 77, 255, 70)
    # outline: watershed cells beside a non-watershed cell
    p = np.pad(m, 1, constant_values=False)
    edge = m & ~(p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:])
    rgba[edge] = (98, 0, 234, 255)
    return rgba


def a_json(app, sid):
    return app.study_json(sid)


def serve(workspace, port=0, open_browser=True):
    app = App(workspace)
    Handler.app = app
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    httpd.daemon_threads = True
    url = "http://127.0.0.1:{}/?t={}".format(httpd.server_address[1], app.token)
    print("Boann app {} - studies in {}".format(APP_VERSION, app.workspace))
    print("Open: " + url)
    print("Press Ctrl+C to stop.")
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for r in app.runs.values():
            r.cancel()
        httpd.server_close()
    return 0
