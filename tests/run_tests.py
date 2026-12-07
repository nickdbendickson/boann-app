"""The app's tests: python tests/run_tests.py [name-filter]

The engine test runs Boann (CPU) on a small valley and skips, saying so, when Boann is not
found (install it, or set BOANN_HOME to a clone of the boann repo).
"""
import http.client
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from boann_app import checks, engine, raster, results  # noqa: E402
from boann_app.study import Study, StudyError, breach_series  # noqa: E402

DATA = os.path.join(HERE, "data")


def valley(folder, ny=150, nx=240, dx=4.0):
    """A small valley DEM (ASCII + .prj, UTM 14N) running west to east; returns its path and the
    channel's (x, y) near the west end."""
    yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
    centre = ny / 2 + 0.15 * ny * np.sin(xx / nx * 2.2 * np.pi)
    across = np.abs(yy - centre) * dx
    z = 400 + 0.004 * (nx - xx) * dx + 0.03 * across + 2.0 * np.tanh(across / 40.0)
    g = raster.Grid(z, 600000.0, 5200000.0, dx)
    p = os.path.join(folder, "valley.asc")
    raster.write_asc(p, g)
    with open(os.path.join(folder, "valley.prj"), "w") as f:
        f.write('PROJCS["NAD83 / UTM zone 14N",GEOGCS["NAD83"],UNIT["metre",1],'
                'AUTHORITY["EPSG","26914"]]')
    r = int(round(centre[0, 4]))
    return p, (600000.0 + 4.5 * dx, 5200000.0 + ny * dx - (r + 0.5) * dx)


class RasterTests(unittest.TestCase):
    def test_geotiff_variants_match_ascii(self):
        ref = raster.read_dem(os.path.join(DATA, "small.asc"))
        for name in ("small_deflate_p3_tiled", "small_bigtiff_f64", "small_lzw_strip",
                     "small_lzw_p2_int16"):
            g = raster.read_dem(os.path.join(DATA, name + ".tif"))
            tol = 0.5 + 1e-6 if "int16" in name else 1e-3      # GDAL rounded to whole numbers
            self.assertEqual(g.z.shape, ref.z.shape, name)
            self.assertTrue(np.isnan(g.z[3, 4]), name)
            self.assertLessEqual(np.nanmax(np.abs(g.z - ref.z)), tol, name)
            self.assertEqual((g.xll, g.yll, g.dx), (500000.0, 5200000.0, 2.0), name)
            self.assertEqual((g.epsg, g.units), (26914, "m"), name)

    def test_units_found(self):
        self.assertEqual(raster.read_dem(os.path.join(DATA, "small_feet.tif")).units, "ft")
        self.assertRaisesRegex(raster.RasterError, "degrees", raster.read_dem, os.path.join(DATA, "small_geographic.tif"))

    def test_resample_block_and_bilinear(self):
        z = np.arange(16.0).reshape(4, 4)
        g = raster.Grid(z, 0, 0, 1.0)
        b = raster.resample(g, 2.0)
        self.assertEqual(b.z.tolist(), [[2.5, 4.5], [10.5, 12.5]])
        c = raster.resample(g, 1.5)
        self.assertEqual(c.z.shape, (2, 2))
        self.assertTrue(np.isfinite(c.z).all())

    def test_clip(self):
        g = raster.Grid(np.zeros((10, 10)), 0, 0, 1.0)
        c = raster.clip(g, 2.5, 3.0, 6.2, 8.0)
        self.assertEqual((c.nx, c.ny, c.xll, c.yll), (5, 5, 2.0, 3.0))

    def test_png(self):
        b = raster.terrain_png(raster.read_dem(os.path.join(DATA, "small.asc")))
        self.assertTrue(b.startswith(b"\x89PNG"))


class StudyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.dem, self.src = valley(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def study(self, **kw):
        s = Study(os.path.join(self.tmp, "s"))
        cfg = {"dem": self.dem, "hours": 1.0,
               "inflows": [{"name": "breach", "x": self.src[0], "y": self.src[1],
                            "series": breach_series(80, 0.25, 1.0)}]}
        cfg.update(kw)
        s.update(cfg)
        return s

    def test_breach_series(self):
        s = breach_series(100, 0.5, 4)
        self.assertEqual(s[1], [0.5, 100.0])
        self.assertEqual(s[-1][1], 0.0)
        self.assertRaises(StudyError, breach_series, 100, 2, 1)

    def test_checks_pass_and_block(self):
        f, summary = checks.run_checks(self.study())
        self.assertFalse(checks.blocking(f), f)
        self.assertEqual(summary["cell"], 4.0)
        f, _ = checks.run_checks(self.study(inflows=[]))
        self.assertTrue(any("nothing puts water" in t for t in checks.blocking(f)))
        f, _ = checks.run_checks(self.study(inflows=[{"name": "q", "x": 1, "y": 1,
                                                      "series": [[0, 1], [1, 1]]}]))
        self.assertTrue(any("outside the study area" in t for t in checks.blocking(f)))
        f, _ = checks.run_checks(self.study(roughness=0.5))
        self.assertTrue(any("Manning" in t for t in checks.blocking(f)))

    def test_feet_and_degrees_blocked(self):
        for name, word in (("small_feet.tif", "feet"), ("small_geographic.tif", "degrees")):
            s = Study(os.path.join(self.tmp, name))
            s.update({"dem": os.path.join(DATA, name), "rain": [[0, 10], [1, 10]]})
            f, _ = checks.run_checks(s)
            self.assertTrue(any(word in t for t in checks.blocking(f)), (name, f))

    def test_preset_and_cell(self):
        self.assertEqual(self.study(preset="screen").cell, 10.0)
        self.assertEqual(self.study(preset="final").solver, "fv")
        self.assertEqual(self.study(preset="final", solver="acc").solver, "acc")
        self.assertEqual(self.study(cell=2.0).cell, 4.0)      # never finer than the DEM

    def test_model_files(self):
        s = self.study(rain=[[0, 5], [0.5, 5]], gauges=[{"name": "a b", "x": 600400,
                                                          "y": 5200300}], edges="EW")
        case = s.write_model()
        text = open(case).read()
        self.assertIn('crs = "EPSG:26914"', text)
        self.assertIn('rain = "storm.rain"', text)
        bci = open(os.path.join(s.model, "run.bci")).read()
        self.assertIn("QVAR breach", bci)
        self.assertNotIn("\nN ", bci)
        self.assertIn("E ", bci)
        bdy = open(os.path.join(s.model, "run.bdy")).read().splitlines()
        self.assertEqual(float(bdy[4].split()[0]), 80 / 4.0)       # per unit width
        self.assertIn("a_b,", open(os.path.join(s.model, "points.csv")).read())

    def test_unknown_setting_refused(self):
        s = Study(os.path.join(self.tmp, "x"))
        self.assertRaises(StudyError, s.update, {"nope": 1})
        self.assertRaises(StudyError, s.update, {"solver": "sgc"})


def boann_found():
    try:
        engine.boann_root()
        return True
    except RuntimeError:
        return False


@unittest.skipUnless(boann_found(), "Boann not found: install it or set BOANN_HOME")
class EngineTests(unittest.TestCase):
    def test_run_and_read_results(self):
        tmp = tempfile.mkdtemp()
        old = os.environ.get("HOME")
        os.environ["HOME"] = tmp                       # keep perf.json out of the real home
        try:
            dem, src = valley(tmp)
            s = Study(os.path.join(tmp, "s"))
            s.update({"dem": dem, "hours": 0.75, "preset": "screen",
                      "inflows": [{"name": "breach", "x": src[0], "y": src[1],
                                   "series": breach_series(60, 0.2, 0.75)}],
                      "gauges": [{"name": "g1", "x": src[0] + 30, "y": src[1]}]})
            f, summary = checks.run_checks(s)
            self.assertFalse(checks.blocking(f), f)
            run = engine.Run(s.write_model(), s.solver, summary["cells"])
            t0 = time.time()
            while run.state in ("starting", "running") and time.time() - t0 < 300:
                time.sleep(0.5)
            st = run.status()
            self.assertEqual(st["state"], "done", st["log"])
            keys = [m["key"] for m in results.available(s)]
            self.assertEqual(keys, ["depth", "speed", "hazard", "arrival", "wse"])
            depth = [m for m in results.available(s) if m["key"] == "depth"][0]
            self.assertGreater(depth["peak"], 0.1)
            self.assertLess(abs(results.mass(s)["error_pct"]), 0.01)
            self.assertIn("g1", results.gauges(s)["series"])
            self.assertTrue(results.layer_png(s, "arrival").startswith(b"\x89PNG"))
            self.assertEqual(results.record(s)["crs"]["epsg"], 26914)
        finally:
            if old is not None:
                os.environ["HOME"] = old
            shutil.rmtree(tmp, ignore_errors=True)


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from http.server import ThreadingHTTPServer
        from boann_app import server
        cls.tmp = tempfile.mkdtemp()
        cls.app = server.App(cls.tmp)
        server.Handler.app = cls.app
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.httpd.server_address[1]
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def req(self, method, path, body=None, cookie=True, host=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        h = {"Host": host or "127.0.0.1:{}".format(self.port)}
        if cookie:
            h["Cookie"] = "boann_app=" + self.app.token
        if body is not None:
            body = json.dumps(body)
            h["Content-Type"] = "application/json"
        c.request(method, path, body=body, headers=h)
        r = c.getresponse()
        data = r.read()
        return r.status, (json.loads(data) if r.getheader("Content-Type", "").startswith(
            "application/json") else data), r

    def test_guards(self):
        self.assertEqual(self.req("GET", "/api/studies", cookie=False)[0], 403)
        self.assertEqual(self.req("GET", "/api/studies", host="evil.example")[0], 403)
        self.assertEqual(self.req("GET", "/", cookie=False)[0], 403)
        code, _b, r = self.req("GET", "/?t=" + self.app.token, cookie=False)
        self.assertEqual(code, 302)
        self.assertIn("SameSite=Strict", r.getheader("Set-Cookie"))
        self.assertEqual(self.req("GET", "/../server.py")[0], 404)

    def test_study_flow(self):
        code, b, _ = self.req("POST", "/api/studies", {"name": "Flow test"})
        self.assertEqual(code, 200)
        sid = b["id"]
        dem, src = valley(self.tmp)
        code, b, _ = self.req("POST", "/api/study/{}/dem".format(sid), {"path": dem})
        self.assertEqual(code, 200, b)
        self.assertEqual(b["dem"]["epsg"], 26914)
        code, b, _ = self.req("POST", "/api/study/" + sid, {"hours": 2, "preset": "screen"})
        self.assertEqual((code, b["cell"], b["solver"]), (200, 10.0, "acc"))
        code, b, _ = self.req("POST", "/api/study/" + sid, {"preset": "bogus"})
        self.assertEqual(code, 400)
        code, b, _ = self.req("GET", "/api/study/{}/checks".format(sid))
        self.assertTrue(any(f["level"] == "stop" for f in b["findings"]))
        code, b, _ = self.req("POST", "/api/study/{}/run".format(sid))
        self.assertEqual(code, 400)                     # no water yet: the run is refused
        code, b, _ = self.req("GET", "/api/study/{}/terrain.png".format(sid))
        self.assertTrue(b.startswith(b"\x89PNG"))
        self.assertEqual(self.req("GET", "/api/study/..%2Fetc")[0], 400)


if __name__ == "__main__":
    filt = sys.argv[1] if len(sys.argv) > 1 else ""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for case in (RasterTests, StudyTests, EngineTests, ServerTests):
        for t in loader.loadTestsFromTestCase(case):
            if filt in t.id():
                suite.addTest(t)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if res.wasSuccessful() else 1)
