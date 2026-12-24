"""The app's tests: python tests/run_tests.py [name-filter]

The engine test runs Boann (CPU) on a small valley and skips, saying so, when Boann is not
found (install it, or set BOANN_HOME to a clone of the boann repo).
"""
import http.client
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from boann_app import basemap, checks, engine, fetch, raster, report, results, watershed  # noqa: E402
from boann_app.study import (Study, StudyError, breach_series, ensemble_count,  # noqa: E402
                              ensemble_vary, rain_depth_m)

DATA = os.path.join(HERE, "data")


def valley(folder, ny=150, nx=240, dx=4.0, feet=False):
    """A small valley DEM (ASCII + .prj, UTM 14N) running west to east; returns its path and the
    channel's (x, y) near the west end. feet: the same valley with coordinates and heights in US
    survey feet (a State Plane feet .prj)."""
    yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
    centre = ny / 2 + 0.15 * ny * np.sin(xx / nx * 2.2 * np.pi)
    across = np.abs(yy - centre) * dx
    z = 400 + 0.004 * (nx - xx) * dx + 0.03 * across + 2.0 * np.tanh(across / 40.0)
    g = raster.Grid(z, 600000.0, 5200000.0, dx)
    r = int(round(centre[0, 4]))
    src = (600000.0 + 4.5 * dx, 5200000.0 + ny * dx - (r + 0.5) * dx)
    name = "valley_ft" if feet else "valley"
    if feet:
        f = 3937.0 / 1200.0
        g = raster.scale_grid(g, f, f)
        src = (src[0] * f, src[1] * f)
    p = os.path.join(folder, name + ".asc")
    raster.write_asc(p, g, fmt="%.6f")
    with open(os.path.join(folder, name + ".prj"), "w") as fh:
        if feet:
            fh.write('PROJCS["NAD83 / North Dakota South (ftUS)",GEOGCS["NAD83"],'
                     'UNIT["US survey foot",0.304800609601219],AUTHORITY["EPSG","2266"]]')
        else:
            # a complete WKT1 (as gdalsrsinfo -o wkt1 EPSG:26914 writes it): newer GDAL/PROJ (the
            # QGIS on ubuntu-latest) rejects a PROJCS with no PROJECTION ("missing CONVERSION
            # node") and the layer then has no CRS
            fh.write('PROJCS["NAD83 / UTM zone 14N",GEOGCS["NAD83",DATUM["North_American_Datum_1983",'
                     'SPHEROID["GRS 1980",6378137,298.257222101,AUTHORITY["EPSG","7019"]],'
                     'AUTHORITY["EPSG","6269"]],PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],'
                     'UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],'
                     'AUTHORITY["EPSG","4269"]],PROJECTION["Transverse_Mercator"],'
                     'PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",-99],'
                     'PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],'
                     'PARAMETER["false_northing",0],UNIT["metre",1,AUTHORITY["EPSG","9001"]],'
                     'AXIS["Easting",EAST],AXIS["Northing",NORTH],AUTHORITY["EPSG","26914"]]')
    return p, src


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

    def test_geotiff_writer_round_trip(self):
        g = raster.read_dem(os.path.join(DATA, "small.asc"))
        g.epsg = 26914
        g.z[3, 4] = np.nan
        out = os.path.join(tempfile.mkdtemp(), "w.tif")
        raster.write_geotiff(out, g)
        h = raster.read_dem(out)
        self.assertEqual((h.epsg, h.units, h.dx, h.xll, h.yll), (26914, "m", g.dx, g.xll, g.yll))
        self.assertTrue(np.isnan(h.z[3, 4]))
        self.assertLess(np.nanmax(np.abs(h.z - g.z)), 1e-3)

    def test_model_transformation_geotiff(self):
        """A GeoTIFF placed by ModelTransformation (as the NLCD service sends) reads."""
        g = raster.read_dem(os.path.join(DATA, "small.asc"))
        g.epsg = 5070
        out = os.path.join(tempfile.mkdtemp(), "w.tif")
        raster.write_geotiff(out, g)
        b = bytearray(open(out, "rb").read())
        # turn the scale / tie point tags into a ModelTransformation tag in place
        import struct
        n = struct.unpack("<H", b[8:10])[0]
        for i in range(n):
            o = 10 + 12 * i
            tag, typ, cnt, where = struct.unpack("<HHII", b[o:o + 12])
            if tag == 33550:
                b[o:o + 2] = struct.pack("<H", 1)          # hide it
            if tag == 33922:
                top = g.yll + g.ny * g.dx
                m = [g.dx, 0, 0, g.xll, 0, -g.dx, 0, top, 0, 0, 0, 0, 0, 0, 0, 1]
                b += struct.pack("<16d", *m)
                b[o:o + 12] = struct.pack("<HHII", 34264, 12, 16, len(b) - 128)
        open(out, "wb").write(bytes(b))
        h = raster.read_dem(out)
        self.assertEqual((h.dx, h.xll, h.yll), (g.dx, g.xll, g.yll))

    def test_png(self):
        b = raster.terrain_png(raster.read_dem(os.path.join(DATA, "small.asc")))
        self.assertTrue(b.startswith(b"\x89PNG"))


class RasterRobustnessTests(unittest.TestCase):
    """A malformed or hostile GeoTIFF must raise a clean RasterError (never hang, OOM, or crash
    with a raw traceback), and the custom LZW/deflate decoders must stay bounded."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        g = raster.read_dem(os.path.join(DATA, "small.asc"))
        g.epsg = 26914
        out = os.path.join(self.tmp, "valid.tif")
        raster.write_geotiff(out, g)
        with open(out, "rb") as f:
            self.valid = f.read()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _read(self, b):
        import struct  # noqa: F401  (kept local, mirroring the other raster tests)
        p = os.path.join(self.tmp, "bad.tif")
        with open(p, "wb") as f:
            f.write(bytes(b))
        return raster.read_geotiff(p)

    def _patch_tag(self, b, tag, value):
        import struct
        n = struct.unpack("<H", b[8:10])[0]
        for i in range(n):
            o = 10 + 12 * i
            t, _typ, _cnt = struct.unpack("<HHI", b[o:o + 8])
            if t == tag:
                b[o + 8:o + 12] = struct.pack("<H", value).ljust(4, b"\0")
                return
        raise AssertionError("tag {} not in the fixture".format(tag))

    def test_valid_fixture_reads(self):
        self.assertEqual(self._read(self.valid).epsg, 26914)   # the fixture itself is fine

    def test_truncated_file(self):
        self.assertRaises(raster.RasterError, self._read, self.valid[:12])

    def test_directory_offset_past_eof(self):
        import struct
        b = bytearray(self.valid)
        b[4:8] = struct.pack("<I", len(b) + 10_000)            # IFD offset past the file
        self.assertRaises(raster.RasterError, self._read, b)

    def test_image_too_large(self):
        b = bytearray(self.valid)
        self._patch_tag(b, 256, 60000)
        self._patch_tag(b, 257, 60000)                         # 3.6e9 cells > max_cells
        self.assertRaisesRegex(raster.RasterError, "too large", self._read, b)

    def test_bad_bits_per_sample(self):
        b = bytearray(self.valid)
        self._patch_tag(b, 258, 24)                            # 24-bit samples: rejected
        self.assertRaises(raster.RasterError, self._read, b)

    def test_bad_sample_format(self):
        b = bytearray(self.valid)
        self._patch_tag(b, 339, 7)                             # unknown sample format
        self.assertRaises(raster.RasterError, self._read, b)

    def test_huge_samples_per_pixel(self):
        b = bytearray(self.valid)
        self._patch_tag(b, 277, 50000)                         # absurd band count
        self.assertRaises(raster.RasterError, self._read, b)

    def test_cut_short_deflate_strip_raises(self):
        # a strip cut short (a part-downloaded DEM) used to read its missing cells as 0 m
        import struct
        b = bytearray(self.valid)
        n = struct.unpack("<H", b[8:10])[0]
        for i in range(n):
            o = 10 + 12 * i
            t, _typ, cnt = struct.unpack("<HHI", b[o:o + 8])
            if t == 279:
                self.assertEqual(cnt, 1, "the fixture should be one strip")
                full = struct.unpack("<I", b[o + 8:o + 12])[0]
                b[o + 8:o + 12] = struct.pack("<I", full // 2)
                break
        self.assertRaisesRegex(raster.RasterError, "truncated", self._read, b)

    def test_lzw_output_is_bounded(self):
        # a long run of zero bytes would decode without end; the limit must cap it
        out = raster._lzw_decode(b"\x00" * 200_000, limit=512)
        self.assertLessEqual(len(out), 512 + 8)

    def test_lzw_bad_code_raises(self):
        # a first 9-bit code of 300 (no prior entry) is invalid -> clean RasterError, not IndexError
        self.assertRaises(raster.RasterError, raster._lzw_decode, bytes([0x96, 0x00, 0x00, 0x00]))

    def test_deflate_output_is_bounded(self):
        import zlib
        bomb = zlib.compress(b"\x00" * 20_000_000)             # ~20 MB of zeros, tiny compressed
        out = raster._inflate(bomb, 1000)
        self.assertLessEqual(len(out), 1000)                   # inflate stops at the limit


class PdfTests(unittest.TestCase):
    def test_png_and_alpha_images(self):
        """A basemap PNG goes into the PDF as is (PNG predictors) and a result with alpha gets
        a soft mask."""
        import struct
        import zlib
        from boann_app.pdf import Document
        w, h = 7, 5
        rows = b"".join(b"\x00" + bytes([(r * 30 + c) % 256 for c in range(w * 3)])
                        for r in range(h))

        def chunk(tag, data):
            return (struct.pack(">I", len(data)) + tag + data
                    + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))
        png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
        self.assertEqual(basemap.png_info(png), (w, h, 8, 2, 0))
        self.assertEqual(zlib.decompress(basemap.png_idat(png)), rows)
        doc = Document()
        p = doc.page()
        p.image(png, 10, 10, 70, 50)
        p.image(np.zeros((h, w, 4), np.uint8), 10, 10, 70, 50)
        pdf = doc.bytes()
        self.assertIn(b"/Predictor 15 /Colors 3 /BitsPerComponent 8 /Columns 7", pdf)
        self.assertIn(b"/SMask", pdf)
        self.assertTrue(pdf.rstrip().endswith(b"%%EOF"))


class BasemapTests(unittest.TestCase):
    # (EPSG, x, y) of lon -100.7, lat 47.1 (NAD83), from GDAL's gdaltransform
    KNOWN = ((26914, 370999.2216, 5217678.9592), (2265, 1918687.5794, 36541.9477),
             (2266, 1918694.3318, 522787.8762), (32120, 584815.9742, 11137.9856),
             (5070, -358421.7565, 2687619.7992), (3857, -11209872.7229, 5958411.9200))

    def test_projections_match_gdal(self):
        for epsg, x, y in self.KNOWN:
            p = basemap.from_epsg(epsg)
            fx, fy = p.forward(-100.7, 47.1)
            self.assertLess(max(abs(fx - x), abs(fy - y)), 0.01, epsg)
            lon, lat = p.inverse(x, y)
            self.assertLess(max(abs(lon + 100.7), abs(lat - 47.1)), 1e-7, epsg)

    def test_wkt_projection(self):
        wkt = ('PROJCS["NAD83 / North Dakota South (ft)",GEOGCS["NAD83"],'
               'PROJECTION["Lambert_Conformal_Conic_2SP"],PARAMETER["latitude_of_origin",45.6666666666667],'
               'PARAMETER["central_meridian",-100.5],PARAMETER["standard_parallel_1",47.4833333333333],'
               'PARAMETER["standard_parallel_2",46.1833333333333],PARAMETER["false_easting",1968503.937],'
               'PARAMETER["false_northing",0],UNIT["foot",0.3048]]')
        fx, fy = basemap.from_wkt(wkt).forward(-100.7, 47.1)
        self.assertLess(max(abs(fx - 1918694.3318), abs(fy - 522787.8762)), 0.01)
        self.assertEqual(raster.wkt_info(wkt)[1], "ft")

    def test_tiles_cover_the_box(self):
        p = basemap.from_epsg(26914)
        t = basemap.tiles_for(p, (600000, 5200000, 601600, 5201000), 2.0)
        self.assertTrue(0 < len(t) <= 150)
        self.assertTrue(all(t[0]["z"] == x["z"] for x in t))
        xs = [c[0] for x in t for c in (x["p0"], x["p1"])]
        self.assertLessEqual(min(xs), 600000)
        self.assertGreaterEqual(max(xs), 601600)

    def test_feet_epsg_units(self):
        self.assertEqual(raster.epsg_units(2266), "ft")       # North Dakota: international feet
        self.assertEqual(raster.epsg_units(2232), "ftUS")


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

    def test_degrees_blocked(self):
        for name, word in (("small_geographic.tif", "degrees"),):
            s = Study(os.path.join(self.tmp, name))
            s.update({"dem": os.path.join(DATA, name), "rain": [[0, 10], [1, 10]]})
            f, _ = checks.run_checks(s)
            self.assertTrue(any(word in t for t in checks.blocking(f)), (name, f))

    def test_feet_dem_does_not_stop(self):
        """Feet DEMs are ok (scaled to metres); only geographic degrees stop the run."""
        dem, src = valley(self.tmp, feet=True)
        s = Study(os.path.join(self.tmp, "ft"))
        s.update({"dem": dem, "hours": 1.0,
                  "inflows": [{"name": "breach", "x": src[0], "y": src[1],
                               "series": breach_series(80, 0.25, 1.0)}]})
        f, _ = checks.run_checks(s)
        self.assertFalse(checks.blocking(f), f)
        self.assertTrue(any(lv == "ok" and "feet" in t for lv, t in f), f)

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
        self.assertNotIn("\nr =", text)
        self.assertNotIn("works.geojson", text)
        self.assertIn('name = "acc"', text)

    def test_study_name_control_chars_sanitized(self):
        # L1: a name pasted with \r\n or a vertical tab must not leave a control char in the
        # case.toml "# study:" comment (strict TOML parsers would then reject the app's own case).
        s = self.study(name="Fargo\r\nFlood\x0b2024")
        text = open(s.write_model()).read()
        self.assertNotIn("\r", text)
        self.assertNotIn("\x0b", text)
        self.assertIn("# study: Fargo", text)

    def test_toml_keeps_whole_numbers_integer(self):
        # L2: a genuine int is written as a TOML integer, not 1.0; floats and bools unchanged.
        from boann_app.study import _toml
        self.assertEqual(_toml(1), "1")
        self.assertEqual(_toml(np.int64(4)), "4")
        self.assertEqual(_toml(True), "true")
        self.assertEqual(_toml(1.0), "1.0")
        self.assertEqual(_toml("x"), '"x"')

    def test_malformed_feature_raises_studyerror(self):
        # L4: a value of the wrong shape is a clean StudyError (HTTP 400), not a raw 500.
        s = self.study()
        self.assertRaises(StudyError, s.update, {"inflows": [{"x": 1, "y": 2}]})  # no series
        self.assertRaises(StudyError, s.update,
                          {"breaklines": [{"name": "b", "pts": [[1, 2], [3]]}]})  # short point
        self.assertRaises(StudyError, s.update, {"gauges": "not a list"})

    def test_losses_settings_and_checks(self):
        s = self.study()
        self.assertRaises(StudyError, s.update, {"losses": {"method": "horton"}})
        self.assertRaises(StudyError, s.update, {"losses": {"method": "scs", "cn": 120}})
        self.assertRaises(StudyError, s.update, {"losses": {"method": "greenampt",
                                                            "texture": "peat"}})
        self.assertRaises(StudyError, s.update, {"losses": {"frozen": "solid"}})
        s.update({"rain": [[0, 20], [1, 20]], "losses": {"method": "scs", "cn": 80}})
        self.assertEqual(s.cfg["losses"]["cn"], 80.0)
        old = engine.losses_level
        try:
            engine.losses_level = lambda: 0
            f, _ = checks.run_checks(s)
            self.assertTrue(any("no losses" in t for t in checks.blocking(f)), f)
            engine.losses_level = lambda: 1
            f, _ = checks.run_checks(s)
            self.assertFalse(checks.blocking(f), f)
            s.update({"losses": {"method": "greenampt", "runon": True}})
            f, _ = checks.run_checks(s)
            self.assertTrue(any("13.3.0" in t for t in checks.blocking(f)), f)
            engine.losses_level = lambda: 2
            f, _ = checks.run_checks(s)
            self.assertFalse(checks.blocking(f), f)
            s.update({"losses": {"method": "scs", "runon": True}})
            f, _ = checks.run_checks(s)
            self.assertTrue(any("Green-Ampt" in t for t in checks.blocking(f)), f)
            s.update({"losses": {"method": "scs", "return_frac": 0.3}})
            f, _ = checks.run_checks(s)
            self.assertTrue(any("time it takes" in t for t in checks.blocking(f)), f)
            s.update({"losses": {"method": "none", "melt": [[0, 5], [1, 5]], "return_frac": 0.3,
                                 "return_hours": 6}})
            f, _ = checks.run_checks(s)
            self.assertTrue(any("gives back water" in t for t in checks.blocking(f)), f)
            self.assertRaises(StudyError, s.update, {"losses": {"method": "scs",
                                                                "return_frac": 1.5}})
            s.update({"losses": {"method": "none", "frozen": "limited"}})
            f, _ = checks.run_checks(s)
            self.assertTrue(any("how much water" in t for t in checks.blocking(f)), f)
            # snowmelt alone puts water in the model
            s.update({"inflows": [], "rain": None,
                      "losses": {"method": "none", "melt": [[0, 5], [10, 5]], "swe": 30}})
            f, _ = checks.run_checks(s)
            self.assertFalse(any("nothing puts water" in t for t in checks.blocking(f)), f)
            # quadtree acc/fv run losses; run-on there needs Boann 14.14.1 (level 3)
            s.update({"mesh": "quadtree"})
            f, _ = checks.run_checks(s)
            self.assertFalse(checks.blocking(f), f)
            s.update({"losses": {"method": "greenampt", "runon": True,
                                 "melt": [[0, 5], [10, 5]], "swe": 30}})
            f, _ = checks.run_checks(s)
            self.assertTrue(any("14.14.1" in t for t in checks.blocking(f)), f)
            engine.losses_level = lambda: 3
            f, _ = checks.run_checks(s)
            self.assertFalse(checks.blocking(f), f)
            self.assertTrue(any(lv == "warn" and "coarse cells" in t for lv, t in f), f)
            s.update({"mesh": "uniform"})
            f, _ = checks.run_checks(s)
            self.assertFalse(any("coarse cells" in t for _lv, t in f), f)
        finally:
            engine.losses_level = old

    def test_losses_level_reads_the_engine(self):
        """What losses_level reads out of each generation of Boann's losses.py; the copy the app
        ships runs run-on on the quadtree."""
        old = os.environ.get("BOANN_HOME")
        root = os.path.join(self.tmp, "engine")
        hydro = os.path.join(root, "boann", "hydro")
        os.makedirs(hydro)
        open(os.path.join(hydro, "cli.py"), "w").close()
        try:
            os.environ["BOANN_HOME"] = root
            self.assertEqual(engine.losses_level(), 0)
            text = ""
            for add, level in (("def scs(): pass\n", 1),
                               ("def runon_capacity(): pass\ndef set_return(): pass\n", 2),
                               ("def runon_subgrid(): pass\n", 3)):
                text += add
                with open(os.path.join(hydro, "losses.py"), "w") as f:
                    f.write(text)
                self.assertEqual(engine.losses_level(), level, text)
            os.environ["BOANN_HOME"] = engine.VENDOR
            self.assertEqual(engine.losses_level(), 3)
        finally:
            if old is None:
                os.environ.pop("BOANN_HOME", None)
            else:
                os.environ["BOANN_HOME"] = old

    def test_rain_depth(self):
        self.assertAlmostEqual(rain_depth_m([[0, 50], [1, 50], [1.01, 0]], 2), 0.05025)
        self.assertAlmostEqual(rain_depth_m([[0, 10], [4, 10]], 2), 0.02)
        self.assertEqual(rain_depth_m(None, 2), 0.0)

    def test_structures_written_and_checked(self):
        x0, y0 = self.src
        s = self.study(culverts=[{"name": "c 1", "x1": x0 + 200, "y1": y0, "x2": x0 + 220,
                                  "y2": y0, "shape": "box", "span": 2, "rise": 1.5,
                                  "barrels": 2, "blocked": 0.25, "block_method": "energy"}],
                       bridges=[{"name": "b1", "x1": x0 + 300, "y1": y0 - 40, "x2": x0 + 300,
                                 "y2": y0 + 40, "low_chord": 401.0, "deck_top": 403.0,
                                 "piers": 2}])
        case = s.write_model()
        text = open(case).read()
        self.assertIn('culverts = "culverts.txt"', text)
        self.assertIn('bridges = "bridges.txt"', text)
        cl = open(os.path.join(s.model, "culverts.txt")).read().splitlines()[1].split()
        self.assertEqual(cl[0], "c_1")
        self.assertIn("shape=box", cl)
        self.assertIn("barrels=2", cl)
        self.assertTrue(any(t.startswith("inv_up=") for t in cl))
        self.assertIn("br=0.25", cl)
        self.assertIn("bm=energy", cl)
        bl = open(os.path.join(s.model, "bridges.txt")).read()
        self.assertIn("low_chord=401", bl)
        self.assertIn("piers=2", bl)
        notes = json.load(open(os.path.join(s.model, "app_notes.json")))
        self.assertTrue(any("invert" in n for n in notes))
        f, _ = checks.run_checks(s)
        self.assertFalse(checks.blocking(f), f)
        s.update({"preset": "final"})                     # fv: culverts and bridges
        self.assertFalse(checks.blocking(checks.run_checks(s)[0]))
        for solver in ("fv2", "dg2", "subfv", "nit"):
            s.update({"solver": solver})
            self.assertFalse(checks.blocking(checks.run_checks(s)[0]), solver)
        self.assertRaises(StudyError, s.update, {"culverts": [{"x1": 0, "y1": 0, "x2": 1,
                                                               "y2": 1, "blocked": 0.95}]})
        self.assertRaises(StudyError, s.update, {"bridges": [{"x1": 0, "y1": 0, "x2": 1, "y2": 1,
                                                              "deck_top": 1, "low_chord": 2}]})
        self.assertRaises(StudyError, s.update, {"culverts": [{"x1": 0, "y1": 0, "x2": 1,
                                                               "y2": 1, "shape": "oval"}]})

    def test_solver_feature_matrix(self):
        """Boann 14.11.0: each newly allowed combination passes, and each still-refused one
        stops with a message that names the feature."""
        x0, y0 = self.src
        culvert = {"name": "c1", "x1": x0 + 200, "y1": y0, "x2": x0 + 220, "y2": y0,
                   "shape": "pipe", "rise": 1.2}
        bridge = {"name": "b1", "x1": x0 + 300, "y1": y0 - 40, "x2": x0 + 300, "y2": y0 + 40,
                  "low_chord": 401.0, "deck_top": 403.0}
        wall = {"name": "fill", "pts": [[x0 + 400, y0 - 80], [x0 + 400, y0 + 80]], "crest_z": 412.0}
        weir = {"name": "w", "kind": "weir", "pts": [[x0 + 250, y0 - 40], [x0 + 250, y0 + 40]],
                "crest_z": 411.0}
        rain = [[0, 10], [1, 10]]
        losses = {"method": "scs", "cn": 75}
        runon = {"method": "greenampt", "runon": True}

        def stops(solver, **kw):
            kw.setdefault("inflows", self.study().cfg["inflows"])
            return checks.blocking(checks.run_checks(self.study(solver=solver, **kw))[0])

        for solver in ("acc", "fv", "fv2", "dg2", "subfv", "nit"):
            self.assertFalse(stops(solver, culverts=[culvert], bridges=[bridge]), solver)
            self.assertFalse(stops(solver, structures=[weir]), solver)
        for solver in ("acc", "fv", "fv2", "dg2", "subfv"):
            self.assertFalse(stops(solver, breaklines=[wall]), solver)
        self.assertTrue(any("Breaklines" in t for t in stops("nit", breaklines=[wall])))
        for solver in ("fv2", "dg2", "subfv", "nit"):
            self.assertTrue(any("quadtree" in t for t in stops(solver, mesh="quadtree")), solver)
        self.assertFalse(stops("fv", mesh="quadtree", bridges=[bridge]))
        self.assertFalse(stops("acc", mesh="quadtree", bridges=[bridge], breaklines=[wall]))
        self.assertTrue(any("quadtree" in t for t in stops("fv", mesh="quadtree", structures=[weir])))
        self.assertTrue(any("quadtree" in t for t in stops("acc", mesh="quadtree", structures=[weir])))
        self.assertTrue(any("Rainfall" in t for t in stops("subfv", rain=rain, inflows=[])))
        self.assertFalse(stops("fv2", rain=rain, inflows=[]))
        self.assertFalse(stops("dg2", rain=rain, inflows=[], losses=losses))
        for solver in ("acc", "fv", "fv2", "dg2", "nit"):
            self.assertFalse(stops(solver, rain=rain, inflows=[], losses=losses), solver)
        self.assertTrue(any("Losses" in t for t in stops(
            "subfv", rain=rain, inflows=[], losses=losses)))
        self.assertFalse(stops("acc", mesh="quadtree", rain=rain, inflows=[], losses=losses))
        self.assertFalse(stops("fv", mesh="quadtree", rain=rain, inflows=[], losses=losses))
        if engine.losses_level() >= 3:             # BOANN_HOME may name an older Boann
            self.assertFalse(stops("acc", mesh="quadtree", rain=rain, inflows=[], losses=runon))
            self.assertFalse(stops("fv", mesh="quadtree", rain=rain, inflows=[], losses=runon))
        self.assertFalse(stops("fv2", rain=rain, inflows=[], losses=runon))
        road = {"name": "rd", "kind": "road", "pts": [[x0 + 200, y0 - 30], [x0 + 200, y0 + 30]],
                "culvert": "missing"}
        self.assertTrue(any("culvert" in t for t in stops("fv", structures=[road])))
        self.assertFalse(stops("fv", culverts=[culvert], structures=[{
            "name": "rd", "kind": "road", "pts": [[x0 + 200, y0 - 30], [x0 + 200, y0 + 30]],
            "culvert": "c1"}]))
        bad = Study(os.path.join(self.tmp, "badgate"))
        self.assertRaises(StudyError, bad.update, {
            "dem": self.dem, "structures": [{
                "kind": "gate", "pts": [[x0, y0], [x0 + 10, y0]]}]})
        self.assertRaises(StudyError, self.study().update, {"structures": [{
            "kind": "pump", "pts": [[x0, y0], [x0 + 10, y0]], "on": 5, "off": 6, "q": 1}]})
        bare = self.study(structures=[{"kind": "pump", "pts": [[x0, y0], [x0 + 20, y0]], "q": 1}])
        self.assertTrue(any("switches on" in t for t in checks.blocking(checks.run_checks(bare)[0])))

    def test_subfv_writes_fine_dem_and_factor(self):
        """subfv writes [domain] r and a fine DEM. r = 1 is written too, so Boann does not
        apply its default of 4. An everyday acc case does not gain either."""
        s = self.study(solver="subfv")
        self.assertEqual(s.subgrid_r, 1)
        self.assertAlmostEqual(s.dem_cell, s.cell)
        case = s.write_model()
        text = open(case).read()
        self.assertIn('name = "subfv"', text)
        self.assertIn("\nr = 1\n", text)                   # a whole number, not 1.0 (L2)
        sys.path.insert(0, engine.VENDOR)
        from boann.hydro.tomldeck import read_case
        lines, name, _backend, _notes = read_case(case)
        self.assertEqual(name, "subfv")
        self.assertIn(("subgrid", "1"), lines)
        g = raster.read_asc(os.path.join(s.model, "dem.asc"))
        self.assertAlmostEqual(g.dx, 4.0)
        self.assertAlmostEqual(g.dx * s.subgrid_r, s.cell)
        dem, src = valley(self.tmp, dx=2.0, ny=40, nx=40)
        s2 = Study(os.path.join(self.tmp, "fine"))
        s2.update({"dem": dem, "hours": 1.0, "solver": "subfv", "cell": 10.0,
                   "inflows": [{"name": "q", "x": src[0], "y": src[1],
                                "series": breach_series(80, 0.25, 1.0)}]})
        self.assertEqual(s2.subgrid_r, 5)
        self.assertAlmostEqual(s2.dem_cell, 2.0)
        text = open(s2.write_model()).read()
        self.assertIn("\nr = 5\n", text)                  # a whole number, not 5.0 (L2)
        g = raster.read_asc(os.path.join(s2.model, "dem.asc"))
        self.assertAlmostEqual(g.dx, 2.0, places=6)
        self.assertAlmostEqual(g.dx * s2.subgrid_r, s2.cell, places=6)
        bdy = open(os.path.join(s2.model, "run.bdy")).read().splitlines()
        self.assertAlmostEqual(float(bdy[4].split()[0]), 80 / g.dx, places=4)
        # factor caps at 8, and the fine DEM is resampled so the solver cells stay put
        z = np.full((30, 30), 100.0)
        p = os.path.join(self.tmp, "fine1.asc")
        raster.write_asc(p, raster.Grid(z, 500000.0, 5000000.0, 1.0, 26914, "m", False))
        s3 = Study(os.path.join(self.tmp, "cap"))
        s3.update({"dem": p, "hours": 1.0, "solver": "subfv", "cell": 10.0,
                   "inflows": [{"name": "q", "x": 500010.0, "y": 5000010.0,
                                "series": [[0, 1], [1, 1]]}]})
        self.assertEqual(s3.subgrid_r, 8)
        self.assertAlmostEqual(s3.dem_cell, 1.25)
        f, _ = checks.run_checks(s3)
        self.assertTrue(any(lv == "warn" and "factor" in t for lv, t in f), f)
        self.assertFalse(checks.blocking(f), f)

    def test_nit_writes_fine_dem_and_factor(self):
        """NIT writes [domain] r too, so Boann does not apply its default of 4 on top of the
        cell size. On a 1 m DEM a 10 m solver cell is factor 10 (NIT allows 16; subfv caps at 8)."""
        s = self.study(solver="nit")
        self.assertEqual(s.subgrid_r, 1)
        text = open(s.write_model()).read()
        self.assertIn("\nr = 1\n", text)
        notes = json.load(open(os.path.join(s.model, "app_notes.json")))
        self.assertTrue(any(n.startswith("NIT:") for n in notes), notes)
        z = np.full((30, 30), 100.0)
        p = os.path.join(self.tmp, "nit1.asc")
        raster.write_asc(p, raster.Grid(z, 500000.0, 5000000.0, 1.0, 26914, "m", False))
        s3 = Study(os.path.join(self.tmp, "nitcap"))
        s3.update({"dem": p, "hours": 1.0, "solver": "nit", "cell": 10.0,
                   "inflows": [{"name": "q", "x": 500010.0, "y": 5000010.0,
                                "series": [[0, 1], [1, 1]]}]})
        self.assertEqual(s3.subgrid_r, 10)
        self.assertAlmostEqual(s3.dem_cell, 1.0)
        self.assertIn("\nr = 10\n", open(s3.write_model()).read())

    def test_ensemble_factors(self):
        s = self.study()
        s.update({"ensemble": {"on": True, "nscale": [0.8, 1, 1.2], "qscale": "0.75, 1"}})
        self.assertEqual(s.cfg["ensemble"]["qscale"], [0.75, 1.0])
        self.assertEqual(ensemble_count(s.cfg["ensemble"]), 6)
        # one Manning's n factor is still applied; it must not be dropped and read as 1
        one = {"on": True, "nscale": [0.8], "qscale": [0.75, 1.0]}
        self.assertEqual(ensemble_vary(one), [("nscale", [0.8]), ("qscale", [0.75, 1.0])])
        self.assertEqual(ensemble_count(one), 2)
        f, summary = checks.run_checks(s)
        self.assertTrue(any("Ensemble: 6 runs" in t for _lv, t in f), f)
        self.assertGreater(summary["estimate_s"], 0)
        self.assertRaises(StudyError, s.update, {"ensemble": {"on": True, "nscale": [1]}})
        self.assertEqual(s.cfg["ensemble"]["nscale"], [0.8, 1, 1.2])

    def test_block_edit_cycles_and_is_written(self):
        s = self.study(mesh="quadtree")
        os.makedirs(os.path.join(s.model, "results"))
        z = np.array([[4.0, 8.0], [16.0, 32.0]])
        raster.write_asc(os.path.join(s.model, "results", "run_blocks.asc"),
                         raster.Grid(z, 0.0, 0.0, 64.0))
        s.edit_block(0, 0)                                  # 4 -> 8
        self.assertEqual(s.cfg["mesh_levels"]["sizes"][0][0], 8.0)
        s.edit_block(1, 1)                                  # 32 -> 4 (back to finest)
        self.assertEqual(s.cfg["mesh_levels"]["sizes"][1][1], 4.0)
        self.assertTrue(s.cfg["mesh_preview"]["hand"])
        text = open(s.write_model()).read()
        self.assertIn('levels = "mesh_levels.asc"', text)
        g = raster.read_asc(os.path.join(s.model, "mesh_levels.asc"))
        self.assertEqual(float(g.z[1, 1]), 4.0)
        # colours use the original finest cell, not the smallest size still on the map
        from boann_app.server import _blocks_rgba
        coarse = np.full((2, 2), 16.0)
        rgba = _blocks_rgba(coarse, finest=4.0)
        self.assertEqual(tuple(rgba[0, 0]), (239, 101, 72, 160))   # 16/4 = 4x, not "finest"
        s.update({"mesh_tol": 0.25})
        self.assertIsNone(s.cfg.get("mesh_levels"))
        self.assertNotIn("levels =", open(s.write_model()).read())

    def test_subgrid_drops_a_crossing_inside_one_solver_cell(self):
        """Sub-grid FV and NIT place culverts, pumps and lines on the coarse grid. A crossing
        that only sits inside the study but shares one solver cell is stopped before the run."""
        os.makedirs(os.path.join(self.tmp, "fine"))
        dem, src = valley(os.path.join(self.tmp, "fine"), dx=2.0, ny=40, nx=40)
        x0, y0 = src
        # coarse cells are 10 m. These two ends are in column 0, row 4 of that grid
        # (xll 600000, north edge 5200080); the third end is the next column.
        short = (600002.0, 5200035.0)
        short2 = (600004.0, 5200036.0)
        far = (600015.0, 5200035.0)
        culvert = {"name": "c1", "x1": short[0], "y1": short[1], "x2": short2[0], "y2": short2[1],
                   "shape": "pipe", "rise": 1.0}
        s = Study(os.path.join(self.tmp, "coarse"))
        s.update({"dem": dem, "hours": 1.0, "solver": "subfv", "cell": 10.0,
                  "inflows": [{"name": "q", "x": x0, "y": y0,
                               "series": breach_series(20, 0.2, 1.0)}],
                  "culverts": [culvert]})
        self.assertEqual(s.placement_r, 5)
        self.assertEqual(s.placement_cell(*short), s.placement_cell(*short2))
        self.assertNotEqual(s.placement_cell(*short), s.placement_cell(*far))
        stop = checks.blocking(checks.run_checks(s)[0])
        self.assertTrue(any("leaves it out" in t and "c1" in t for t in stop), stop)
        s.update({"culverts": [], "structures": [{
            "name": "p", "kind": "pump", "on": 401.0, "q": 1.0,
            "pts": [list(short), list(short2)]}]})
        stop = checks.blocking(checks.run_checks(s)[0])
        self.assertTrue(any("Pump p" in t and "leaves it out" in t for t in stop), stop)
        s.update({"structures": [], "culverts": [{**culvert, "x2": far[0], "y2": far[1]}]})
        self.assertFalse(any("leaves it out" in t for t in checks.blocking(checks.run_checks(s)[0])))
        # the same short culvert is fine on fv: that solver does not coarsen
        s.update({"solver": "fv", "cell": 2.0, "culverts": [culvert]})
        self.assertFalse(any("leaves it out" in t for t in checks.blocking(checks.run_checks(s)[0])))
        # a weir that snaps to one corner never reaches a coarse face; a long one does
        s.update({"solver": "subfv", "cell": 10.0, "culverts": [],
                  "structures": [{"name": "w", "kind": "weir", "crest_z": 412.0,
                                  "pts": [[600001.0, 5200035.0], [600002.0, 5200036.0]]}]})
        self.assertFalse(s.crosses_placement_face(s.cfg["structures"][0]["pts"]))
        stop = checks.blocking(checks.run_checks(s)[0])
        self.assertTrue(any("never reaches the solver" in t and "Weir" in t for t in stop), stop)
        s.update({"structures": [{"name": "w", "kind": "weir", "crest_z": 412.0,
                                  "pts": [[600010.0, 5200020.0], [600010.0, 5200060.0]]}]})
        self.assertFalse(any("never reaches the solver" in t
                             for t in checks.blocking(checks.run_checks(s)[0])))
        # a short diagonal deck separates two cell centres, which is how Boann places a bridge,
        # while both ends round to one corner (the breakline staircase would miss it)
        deck = [[600042.0, 5200027.0], [600044.0, 5200031.0]]
        self.assertTrue(s.crosses_bridge_face(deck))
        self.assertFalse(s.crosses_placement_face(deck))
        s.update({"structures": [], "bridges": [{
            "name": "diag", "x1": deck[0][0], "y1": deck[0][1],
            "x2": deck[1][0], "y2": deck[1][1], "deck_top": 412.0, "low_chord": 410.0}]})
        self.assertFalse(any("Bridge diag" in t for t in checks.blocking(checks.run_checks(s)[0])))
        # a line whose only faces are between no-data cells still stops the solver
        g = raster.read_asc(self.dem)
        g.z[:, 20:24] = np.nan
        hole = os.path.join(self.tmp, "holes.asc")
        raster.write_asc(hole, g)
        shutil.copy(os.path.splitext(self.dem)[0] + ".prj", os.path.splitext(hole)[0] + ".prj")
        xh = g.xll + 21.5 * g.dx
        s = self.study(dem=hole, solver="subfv", structures=[{
            "name": "gap", "kind": "weir", "crest_z": 500.0,
            "pts": [[xh, g.yll + 40 * g.dx], [xh, g.yll + 80 * g.dx]]}])
        stop = checks.blocking(checks.run_checks(s)[0])
        self.assertTrue(any("gap" in t and "ground" in t for t in stop), stop)
        xv = g.xll + 50.5 * g.dx
        s.update({"structures": [{"name": "ok", "kind": "weir", "crest_z": 500.0,
                                  "pts": [[xv, g.yll + 40 * g.dx], [xv, g.yll + 80 * g.dx]]}]})
        self.assertFalse(any("never reaches the solver" in t
                             for t in checks.blocking(checks.run_checks(s)[0])))
        # a pump end on a coarse cell with no ground aborts the run, even when the ends differ
        s.update({"structures": [{"name": "dry", "kind": "pump", "on": 401.0, "q": 1.0,
                                  "pts": [[xh, g.yll + 60 * g.dx], [xv, g.yll + 60 * g.dx]]}]})
        stop = checks.blocking(checks.run_checks(s)[0])
        self.assertTrue(any("dry" in t and "no ground" in t for t in stop), stop)
        # the placement grid is read from the DEM each time, so a replaced file is seen
        live_path = os.path.join(self.tmp, "live.asc")
        shutil.copy(self.dem, live_path)
        shutil.copy(os.path.splitext(self.dem)[0] + ".prj", os.path.splitext(live_path)[0] + ".prj")
        live = self.study(dem=live_path, solver="subfv")
        wide = live.placement_grid()[3]
        cut = raster.read_asc(live_path)
        cut.z = cut.z[:, :30]
        raster.write_asc(live_path, cut)
        self.assertLess(live.placement_grid()[3], wide)
        # NIT writes r so the solver cells are the 4 m asked for (not Boann's default of 4
        # on top of that). A 1 m culvert still shares one of those cells.
        x0, y0 = self.src
        s = self.study(solver="nit", culverts=[{
            "name": "short", "x1": x0 + 100, "y1": y0,
            "x2": x0 + 101, "y2": y0, "shape": "pipe", "rise": 1.0}])
        stop = checks.blocking(checks.run_checks(s)[0])
        self.assertTrue(any("leaves it out" in t and "NIT" in t for t in stop), stop)

    def test_structures_written(self):
        x0, y0 = self.src
        s = self.study(
            culverts=[{"name": "c1", "x1": x0 + 180, "y1": y0, "x2": x0 + 200, "y2": y0,
                       "shape": "box", "span": 2, "rise": 1.2}],
            structures=[
                {"name": "w 1", "kind": "weir", "pts": [[x0 + 220, y0 - 20], [x0 + 240, y0 + 20]]},
                {"kind": "gate", "pts": [[x0 + 260, y0 - 10], [x0 + 260, y0 + 10]],
                 "opening": 0.4, "sill": 400.0},
                {"kind": "pump", "pts": [[x0 + 280, y0], [x0 + 320, y0]], "on": 401.0,
                 "off": 400.0, "q": 2.0},
                {"kind": "road", "pts": [[x0 + 180, y0 - 15], [x0 + 180, y0 + 15]],
                 "culvert": "c1", "crest_z": 404.0}])
        self.assertFalse(checks.blocking(checks.run_checks(s)[0]))
        text = open(s.write_model()).read()
        self.assertIn('structures = "works.geojson"', text)
        self.assertIn('breakline_dem = "crest_dem.asc"', text)
        gj = json.load(open(os.path.join(s.model, "works.geojson")))
        kinds = [f["properties"]["type"] for f in gj["features"]]
        self.assertEqual(kinds, ["weir", "gate", "pump", "road"])
        weir, gate, pump, road = [f["properties"] for f in gj["features"]]
        self.assertEqual(weir["name"], "w_1")
        self.assertNotIn("crest_z", weir)
        self.assertEqual(gate["opening"], 0.4)
        self.assertEqual(gate["sill"], 400.0)
        self.assertEqual(pump["on"], 401.0)
        self.assertEqual(pump["q"], 2.0)
        self.assertEqual(road["culvert"], "c1")
        self.assertTrue(os.path.isfile(os.path.join(s.model, "crest_dem.asc")))
        notes = json.load(open(os.path.join(s.model, "app_notes.json")))
        self.assertTrue(any("weir and road" in n for n in notes), notes)

    def test_watershed(self):
        """A valley draining east: the watershed above a point on the channel holds the valley
        upstream and not the land downstream; rain checks warn when the area cuts it."""
        g = raster.read_asc(self.dem)
        ny, nx = g.ny, g.nx
        x_out = g.xll + 0.6 * nx * g.dx
        # the channel's row at that column
        c = int(0.6 * nx)
        r = int(np.argmin(g.z[:, c]))
        y_out = g.yll + (ny - r - 0.5) * g.dx
        w = watershed.find(g, x_out, y_out)
        self.assertTrue(w["touches_edge"])                 # the valley runs out of the DEM west
        self.assertLess(w["bbox"][2], x_out + 0.1 * nx * g.dx)   # the meander curls back a bit
        self.assertLess(w["area_km2"], nx * ny * g.dx ** 2 / 1e6 * 0.75)
        self.assertGreater(w["area_km2"], nx * ny * g.dx ** 2 / 1e6 * 0.3)
        s = self.study(rain=[[0, 20], [1, 20]], area=[x_out - 100, g.yll, g.xll + nx * g.dx,
                                                      g.yll + ny * g.dx])
        s.cfg["watershed"] = {k: w[k] for k in ("outlet", "area_km2", "bbox", "touches_edge")}
        f, _ = checks.run_checks(s)
        self.assertTrue(any("cuts through the watershed" in t for lv, t in f), f)
        s.cfg["area"] = None
        f, _ = checks.run_checks(s)
        self.assertTrue(any("holds the" in t for lv, t in f), f)

    def test_hazard_classes(self):
        d = np.array([0.01, 0.2, 0.4, 1.0, 1.5, 3.0, 5.0, 0.2])
        v = np.array([0.0, 0.5, 0.5, 0.3, 0.5, 1.0, 1.0, 3.0])
        self.assertEqual(results.hazard_classes(d, v, None).tolist(), [0, 1, 2, 3, 4, 5, 6, 5])

    def test_nlcd_table(self):
        classes = np.array([[11, 82], [0, 41]], dtype=np.uint8)
        n = fetch.n_grid(classes, {11: 0.035, 82: 0.04, 41: 0.12}, 0.05)
        self.assertEqual(n.tolist(), [[0.035, 0.04], [0.05, 0.12]])
        s = self.study(landcover=True, n_table={"82": 0.06})
        self.assertEqual(s.n_table()[82], 0.06)
        self.assertRaises(StudyError, s.update, {"n_table": {"82": 5}})

    def test_unknown_setting_refused(self):
        s = Study(os.path.join(self.tmp, "x"))
        self.assertRaises(StudyError, s.update, {"nope": 1})
        self.assertRaises(StudyError, s.update, {"solver": "sgc"})

    def test_duplicate_feature_names_refused(self):
        """Two names that collapse to the same identifier (via safe_name) are refused, so a run
        cannot silently bind the wrong inflow series or merge two gauges."""
        s = Study(os.path.join(self.tmp, "dup"))
        two = [{"name": "Main #1", "x": self.src[0], "y": self.src[1],
                "series": breach_series(10, 0.25, 1.0)},
               {"name": "Main (1)", "x": self.src[0] + 20, "y": self.src[1],
                "series": breach_series(10, 0.25, 1.0)}]        # both -> "Main_1"
        self.assertRaisesRegex(StudyError, "inflows", s.update, {"dem": self.dem, "inflows": two})
        g = [{"name": "Gauge.A", "x": self.src[0], "y": self.src[1]},
             {"name": "Gauge A", "x": self.src[0] + 20, "y": self.src[1]}]  # both -> "Gauge_A"
        self.assertRaisesRegex(StudyError, "gauges", s.update, {"dem": self.dem, "gauges": g})
        # distinct names still go through
        ok = [{"name": "north", "x": self.src[0], "y": self.src[1]},
              {"name": "south", "x": self.src[0] + 20, "y": self.src[1]}]
        s.update({"dem": self.dem, "gauges": ok})
        self.assertEqual([x["name"] for x in s.cfg["gauges"]], ["north", "south"])

    def test_mass_suspect_flags_nonfinite(self):
        """A non-finite volume error is flagged, not silently treated as acceptable."""
        self.assertTrue(report._mass_suspect(float("nan")))
        self.assertTrue(report._mass_suspect(float("inf")))
        self.assertTrue(report._mass_suspect(2.5))
        self.assertFalse(report._mass_suspect(0.5))
        self.assertFalse(report._mass_suspect(None))


class NoDg2Tests(unittest.TestCase):
    """A public build (tools/strip_dg2.py) has no DG2. Up to Boann 11 the DG2 solver used a
    reconstruction that had to be rewritten clean-room; Boann 12.0.0 did that rewrite. Public
    builds still leave DG2 out until that is signed off. The app stops offering it and the
    kernel prebuild skips it."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.old = os.environ.get("BOANN_HOME")

    def tearDown(self):
        if self.old is None:
            os.environ.pop("BOANN_HOME", None)
        else:
            os.environ["BOANN_HOME"] = self.old
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_strip(self):
        if not os.path.isdir(engine.VENDOR):
            self.skipTest("no vendor/boann")
        sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))
        import strip_dg2
        app = os.path.join(self.tmp, "app")      # laid out as in a bundle: app/tools, app/vendor
        root = os.path.join(app, "vendor", "boann")
        os.makedirs(os.path.join(app, "tools"))
        shutil.copy2(os.path.join(os.path.dirname(HERE), "tools", "prebuild_boann.py"), os.path.join(app, "tools"))
        shutil.copytree(engine.VENDOR, root,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "prebuilt"))
        pre = os.path.join(root, "boann", "hydro", "prebuilt", "x")
        os.makedirs(pre)
        for n in ("libmf_dg2_omp.so", "libmf_fv_omp.so"):
            open(os.path.join(pre, n), "w").close()
        self.assertIn("dg2", engine.solvers())
        gone = strip_dg2.strip(root)
        self.assertEqual(len(gone), 4, gone)
        self.assertEqual(os.listdir(pre), ["libmf_fv_omp.so"])
        self.assertFalse(os.path.exists(os.path.join(root, "boann", "hydro", "engine_dg2.py")))
        os.environ["BOANN_HOME"] = root
        self.assertEqual(engine.solvers(), ["acc", "fv", "fv2", "subfv", "nit"])
        s = Study(os.path.join(self.tmp, "s"))
        self.assertRaises(StudyError, s.update, {"solver": "dg2"})
        s.update({"solver": "fv2"})
        # the bundle's prebuild list, run in a child so it imports the stripped copy
        import subprocess
        code = ("import sys; sys.path.insert(0, {!r}); import prebuild_boann as p; "
                "print(sorted(s.name for s in p.specs()))").format(os.path.join(app, "tools"))
        r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("'dg2'", r.stdout)
        self.assertIn("'fv2'", r.stdout)
        self.assertIn("'subfv'", r.stdout)
        # Boann itself still starts and lists every other solver
        rc, so, se = engine.call("version")
        self.assertEqual(rc, 0, se)
        self.assertNotIn("dg2", so)
        self.assertIn("fv2", so)

    def test_strip_catches_a_new_dg2_file(self):
        """If a future Boann adds a DG2 source file that DG2_FILES does not list, the strip must
        fail loudly rather than ship DG2 in a public build."""
        if not os.path.isdir(engine.VENDOR):
            self.skipTest("no vendor/boann")
        sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))
        import strip_dg2
        root = os.path.join(self.tmp, "app", "vendor", "boann")
        shutil.copytree(engine.VENDOR, root,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "prebuilt"))
        # a new DG2 engine file the hardcoded DG2_FILES list does not know about
        with open(os.path.join(root, "boann", "hydro", "engine_dg2_rain.py"), "w") as f:
            f.write("# DG2 rain module\n")
        self.assertRaisesRegex(RuntimeError, "DG2 files remain", strip_dg2.strip, root)


def boann_found():
    """Boann is here and can run on this computer (a GPU, prebuilt kernels or a compiler)."""
    try:
        engine.boann_root()
    except RuntimeError:
        return False
    dev = engine.info().get("device") or ""
    return dev.startswith("ready")


@unittest.skipUnless(boann_found(), "Boann cannot run here (no GPU, prebuilt kernels "
                     "or C++ compiler)")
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
            self.assertEqual(keys, ["depth", "speed", "hclass", "hazard", "arrival", "wse"])
            depth = [m for m in results.available(s) if m["key"] == "depth"][0]
            self.assertGreater(depth["peak"], 0.1)
            self.assertLess(abs(results.mass(s)["error_pct"]), 0.01)
            self.assertIn("g1", results.gauges(s)["series"])
            self.assertTrue(results.layer_png(s, "arrival").startswith(b"\x89PNG"))
            self.assertEqual(results.record(s)["crs"]["epsg"], 26914)
            pdf = report.build(s)
            self.assertTrue(pdf.startswith(b"%PDF-1.4") and pdf.rstrip().endswith(b"%%EOF"))
            self.assertIn(b"/Count 3", pdf)
        finally:
            if old is not None:
                os.environ["HOME"] = old
            shutil.rmtree(tmp, ignore_errors=True)

    def test_ensemble_maps_the_spread(self):
        """Two Manning's n factors: boann ensemble writes the median depth and the 0.3 m share."""
        tmp = tempfile.mkdtemp()
        old = os.environ.get("HOME")
        os.environ["HOME"] = tmp
        try:
            dem, src = valley(tmp, ny=36, nx=48, dx=10.0)
            s = Study(os.path.join(tmp, "s"))
            s.update({"dem": dem, "hours": 0.15, "preset": "screen",
                      "ensemble": {"on": True, "nscale": [0.8, 1.2]},
                      "inflows": [{"name": "breach", "x": src[0], "y": src[1],
                                   "series": breach_series(30, 0.05, 0.15)}]})
            f, summary = checks.run_checks(s)
            self.assertFalse(checks.blocking(f), f)
            run = engine.Run(s.write_model(), s.solver, summary["cells"],
                             ensemble=s.cfg["ensemble"])
            t0 = time.time()
            while run.state in ("starting", "running") and time.time() - t0 < 300:
                time.sleep(0.5)
            st = run.status()
            self.assertEqual(st["state"], "done", (st.get("error"), st["log"][-20:]))
            keys = [m["key"] for m in results.available(s)]
            self.assertIn("ens_p50", keys)
            self.assertIn("ens_prob", keys)
            self.assertTrue(results.layer_png(s, "ens_p50").startswith(b"\x89PNG"))
            self.assertEqual(results.record(s).get("members"), 2)
            pdf = report.build(s)
            self.assertTrue(pdf.startswith(b"%PDF-1.4"))
        finally:
            if old is not None:
                os.environ["HOME"] = old
            shutil.rmtree(tmp, ignore_errors=True)


    @unittest.skipUnless(engine.losses_level() >= 2, "this Boann has no 13.3.0 losses")
    def test_losses_run_soak_up_rain(self):
        """Boann 13.3.0: rain with Green-Ampt losses (ponded water soaking in), return flow and snowmelt on
        the valley: the case has a [losses] table with Boann's own soil grids, the run loses
        water and its volume check closes."""
        tmp = tempfile.mkdtemp()
        old = os.environ.get("HOME")
        os.environ["HOME"] = tmp
        try:
            dem, src = valley(tmp)
            s = Study(os.path.join(tmp, "s"))
            s.update({"dem": dem, "hours": 0.75, "preset": "screen", "inflows": [],
                      "rain": [[0, 40], [0.5, 40], [0.51, 0]],
                      "losses": {"method": "greenampt", "texture": "silt loam",
                                 "saturation": 0.2, "runon": True,
                                 "melt": [[0, 4], [1, 4]], "swe": 2,
                                 "return_frac": 0.5, "return_hours": 0.25}})
            f, summary = checks.run_checks(s)
            self.assertFalse(checks.blocking(f), f)
            case = s.write_model()
            text = open(case).read()
            for w in ("[losses]", 'method = "greenampt"', 'ks_file = "ga_ks.asc"', "runon = true",
                      'snowmelt_file = "melt.rain"', "swe = 2.0", "return_frac = 0.5",
                      "return_hours = 0.25"):
                self.assertIn(w, text)
            for n in ("ga_ks.asc", "ga_psi.asc", "ga_dtheta.asc", "melt.rain"):
                self.assertTrue(os.path.isfile(os.path.join(s.model, n)), n)
            run = engine.Run(case, s.solver, summary["cells"])
            t0 = time.time()
            while run.state in ("starting", "running") and time.time() - t0 < 300:
                time.sleep(0.5)
            st = run.status()
            self.assertEqual(st["state"], "done", st["log"])
            rec = json.load(open(os.path.join(s.model, "results", "run_run.json")))
            lo = rec["losses"]
            self.assertGreater(lo["loss_m3"], 0.0)
            self.assertGreater(lo["runon_m3"], 0.0)
            self.assertGreater(lo["melt_m3"], 0.0)
            self.assertGreater(lo["mean_return_depth_m"], 0.0)
            self.assertLess(abs(rec["mass_balance"]["error_m3"]), 1e-3 * lo["rain_gross_m3"])
            self.assertTrue(os.path.isfile(os.path.join(s.model, "results",
                                                        "run_infiltrated_depth.tif")))
            self.assertTrue(report.build(s).startswith(b"%PDF"))
        finally:
            if old is not None:
                os.environ["HOME"] = old
            shutil.rmtree(tmp, ignore_errors=True)

    @unittest.skipUnless(engine.losses_level() >= 3, "this Boann has no quadtree run-on")
    def test_runon_runs_on_the_quadtree(self):
        """Ponded water soaking in on both quadtree solvers, on a mesh whose coarse cells really
        soaked some up: the run finishes, reports the soaked volume and its volume check closes."""
        tmp = tempfile.mkdtemp()
        old = os.environ.get("HOME")
        os.environ["HOME"] = tmp
        try:
            dem, _src = valley(tmp)
            for solver in ("acc", "fv"):
                s = Study(os.path.join(tmp, solver))
                s.update({"dem": dem, "hours": 0.75, "preset": "screen", "solver": solver,
                          "mesh": "quadtree", "mesh_tol": 0.5, "inflows": [],
                          "rain": [[0, 40], [0.5, 40], [0.51, 0]],
                          "losses": {"method": "greenampt", "texture": "silt loam",
                                     "saturation": 0.2, "runon": True}})
                f, summary = checks.run_checks(s)
                self.assertFalse(checks.blocking(f), f)
                run = engine.Run(s.write_model(), s.engine_solver, summary["cells"])
                t0 = time.time()
                while run.state in ("starting", "running") and time.time() - t0 < 300:
                    time.sleep(0.2)
                st = run.status()
                self.assertEqual(st["state"], "done", (solver, st["log"]))
                rec = results.record(s)
                self.assertEqual(rec["solver"], s.engine_solver)
                lo = rec["losses"]
                self.assertGreater(lo["runon_subgrid"]["coarse_groups"], 0, solver)
                self.assertGreater(lo["runon_m3"], 0.0, solver)
                self.assertLess(abs(rec["mass_balance"]["error_m3"]), 1e-3 * lo["rain_gross_m3"])
        finally:
            if old is not None:
                os.environ["HOME"] = old
            shutil.rmtree(tmp, ignore_errors=True)

    def test_structures_run_on_fv_and_nit(self):
        """Boann 11: a part-blocked culvert and a bridge run on fv and nit, not only acc."""
        tmp = tempfile.mkdtemp()
        old = os.environ.get("HOME")
        os.environ["HOME"] = tmp
        try:
            dem, src = valley(tmp)
            x0, y0 = src
            for solver in ("fv", "nit"):
                s = Study(os.path.join(tmp, solver))
                s.update({"dem": dem, "hours": 0.25, "preset": "everyday", "solver": solver,
                          "inflows": [{"name": "breach", "x": x0, "y": y0,
                                       "series": breach_series(60, 0.1, 0.25)}],
                          "culverts": [{"name": "c1", "x1": x0 + 200, "y1": y0, "x2": x0 + 220,
                                        "y2": y0, "shape": "box", "span": 2, "rise": 1.5,
                                        "blocked": 0.3}],
                          "bridges": [{"name": "b1", "x1": x0 + 300, "y1": y0 - 40,
                                       "x2": x0 + 300, "y2": y0 + 40, "piers": 1}]})
                f, summary = checks.run_checks(s)
                self.assertFalse(checks.blocking(f), (solver, f))
                run = engine.Run(s.write_model(), s.solver, summary["cells"])
                t0 = time.time()
                while run.state in ("starting", "running") and time.time() - t0 < 300:
                    time.sleep(0.5)
                st = run.status()
                self.assertEqual(st["state"], "done", (solver, st["log"][-2000:]))
                log = "\n".join(st["log"]) if isinstance(st["log"], list) else st["log"]
                self.assertIn("bridge", log.lower(), solver)
        finally:
            if old is not None:
                os.environ["HOME"] = old
            shutil.rmtree(tmp, ignore_errors=True)


    def test_quadtree_and_breaklines(self):
        """Boann 13: a breakline across the valley holds the flood back, on acc
        and fv; the quadtree (fvq, accq) builds fewer cells and runs with it."""
        tmp = tempfile.mkdtemp()
        old = os.environ.get("HOME")
        os.environ["HOME"] = tmp
        try:
            dem, src = valley(tmp)
            x0, y0 = src
            wall = [[x0 + 400, y0 - 700], [x0 + 400, y0 + 700]]

            def chan_y(x):                         # the valley's channel at map x (see valley)
                col = (x - 600000.0) / 4.0
                centre = 75 + 0.15 * 150 * np.sin(col / 240 * 2.2 * np.pi)
                return 5200000.0 + 600.0 - (centre + 0.5) * 4.0
            gx = x0 + 600
            gy = chan_y(gx)

            def run(name, **kw):
                s = Study(os.path.join(tmp, name))
                cfg = {"dem": dem, "hours": 0.5, "preset": "everyday",
                       "inflows": [{"name": "breach", "x": x0, "y": y0,
                                    "series": breach_series(40, 0.1, 0.5)}],
                       "gauges": [{"name": "below", "x": gx, "y": gy}]}
                cfg.update(kw)
                s.update(cfg)
                f, summary = checks.run_checks(s)
                self.assertFalse(checks.blocking(f), (name, f))
                r = engine.Run(s.write_model(), s.engine_solver, summary["cells"])
                t0 = time.time()
                while r.state in ("starting", "running") and time.time() - t0 < 300:
                    time.sleep(0.5)
                st = r.status()
                self.assertEqual(st["state"], "done", (name, st["log"]))
                return s, results.value_at(s, gx, gy)

            def depth(v):
                return float((v.get("depth") or {}).get("value") or 0.0)

            _s, open_v = run("open")
            self.assertGreater(depth(open_v), 0.05)
            for solver in ("acc", "fv"):
                s, v = run("wall_" + solver, solver=solver,
                           breaklines=[{"name": "fill", "pts": wall, "crest_z": 412.0}])
                self.assertLess(depth(v), 0.01, solver)
                case = open(os.path.join(s.model, "case.toml")).read()
                self.assertIn('breaklines = "breaklines.geojson"', case)
            # crest from the DEM (no crest given): crest_dem.asc is written
            s = Study(os.path.join(tmp, "demcrest"))
            s.update({"dem": dem, "breaklines": [{"name": "f", "pts": wall}]})
            s.write_model()
            self.assertTrue(os.path.isfile(os.path.join(s.model, "crest_dem.asc")))
            # quadtree: preview, then runs on fv (fvq) and acc (accq)
            for solver in ("fv", "acc"):
                s, v = run("qt_" + solver, solver=solver, mesh="quadtree", mesh_tol=0.5)
                self.assertGreater(depth(v), 0.05, solver)
                self.assertEqual(s.engine_solver, solver + "q")
                st = engine.mesh_preview(os.path.join(s.model, "case.toml"))
                self.assertLess(st["cells"], st["fine_cells"])
                self.assertEqual(sum(st["by_size"].values()), st["cells"])
                self.assertTrue(os.path.isfile(os.path.join(s.model, "results",
                                                            "run_blocks.asc")))
            # quadtree fv runs bridges (Boann 13.9.0); weirs still need the uniform grid
            s = Study(os.path.join(tmp, "qtbridge"))
            s.update({"dem": dem, "preset": "final", "mesh": "quadtree", "rain": [[0, 10], [1, 10]],
                      "bridges": [{"x1": x0 + 300, "y1": y0 - 40, "x2": x0 + 300,
                                   "y2": y0 + 40}]})
            self.assertFalse(checks.blocking(checks.run_checks(s)[0]))
            s.update({"structures": [{"name": "w", "kind": "weir", "crest_z": 412.0,
                                      "pts": [[x0 + 300, y0 - 40], [x0 + 300, y0 + 40]]}]})
            stop = checks.blocking(checks.run_checks(s)[0])
            self.assertTrue(any("quadtree" in t for t in stop), stop)
        finally:
            if old is not None:
                os.environ["HOME"] = old
            shutil.rmtree(tmp, ignore_errors=True)


    def test_feet_dem_matches_metres(self):
        """The same valley in metres and in US survey feet: the same flood, and the feet run's
        outputs sit on the feet grid."""
        tmp = tempfile.mkdtemp()
        old = os.environ.get("HOME")
        os.environ["HOME"] = tmp
        try:
            peaks = {}
            for feet in (False, True):
                dem, src = valley(tmp, feet=feet)
                s = Study(os.path.join(tmp, "ft" if feet else "m"))
                s.update({"dem": dem, "hours": 0.5, "preset": "screen",
                          "inflows": [{"name": "q", "x": src[0], "y": src[1],
                                       "series": [[0, 0], [0.1, 40], [0.5, 40]]}]})
                f, summary = checks.run_checks(s)
                self.assertFalse(checks.blocking(f), f)
                run = engine.Run(s.write_model(), s.solver, summary["cells"],
                                 on_done=s.reframe_results)
                t0 = time.time()
                while run.state in ("starting", "running") and time.time() - t0 < 300:
                    time.sleep(0.5)
                self.assertEqual(run.status()["state"], "done", run.status()["log"])
                depth = raster.read_asc(os.path.join(s.model, "results", "run.max"))
                tif = raster.read_dem(os.path.join(s.model, "results", "run_peak_depth.tif"))
                g = s.source_dem()
                self.assertAlmostEqual(depth.xll, g.xll, 3)
                self.assertAlmostEqual(tif.xll, g.xll, 3)
                self.assertAlmostEqual(tif.dx, depth.dx, 6)
                peaks[feet] = depth.z
                gj = json.load(open(os.path.join(s.model, "results", "run_extent.geojson")))
                x0 = gj["features"][0]["geometry"]["coordinates"][0][0][0][0]
                self.assertTrue(g.xll - 1 <= x0 <= g.xll + g.nx * g.dx + 1)
            self.assertEqual(peaks[False].shape, peaks[True].shape)
            self.assertLess(np.nanmax(np.abs(peaks[False] - peaks[True])), 0.01)
        finally:
            if old is not None:
                os.environ["HOME"] = old
            shutil.rmtree(tmp, ignore_errors=True)


@unittest.skipUnless(os.environ.get("BOANN_APP_NET"), "set BOANN_APP_NET=1 to test the USGS "
                     "3DEP and NLCD downloads")
class NetTests(unittest.TestCase):
    def test_basemap_export(self):
        """The USGS topo drawn in UTM 14N by the service: an 8-bit RGB PNG of the size asked."""
        png = basemap.export_image("topo", (600000, 5200000, 601920, 5201200), 480, 300,
                                   epsg=26914)
        self.assertIsNotNone(png)
        self.assertEqual(basemap.png_info(png), (480, 300, 8, 2, 0))

    def test_3dep_and_nlcd(self):
        tmp = tempfile.mkdtemp()
        try:
            out = os.path.join(tmp, "d.tif")
            g = fetch.dem_3dep(-97.03, 46.85, 1.0, 10, out)
            self.assertEqual((g.epsg, g.nx, g.ny), (26914, 100, 100))
            self.assertTrue(np.isfinite(g.z).all())
            h = raster.read_dem(out)
            c = fetch.nlcd_classes(h, h.epsg)
            self.assertTrue((c > 0).mean() > 0.95)
        finally:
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
            h["Cookie"] = "boann_app_{}={}".format(self.port, self.app.token)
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

    def test_dem_upload_too_large_rejected(self):
        # L7: an upload declaring more than the cap is refused up front, before any bytes are
        # read, so a huge Content-Length can't fill the disk.
        import socket
        from boann_app import server
        code, b, _ = self.req("POST", "/api/studies", {"name": "cap"})
        sid = b["id"]
        n = server.MAX_DEM_BYTES + 1
        head = ("POST /api/study/{}/dem HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n"
                "Cookie: boann_app_{}={}\r\nX-Filename: big.tif\r\n"
                "Content-Type: application/octet-stream\r\nContent-Length: {}\r\n\r\n").format(
                    sid, self.port, self.port, self.app.token, n)
        sk = socket.create_connection(("127.0.0.1", self.port), timeout=15)
        sk.sendall(head.encode() + b"x")             # only one body byte, never the declared n
        resp = b""
        while b"\r\n\r\n" not in resp:
            chunk = sk.recv(4096)
            if not chunk:
                break
            resp += chunk
        sk.close()
        self.assertIn(b"400", resp.split(b"\r\n", 1)[0])


class BundleTests(unittest.TestCase):
    """The double-click bundle builder verifies the downloaded Python against a pinned SHA-256 and
    unpacks the archive safely (no path traversal), while keeping its in-tree symlinks."""

    def _bundle(self):
        sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))
        import build_bundle
        return build_bundle

    def test_sha256_matches_hashlib(self):
        import hashlib
        b = self._bundle()
        p = os.path.join(tempfile.mkdtemp(), "f.bin")
        payload = b"boann" * 1000
        with open(p, "wb") as f:
            f.write(payload)
        self.assertEqual(b._sha256(p), hashlib.sha256(payload).hexdigest())

    def test_pins_cover_every_platform(self):
        b = self._bundle()
        self.assertEqual(set(b.PBS_SHA256), set(b.TRIPLES))
        self.assertTrue(all(len(v) == 64 and int(v, 16) >= 0 for v in b.PBS_SHA256.values()))

    def test_safe_extract_keeps_in_tree_symlink(self):
        import io
        import tarfile
        if not hasattr(tarfile, "data_filter"):
            self.skipTest("this Python has no tar data filter (needs 3.12+ or a backport)")
        b = self._bundle()
        tmp = tempfile.mkdtemp()
        tarp = os.path.join(tmp, "a.tar")
        with tarfile.open(tarp, "w") as t:
            data = b"hello"
            ti = tarfile.TarInfo("python/real.txt")
            ti.size = len(data)
            t.addfile(ti, io.BytesIO(data))
            link = tarfile.TarInfo("python/link.txt")
            link.type = tarfile.SYMTYPE
            link.linkname = "real.txt"           # relative, in the same folder: a safe symlink
            t.addfile(link)
        dest = os.path.join(tmp, "out")
        os.makedirs(dest)
        with tarfile.open(tarp) as t:
            b._safe_extract(t, dest)
        self.assertTrue(os.path.isfile(os.path.join(dest, "python", "real.txt")))
        self.assertTrue(os.path.lexists(os.path.join(dest, "python", "link.txt")))

    def test_safe_extract_rejects_traversal(self):
        import io
        import tarfile
        if not hasattr(tarfile, "data_filter"):
            self.skipTest("this Python has no tar data filter (needs 3.12+ or a backport)")
        b = self._bundle()
        tmp = tempfile.mkdtemp()
        tarp = os.path.join(tmp, "evil.tar")
        with tarfile.open(tarp, "w") as t:
            data = b"pwned"
            ti = tarfile.TarInfo("../escape.txt")
            ti.size = len(data)
            t.addfile(ti, io.BytesIO(data))
        dest = os.path.join(tmp, "out")
        os.makedirs(dest)
        with tarfile.open(tarp) as t:
            self.assertRaises(Exception, b._safe_extract, t, dest)
        self.assertFalse(os.path.exists(os.path.join(tmp, "escape.txt")))


class CompilerProbeTests(unittest.TestCase):
    def test_find_compiler_skips_broken_cxx(self):
        """Smoke-compile: PATH's c++ that cannot link is skipped so a working g++ is used."""
        root = engine.boann_root()
        sys.path.insert(0, root)
        try:
            from boann.hydro import backends as be
            be._COMPILER_CACHE = None
            cxx = be.find_compiler()
            if cxx is None:
                self.skipTest("no linking C++ compiler on PATH")
            self.assertTrue(be._compiler_smoke(cxx), cxx)
            # On this Ubuntu image /usr/bin/c++ fails to link; g++ must win when both exist.
            if (os.path.isfile("/usr/bin/c++") and os.path.isfile("/usr/bin/g++")
                    and not be._compiler_smoke("/usr/bin/c++")
                    and be._compiler_smoke("/usr/bin/g++")):
                self.assertEqual(os.path.realpath(cxx), os.path.realpath("/usr/bin/g++"))
        finally:
            if sys.path and sys.path[0] == root:
                sys.path.pop(0)


class LowFindingsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _results(self, mass_csv=None, points_csv=None):
        s = Study(os.path.join(self.tmp, "s"))
        rd = results.results_dir(s)
        os.makedirs(rd, exist_ok=True)
        if mass_csv is not None:
            with open(os.path.join(rd, "run_mass.csv"), "w") as f:
                f.write(mass_csv)
        if points_csv is not None:
            with open(os.path.join(rd, "run_points.csv"), "w") as f:
                f.write(points_csv)
        return s

    def test_mass_drops_ragged_and_keeps_nonfinite_error(self):
        # L5: a short/ragged row is skipped rather than raising; a non-finite error % survives
        # (so the M4 "mass suspect" flag still fires on it).
        s = self._results(mass_csv="time_s,wet_area_m2,volume_m3,cumulative_error_pct\n"
                                   "0,10,100,0.1\n"
                                   "3600,20\n"                 # ragged: dropped
                                   "7200,30,300,nan\n")
        m = results.mass(s)
        self.assertEqual(len(m["time_h"]), 2)                 # the ragged row is gone
        self.assertNotEqual(m["error_pct"], m["error_pct"])   # NaN preserved from the last row
        # an unreadable error cell is NaN too, not a perfect 0% balance
        bad = self._results(mass_csv="time_s,wet_area_m2,volume_m3,cumulative_error_pct\n"
                                     "0,10,100,0.1\n"
                                     "3600,20,200,n/a\n")
        self.assertNotEqual(results.mass(bad)["error_pct"], results.mass(bad)["error_pct"])

    def test_mass_renamed_column_returns_none(self):
        # L5: a renamed time column yields no usable rows instead of a KeyError.
        s = self._results(mass_csv="t,wet_area_m2,volume_m3\n0,10,100\n")
        self.assertIsNone(results.mass(s))

    def test_gauges_pads_ragged_rows(self):
        # L5: a short gauge row is padded with NaN, not fed as a ragged array to numpy.
        s = self._results(points_csv="time_s,g1_depth_m,g1_speed_ms\n"
                                     "0,0.5,0.1\n"
                                     "3600,0.6\n")             # missing the speed cell
        g = results.gauges(s)
        self.assertEqual(len(g["time_h"]), 2)
        self.assertIn("g1", g["series"])
        self.assertIsNone(g["series"]["g1"]["speed"][1])      # padded cell reads as None

    def test_map_box_handles_zero_dimension_image(self):
        # L6: a 0-dimension result image must not divide by zero.
        from boann_app import pdf
        p = pdf.Document().page()
        self.assertEqual(report._map_box(p, np.zeros((0, 5, 3), np.uint8), 0, 0, 100, 80)[2:],
                         (0, 0))
        box = report._map_box(p, np.zeros((10, 20, 3), np.uint8), 0, 0, 100, 80)
        self.assertTrue(box[2] > 0 and box[3] > 0)

    def test_redirect_only_to_public_https(self):
        # L9: redirects may go only to public HTTPS hosts, never a private/metadata IP, loopback
        # or a scheme downgrade.
        ok = basemap._redirect_ok
        self.assertTrue(ok("https://elevation.nationalmap.gov/x"))
        self.assertTrue(ok("https://8.8.8.8/x"))
        for bad in ("http://elevation.nationalmap.gov/x",   # downgrade
                    "https://169.254.169.254/latest/meta",  # cloud metadata
                    "https://127.0.0.1/x", "https://10.0.0.5/x", "https://192.168.1.1/x",
                    "file:///etc/passwd"):
            self.assertFalse(ok(bad), bad)


class QgisPluginLogicTests(unittest.TestCase):
    """The QGIS plugin's pure logic (tests/qgis_plugin_test.py needs QGIS for the rest): the
    Processing tool and the dock share these functions with the web app."""
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_new_study_never_reuses_an_existing_folder(self):
        """Issue #36: a study called "QGIS study" already set up in the web app with a solver
        override, an ensemble, losses and one open edge. The Processing tool used to open that
        very folder (Study() loads its study.json) and update only the keys it exposes, so the
        hidden settings drove the run while the dialog said Everyday (acc 4 m). A new study gets
        a new folder, and starts from the defaults."""
        from boann_app.study import DEFAULTS, new_study_id
        ws = self.tmp
        old = Study(os.path.join(ws, "qgis_study"))
        old.cfg.update({"name": "QGIS study", "solver": "subfv", "cell": 25.0, "edges": "N",
                        "z_units": "ft", "ensemble": {"on": True, "nscale": [0.8, 1.2],
                                                      "qscale": [1.0]},
                        "losses": {"method": "scs", "cn": 70}})
        old.save()
        before = open(os.path.join(ws, "qgis_study", "study.json")).read()
        # what the Processing tool does with its parameters (preset Everyday, no rain)
        sid = new_study_id(ws, "QGIS study")
        self.assertEqual(sid, "qgis_study-2")
        s = Study(os.path.join(ws, sid))
        s.cfg["name"] = "QGIS study"
        s.update({"preset": "everyday", "hours": 24.0, "roughness": 0.05, "landcover": False,
                  "area": None, "inflows": [], "rain": None, "mesh": "uniform", "mesh_tol": 0.1})
        s.save()
        self.assertEqual(s.solver, "acc")
        self.assertEqual(s.engine_solver, "acc")
        for key in ("solver", "cell", "edges", "z_units", "ensemble", "losses"):
            self.assertEqual(s.cfg[key], DEFAULTS[key], key)
        # the web-app study is left as it was, and a third study of the name goes to -3
        self.assertEqual(open(os.path.join(ws, "qgis_study", "study.json")).read(), before)
        self.assertEqual(new_study_id(ws, "QGIS study"), "qgis_study-3")
        self.assertEqual(new_study_id(ws, "Other"), "other")

    def test_rain_series_from_the_app_is_not_reduced_to_a_block(self):
        """Issue #37: the dock's two rain boxes (total, hours) used to be filled from any series
        as first intensity x second hour and written back as a uniform block on every Check and
        Run, so a hyetograph authored in the web app was replaced, and one starting at zero
        intensity was dropped altogether. Only a uniform block as the boxes write it reads back
        as (mm, hours); any other series reads as None, which the dock keeps whole."""
        from boann_app.study import rain_block, rain_block_of, rain_depth_m
        # the series the issue names: ramping from zero (the dock read 0 mm), and a peaked storm
        # (the dock read a flat 20 mm over 2 h for a 70 mm storm)
        ramp = [[0, 0], [1, 20], [3, 40], [6, 0]]
        peaked = [[0, 10], [2, 30], [4, 0]]
        self.assertIsNone(rain_block_of(ramp))
        self.assertIsNone(rain_block_of(peaked))
        self.assertAlmostEqual(rain_depth_m(peaked, 24) * 1000, 70.0)
        # the uniform block round-trips, also through study.json's floats
        blk = rain_block(20, 0.5)
        self.assertEqual(blk, [[0.0, 40.0], [0.5, 40.0], [0.501, 0.0]])
        self.assertEqual(rain_block_of(blk), (20.0, 0.5))
        mm, h = rain_block_of(json.loads(json.dumps(rain_block(37.3, 6))))
        self.assertAlmostEqual(mm, 37.3)
        self.assertEqual(h, 6.0)
        self.assertEqual(rain_block_of([[0, 20 / 6], [6, 20 / 6], [6.001, 0]]), (20.0, 6.0))
        # no rain, and series that are not a block: too few or too many points, a block that
        # does not end, a block that does not start at hour 0
        self.assertIsNone(rain_block(0, 6))
        self.assertIsNone(rain_block(20, 0))
        for s in (None, [], [[0, 20], [1, 20]], [[0, 20], [1, 20], [1.001, 0], [2, 0]],
                  [[0, 20], [1, 20], [1.001, 5]], [[1, 20], [2, 20], [2.001, 0]]):
            self.assertIsNone(rain_block_of(s), s)
        # study.update takes both shapes unchanged
        s = Study(os.path.join(self.tmp, "r"))
        s.update({"rain": ramp})
        self.assertEqual(s.cfg["rain"], [[0.0, 0.0], [1.0, 20.0], [3.0, 40.0], [6.0, 0.0]])
        s.update({"rain": blk})
        self.assertEqual(rain_block_of(s.cfg["rain"]), (20.0, 0.5))

    def test_watershed_refuses_a_dem_in_degrees(self):
        """Issue #38: the Processing tool passed 1.0 m per unit for a DEM in degrees (and the
        dock's study.k is 1.0 for "deg" too), so a 1 arc-second DEM's watershed came out as
        ~5e-8 km2 instead of ~50 km2. find() refuses a geographic DEM with a message instead
        of measuring an area on it; a projected DEM is found as before."""
        yy, xx = np.mgrid[0:40, 0:60].astype(float)
        z = 300 + 0.5 * (60 - xx) + np.abs(yy - 20)              # a valley draining east
        g = raster.Grid(z, -100.0, 45.0, 1.0 / 3600.0, 4326, "deg")
        with self.assertRaises(watershed.WatershedError) as cm:
            watershed.find(g, -100.0 + 50.5 / 3600.0, 45.0 + 19.5 / 3600.0, 1.0)
        self.assertIn("degrees", str(cm.exception))
        # the flag alone (units unknown) is refused too
        g2 = raster.Grid(z, -100.0, 45.0, 1.0 / 3600.0, None, None, geographic=True)
        self.assertRaises(watershed.WatershedError, watershed.find, g2,
                          -100.0 + 50.5 / 3600.0, 45.0 + 19.5 / 3600.0)
        # the same ground in UTM metres is fine, and the area is in km2 of ground
        gm = raster.Grid(z, 600000.0, 5200000.0, 30.0, 26914, "m")
        w = watershed.find(gm, 600000.0 + 50.5 * 30, 5200000.0 + 19.5 * 30, 1.0)
        self.assertGreater(w["area_km2"], 0.5 * 50 * 40 * 900 / 1e6)
        self.assertLessEqual(w["area_km2"], 60 * 40 * 900 / 1e6)


    def test_plugin_metadata_version_is_the_shipped_one(self):
        """The plugin zip ships with version= rewritten to APP_VERSION (tools/build_qgis_plugin.py),
        so the source metadata.txt must say the same version and its newest changelog entry must
        be labelled with it: a changelog headed by a version that is never installed tells nobody
        which install carries a fix."""
        from boann_app.version import APP_VERSION
        meta = os.path.join(os.path.dirname(HERE), "qgis_plugin", "boann_qgis", "metadata.txt")
        with open(meta, encoding="utf-8") as f:
            text = f.read()
        m = re.search(r"(?m)^version=(.*)$", text)
        self.assertIsNotNone(m)
        self.assertEqual(m.group(1).strip(), APP_VERSION)
        m = re.search(r"(?m)^changelog=(\S+)", text)
        self.assertIsNotNone(m, "metadata.txt has no changelog= block")
        self.assertEqual(m.group(1), APP_VERSION)


class EnsembleResultsTests(unittest.TestCase):
    """The ensemble highest-hazard-class layer reads as discrete H1-H6 (not a continuous depth
    ramp), and record() tolerates a bad or differently-shaped ensemble.json."""
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.s = Study(os.path.join(self.tmp, "s"))
        self.edir = os.path.join(results.results_dir(self.s), "ensemble")
        os.makedirs(self.edir, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write_hmax(self):
        z = np.array([[0.0, 1.0, 3.0], [6.0, 0.0, 2.0]])      # 0 dry, 1-6 = H1-H6
        g = raster.Grid(z, 600000.0, 5200000.0, 10.0, 26914, "metre", False)
        raster.write_geotiff(os.path.join(self.edir, "ensemble_hazard_max.tif"), g)

    def test_ens_hmax_is_categorical_not_a_depth_ramp(self):
        self._write_hmax()
        meta = [m for m in results.available(self.s) if m["key"] == "ens_hmax"][0]
        self.assertEqual(meta["ramp"], "classes")
        self.assertEqual((meta["min"], meta["max"]), (1, 6))
        self.assertEqual([c["class"] for c in meta["classes"]],
                         ["H1", "H2", "H3", "H4", "H5", "H6"])
        self.assertTrue(results.layer_png(self.s, "ens_hmax").startswith(b"\x89PNG"))
        # the bottom-left cell is class 6; it reads as an H-class string, not 6.0
        self.assertEqual(results.value_at(self.s, 600005.0, 5200005.0)["ens_hmax"]["value"], "H6")
        # a class-0 (dry) cell has no hazard class
        self.assertIsNone(results.value_at(self.s, 600015.0, 5200005.0)["ens_hmax"]["value"])

    def test_record_tolerates_bad_or_int_members(self):
        ejson = os.path.join(self.edir, "ensemble.json")
        with open(ejson, "w") as f:
            f.write("{ not valid json")
        self.assertEqual(results.record(self.s), {"ensemble": True})       # no crash
        with open(ejson, "w") as f:
            json.dump({"solver": "acc", "members": 7}, f)                  # a count
        self.assertEqual(results.record(self.s)["members"], 7)
        with open(ejson, "w") as f:
            json.dump({"solver": "acc", "members": [1, 2, 3]}, f)          # a list
        self.assertEqual(results.record(self.s)["members"], 3)


if __name__ == "__main__":
    filt = sys.argv[1] if len(sys.argv) > 1 else ""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for case in (RasterTests, RasterRobustnessTests, PdfTests, BasemapTests, StudyTests,
                 NoDg2Tests, BundleTests, EngineTests, NetTests, ServerTests, CompilerProbeTests,
                 LowFindingsTests, EnsembleResultsTests, QgisPluginLogicTests):
        for t in loader.loadTestsFromTestCase(case):
            if filt in t.id():
                suite.addTest(t)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if res.wasSuccessful() else 1)
