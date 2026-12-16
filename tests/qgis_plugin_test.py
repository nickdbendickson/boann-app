"""The QGIS plugin in a headless QGIS: the Processing tools and the dock, on a small valley.

    python3 tests/qgis_plugin_test.py <unpacked plugin folder>

(the folder holding boann_qgis/, from tools/build_qgis_plugin.py). Needs QGIS's Python
bindings (python3-qgis) and a C++ compiler or prebuilt kernels for Boann's CPU build."""
import os
import shutil
import sys
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
for p in ("/usr/share/qgis/python/plugins",):
    if os.path.isdir(p):
        sys.path.insert(0, p)
sys.path.insert(0, os.path.abspath(sys.argv[1]))

from qgis.core import (QgsApplication, QgsCoordinateReferenceSystem, QgsFeature,  # noqa: E402
                       QgsGeometry, QgsPointXY, QgsProcessingFeedback, QgsProject,
                       QgsRasterLayer, QgsVectorLayer)

app = QgsApplication([], False)
app.initQgis()
from processing.core.Processing import Processing  # noqa: E402
Processing.initialize()
import processing  # noqa: E402

from boann_qgis.provider import BoannProvider  # noqa: E402
from run_tests import valley  # noqa: E402

fails = []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what, flush=True)
    if not ok:
        fails.append(what)


tmp = tempfile.mkdtemp()
os.environ["HOME"] = tmp
try:
    provider = BoannProvider()                       # kept: the registry does not own it
    QgsApplication.processingRegistry().addProvider(provider)
    dem_path, src = valley(tmp)
    dem = QgsRasterLayer(dem_path, "valley")
    check(dem.isValid(), "the valley DEM loads")
    # valley() writes a terse WKT1 .prj that newer PROJ builds refuse to read into a CRS
    # ("missing CONVERSION node"), leaving the layer with no CRS; give it its real one (the
    # vector inputs below are already EPSG:26914) so the tools can place points on the DEM.
    dem.setCrs(QgsCoordinateReferenceSystem("EPSG:26914"))
    check(dem.crs().isValid(), "the valley DEM has a CRS")
    QgsProject.instance().addMapLayer(dem)
    cul = QgsVectorLayer("LineString?crs=EPSG:26914&field=name:string&field=shape:string"
                         "&field=rise:double&field=barrels:integer", "culverts", "memory")
    f = QgsFeature(cul.fields())
    f.setGeometry(QgsGeometry.fromPolylineXY([QgsPointXY(src[0] + 300, src[1]),
                                              QgsPointXY(src[0] + 320, src[1])]))
    f.setAttributes(["c1", "pipe", 1.2, 2])
    cul.dataProvider().addFeatures([f])
    gau = QgsVectorLayer("Point?crs=EPSG:26914&field=name:string", "gauges", "memory")
    g = QgsFeature(gau.fields())
    g.setGeometry(QgsGeometry.fromPointXY(QgsPointXY(src[0] + 100, src[1])))
    g.setAttributes(["g1"])
    gau.dataProvider().addFeatures([g])
    brk = QgsVectorLayer("LineString?crs=EPSG:26914&field=name:string&field=crest_z:double",
                         "breaklines", "memory")
    b = QgsFeature(brk.fields())
    b.setGeometry(QgsGeometry.fromPolylineXY([QgsPointXY(src[0] + 500, src[1] - 200),
                                              QgsPointXY(src[0] + 510, src[1]),
                                              QgsPointXY(src[0] + 500, src[1] + 200)]))
    b.setAttributes(["fill", 403.5])
    brk.dataProvider().addFeatures([b])
    QgsProject.instance().addMapLayers([cul, gau, brk])
    ws = os.path.join(tmp, "studies")
    r = processing.run("boann:runstudy", {
        "DEM": dem, "PRESET": 0, "HOURS": 0.5, "N": 0.05, "LANDCOVER": False,
        "BREACH": "{},{} [EPSG:26914]".format(*src), "PEAK": 60, "TP": 0.2, "DURATION": 0.5,
        "RAIN_MM": 0, "RAIN_H": 1, "CULVERTS": cul, "GAUGES": gau, "NAME": "Plugin test",
        "BREAKLINES": brk, "QUADTREE": True, "QUADTREE_TOL": 0.25,
        "FOLDER": ws}, feedback=QgsProcessingFeedback())
    check(os.path.isfile(r["DEPTH"]) and os.path.isfile(r["REPORT"]), "runstudy writes depth "
          "and the report")
    model = os.path.join(ws, "plugin_test", "model")
    check("c1 " in open(os.path.join(model, "culverts.txt")).read(), "the culvert layer reached "
          "Boann")
    case = open(os.path.join(model, "case.toml")).read()
    check('kind = "quadtree"' in case and "breaklines.geojson" in case and
          os.path.isfile(os.path.join(model, "results", "run_blocks.asc")),
          "the breakline layer and the quadtree reached Boann")
    names = [lyr.name() for lyr in QgsProject.instance().mapLayers().values()]
    check("Peak depth (m)" in names and "Hazard class (ARR 2019)" in names, "result layers load")
    out = os.path.join(tmp, "ws.tif")
    w = processing.run("boann:watershed", {"DEM": dem, "OUTLET": "{},{} [EPSG:26914]".format(
        src[0] + 600, src[1]), "OUTPUT": out}, feedback=QgsProcessingFeedback())
    check(w["AREA_KM2"] > 0 and os.path.isfile(out), "watershed tool")
    # the dock, with a stand-in for QGIS's interface
    from qgis.gui import QgsMapCanvas, QgsMessageBar
    from qgis.PyQt.QtWidgets import QMainWindow

    class Iface(object):
        def __init__(self):
            self.mw, self.c, self.mb = QMainWindow(), QgsMapCanvas(), QgsMessageBar()
            self.c.setDestinationCrs(QgsCoordinateReferenceSystem("EPSG:3857"))

        def mapCanvas(self):
            return self.c

        def mainWindow(self):
            return self.mw

        def messageBar(self):
            return self.mb

    from boann_qgis.dock import BoannDock
    d = BoannDock(Iface())
    d.workspace = ws
    d._load_studies(select="plugin_test")
    check(d.study is not None and d.breach_xy is not None, "the dock opens the study")
    d.demBox.setLayer(dem)
    d.rainMm.setValue(20)
    d.rainH.setValue(0.5)
    d._run()
    t0 = time.time()
    while d.timer.isActive() and time.time() - t0 < 300:
        app.processEvents()
        time.sleep(0.2)
    check("Done" in d.out.toPlainText(), "the dock runs the study: " + d.out.toPlainText()[:200])
    d.shutdown()
finally:
    app.exitQgis()
    shutil.rmtree(tmp, ignore_errors=True)
print("{} failed".format(len(fails)) if fails else "all passed")
sys.exit(1 if fails else 0)
