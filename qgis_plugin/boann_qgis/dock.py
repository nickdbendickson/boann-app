"""The Boann dock: one study at a time, set up from the project's layers and the map, checked,
run in the background, and its results loaded as layers."""
import json
import os

from qgis.core import (QgsCoordinateTransform, QgsMapLayerProxyModel, QgsPointXY, QgsProject,
                       QgsRectangle, QgsWkbTypes)
from qgis.gui import (QgsMapLayerComboBox, QgsMapToolEmitPoint, QgsMapToolExtent, QgsRubberBand,
                      QgsVertexMarker)
from qgis.PyQt.QtCore import QTimer, QUrl
from qgis.PyQt.QtGui import QColor, QDesktopServices
from qgis.PyQt.QtWidgets import (QCheckBox, QComboBox, QDockWidget, QDoubleSpinBox, QFileDialog,
                                 QFormLayout, QGroupBox, QHBoxLayout, QInputDialog, QLabel,
                                 QLineEdit, QMessageBox, QProgressBar, QPushButton, QScrollArea,
                                 QTextBrowser, QVBoxLayout, QWidget)

from . import common
from .common import checks, engine, results


def _spin(v, lo, hi, step, dec=2, suffix=""):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSingleStep(step)
    s.setValue(v)
    if suffix:
        s.setSuffix(" " + suffix)
    return s


class BoannDock(QDockWidget):
    def __init__(self, iface, parent=None):
        super().__init__("Boann flood study", parent or iface.mainWindow())
        self.setObjectName("BoannDock")
        self.iface = iface
        self.canvas = iface.mapCanvas()
        self.workspace = common.WORKSPACE
        self.study = None
        self.run = None
        self.breach_xy = None          # in the DEM's CRS
        self.outlet = None
        self.dem_key = None
        self.tool = None
        self.prev_tool = None
        self.timer = QTimer(self)
        self.timer.setInterval(1000)
        self.timer.timeout.connect(self._poll)
        self.marks = []
        self.band = QgsRubberBand(self.canvas, QgsWkbTypes.PolygonGeometry)
        self.band.setColor(QColor(255, 213, 79, 40))
        self.band.setStrokeColor(QColor(255, 179, 0))
        self.band.setWidth(2)
        self._build()
        self._load_studies()

    # ------------------------------------------------------------ layout

    def _build(self):
        body = QWidget()
        lay = QVBoxLayout(body)
        # study
        row = QHBoxLayout()
        self.studyBox = QComboBox()
        self.studyBox.currentIndexChanged.connect(self._open_selected)
        newBtn = QPushButton("New")
        newBtn.clicked.connect(self._new_study)
        folderBtn = QPushButton("Folder...")
        folderBtn.clicked.connect(self._pick_folder)
        row.addWidget(QLabel("Study"))
        row.addWidget(self.studyBox, 1)
        row.addWidget(newBtn)
        row.addWidget(folderBtn)
        lay.addLayout(row)
        self.folderLabel = QLabel()
        self.folderLabel.setWordWrap(True)
        self.folderLabel.setStyleSheet("color: #66717e; font-size: 11px")
        lay.addWidget(self.folderLabel)
        # terrain and area
        g = QGroupBox("Terrain and area")
        f = QFormLayout(g)
        self.demBox = QgsMapLayerComboBox()
        self.demBox.setFilters(QgsMapLayerProxyModel.RasterLayer)
        f.addRow("DEM layer", self.demBox)
        ab = QHBoxLayout()
        b1 = QPushButton("Map view")
        b1.clicked.connect(self._area_from_view)
        b2 = QPushButton("Draw")
        b2.clicked.connect(self._area_draw)
        b3 = QPushButton("Whole DEM")
        b3.clicked.connect(lambda: self._set_area(None))
        for b in (b1, b2, b3):
            ab.addWidget(b)
        f.addRow("Area", ab)
        self.areaLabel = QLabel("the whole DEM")
        f.addRow("", self.areaLabel)
        wb = QHBoxLayout()
        b4 = QPushButton("Find watershed...")
        b4.setToolTip("Click the outlet on the stream: the app traces what drains to it")
        b4.clicked.connect(self._watershed_tool)
        self.fitBtn = QPushButton("Fit area to it")
        self.fitBtn.setEnabled(False)
        self.fitBtn.clicked.connect(self._fit_ws)
        wb.addWidget(b4)
        wb.addWidget(self.fitBtn)
        f.addRow("Watershed", wb)
        self.wsLabel = QLabel("")
        self.wsLabel.setWordWrap(True)
        f.addRow("", self.wsLabel)
        lay.addWidget(g)
        # accuracy
        g = QGroupBox("Accuracy and settings")
        f = QFormLayout(g)
        self.presetBox = QComboBox()
        for k, p in common.PRESETS.items():
            self.presetBox.addItem("{}: {}".format(p["label"], p["about"]), k)
        f.addRow("Accuracy", self.presetBox)
        self.hours = _spin(24, 0.05, 720, 1, 2, "h")
        f.addRow("Run length", self.hours)
        self.rough = _spin(0.05, 0.01, 0.25, 0.005, 3)
        f.addRow("Manning's n", self.rough)
        self.lc = QCheckBox("Manning's n from NLCD land cover (lower 48)")
        f.addRow("", self.lc)
        self.qt = QCheckBox("Quadtree grid: bigger cells where the ground is flat (acc, fv; "
                            "bridges included)")
        f.addRow("", self.qt)
        self.qtTol = QComboBox()
        for v, t in ((0.10, "10 cm (most detail)"), (0.25, "25 cm"), (0.50, "50 cm (fewest cells)")):
            self.qtTol.addItem(t, v)
        self.qtTol.setToolTip("Cells grow to 2, 4 or 8 times where the ground under them varies "
                              "less than this; channels, breaklines, inflows, culverts and gauges "
                              "keep the finest cell.")
        f.addRow("Bigger cells below", self.qtTol)
        lay.addWidget(g)
        # water
        g = QGroupBox("Water")
        f = QFormLayout(g)
        bb = QHBoxLayout()
        b5 = QPushButton("Place breach...")
        b5.clicked.connect(self._breach_tool)
        b6 = QPushButton("Remove")
        b6.clicked.connect(self._clear_breach)
        bb.addWidget(b5)
        bb.addWidget(b6)
        f.addRow("Breach", bb)
        self.breachLabel = QLabel("none")
        f.addRow("", self.breachLabel)
        self.peak = _spin(500, 0, 1e6, 50, 1, "m3/s")
        self.tp = _spin(0.5, 0.01, 100, 0.25, 2, "h")
        self.dur = _spin(6, 0.02, 500, 1, 2, "h")
        f.addRow("Peak flow", self.peak)
        f.addRow("Time to peak", self.tp)
        f.addRow("Duration", self.dur)
        self.rainMm = _spin(0, 0, 2000, 5, 1, "mm")
        self.rainH = _spin(6, 0.01, 240, 1, 2, "h")
        f.addRow("Rain total", self.rainMm)
        f.addRow("Rain over", self.rainH)
        # a rain series authored in the Boann app (any [hour, mm/h] points) is kept whole: the
        # two boxes cannot hold it, so they are greyed out until the person chooses to replace it
        self.rain_series = None
        self.rainLabel = QLabel("")
        self.rainLabel.setWordWrap(True)
        self.rainLabel.setStyleSheet("color: #66717e; font-size: 11px")
        self.rainReplace = QPushButton("Replace with the boxes")
        self.rainReplace.setToolTip("Drop the rain series set in the Boann app and use the total "
                                    "and hours above instead")
        self.rainReplace.clicked.connect(self._drop_rain_series)
        self.rainReplace.setVisible(False)
        rr = QHBoxLayout()
        rr.addWidget(self.rainLabel, 1)
        rr.addWidget(self.rainReplace)
        f.addRow("", rr)
        self.ens = QCheckBox("Ensemble: several runs, then the spread")
        self.ens.setToolTip("Every combination of the Manning's n factors and the inflow "
                            "factors is one run (up to 24). The maps are the median peak "
                            "depth and the share of runs reaching 0.3 m.")
        self.ensN = QLineEdit()
        self.ensN.setPlaceholderText("0.8, 1, 1.2")
        self.ensQ = QLineEdit()
        self.ensQ.setPlaceholderText("0.75, 1, 1.25")
        f.addRow(self.ens)
        f.addRow("n factors", self.ensN)
        f.addRow("inflow factors", self.ensQ)
        lay.addWidget(g)
        # structures, gauges
        g = QGroupBox("Culverts, bridges, breaklines, weirs, gauges (layers)")
        f = QFormLayout(g)
        self.culvBox = self._layer_box(QgsMapLayerProxyModel.LineLayer)
        self.culvBox.setToolTip("Lines from the upstream end to the downstream end. Fields used: "
                                "name, shape (box/pipe), span, rise (or diameter), barrels, "
                                "inv_up, inv_dn, n, inlet, blocked, block_method (metres). Runs on {}."
                                .format(common.solver_phrase(common.CULVERT_SOLVERS)))
        self.bridgeBox = self._layer_box(QgsMapLayerProxyModel.LineLayer)
        self.bridgeBox.setToolTip("Lines along the upstream deck edge, abutment to abutment. "
                                  "Fields used: name, deck_top, low_chord, piers, pier_width "
                                  "(metres). Runs on {}, including the quadtree."
                                  .format(common.solver_phrase(common.BRIDGE_SOLVERS)))
        self.breakBox = self._layer_box(QgsMapLayerProxyModel.LineLayer)
        self.breakBox.setToolTip("Lines along the top of road and rail fills, levees and dam "
                                 "crests. Field used: crest_z (metres; empty = the highest "
                                 "ground across the line from the DEM). Runs on {}."
                                 .format(common.solver_phrase(common.BREAKLINE_SOLVERS)))
        self.structBox = self._layer_box(QgsMapLayerProxyModel.LineLayer)
        self.structBox.setToolTip("Weirs, roads, gates and pumps. The type field is weir, road, "
                                  "gate or pump. A road may name a culvert; a gate needs opening "
                                  "(m); a pump needs on (m) and q (m3/s). Runs on {} on the "
                                  "uniform grid, not on the quadtree.".format(
                                      common.solver_phrase(common.STRUCTURE_SOLVERS)))
        self.gaugeBox = self._layer_box(QgsMapLayerProxyModel.PointLayer)
        f.addRow("Culverts", self.culvBox)
        f.addRow("Bridges", self.bridgeBox)
        f.addRow("Breaklines", self.breakBox)
        f.addRow("Weirs, roads, gates, pumps", self.structBox)
        f.addRow("Gauges", self.gaugeBox)
        lay.addWidget(g)
        # check and run
        row = QHBoxLayout()
        self.checkBtn = QPushButton("Check")
        self.checkBtn.clicked.connect(self._check)
        self.runBtn = QPushButton("Run")
        self.runBtn.setStyleSheet("font-weight: bold")
        self.runBtn.clicked.connect(self._run)
        self.cancelBtn = QPushButton("Cancel")
        self.cancelBtn.setEnabled(False)
        self.cancelBtn.clicked.connect(self._cancel)
        for b in (self.checkBtn, self.runBtn, self.cancelBtn):
            row.addWidget(b)
        lay.addLayout(row)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setVisible(False)
        lay.addWidget(self.bar)
        self.out = QTextBrowser()
        self.out.setOpenExternalLinks(True)
        self.out.setMinimumHeight(160)
        lay.addWidget(self.out)
        row = QHBoxLayout()
        self.loadBtn = QPushButton("Load results")
        self.loadBtn.clicked.connect(self._load_results)
        self.reportBtn = QPushButton("Open report")
        self.reportBtn.clicked.connect(self._open_report)
        self.openBtn = QPushButton("Open folder")
        self.openBtn.clicked.connect(lambda: self.study and QDesktopServices.openUrl(
            QUrl.fromLocalFile(self.study.folder)))
        for b in (self.loadBtn, self.reportBtn, self.openBtn):
            row.addWidget(b)
        lay.addLayout(row)
        info = QLabel("Boann app {}. Studies are shared with the Boann app. For planning and "
                      "screening; not an official hazard classification.".format(
                          common.APP_VERSION))
        info.setWordWrap(True)
        info.setStyleSheet("color: #66717e; font-size: 11px")
        lay.addWidget(info)
        lay.addStretch(1)
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setWidget(body)
        self.setWidget(sc)

    def _layer_box(self, filt):
        b = QgsMapLayerComboBox()
        b.setFilters(filt)
        b.setAllowEmptyLayer(True)
        b.setLayer(None)
        return b

    # ------------------------------------------------------------ studies

    def _say(self, html):
        self.out.setHtml(html)

    def _load_studies(self, select=None):
        os.makedirs(self.workspace, exist_ok=True)
        self.folderLabel.setText("Studies folder: " + self.workspace)
        self.studyBox.blockSignals(True)
        self.studyBox.clear()
        items = []
        for n in sorted(os.listdir(self.workspace)):
            p = os.path.join(self.workspace, n, "study.json")
            if os.path.isfile(p):
                try:
                    with open(p, encoding="utf-8") as f:
                        items.append((json.load(f).get("name", n), n))
                except (OSError, ValueError):
                    continue
        for name, sid in items:
            self.studyBox.addItem(name, sid)
        self.studyBox.blockSignals(False)
        if select:
            i = self.studyBox.findData(select)
            if i >= 0:
                self.studyBox.setCurrentIndex(i)
        self._open_selected()

    def _pick_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Studies folder", self.workspace)
        if d:
            self.workspace = d
            self._load_studies()

    def _new_study(self):
        name, ok = QInputDialog.getText(self, "New study", "Name", text="New study")
        if not ok or not name:
            return
        sid = common.new_study_id(self.workspace, name)
        s = common.Study(os.path.join(self.workspace, sid))
        s.cfg["name"] = name
        s.save()
        self._load_studies(select=sid)

    def _open_selected(self):
        sid = self.studyBox.currentData()
        self._clear_marks()
        if not sid:
            self.study = None
            return
        self.study = common.Study(os.path.join(self.workspace, sid))
        c = self.study.cfg
        i = self.presetBox.findData(c["preset"])
        self.presetBox.setCurrentIndex(max(i, 0))
        self.hours.setValue(c["hours"])
        self.rough.setValue(c["roughness"])
        self.lc.setChecked(bool(c.get("landcover")))
        e = c.get("ensemble") or {}
        self.ens.setChecked(bool(e.get("on")))
        self.ensN.setText(", ".join("{:g}".format(v) for v in e.get("nscale") or []))
        self.ensQ.setText(", ".join("{:g}".format(v) for v in e.get("qscale") or []))
        self.qt.setChecked(c.get("mesh") == "quadtree")
        j = self.qtTol.findData(c.get("mesh_tol", 0.10))
        self.qtTol.setCurrentIndex(max(j, 0))
        self.breach_xy = None
        for q in c["inflows"]:
            if q.get("kind") == "breach" and q.get("breach"):
                self.breach_xy = (q["x"], q["y"])
                b = q["breach"]
                self.peak.setValue(b.get("peak") or 500)
                self.tp.setValue(b.get("tp") or 0.5)
                self.dur.setValue(b.get("duration") or 6)
        self._show_rain(c.get("rain"))
        self.outlet = c.get("watershed")
        self.fitBtn.setEnabled(bool(self.outlet))
        self.wsLabel.setText(self._ws_text())
        self.dem_key = None
        if c.get("dem"):
            for lyr in QgsProject.instance().mapLayers().values():
                try:
                    if os.path.normpath(lyr.source()) == os.path.normpath(c["dem"]):
                        self.demBox.setLayer(lyr)
                except Exception:
                    pass
        self._show_area()
        self._show_breach()
        has = results.has_results(os.path.join(self.study.model, "results"))
        self._say("<b>{}</b><br>{}".format(c["name"], "Results are there: Load results or Open "
                  "report." if has else "Set it up, then Check and Run."))

    # ------------------------------------------------------------ map helpers

    def _dem_layer(self):
        lyr = self.demBox.currentLayer()
        if lyr is None:
            raise common.StudyError("pick a DEM layer")
        return lyr

    def _to_dem(self, pt):
        lyr = self._dem_layer()
        src = self.canvas.mapSettings().destinationCrs()
        return common.to_dem_crs(lyr.crs(), src, pt.x(), pt.y())

    def _from_dem(self, x, y):
        lyr = self.demBox.currentLayer()
        dst = self.canvas.mapSettings().destinationCrs()
        if lyr is None or lyr.crs() == dst:
            return QgsPointXY(x, y)
        t = QgsCoordinateTransform(lyr.crs(), dst, QgsProject.instance())
        return t.transform(QgsPointXY(x, y))

    def _use_tool(self, tool):
        self.prev_tool = self.canvas.mapTool()
        self.tool = tool
        self.canvas.setMapTool(tool)

    def _done_tool(self):
        if self.prev_tool is not None:
            self.canvas.setMapTool(self.prev_tool)
        self.tool = None

    def _clear_marks(self):
        for m in self.marks:
            self.canvas.scene().removeItem(m)
        self.marks = []
        self.band.reset(QgsWkbTypes.PolygonGeometry)

    def _mark(self, x, y, colour, icon=QgsVertexMarker.ICON_TRIANGLE):
        m = QgsVertexMarker(self.canvas)
        m.setCenter(self._from_dem(x, y))
        m.setColor(QColor(colour))
        m.setIconType(icon)
        m.setIconSize(14)
        m.setPenWidth(3)
        self.marks.append(m)

    # ------------------------------------------------------------ area

    def _set_area(self, box):
        if self.study is None:
            return
        self.study.cfg["area"] = box
        self.study.save()
        self._show_area()

    def _show_area(self):
        self.band.reset(QgsWkbTypes.PolygonGeometry)
        a = self.study.cfg.get("area") if self.study else None
        if not a:
            self.areaLabel.setText("the whole DEM")
            return
        k = 1.0
        try:
            k = self.study.k
        except Exception:
            pass
        self.areaLabel.setText("{:.2f} x {:.2f} km".format((a[2] - a[0]) * k / 1000,
                                                          (a[3] - a[1]) * k / 1000))
        for x, y in ((a[0], a[1]), (a[2], a[1]), (a[2], a[3]), (a[0], a[3])):
            try:
                self.band.addPoint(self._from_dem(x, y))
            except Exception:
                return

    def _rect_to_dem(self, r):
        lyr = self._dem_layer()
        src = self.canvas.mapSettings().destinationCrs()
        if src != lyr.crs():
            r = QgsCoordinateTransform(src, lyr.crs(), QgsProject.instance()).transformBoundingBox(r)
        r = r.intersect(lyr.extent())
        if r.isEmpty():
            raise common.StudyError("the area does not overlap the DEM")
        return [r.xMinimum(), r.yMinimum(), r.xMaximum(), r.yMaximum()]

    def _area_from_view(self):
        try:
            self._set_area(self._rect_to_dem(self.canvas.extent()))
        except common.StudyError as e:
            QMessageBox.warning(self, "Boann", str(e))

    def _area_draw(self):
        t = QgsMapToolExtent(self.canvas)

        def got(r):
            self._done_tool()
            try:
                self._set_area(self._rect_to_dem(QgsRectangle(r)))
            except common.StudyError as e:
                QMessageBox.warning(self, "Boann", str(e))
        t.extentChanged.connect(got)
        self._use_tool(t)

    # ------------------------------------------------------------ breach

    def _point_tool(self, then):
        t = QgsMapToolEmitPoint(self.canvas)

        def got(pt, _button):
            self._done_tool()
            try:
                then(*self._to_dem(pt))
            except common.StudyError as e:
                QMessageBox.warning(self, "Boann", str(e))
        t.canvasClicked.connect(got)
        self._use_tool(t)

    def _breach_tool(self):
        self.iface.messageBar().pushInfo("Boann", "Click where the breach water enters, just "
                                         "downstream of the dam on the valley floor")
        self._point_tool(self._set_breach)

    def _set_breach(self, x, y):
        self.breach_xy = (x, y)
        self._show_breach()

    def _clear_breach(self):
        self.breach_xy = None
        self._show_breach()

    def _show_breach(self):
        self._clear_marks_kind()
        if self.breach_xy:
            self.breachLabel.setText("at {:.1f}, {:.1f}".format(*self.breach_xy))
            self._mark(*self.breach_xy, "#d32f2f")
        else:
            self.breachLabel.setText("none")
        self._show_area()

    def _clear_marks_kind(self):
        for m in self.marks:
            self.canvas.scene().removeItem(m)
        self.marks = []

    # ------------------------------------------------------------ rain

    def _show_rain(self, series):
        """The study's rain in the form. A uniform block (what the boxes write) fills the two
        boxes; any other series (a hyetograph from the Boann app) is kept whole in
        self.rain_series and the boxes are greyed out, so Check and Run do not rewrite it."""
        blk = common.rain_block_of(series)
        self.rain_series = series if series and blk is None else None
        if blk is not None:
            self.rainMm.setValue(blk[0])
            self.rainH.setValue(blk[1])
        elif not series:
            self.rainMm.setValue(0)
        held = self.rain_series is not None
        self.rainMm.setEnabled(not held)
        self.rainH.setEnabled(not held)
        self.rainReplace.setVisible(held)
        if held:
            hours = float(self.study.cfg.get("hours") or 0) if self.study is not None else 0.0
            depth = common.rain_depth_m(series, hours) * 1000.0
            self.rainLabel.setText("Rain series from the Boann app: {} points, {:.1f} mm over "
                                   "the run. It is kept as it is.".format(len(series), depth))
        else:
            self.rainLabel.setText("")

    def _drop_rain_series(self):
        self._show_rain(None)

    # ------------------------------------------------------------ watershed

    def _watershed_tool(self):
        self.iface.messageBar().pushInfo("Boann", "Click the watershed's outlet, on the stream")
        self._point_tool(self._find_ws)

    def _find_ws(self, x, y):
        from boann_app import watershed
        self._sync_dem()
        g = self.study.source_dem()
        try:
            r = watershed.find(g, x, y, self.study.k)
        except watershed.WatershedError as e:      # e.g. a DEM in degrees: shown, not run
            raise common.StudyError(str(e))
        t = r["grid"]
        self.outlet = {"outlet": r["outlet"], "area_km2": round(r["area_km2"], 4),
                       "bbox": r["bbox"], "touches_edge": r["touches_edge"],
                       "bounds": list(t.bounds)}
        self.study.cfg["watershed"] = self.outlet
        self.study.save()
        # show it: a GeoTIFF of the watershed, loaded once
        import numpy as np
        inputs = os.path.join(self.study.folder, "inputs")
        os.makedirs(inputs, exist_ok=True)
        np.savez_compressed(os.path.join(inputs, "watershed.npz"), mask=r["mask"])
        out = os.path.join(inputs, "watershed.tif")
        common.raster.write_geotiff(out, common.raster.Grid(
            np.where(r["mask"], 1.0, np.nan), t.xll, t.yll, t.dx, t.epsg, t.units))
        from qgis.core import QgsRasterLayer
        for lyr in QgsProject.instance().mapLayersByName("Watershed: " + self.study.cfg["name"]):
            QgsProject.instance().removeMapLayer(lyr.id())
        lyr = QgsRasterLayer(out, "Watershed: " + self.study.cfg["name"])
        if lyr.isValid():
            lyr.setOpacity(0.35)
            QgsProject.instance().addMapLayer(lyr)
        self.fitBtn.setEnabled(True)
        self.wsLabel.setText(self._ws_text())

    def _ws_text(self):
        w = self.outlet
        if not w:
            return ""
        return "{:.3g} km2 above the outlet{}".format(
            w["area_km2"], "; it reaches the DEM's edge (part may be outside)"
            if w.get("touches_edge") else "")

    def _fit_ws(self):
        w = self.outlet
        if not w:
            return
        b = w["bbox"]
        m = 0.05 * max(b[2] - b[0], b[3] - b[1])
        self._set_area([b[0] - m, b[1] - m, b[2] + m, b[3] + m])

    # ------------------------------------------------------------ settings to the study

    def _sync_dem(self):
        """The DEM layer as the study's DEM file (written to the study when QGIS has to)."""
        if self.study is None:
            raise common.StudyError("make or pick a study first (New)")
        lyr = self._dem_layer()
        a = self.study.cfg.get("area")
        key = (lyr.id(), lyr.source(), tuple(a) if a else None)
        if key != self.dem_key or not self.study.cfg.get("dem"):
            ext = QgsRectangle(*a) if a else None
            path = common.dem_file(lyr, self.study.folder, ext)
            if path != self.study.cfg.get("dem"):
                self.study.update({"dem": path})
            self.dem_key = key

    def _gather(self):
        self._sync_dem()
        crs = self._dem_layer().crs()
        c = {"preset": self.presetBox.currentData(), "hours": self.hours.value(),
             "roughness": self.rough.value(), "landcover": self.lc.isChecked(),
             "area": self.study.cfg.get("area"), "watershed": self.outlet,
             "mesh": "quadtree" if self.qt.isChecked() else "uniform",
             "mesh_tol": self.qtTol.currentData(),
             "ensemble": {"on": True, "nscale": self.ensN.text(), "qscale": self.ensQ.text()}
             if self.ens.isChecked() else None}
        inflows = [q for q in self.study.cfg["inflows"] if q.get("kind") != "breach"]
        if self.breach_xy:
            b = {"peak": self.peak.value(), "tp": self.tp.value(),
                 "duration": self.dur.value(), "base": 0.0}
            inflows.insert(0, {"name": "breach", "x": self.breach_xy[0], "y": self.breach_xy[1],
                               "kind": "breach", "breach": b,
                               "series": common.breach_series(b["peak"], b["tp"], b["duration"])})
        c["inflows"] = inflows
        # a series from the Boann app is kept as it is; the boxes only write a uniform block
        c["rain"] = (self.rain_series if self.rain_series is not None else
                     common.rain_block(self.rainMm.value(), self.rainH.value()))
        if self.culvBox.currentLayer() is not None:
            c["culverts"] = common.culverts_from(self.culvBox.currentLayer(), crs)
        if self.bridgeBox.currentLayer() is not None:
            c["bridges"] = common.bridges_from(self.bridgeBox.currentLayer(), crs)
        if self.breakBox.currentLayer() is not None:
            c["breaklines"] = common.breaklines_from(self.breakBox.currentLayer(), crs)
        if self.structBox.currentLayer() is not None:
            c["structures"] = common.structures_from(self.structBox.currentLayer(), crs)
        if self.gaugeBox.currentLayer() is not None:
            c["gauges"] = common.points_from(self.gaugeBox.currentLayer(), crs)
        self.study.update(c)
        self.study.save()

    # ------------------------------------------------------------ check and run

    def _findings_html(self, findings, summary):
        col = {"stop": "#b3261e", "warn": "#9a6700", "ok": "#2e7d32"}
        sym = {"stop": "STOP", "warn": "!", "ok": "ok"}
        rows = "".join('<li style="color:{}"><b>{}</b> {}</li>'.format(
            col[lv], sym[lv], t.replace("<", "&lt;")) for lv, t in findings)
        return "<ul style='margin-left:-20px'>{}</ul>".format(rows)

    def _check(self):
        try:
            self._gather()
        except Exception as e:
            self._say("<b style='color:#b3261e'>{}</b>".format(e))
            return None
        findings, summary = checks.run_checks(self.study)
        self._say(self._findings_html(findings, summary))
        return findings, summary

    def _run(self):
        if self.run is not None and self.run.state in ("starting", "running", "cancelling"):
            return
        r = self._check()
        if r is None:
            return
        findings, summary = r
        if checks.blocking(findings):
            self._say(self.out.toHtml() + "<p><b>Fix the items marked STOP first.</b></p>")
            return
        self.study.clear_results()
        case = self.study.write_model()
        try:
            self.run = engine.Run(case, self.study.engine_solver, summary.get("cells"),
                                   ensemble=self.study.cfg.get("ensemble"))
        except Exception as e:
            self._say("<b style='color:#b3261e'>Boann could not start: {}</b>".format(e))
            return
        self.bar.setValue(0)
        self.bar.setVisible(True)
        self.runBtn.setEnabled(False)
        self.cancelBtn.setEnabled(True)
        self.timer.start()

    def _cancel(self):
        if self.run is not None:
            self.run.cancel()

    def _poll(self):
        r = self.run
        if r is None:
            self.timer.stop()
            return
        if r.members_total:
            # "member k/N" is printed before member k runs
            started = r.members_done or 0
            finished = started if r.state not in ("starting", "running", "cancelling") else max(0, started - 1)
            self.bar.setValue(int(1000 * min(1.0, finished / float(r.members_total))))
            self.bar.setFormat("member {} of {}".format(started, r.members_total))
        elif r.sim_h:
            self.bar.setValue(int(1000 * min(1.0, r.t_h / r.sim_h)))
            self.bar.setFormat("{:.2f} of {:.1f} h".format(r.t_h, r.sim_h))
        if r.state in ("starting", "running", "cancelling"):
            return
        self.timer.stop()
        self.runBtn.setEnabled(True)
        self.cancelBtn.setEnabled(False)
        self.bar.setVisible(False)
        if r.state == "done":
            try:
                common.finish(self.study)
                self._load_results()
                m = results.mass(self.study)
                rec = results.record(self.study) or {}
                err = None if m is None else m.get("error_pct")
                if err is not None and err == err:
                    extra = "Volume error {:.4f} %.".format(err)
                elif m is not None:
                    extra = "Volume error could not be read."
                elif rec.get("ensemble"):
                    extra = "Ensemble of {} runs.".format(rec.get("members"))
                else:
                    extra = "No volume check."
                self._say("<b>Done</b> in {:.0f} s. {}<br>Report: <a href='{}'>"
                          "run_report.pdf</a>".format(
                              r.status()["elapsed_s"], extra,
                              QUrl.fromLocalFile(os.path.join(results.results_dir(self.study),
                                                              "run_report.pdf")).toString()))
            except Exception as e:
                self._say("<b>The run finished, but: {}</b>".format(e))
        else:
            self._say("<b style='color:#b3261e'>{}</b><pre>{}</pre>".format(
                r.error or r.state, "\n".join(r.log[-25:]).replace("<", "&lt;")))

    def _load_results(self):
        if self.study is None:
            return
        if not results.has_results(results.results_dir(self.study)):
            self._say("No results yet: Run the study first.")
            return
        common.load_results(self.study)

    def _open_report(self):
        if self.study is None:
            return
        p = os.path.join(results.results_dir(self.study), "run_report.pdf")
        if not os.path.isfile(p):
            try:
                p = common.report.write(self.study)
            except Exception as e:
                self._say("No report: {}".format(e))
                return
        QDesktopServices.openUrl(QUrl.fromLocalFile(p))

    def shutdown(self):
        self.timer.stop()
        if self.run is not None:
            self.run.cancel()
        self._clear_marks()
        self.band.reset(QgsWkbTypes.PolygonGeometry)
        if self.tool is not None:
            self._done_tool()
