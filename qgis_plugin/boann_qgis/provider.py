"""Processing tools: run a Boann flood study, and find a watershed. They take layers and
numbers, so they work in models, batch runs and scripts."""
import os
import time

from qgis.core import (QgsProcessing, QgsProcessingAlgorithm, QgsProcessingException,
                       QgsProcessingParameterBoolean, QgsProcessingParameterEnum,
                       QgsProcessingParameterExtent, QgsProcessingParameterFeatureSource,
                       QgsProcessingParameterFile, QgsProcessingParameterNumber,
                       QgsProcessingParameterPoint, QgsProcessingParameterRasterDestination,
                       QgsProcessingParameterRasterLayer, QgsProcessingParameterString,
                       QgsProcessingProvider)
from qgis.PyQt.QtGui import QIcon

from . import common
from .common import checks, engine, raster, results

ICON = os.path.join(os.path.dirname(__file__), "icon.png")
PRESET_KEYS = list(common.PRESETS)


class BoannProvider(QgsProcessingProvider):
    def id(self):
        return "boann"

    def name(self):
        return "Boann"

    def icon(self):
        return QIcon(ICON)

    def loadAlgorithms(self):
        self.addAlgorithm(RunStudy())
        self.addAlgorithm(FindWatershed())


class RunStudy(QgsProcessingAlgorithm):
    DEM, EXTENT, PRESET, HOURS, N, LANDCOVER = "DEM", "EXTENT", "PRESET", "HOURS", "N", "LANDCOVER"
    BREACH, PEAK, TP, DUR, RAIN, RAINH = "BREACH", "PEAK", "TP", "DURATION", "RAIN_MM", "RAIN_H"
    CULVERTS, BRIDGES, GAUGES, NAME, FOLDER = "CULVERTS", "BRIDGES", "GAUGES", "NAME", "FOLDER"
    BREAKLINES, STRUCTURES, QUADTREE, QTTOL = "BREAKLINES", "STRUCTURES", "QUADTREE", "QUADTREE_TOL"

    def name(self):
        return "runstudy"

    def displayName(self):
        return "Run a flood study"

    def shortHelpString(self):
        return ("Runs Boann on a DEM: a dam-breach hydrograph at a point and/or rain on the whole "
                "area, culverts, bridges, breaklines and weirs, roads, gates and pumps from line "
                "layers, gauges from a point layer, Manning's n uniform or from "
                "NLCD land cover. Screen = acc 10 m, Everyday = acc 4 m, Final = fv 4 m. The study "
                "is written to a new folder in the studies folder (it opens in the Boann app too; "
                "a name already in use gets -2, -3, ...), the checks run first, and the results "
                "are loaded as layers with a PDF report.")

    def createInstance(self):
        return RunStudy()

    def icon(self):
        return QIcon(ICON)

    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterRasterLayer(self.DEM, "DEM (metres or feet, projected)"))
        self.addParameter(QgsProcessingParameterExtent(self.EXTENT, "Area to model (empty: the whole DEM)", optional=True))
        self.addParameter(QgsProcessingParameterEnum(self.PRESET, "Accuracy", [common.PRESETS[k]["label"] + ": " + common.PRESETS[k]["about"] for k in PRESET_KEYS], defaultValue=1))
        self.addParameter(QgsProcessingParameterNumber(self.HOURS, "Run length (hours)", QgsProcessingParameterNumber.Double, 24.0, minValue=0.05))
        self.addParameter(QgsProcessingParameterNumber(self.N, "Manning's n", QgsProcessingParameterNumber.Double, 0.05, minValue=0.01, maxValue=0.25))
        self.addParameter(QgsProcessingParameterBoolean(self.LANDCOVER, "Manning's n from NLCD land cover (lower 48 states)", False))
        self.addParameter(QgsProcessingParameterPoint(self.BREACH, "Breach (inflow) point", optional=True))
        self.addParameter(QgsProcessingParameterNumber(self.PEAK, "Breach peak flow (m3/s)", QgsProcessingParameterNumber.Double, 500.0, minValue=0.0))
        self.addParameter(QgsProcessingParameterNumber(self.TP, "Time to peak (h)", QgsProcessingParameterNumber.Double, 0.5, minValue=0.01))
        self.addParameter(QgsProcessingParameterNumber(self.DUR, "Hydrograph duration (h)", QgsProcessingParameterNumber.Double, 6.0, minValue=0.02))
        self.addParameter(QgsProcessingParameterNumber(self.RAIN, "Rain total (mm, 0 = none)", QgsProcessingParameterNumber.Double, 0.0, minValue=0.0))
        self.addParameter(QgsProcessingParameterNumber(self.RAINH, "Rain over (hours)", QgsProcessingParameterNumber.Double, 6.0, minValue=0.01))
        self.addParameter(QgsProcessingParameterFeatureSource(self.CULVERTS, "Culverts (lines, upstream end first)", [QgsProcessing.TypeVectorLine], optional=True))
        self.addParameter(QgsProcessingParameterFeatureSource(self.BRIDGES, "Bridges (lines along the upstream deck edge)", [QgsProcessing.TypeVectorLine], optional=True))
        self.addParameter(QgsProcessingParameterFeatureSource(self.BREAKLINES, "Breaklines (road / rail fills, levees: lines along the crest; crest_z field optional)", [QgsProcessing.TypeVectorLine], optional=True))
        self.addParameter(QgsProcessingParameterFeatureSource(self.STRUCTURES, "Weirs, roads, gates and pumps (lines; type field weir, road, gate or pump)", [QgsProcessing.TypeVectorLine], optional=True))
        self.addParameter(QgsProcessingParameterBoolean(self.QUADTREE, "Quadtree grid (bigger cells where the ground is flat; acc and fv, bridges included)", False))
        self.addParameter(QgsProcessingParameterNumber(self.QTTOL, "Quadtree: bigger cells where the ground varies less than (m)", QgsProcessingParameterNumber.Double, 0.10, minValue=0.02, maxValue=2.0))
        self.addParameter(QgsProcessingParameterFeatureSource(self.GAUGES, "Gauges (points)", [QgsProcessing.TypeVectorPoint], optional=True))
        self.addParameter(QgsProcessingParameterString(self.NAME, "Study name", "QGIS study"))
        self.addParameter(QgsProcessingParameterFile(self.FOLDER, "Studies folder", QgsProcessingParameterFile.Folder, defaultValue=common.WORKSPACE, optional=True))

    def processAlgorithm(self, p, context, feedback):
        dem = self.parameterAsRasterLayer(p, self.DEM, context)
        if dem is None:
            raise QgsProcessingException("pick a DEM layer")
        ws = self.parameterAsFile(p, self.FOLDER, context) or common.WORKSPACE
        name = self.parameterAsString(p, self.NAME, context) or "QGIS study"
        # always a new folder (name-2, name-3, ... when the name is taken): an existing study of
        # the same name holds settings this tool does not set (solver / cell overrides, ensemble,
        # losses, edges, height units), which would otherwise drive the run unseen
        folder = os.path.join(ws, common.new_study_id(ws, name))
        s = common.Study(folder)
        s.cfg["name"] = name
        crs = dem.crs()
        ext = None
        if p.get(self.EXTENT):
            ext = self.parameterAsExtent(p, self.EXTENT, context, crs)
        try:
            demfile = common.dem_file(dem, folder, ext)
            cfg = {"dem": demfile, "preset": PRESET_KEYS[self.parameterAsEnum(p, self.PRESET, context)],
                   "hours": self.parameterAsDouble(p, self.HOURS, context),
                   "roughness": self.parameterAsDouble(p, self.N, context),
                   "landcover": self.parameterAsBool(p, self.LANDCOVER, context),
                   "area": None, "inflows": [], "rain": None,
                   "mesh": "quadtree" if self.parameterAsBool(p, self.QUADTREE, context) else "uniform",
                   "mesh_tol": self.parameterAsDouble(p, self.QTTOL, context)}
            if ext is not None and not ext.isEmpty():
                cfg["area"] = [ext.xMinimum(), ext.yMinimum(), ext.xMaximum(), ext.yMaximum()]
            if p.get(self.BREACH):
                pt = self.parameterAsPoint(p, self.BREACH, context, crs)
                b = {"peak": self.parameterAsDouble(p, self.PEAK, context),
                     "tp": self.parameterAsDouble(p, self.TP, context),
                     "duration": self.parameterAsDouble(p, self.DUR, context), "base": 0.0}
                cfg["inflows"] = [{"name": "breach", "x": pt.x(), "y": pt.y(), "kind": "breach",
                                   "breach": b, "series": common.breach_series(b["peak"], b["tp"], b["duration"])}]
            rain = self.parameterAsDouble(p, self.RAIN, context)
            if rain > 0:
                h = self.parameterAsDouble(p, self.RAINH, context)
                cfg["rain"] = [[0, rain / h], [h, rain / h], [h + 0.001, 0]]
            for key, fn, kind in ((self.CULVERTS, common.culverts_from, "culverts"),
                                  (self.BRIDGES, common.bridges_from, "bridges"),
                                  (self.BREAKLINES, common.breaklines_from, "breaklines"),
                                  (self.STRUCTURES, common.structures_from, "structures"),
                                  (self.GAUGES, common.points_from, "gauges")):
                src = self.parameterAsSource(p, key, context)
                cfg[kind] = fn(src, crs) if src is not None else []
            s.update(cfg)
            s.save()
        except (common.StudyError, raster.RasterError, ValueError) as e:
            raise QgsProcessingException(str(e))
        findings, summary = checks.run_checks(s)
        for lv, t in findings:
            (feedback.reportError if lv == "stop" else feedback.pushInfo)(
                {"stop": "STOP: ", "warn": "Warning: ", "ok": ""}[lv] + t)
        if checks.blocking(findings):
            raise QgsProcessingException("the checks stopped the run (see the log)")
        s.clear_results()
        case = s.write_model()
        feedback.pushInfo("Boann case: " + case)
        run = engine.Run(case, s.engine_solver, summary.get("cells"),
                         ensemble=s.cfg.get("ensemble"))
        shown = 0
        while run.state in ("starting", "running", "cancelling"):
            if feedback.isCanceled():
                run.cancel()
                break
            if run.members_total:
                started = run.members_done or 0
                finished = started if run.state == "done" else max(0, started - 1)
                feedback.setProgress(100.0 * finished / float(run.members_total))
            elif run.sim_h:
                feedback.setProgress(100.0 * run.t_h / run.sim_h)
            for line in run.log[shown:]:
                feedback.pushConsoleInfo(line)
            shown = len(run.log)
            time.sleep(0.5)
        for line in run.log[shown:]:
            feedback.pushConsoleInfo(line)
        if run.state != "done":
            raise QgsProcessingException("Boann did not finish: {}".format(run.error or run.state))
        common.finish(s)
        d = results.results_dir(s)
        out = {"FOLDER": folder, "DEPTH": os.path.join(d, "run_peak_depth.tif"),
               "HAZARD": os.path.join(d, "run_hazard_class.tif"),
               "REPORT": os.path.join(d, "run_report.pdf")}
        self._study = s
        feedback.pushInfo("Report: " + out["REPORT"])
        return out

    def postProcessAlgorithm(self, context, feedback):
        s = getattr(self, "_study", None)
        if s is not None:
            try:
                common.load_results(s, context.project())
            except Exception as e:                       # loading is a convenience
                feedback.pushInfo("the result layers could not be loaded: {}".format(e))
        return {}


class FindWatershed(QgsProcessingAlgorithm):
    DEM, OUTLET, OUTPUT = "DEM", "OUTLET", "OUTPUT"

    def name(self):
        return "watershed"

    def displayName(self):
        return "Find the watershed above a point"

    def shortHelpString(self):
        return ("Traces everything on the DEM that drains to the outlet (priority-flood; the outlet "
                "snaps to the largest flow within 5 cells). Writes the watershed as a raster "
                "(1 inside) and reports its area and whether it runs off the DEM's edge. For "
                "screening: rain falls only on the model area, so the area must hold the watershed.")

    def createInstance(self):
        return FindWatershed()

    def icon(self):
        return QIcon(ICON)

    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterRasterLayer(self.DEM, "DEM"))
        self.addParameter(QgsProcessingParameterPoint(self.OUTLET, "Outlet (on the stream)"))
        self.addParameter(QgsProcessingParameterRasterDestination(self.OUTPUT, "Watershed"))

    def processAlgorithm(self, p, context, feedback):
        from boann_app import watershed
        dem = self.parameterAsRasterLayer(p, self.DEM, context)
        pt = self.parameterAsPoint(p, self.OUTLET, context, dem.crs())
        tmp = os.path.join(os.path.dirname(self.parameterAsOutputLayer(p, self.OUTPUT, context)), "_ws")
        path = common.dem_file(dem, tmp)
        g = raster.read_dem(path)
        try:
            r = watershed.find(g, pt.x(), pt.y(), raster.to_metres(g.units) if g.units != "deg" else 1.0)
        except watershed.WatershedError as e:
            raise QgsProcessingException(str(e))
        t = r["grid"]
        out = self.parameterAsOutputLayer(p, self.OUTPUT, context)
        import numpy as np
        mg = raster.Grid(np.where(r["mask"], 1.0, np.nan), t.xll, t.yll, t.dx, t.epsg, t.units)
        raster.write_geotiff(out, mg)
        feedback.pushInfo("Watershed: {:.4g} km2{}".format(r["area_km2"], "; it reaches the DEM's "
                          "edge, so part of it may be outside the DEM" if r["touches_edge"] else ""))
        return {self.OUTPUT: out, "AREA_KM2": r["area_km2"], "TOUCHES_EDGE": r["touches_edge"]}
