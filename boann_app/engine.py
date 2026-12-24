"""Finding Boann and running it. The app talks to Boann only through its command line
(`python -m boann.hydro run case.toml`), in a child process, so a run can be cancelled and the
app never depends on Boann's insides.

Which Boann runs, in this order: the folder BOANN_HOME names (a clone of the boann repo, for
trying another version), else the copy this app ships in vendor/boann (pinned in BOANN.lock),
else an installed `boann` package.
"""
import importlib.util
import json
import os
import re
import subprocess
import sys
import threading
import time

from . import checks
from .study import SOLVERS

APP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCK = os.path.join(APP_ROOT, "BOANN.lock")
VENDOR = os.path.join(APP_ROOT, "vendor", "boann")


def _has_boann(folder):
    return bool(folder) and os.path.isfile(os.path.join(folder, "boann", "hydro", "cli.py"))


def boann_root():
    """The folder that holds the boann package to run (None: the installed package)."""
    env = os.environ.get("BOANN_HOME")
    if env:
        if not _has_boann(env):
            raise RuntimeError("BOANN_HOME={} holds no boann package".format(env))
        return os.path.abspath(env)
    if _has_boann(VENDOR):
        return VENDOR
    if importlib.util.find_spec("boann") is not None:
        return None
    raise RuntimeError("Boann is not here: this copy of the app has no vendor/boann folder and no "
                       "boann package is installed (or set BOANN_HOME to a clone of the boann "
                       "repo).")


def _hydro_dir():
    root = boann_root()
    if root:
        return os.path.join(root, "boann", "hydro")
    spec = importlib.util.find_spec("boann")
    locs = list(spec.submodule_search_locations or []) if spec else []
    return os.path.join(locs[0], "hydro") if locs else None


def solvers():
    """The solvers this copy of Boann has. Up to Boann 11 the DG2 solver used a reconstruction
    that had to be rewritten clean-room; Boann 12.0.0 did that rewrite. Public builds still
    leave DG2 out (tools/strip_dg2.py) until that is signed off."""
    try:
        hydro = _hydro_dir()
    except Exception:
        return list(SOLVERS)
    if not hydro:
        return list(SOLVERS)
    return [s for s in SOLVERS
            if s != "dg2" or os.path.isfile(os.path.join(hydro, "engine_dg2.py"))]


def losses_level():
    """What this copy of Boann's losses can do: 0 none (before 11.2.0), 1 rain losses (curve
    number, Green-Ampt; 11.2.0), 2 also run-on, frozen ground, snowmelt, recovery and return flow
    (13.3.0), 3 also run-on on the quadtree, with Boann's warning for coarse cells over mixed soil
    (14.14.1; 14.14.0 ran it with no such warning)."""
    try:
        hydro = _hydro_dir()
    except Exception:
        return 0
    p = os.path.join(hydro, "losses.py") if hydro else None
    if not p or not os.path.isfile(p):
        return 0
    with open(p, encoding="utf-8", errors="replace") as f:
        text = f.read()
    if "def runon_capacity" not in text or "def set_return" not in text:
        return 1
    return 3 if "def runon_subgrid" in text else 2


def _env():
    env = dict(os.environ)
    root = boann_root()
    if root:
        env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"          # Boann's log decodes the same on every system
    return env


def python_exe():
    """The Python that runs Boann: this one, or, inside QGIS (where sys.executable is the QGIS
    program), the Python QGIS ships with. BOANN_PYTHON overrides."""
    env = os.environ.get("BOANN_PYTHON")
    if env and os.path.isfile(env):
        return env
    exe = sys.executable or ""
    if os.path.basename(exe).lower().startswith("python"):
        return exe
    cands = [os.path.join(sys.exec_prefix, "python.exe"), os.path.join(sys.prefix, "python.exe"),
             os.path.join(sys.exec_prefix, "bin", "python3"), os.path.join(sys.prefix, "bin",
                                                                            "python3"),
             os.path.join(os.path.dirname(exe), "python3"),
             os.path.join(os.path.dirname(exe), "bin", "python3"),
             os.path.join(os.path.dirname(exe), "python.exe")]
    v = "python{}.{}".format(*sys.version_info[:2])
    cands += [os.path.join(sys.exec_prefix, "bin", v), os.path.join(os.path.dirname(exe), v)]
    for c in cands:
        if os.path.isfile(c):
            return c
    import shutil as _sh
    return _sh.which(v) or _sh.which("python3") or exe


def boann_cmd(*args):
    return [python_exe(), "-m", "boann.hydro"] + list(args)


def call(*args, timeout=120):
    p = subprocess.run(boann_cmd(*args), env=_env(), capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def mesh_preview(case, timeout=900):
    """`boann mesh` on the case: builds the quadtree, writes its block map (results/run_blocks
    .asc/.tif/.geojson) and returns {cells, fine_cells, reduction, by_size: {m: count}}."""
    rc, so, se = call("mesh", case, timeout=timeout)
    if rc != 0:
        raise RuntimeError((se or so or "boann mesh failed").strip().splitlines()[-1])
    out = {}
    m = re.search(r"Quadtree: ([\d,]+) cells for ([\d,]+) fine cells \(([\d.]+)x fewer\)", so)
    if m:
        out["cells"] = int(m.group(1).replace(",", ""))
        out["fine_cells"] = int(m.group(2).replace(",", ""))
        out["reduction"] = float(m.group(3))
    m = re.search(r"cells by side: (.*)", so)
    if m:
        out["by_size"] = {k: int(v.replace(",", "")) for k, v in
                          re.findall(r"([\d.]+ m): ([\d,]+)", m.group(1))}
    if "cells" not in out:
        raise RuntimeError("boann mesh said nothing about the grid: " + so[-300:])
    return out


def info():
    """Boann's version, solvers and the device a run would use."""
    out = {"pinned": None, "solvers": solvers(), "losses": losses_level()}
    if os.path.isfile(LOCK):
        with open(LOCK, encoding="utf-8") as f:
            out["pinned"] = f.read().strip()
    try:
        rc, so, se = call("version")
        out["version"] = so.strip() if rc == 0 else None
        m = re.match(r"boann (\S+)", so or "")
        out["boann"] = m.group(1) if m else None
        pin = (out["pinned"] or "").split()
        if len(pin) >= 2 and out["boann"] and pin[1] != out["boann"]:
            out["pin_note"] = ("This app was tested with Boann {}; this computer has {}."
                               .format(pin[1], out["boann"]))
        rc, so, se = call("check")
        out["device"] = (so or se).strip()
    except Exception as e:                       # Boann missing or broken: say so in the app
        out["error"] = str(e)
    return out


PROGRESS = re.compile(r"t = ([0-9.]+) h of ([0-9.]+) h")
MEMBER = re.compile(r"member (\d+)/(\d+)")


class Run(object):
    """One Boann run in a child process: its log, progress and outcome.

    ensemble is the study's ensemble setting ({on, nscale, qscale}) or None. When it asks for
    more than one run, Boann's `ensemble` command runs every combination and writes the spread
    under results/ensemble/."""

    def __init__(self, case, solver, cells, on_done=None, ensemble=None):
        self.case = case
        self.folder = os.path.dirname(case)
        self.solver = solver
        self.cells = cells
        self.log = []
        self.t_h = 0.0
        self.sim_h = None
        self.members_done = None
        self.members_total = None
        self.state = "starting"
        self.started = time.time()
        self.ended = None
        self.error = None
        self.stats = None
        self.on_done = on_done
        stats_json = os.path.join(self.folder, "results", "app_stats.json")
        os.makedirs(os.path.dirname(stats_json), exist_ok=True)
        self.stats_json = stats_json
        from .study import ensemble_vary
        vary = ensemble_vary(ensemble)
        if vary:
            cmd = boann_cmd("ensemble", case, "--out",
                            os.path.join(self.folder, "results", "ensemble"))
            for key, vals in vary:
                cmd += ["--vary", "{}={}".format(key, ",".join("{:g}".format(v) for v in vals))]
        else:
            cmd = boann_cmd("run", case, "--progress", "--stats-json", stats_json)
        kw = {}
        if os.name == "nt":
            kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.proc = subprocess.Popen(
            cmd, cwd=self.folder, env=_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1, **kw)
        self.state = "running"
        self._t = threading.Thread(target=self._read, daemon=True)
        self._t.start()

    def _read(self):
        try:
            for line in self.proc.stdout:
                line = line.rstrip()
                m = PROGRESS.match(line)
                if m:
                    self.t_h, self.sim_h = float(m.group(1)), float(m.group(2))
                    continue
                m = MEMBER.search(line)
                if m:
                    self.members_done = int(m.group(1))
                    self.members_total = int(m.group(2))
                self.log.append(line)
                if len(self.log) > 400:
                    del self.log[:100]
        except Exception as e:                     # never leave a run looking alive
            self.log.append("(the app stopped reading Boann's log: {})".format(e))
        rc = self.proc.wait()
        self.ended = time.time()
        if self.state == "cancelling":
            self.state = "cancelled"
            return
        if rc == 0 and self.on_done is not None:
            try:
                self.on_done()
            except Exception as e:                 # the outputs could not be put back
                self.state = "failed"
                self.error = "the run finished but its outputs could not be finished: {}".format(e)
                return
        if rc == 0:
            self.state = "done"
            try:
                with open(self.stats_json, encoding="utf-8") as f:
                    self.stats = json.load(f)
                checks.record_rate(self.solver, self.cells, int(self.stats.get("steps") or 0),
                                   float(self.stats.get("wall_s") or 0.0))
            except (OSError, ValueError):
                pass
        else:
            self.state = "failed"
            errs = [ln for ln in self.log if "ERROR" in ln or "error" in ln.lower()]
            self.error = errs[-1] if errs else "Boann stopped (exit code {})".format(rc)

    def cancel(self):
        if self.proc.poll() is None:
            self.state = "cancelling"
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def status(self):
        mass = read_mass_tail(os.path.join(self.folder, "results", "run.mass"))
        return {"state": self.state, "t_h": self.t_h, "sim_h": self.sim_h,
                "members_done": self.members_done, "members_total": self.members_total,
                "elapsed_s": (self.ended or time.time()) - self.started,
                "log": self.log[-40:], "error": self.error, "mass": mass,
                "stats": _small(self.stats)}


def _small(stats):
    if not stats:
        return None
    keep = ("wall_s", "steps", "mass_error_m3", "backend", "device", "solver", "boann_version",
            "cells", "min_dt")
    return dict((k, stats[k]) for k in keep if k in stats)


def read_mass_tail(path, n=400):
    """The live mass log's time, wet area and volume, so the app can draw them during a run."""
    if not os.path.isfile(path):
        return None
    rows = []
    try:
        with open(path) as f:
            head = f.readline().split()
            for line in f:
                p = line.split()
                if len(p) == len(head):
                    rows.append(p)
    except OSError:
        return None
    if not rows:
        return None
    idx = {k: i for i, k in enumerate(head)}

    def col(name):
        i = idx.get(name)
        return [float(r[i]) for r in rows] if i is not None else []

    step = max(1, len(rows) // n)
    t = col("Time")[::step]
    return {"time_h": [x / 3600.0 for x in t], "area_m2": col("Area")[::step],
            "volume_m3": col("Vol")[::step], "qin": col("Qin")[::step],
            "qout": col("Qout")[::step]}
