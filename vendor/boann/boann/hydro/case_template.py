"""`boann init`: write a commented starting TOML case (Boann 10.13.0).

Three presets carry the project's recommended settings (2026-12-07 Boann settings review):

    everyday  ACC (local inertial) on 4 m cells: the everyday dam-break run
    final     FV1 (HLLC finite volume) on 4 m cells: a result you sign (EAP, a contested class)
    screen    ACC on 10 m cells: a quick screen of many dams

Boann runs on the DEM's own grid, so the cell size is the DEM's: resample the DEM to the cell the
preset names before the run. The file is a starting point; every value is the engineer's choice.
Nothing here changes what a run computes: the case is read by tomldeck.py like any other.
"""
import os

PRESETS = {
    "everyday": ("acc", 4.0, "ACC (local inertial) on 4 m cells: the everyday dam-break run"),
    "final": ("fv", 4.0, "FV1 (HLLC finite volume) on 4 m cells: a result you sign (EAP, a "
                         "contested class); slower than ACC, best velocities"),
    "screen": ("acc", 10.0, "ACC on 10 m cells: a quick screen of many dams"),
}

_TEMPLATE = """\
# Boann case: {about}
# Written by `boann init --preset {preset}`. Run it with `boann run {name}`;
# `boann convert {name}` writes the .par deck it becomes.
# Paths are relative to this file. Units: metres, seconds.

[domain]
dem = "dem.asc"              # the DEM, resampled to {cell:g} m cells (Boann runs on its grid)
roughness = 0.05             # uniform Manning n where no roughness_file is given
# roughness_file = "n.asc"   # Manning n per cell (e.g. from land cover)
# crs = "EPSG:26914"         # the outputs' coordinate system (or a .prj beside the DEM)
arrival_depth = 0.0305       # m (0.1 ft): the depth the arrival time is read at

[time]
sim_time = 86400.0           # s (24 h)
initial_tstep = 10.0         # s; the solver shortens it to its stable step
massint = 300.0              # s between mass-balance rows
# cfl = 0.6                  # leave out for the solver's own stable value

[sources]
bci = "run.bci"              # boundaries: edges (FREE, HFIX, HVAR) and point inflows (QVAR)
bdy = "run.bdy"              # the series those name (e.g. the breach hydrograph)
# culverts = "run.culvert"   # culverts (ACC, NIT, FV1); `boann prep culverts` guesses them
# bridges = "run.bridge"     # bridges (ACC only)
# rain = "storm.rain"        # rain on the grid

[output]
dirroot = "results"
resroot = "run"
saveint = 3600.0             # s between depth snapshots
outputs = "tif,csv,geojson"  # products beside the result grids (also nc, all, none)

[solver]
name = "{solver}"{solver_note}
"""


def text(preset="everyday", name="case.toml"):
    """The TOML text of a preset (a key of PRESETS)."""
    if preset not in PRESETS:
        raise ValueError("unknown preset '{}' (presets: {})".format(preset, ", ".join(PRESETS)))
    solver, cell, about = PRESETS[preset]
    note = {"acc": "                 # acc (local inertial); fv = FV1 for a final run",
            "fv": "                  # fv = FV1 (HLLC); acc for the everyday run"}[solver]
    return _TEMPLATE.format(about=about, preset=preset, name=os.path.basename(name), cell=cell,
                            solver=solver, solver_note=note)


def write(path, preset="everyday", force=False):
    """Write the preset's case to path; refuses to overwrite unless force. Returns path."""
    if os.path.exists(path) and not force:
        raise OSError("{} exists (use --force to overwrite it)".format(path))
    body = text(preset, path)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(body)
    return path
