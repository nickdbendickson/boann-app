# Boann app

A desktop front end for the [Boann](https://github.com/nickdbendickson/boann) 2-D flood engine.
You set up a study step by step, the app checks it, Boann runs it, and the results show on a
map. It is for flood studies in general: dam breaks, flow hydrographs and rain on the grid.

The app runs on your own computer. `boann-app` starts a small local web server (Python's own
library) and opens the page in your web browser. Nothing goes over the internet.

```
pip install <boann repo folder>     # the engine (or set BOANN_HOME to a clone of the boann repo)
pip install .                       # this app
boann-app                           # opens the app; studies go in ~/Boann Studies
boann-app --workspace D:\floods --port 8800 --no-browser
python tests/run_tests.py           # the tests
```

Python 3.9+ and numpy. Without `pip install`, `python -m boann_app` from this folder works too,
and a `boann` clone in the folder beside this one is found by itself.

## The steps

1. **Terrain**: upload a DEM or point at one on disk. GeoTIFF (none, deflate or LZW
   compression, strips or tiles, BigTIFF) or an ESRI ASCII grid with a `.prj`. It must be
   projected in metres (for example UTM). Feet and latitude/longitude are refused with a
   pointer to reproject.
2. **Area and accuracy**: drag a box for the area to model, and pick one of three settings:

   | Setting | Solver | Cells |
   |---|---|---|
   | Screen | `acc` (local inertial) | 10 m |
   | Everyday | `acc` | 4 m |
   | Final | `fv` (FV1, shock-capturing) | 4 m |

   Run length and Manning's n are on this step too. *Advanced* holds the cell size, the solver
   (acc, fv, nit, fv2, dg2) and the edges water leaves by.
3. **Water**: a dam breach (peak flow, time to peak, duration → a hydrograph), any flow
   hydrograph (hour, m3/s), and/or rain over the whole area (a total over hours, or a series).
4. **Gauges**: click points to get depth and speed over time.
5. **Check and run**: the checks below run first, and the Run button stays off while anything
   is marked red. During the run you see progress, time left, the wet area as it grows, the log
   and a Cancel button.
6. **Results**: peak depth, peak speed, depth x velocity, arrival time and peak water surface
   on the map. Click the map to read the values at a point. You also get the volume check,
   gauge charts, the run record and every output file (GeoTIFF, GeoJSON, CSV) to download.

## The checks

A red item stops the run. An amber one is a warning to read first.

- **Stops the run**: the DEM is in degrees or feet, the study area is empty, nothing adds
  water, an inflow sits outside the area or on a no-data cell, an inflow's hours go backwards
  or its flow goes negative, Manning's n is outside 0.01-0.25, the grid has more than 60
  million cells, or the disk is too full.
- **Warnings**: no coordinate system, a lot of no-data, heights that don't look like metres,
  a DEM coarser than the chosen cells, cells over 30 m, a model over 8 million cells, an
  inflow near an edge, an inflow that outlasts the run, a run of over 240 h, extreme rain or
  unusual n, closed edges, or a solver changed away from the setting's.
- **Run time**: an estimate. It starts as a cautious guess, and the app learns this computer's
  speed from each run (`~/.boann-app/perf.json`).

## What a study holds

```
<studies folder>/<study>/
  study.json          what you set up
  inputs/             an uploaded DEM
  model/case.toml     the Boann case: `boann run model/case.toml` repeats the app's run exactly
  model/dem.asc, run.bci, run.bdy, storm.rain, points.csv
  model/results/      Boann's outputs (GeoTIFF, GeoJSON, CSV, run_run.json, the engine's grids)
```

The TOML case is the record. The app only talks to Boann through its command line
(`python -m boann.hydro run case.toml`) and runs it as a child process. That lets a run be
cancelled, and the app never depends on Boann's internals. `BOANN.lock` names the Boann version
the app was tested with, and the app's header says when the installed one differs.

## Safety

- The server listens on 127.0.0.1 only and refuses any other Host header.
- The link it prints carries a one-time token. The token becomes a `SameSite=Strict`,
  HttpOnly cookie, and every API call needs that cookie, so no other web page can drive the app.
- File names are checked against a strict pattern before any file is served.

## Code

| File | What it does |
|---|---|
| `boann_app/raster.py` | Reads GeoTIFF and ASCII grids (numpy and zlib only), clips and resamples them, draws hillshade and colour-ramp PNGs. |
| `boann_app/study.py` | The study's settings, the three settings presets and writing the Boann model and TOML case. |
| `boann_app/checks.py` | The pre-run checks and the run-time estimate. |
| `boann_app/engine.py` | Finds Boann, runs it, follows progress and the live mass log, and cancels. |
| `boann_app/results.py` | Result layers, point values, gauges, the mass balance and the run record. |
| `boann_app/server.py` | The local server and its JSON API. |
| `boann_app/web/` | The page: plain HTML, CSS and JavaScript, with the map drawn on a canvas in the DEM's own coordinates. |

All of it was written for this app. It has no third-party JavaScript and no Python dependency
except numpy, so it carries no GPL code. It can take whatever licence Boann ends up with.

## Not in v1 (planned)

- A street or aerial basemap. That needs reprojection to web map tiles; the map is drawn over
  a hillshade of the DEM for now.
- DEMs in feet, done by converting them on the way in.
- Hazard classes, breakline and embankment editing, culverts and bridges in the UI, and a
  quadtree mesh UI once the engine has one.
- An ensembles UI, a PDF report, and installers (a double-click app for Windows and Mac).
