# Boann app

A desktop front end for the [Boann](https://github.com/nickdbendickson/boann) 2-D flood engine.
You set up a study step by step, the app checks it, Boann runs it, and the results show on a
map. It is for flood studies in general: dam breaks, flow hydrographs and rain on the grid.

The app runs on your own computer. `boann-app` starts a small local web server (Python's own
library) and opens the page in your web browser. Nothing goes over the internet.

**Most people:** download the zip for your computer from the `bundle` workflow's Artifacts (or a
release), unzip it, and double-click **Boann.bat** (Windows) or **Boann.app** (Mac; the first
time, right-click > Open, because the app is not signed yet). The zip holds its own Python and
Boann with its CPU kernels built in, so nothing else needs installing.

**From the source:**

```
python -m boann_app                 # from this folder; studies go in ~/Boann Studies
pip install . && boann-app          # or installed (this installs the bundled boann package too)
boann-app --workspace D:\floods --port 8800 --no-browser
python tests/run_tests.py           # the tests
python tools/build_bundle.py        # the double-click bundle for this computer's system
python tools/vendor_boann.py ../boann   # take a newer Boann from a boann clone (BOANN.lock)
```

Python 3.9+ and numpy. Boann ships inside the app in `vendor/boann`, copied by
`tools/vendor_boann.py` from the boann repo and checked against its `FILES.json`. Set
`BOANN_HOME` to a boann clone to run another version. From the source, Boann's CPU kernels
build on first use with the computer's C++ compiler. On a Mac with Apple silicon it runs on the
GPU (Metal).

## The steps

1. **Terrain**: upload a DEM or point at one on disk. GeoTIFF (none, deflate or LZW
   compression, strips or tiles, BigTIFF) or an ESRI ASCII grid with a `.prj`. It must be in a
   projected system, in **metres or feet** (UTM, State Plane). Latitude/longitude is refused
   with a pointer to reproject. A feet DEM runs in metres: the app scales the grid's
   coordinates and heights by the foot for Boann, then puts every output back on the DEM's
   feet grid. Heights are taken to be in the coordinates' units; Advanced can change that.
   Depths, levels and speeds are always in metres. North Dakota's State Plane (EPSG 2265 /
   2266) is in international feet; the app knows which State Plane zones use international
   feet and which use US survey feet.

   **Or download one**: give a latitude and longitude, the area's size and the cell size
   (1-10 m), and the app gets the DEM from USGS 3DEP (the best lidar there is, else 10 m),
   centred on the point, in the point's NAD83 UTM zone, and saves it as a GeoTIFF in the study.
2. **Area and accuracy**: drag a box for the area to model, and pick one of three settings:

   | Setting | Solver | Cells |
   |---|---|---|
   | Screen | `acc` (local inertial) | 10 m |
   | Everyday | `acc` | 4 m |
   | Final | `fv` (FV1, shock-capturing) | 4 m |

   Run length and Manning's n are on this step too. *Advanced* holds the cell size, the solver
   (acc, fv, nit, subfv, fv2, dg2) and the edges water leaves by. **subfv** and **nit** write the
   DEM Boann reads as the fine grid and a `subgrid` factor (1 to 8 for subfv, 1 to 16 for nit)
   so the solver cells match the cell size. Rain and losses do not run on subfv. Screen,
   Everyday and Final stay acc, acc and fv.

   **Grid**: *uniform* (every cell the same size) or *quadtree*: cells grow to 2, 4 or 8 times
   the cell size where the ground under them varies less than 10, 25 or 50 cm, while channels,
   breaklines, inflows, culverts and gauges keep the finest cell. The quadtree runs acc (as
   `accq`) and fv (as `fvq`, bridges included), and the results come back on the finest grid.
   Losses run on it too, except ponded water soaking in. Weirs, roads, gates and pumps need
   the uniform grid.
   *Preview grid* runs `boann mesh` and colours the bigger cells on the map with the cell count.
   *Edit cells on the map* cycles a tile through the finest size, 2x, 4x and 8x. Preview grid
   rebuilds from the ground and clears that edit. Boann still refines inflows, channels, gauges
   and neighbours, and keeps cells that differ by at most one level.

   **Find watershed**: click the outlet on the stream and the app traces what drains to it
   (priority-flood on the DEM, thinned to a million cells), shows it on the map, and can fit the
   model area to it. Rain falls only on the model area, so for a rain run the area must hold the
   whole watershed above the place you care about; the checks warn when it does not, and when
   the watershed runs off the DEM's edge.

   **Land cover**: tick "Manning's n from land cover" and each cell's n comes from its NLCD 2021
   class (downloaded from MRLC for the model's cells, lower 48 states). The table of n by class
   starts from typical values and every value can be changed.
3. **Water**: a dam breach (peak flow, time to peak, duration → a hydrograph), any flow
   hydrograph (hour, m3/s), and/or rain over the whole area (a total over hours, or a series).
   **Losses** (off by default; acc, fv, fv2, dg2 and nit, and on the quadtree for acc and fv
   except ponded water soaking in; not subfv): the ground soaks up part of
   the rain by curve number (one value, or from NLCD land cover and a soil group) or Green-Ampt
   (soil texture and starting wetness). Also: ponded water soaking in (Green-Ampt), frozen
   ground, snowmelt (a melt series and the snow water on the ground), soil recovery after a dry
   spell, and return flow (a share of the soaked-in water coming back over a time constant).
4. **Structures and breaklines**: draw a culvert from its upstream end to its downstream end, and a
   bridge along its upstream deck edge. Culverts: pipe or box, size, barrels, inverts (empty =
   the DEM's lowest bed at that end), barrel n, HDS-5 inlet type; they run on acc, fv, fv2, dg2,
   subfv and nit.
   Bridges: deck top, low chord (empty = from the road and a 1 m deck), piers; they run on the
   same solvers, including the quadtree. A culvert can be part blocked (sediment on the floor or debris at the inlet).
   The road or rail fill stays in the DEM, so water that tops it flows over it.
   **Weirs, roads, gates and pumps**: draw the line (a pump is intake, then outlet). They are
   written as `works.geojson` (`structurefile`). A weir or road crest left empty is the highest
   ground across the line. A gate needs an opening (m). A pump needs the level it switches on
   and a flow. They run on acc, fv, fv2, dg2, subfv and nit, on the uniform grid.
   **Breaklines**: click along the top of a road or rail fill, levee or dam crest (double-click
   or Enter to finish). Boann puts the crest on the cell edges, so a fill narrower than a cell
   still holds water back until it is topped (acc, fv, fv2, dg2 and subfv; not nit). The crest is the one you type, or
   the highest ground across the line on the source DEM (written as `crest_dem.asc`).
5. **Gauges**: click points to get depth and speed over time.
6. **Check and run**: the checks below run first, and the Run button stays off while anything
   is marked red. During the run you see progress, time left, the wet area as it grows, the log
   and a Cancel button. **Ensemble** (optional) runs every combination of Manning's n factors
   and inflow factors, up to 24 runs, then maps the spread.
7. **Results**: peak depth, peak speed, depth x velocity, **hazard class** (H1-H6 from
   Australian Rainfall and Runoff 2019, using peak depth, speed and depth x speed; also written
   as `run_hazard_class.tif`), arrival time and peak water surface on the map, in metres or feet. Click the map to read the values at a point. An ensemble instead shows the median, low and high peak depth, the highest peak and the share of runs reaching 0.3 m. You also get the volume check,
   gauge charts, the run record, every output file (GeoTIFF, GeoJSON, CSV) to download, and a
   **three-page PDF report**: inputs, peak-depth, arrival and hazard-class maps, results,
   gauges, wet area over time, hazard areas, the notes the app made (inverts taken from the DEM
   and so on) and how to repeat the run. It is written as `run_report.pdf` after each run.

**Basemap.** The map can show USGS The National Map tiles under the flood: Topo or Aerial,
public domain. Pick "No basemap" to turn it off. Tiles are fetched by the app, not the page,
kept in `~/.boann-app/tiles`, and reused offline. They are placed in the DEM's own coordinate
system, so the DEM is never warped. Projections built in: UTM (NAD83 and WGS 84), North Dakota
State Plane (metres and feet), US Albers (5070), Web Mercator, and Transverse Mercator /
Lambert conformal conic / Albers read from a `.prj`. With `pyproj` installed, any EPSG code
works. All of them are checked against GDAL to under a centimetre.

## The checks

A red item stops the run. An amber one is a warning to read first.

- **Stops the run**: the DEM is in latitude/longitude degrees, the study area is empty, nothing
  adds water, an inflow sits outside the area or on a no-data cell, an inflow's hours go
  backwards or its flow goes negative, Manning's n is outside 0.01-0.25, the grid has more than
  60 million cells, or the disk is too full. A DEM in feet does **not** stop the run: the app
  scales it to metres for Boann and puts the outputs back on the DEM's feet grid (see Terrain).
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
  inputs/             an uploaded or downloaded DEM, the watershed, the land-cover cache
  model/case.toml     the Boann case: `boann run model/case.toml` repeats the app's run exactly
  model/dem.asc, run.bci, run.bdy, storm.rain, points.csv, n.asc, culverts.txt, bridges.txt,
  breaklines.geojson, works.geojson
  model/results/      Boann's outputs (GeoTIFF, GeoJSON, CSV, run_run.json, the engine's grids)
```

The TOML case is the record. The app only talks to Boann through its command line
(`python -m boann.hydro run case.toml`) and runs it as a child process. That lets a run be
cancelled, and the app never depends on Boann's internals. `BOANN.lock` names the Boann version
the app ships and was tested with, and the app's header says when the one running differs.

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
| `boann_app/fetch.py` | USGS 3DEP DEM and NLCD land-cover downloads; land cover to Manning's n. |
| `boann_app/watershed.py` | The watershed above an outlet (priority-flood). |
| `boann_app/basemap.py` | Projections (TM, LCC, Albers), basemap tile placement and the tile cache. |
| `boann_app/report.py`, `pdf.py` | The PDF report and a small PDF writer (standard fonts, images). |
| `boann_app/server.py` | The local server and its JSON API. |
| `tools/` | `vendor_boann.py`, `prebuild_boann.py` (the CPU kernels for a bundle), `build_bundle.py`, `build_qgis_plugin.py`, `strip_dg2.py` (DG2 out of public builds). |
| `boann_app/web/` | The page: plain HTML, CSS and JavaScript, with the map drawn on a canvas in the DEM's own coordinates. |

All of the app's own code was written for this app. It has no third-party JavaScript and no
Python dependency except numpy (pyproj optional), so the app's code carries no GPL code. The
Boann copy in `vendor/boann` is a different matter. Up to Boann 11 its DG2 solver used a
reconstruction that had to be rewritten clean-room; Boann 12.0.0 did that rewrite, so the DG2
in the copy checked at 13.1.0 is the clean-room one. This copy is now Boann 14.11.3; its DG2 has
had more work since (rain, structures, culverts, bridges, breaklines) that has not been through
that check. Public builds still leave DG2 out (below) until that is signed off, and do not
publish the bundles under an open licence before then.

**Public builds leave DG2 out.** `build_bundle.py --no-dg2` and `build_qgis_plugin.py --no-dg2`
run `tools/strip_dg2.py` on the build's copy of Boann (never on `vendor/boann`): the DG2 engine,
its Metal and C++ kernels and any prebuilt DG2 library are removed, Boann's package import of
DG2 is made optional, and `NO_DG2.txt` says why. The app sees DG2 is missing, drops it from the
solver list and refuses it in a study. Builds from a `v*` tag, hand runs with "public"
ticked, and every pull-request build use `--no-dg2` (a fork pull request's artifact can be
downloaded, so it must not carry DG2). The unit tests still run the DG2 solver. A hand run
with "public" left unticked can still build a bundle that includes it.

**Downloads.** Only the area's coordinates go to the USGS 3DEP and MRLC services (both public
US government data), and only when you press Download, Find classes or Run with land cover on.

## The bundles

`.github/workflows/bundle.yml` builds four bundles: Windows x64, Mac Apple silicon, Mac Intel
and Linux x64. A `v*` tag also attaches those zips to a GitHub Release. Each one holds
[python-build-standalone](https://github.com/astral-sh/python-build-standalone) CPython 3.12,
numpy, the app, and Boann with its CPU kernels prebuilt (OpenMP plus a one-core fallback). On
Windows the kernels are built with MinGW `-static`. On a Mac, Metal does the work and the CPU
build is the fallback; the Mac OpenMP build needs `libomp` on the computer, and without it Boann
uses the one-core build. The Windows and Linux bundles are not signed: Windows SmartScreen asks
once.

**Mac signing.** The Mac bundles are signed and notarized when the repository has these Actions
secrets, and built unsigned (right-click > Open the first time) when it does not:

| Secret | What |
|---|---|
| `MACOS_CERT_P12` | the "Developer ID Application" certificate and key, exported as .p12, base64 |
| `MACOS_CERT_PASSWORD` | the .p12's password |
| `MACOS_SIGN_ID` | the identity, e.g. `Developer ID Application: Name (TEAMID)` |
| `MACOS_NOTARY_KEY` | an App Store Connect API key (.p8), base64 |
| `MACOS_NOTARY_KEY_ID`, `MACOS_NOTARY_ISSUER` | that key's ID and issuer ID |

`build_bundle.py` signs every binary inside `Boann.app` with the hardened runtime, sends the app
to Apple's notary service, staples the ticket and packs it with `ditto`.

## The QGIS plugin

`qgis_plugin/boann_qgis/` is the same app as a QGIS plugin (QGIS 3.28 or later), for people who
set up studies in QGIS:

- **A Boann dock** (toolbar button or Plugins > Boann): pick or make a study, choose the DEM
  layer, set the area from the map view or by drawing, find a watershed by clicking its outlet,
  pick Screen / Everyday / Final, place a breach on the map and/or add rain, take culverts,
  bridges, breaklines, weirs, roads, gates, pumps and gauges from line and point layers, Check, Run (in the background, with progress
  and Cancel), and get the results as styled layers (peak depth, speed, arrival time, hazard
  class, flood extent) and the PDF report.
- **Processing tools** (Boann > Run a flood study, Find the watershed above a point) for models,
  batch runs and scripts.

Culvert lines run from the upstream end to the downstream end; fields used when present:
`name, shape, span, rise` (or `diameter`), `barrels, inv_up, inv_dn, n, inlet`. Bridge lines run
along the upstream deck edge; fields `name, deck_top, low_chord, piers, pier_width`. Weir, road,
gate and pump lines need a `type` field (`weir`, `road`, `gate` or `pump`); a gate needs
`opening` (m) and a pump needs `on` (m) and `q` (m3/s). Sizes and levels are metres. Weirs,
roads, gates and pumps run on the uniform grid (acc, fv, fv2, dg2, subfv, nit), not on the
quadtree.

Studies are the same folders as the app's (`~/Boann Studies`), so a study made in QGIS opens in
the app and the other way round. A DEM layer the app cannot read directly (a VRT, a JPEG-compressed
GeoTIFF, a web layer) is written into the study as a GeoTIFF, cut to the study area. Boann runs
as a separate process with the Python that comes with QGIS.

`tools/build_qgis_plugin.py` builds the zip (Plugins > Manage and Install Plugins > Install from
ZIP). The `qgis-plugin` workflow builds Boann's CPU kernels on Windows, both Macs and Linux, puts
them all in one zip, tests it in a headless QGIS, and leaves the zip as the run's artifact.

## Not yet (planned)

How to run each of these, and what it needs, is in [docs/remaining-signoff.md](docs/remaining-signoff.md).

- Ponded water soaking in (run-on) on the quadtree. Boann's quadtree acc and fv solvers still
  refuse it: a coarse cell holds one water level, so the app stops that combination. Use the
  uniform grid for run-on.
- A signed Windows installer. The Windows bundle is unsigned, and SmartScreen asks once.
- A sign-off of the DG2 work since the clean-room check at Boann 13.1.0. Public builds leave
  DG2 out until then. Mac signing needs the six `MACOS_*` Actions secrets listed above.

## License

Copyright (c) 2026 Nicholas Bendickson. All rights reserved. The app and everything in this
repository except `qgis_plugin/` is proprietary software: no use, copying, modification or
distribution without the copyright holder's written permission. See [LICENSE](LICENSE).

- `vendor/boann` is the proprietary [Boann](https://github.com/nickdbendickson/Boann) engine, under the same proprietary license.
- `qgis_plugin/` is licensed under the GNU General Public License, version 3 or later
  (GPL-3.0-or-later), because the plugin imports QGIS. See [qgis_plugin/LICENSE](qgis_plugin/LICENSE).
  The GPL applies only to the files in that directory; a plugin zip that bundles a copy of the app
  or of Boann keeps those parts under the proprietary license.
