# Changelog

## 0.7.0

- Boann 17.1.6 (boann repo a311b80), was 17.1.4. Floods on the CPU run faster, with the same
  result files. 17.1.5 keeps one team of threads for a batch of steps (Windows gains most);
  17.1.6 works out the friction's 4/3 power without the slow `powf` of some Windows compilers
  (fv, fv2, fv2h, DG2, fvq and sub-grid FV; acc does not use it). The GPU kernels are not
  touched. Existing studies' depths, extents, arrivals and speeds do not move.
- Boann 17.1.4 (boann repo 70a336e), was 17.0.11. What each version changed is in
  `vendor/boann/boann/hydro/version.py`. 17.1.0 adds automatic crests (`autocrest`, off by
  default); the app does not write the word, so no study uses it. NIT, accq and fvq stop on
  it. 17.1.1 cuts sub-grid FV memory. 17.1.2–17.1.4 run faster on the CPU (and 17.1.2 on the
  GPU too) with the same result files. Screen, Everyday and Final stay acc, acc and fv.
  Existing studies' depths, extents, arrivals and speeds do not move.
- Boann 17.0.11 (boann repo 1ecc594), was 17.0.6. What each version changed is in
  `vendor/boann/boann/hydro/version.py`. Screen and Everyday stay acc: their depths, extents
  and arrival times do not move, but peak velocity and depth x velocity can (17.0.7): where
  water thinned within a few steps ACC showed a late discharge over the new, thin depth, up
  to hundreds of m/s, and a class that rested on that speed can drop. Final stays fv: those
  depths do not move further (the FREE-edge spike was 17.0.5). FV1, FV2, fv2h and DG2 run
  faster with the same results (17.0.8, 17.0.9) except DG2 with `padaptive`. NIT peak speeds
  in a channel narrower than its cell are no longer cut (17.0.10). 17.0.11 is the float64
  sub-grid FV reference only; no run uses it. Screen, Everyday and Final stay acc, acc and fv.
- Boann 17.0.6 (boann repo 52fb19f), was 17.0.4. What each version changed is in
  `vendor/boann/boann/hydro/version.py`. Results of existing studies move only where an fv,
  quadtree fv, dg2 or subfv study lets water reach a FREE edge slower than its own waves while
  the slope there would drive it faster (17.0.5): the outflow floor now stops at the wave
  speed, so a false spike behind the edge is gone. Screen and Everyday stay acc, so those
  settings do not move. Final stays fv. The app already asks for `--stats-json` in a folder it
  has made; 17.0.5 writes that file after the maps, and 17.0.6 names the maps' error when the
  file cannot be written. The reservoir and deck-list checks of 17.0.5 do not reach the app's
  studies: it writes no reservoir file and leaves those lists to Boann's defaults. Screen,
  Everyday and Final stay acc, acc and fv.
- Boann 17.0.4 (boann repo 1fd4e8b), was 16.2.0. What each version changed is in
  `vendor/boann/boann/hydro/version.py`. Results of existing studies move only where: culverts
  or pumps that share a cell asked for more water than it held (17.0.0); a breakline, weir or
  road runs past or along the edge of the grid, where it left a gap of one cell (17.0.0); a NIT
  study has no-data cells or open edges at the end of its DEM (17.0.0); or an fv, fv2 or
  quadtree fv study uses run-on, return flow or soil recovery (16.2.1). NIT arrival times now
  start at 1 mm of water (16.2.1). The water-level edge, breach-under-a-breakline and partly
  open side fixes of 17.0.0 to 17.0.2 do not reach the app's studies: it opens whole sides only
  and gives a breach as an inflow. Boann now stops on soil values outside their range. 17.0.4 fixes
  `boann prep` and the terrain conditioner, which the app does not use. Screen,
  Everyday and Final stay acc, acc and fv.
- Boann 16.2.0 (boann repo aa5485d), was 16.1.4. What each version changed is in
  `vendor/boann/boann/hydro/version.py`. 16.2.0 adds `fv2h` (FV2 in one stage); the app still
  offers the same solvers. Results of existing studies move where: 16.1.6 NIT rain on a coarse
  cell that is partly no-data or past the grid edge; 16.1.7 FV1 and DG2 where water comes in
  through a water-level edge faster than the level's own waves (the app writes FREE edges);
  16.1.9 FV2 at open edges, at water-level edges with fast inflow, and where an inflow enters
  the last cell above an open edge. Screen, Everyday and Final stay acc, acc and fv. 16.1.8 is
  speed only. The app still talks to Boann through `python -m boann.hydro` and the same TOML
  case.
- Boann 16.1.4 (boann repo b75c6c7), was 16.1.3. No result moves. Runs that start together and
  all need a CPU library nobody has built yet share one build. On Windows with a compiler and no
  prebuilt library, the others could not replace the first one's copy and the last one failed.
- Boann 16.1.3 (boann repo f9367da), was 16.1.0. Boann now refuses a pipe culvert whose span
  is not its rise (16.1.1). The app has always written a pipe's span as its rise, so no study
  moves and none is refused. `boann prep culverts` writes a pipe with one known size as round.
  `boann prep` reads a hand-edited culvert's shape in any case and refuses a word that is
  neither box nor pipe (16.1.2). The app does not use `boann prep`, so nothing in it changes.
  In double precision, FV1, FV2, DG2 and quadtree FV1 take a sudden step of an inflow, rain or
  level series whole (16.1.3); such a run could read it one solver step late. The app sets no
  precision, so its studies do not move unless DAMSAFETY_MF_PRECISION asks for double.
- Boann 16.1.0 (boann repo 7f27058), was 14.15.1. What each version changed is in
  `vendor/boann/boann/hydro/version.py`. Results of existing studies move: Boann 15.0.0
  changes every ACC, ACC quadtree and NIT run (most peak depths by millimetres); 15.0.1
  and 16.0.2 change finite-volume runs with a point inflow onto dry or shallow ground;
  16.0.0 keeps rain on deep water in the finite-volume solvers. 16.1.0 adds single or
  double precision (`--precision`); the default `auto` is what each solver ran in before.
  The app still talks to Boann through `python -m boann.hydro` and the same TOML case.
- Ponded water soaking in (run-on) now runs on the quadtree acc and fv solvers. The check that
  stopped it now stops it only for a Boann older than 14.14.1 (one named by `BOANN_HOME`, say).
  With the shipped Boann it warns instead: a coarse cell holds one water level, so more or less
  water can soak in than on the uniform grid. `docs/remaining-signoff.md` item 1 has the figures.
- Boann 14.15.1 (boann repo 1fb3c5c), was 14.11.3. What each version changed is in
  `vendor/boann/boann/hydro/version.py`.
- NIT writes a fine DEM and a sub-grid factor, the same way sub-grid FV does, so the solver
  cells are the cell size asked for. Boann's own default of 4 is no longer left to coarsen
  the grid a second time. The factor is 1 to 16 (sub-grid FV stays 1 to 8).
- Ensembles: on Check and run (and in the QGIS dock), Manning's n factors and inflow factors
  run as every combination, up to 24. The maps are the median, 10th and 90th percentile peak
  depth, the highest peak, and the share of runs reaching 0.3 m.
- The quadtree block map can be edited on the map: click a tile to cycle finest, 2x, 4x, 8x.
  Preview grid rebuilds from the ground. Boann still refines inflows, channels, gauges and
  neighbours, and keeps the 2:1 rule.
- A `v*` tag build attaches the four bundles to a GitHub Release. The tests workflow cancels
  a run that a newer push replaces, lints with ruff on Linux, walks the page in headless
  Chromium, and checks the USGS downloads on a weekly schedule.
- Security hardening from the audit (GeoTIFF reader, bundle download checks, DG2 strip
  self-check, upload cap, and the low findings), and the proprietary / GPL-3.0 license
  notices. Pull-request bundle and plugin artifacts leave DG2 out; the unit tests still run it.
- actions/checkout is pinned at v7.0.1.
- Ensemble and block-map fixes from review: a one-value factor is still applied, the block-map
  colours keep the original finest cell, tile edits do not race a settings save, the ensemble
  progress bar does not finish when the last member starts, and the QGIS dock loads the
  ensemble maps. An unreadable volume-error cell is flagged instead of shown as 0%.
- QGIS plugin fixes from the adversarial audit (#36, #37, #38): Processing > Run a flood study
  always writes a new study folder (a name in use gets -2, -3, ... like the app and the dock)
  instead of reusing an existing study's hidden solver, ensemble, losses and edges; the dock
  keeps a rain series authored in the app whole (boxes greyed out, "Replace with the boxes" to
  drop it) instead of rewriting it as a flat block or dropping a zero-start storm; Find
  watershed refuses a DEM in degrees instead of reporting an area measured at 1 m per degree.
- `docs/remaining-signoff.md`: the DG2 sign-off, Mac signing, and a signed Windows installer. What each one is, how to run what works today, and what a person
  still has to provide. No certificates are in the repository.

- BOANN.lock re-pinned to boann 334e553: the boann repo's history was rewritten
  (commit authors scrubbed), so every commit hash changed. The vendored files are the
  same, so nothing else moves. The active boann-repo hashes above are updated to the new
  history; older released entries keep their original hashes as a record.

- Boann 14.11.3 (boann repo 334e553), was 14.11.1. 14.11.2: a culvert the on-axis patch cannot seat is no longer refused when a channel cell beside the road fill, within 3 cells, has its bed below the soffit. 14.11.3: the culvert level layer stays on the barrel axis beyond the end, and reads the level from the exchange patch when that layer is above the soffit. Only culverts the earlier code refused or placed off-axis move.
- Boann 14.11.1 (boann repo 5b52d3f), was 13.3.0. Adds, in the engines: DG2 FREE-edge reconstruction (Boann 14.0.0), culverts, bridges, breaklines, Wu eddy viscosity (off by default), depth-varying n with ice (off by default), rainfall and structures (weirs, roads, gates, pumps); FV2 culverts, bridges, breaklines, structures and rain; and sub-grid FV structures, culverts, bridges and breaklines. Only the DG2 FREE-edge change moves existing results (at FREE edges); the rest are new-input-only. `tools/strip_dg2.py` also drops DG2's re-exports from `boann/__init__.py`, so a `--no-dg2` build still imports. The README no longer says the vendored DG2 is the checked clean-room copy: it was checked at 13.1.0 and has had work since.

## 0.6.2

- Compiler probe (vendored Boann `find_compiler`): smoke-compile each candidate and fall
  through to `g++` when PATH's `c++`/`clang++` cannot link (missing libstdc++ / headers).
  Fixes false "ready" / failed CPU builds on Ubuntu clang-as-c++ hosts.
- README checks: feet DEMs do not stop the run (they are scaled to metres); only geographic
  degrees still stop. Matches `checks.py` and the Terrain / QGIS copy.

## 0.6.1

- BOANN.lock pins boann 30dbdf3: the boann repo's history was rewritten (commit authors), so
  every commit hash changed. The files are the same (13.3.0 tree 419fc58), so nothing else
  moves. Older hashes in this changelog are updated to the new history.

## 0.6.0

- Boann 13.3.0 (boann repo 30dbdf3, an export of DWR_Plugins main 84b9a71), was 13.1.0. Ponded
  water soaking in, frozen ground, snowmelt and soil recovery in the Losses box now work in the
  bundled Boann (they were greyed out). Boann 13.2.0's `nitfloor` (NIT, off) comes along but the
  app does not set it.
- Return flow (Losses > Return flow): the share of the soaked-in water that comes back onto the
  ground (0-1) and its time constant in hours, written as return_frac / return_hours. The checks
  stop return flow with no time constant, or with no losses method or frozen ground for water to
  soak into; the PDF lists it and the mean depth that came back.

## 0.5.0

- Losses: the ground can soak up part of the rain (Water step, "Losses"). Curve number (one
  value, or from NLCD land cover with a soil group A-D through Boann's TR-55 table) or
  Green-Ampt (a USDA soil texture and its wetness at the start, through Boann's Rawls et al.
  1983 table). With Boann 13.2.0 or newer also: ponded water soaking in (Green-Ampt), frozen
  ground (restricted / limited / unlimited, with a thaw time), snowmelt (a melt-rate series and
  the snow water equivalent on the ground) and soil recovery after a dry spell. Off by default.
- The case gets a [losses] table and its grids come from `boann losses` (Boann's own tables). The
  checks stop a study whose copy of Boann is too old for what it asks, or that asks for a
  solver without losses (dg2, fv2), and warn when there is no rain or melt for them to act on.
  Snowmelt alone counts as water in the model.
- The PDF report lists the losses and the volume soaked up; the run record keeps Boann's losses
  totals; the infiltrated depth comes out as run_infiltrated_depth.tif (Boann 13.2.0).
- The bundled Boann (13.1.0) has the rain losses (curve number, Green-Ampt); run-on, frozen
  ground, snowmelt and recovery are greyed out until the app is re-vendored on Boann 13.2.0, or
  runs with BOANN_HOME set to a newer clone. Losses run on the uniform grid only: the checks stop
  losses on the quadtree (Boann's quadtree engines refuse them).

## 0.4.0

- Boann 13.1.0 (boann repo 982a890, an export of DWR_Plugins main eafc149), was 11.0.0. It
  brings the quadtree solvers, breaklines, the thin rain sheet fix (13.0.0), NIT conveyance
  ladders, rainfall losses (off unless set) and the metre units check.
- The app no longer works out the rain total itself: Boann's mass CSV now counts rain right.
- Boann 13 refuses a feet coordinate system. A feet DEM still runs as a metre copy; the case
  carries no crs then, and the app tags the result GeoTIFFs with the DEM's EPSG afterwards.
- Quadtree grid (Area and accuracy > Grid): bigger cells where the ground is flat, at a 10, 25
  or 50 cm tolerance; acc runs as accq and fv as fvq. Preview grid builds it with `boann mesh`
  and shows the cell sizes on the map and the cell count. Checks stop quadtree runs on other
  solvers and bridges on the quadtree fv.
- Breaklines (Structures and breaklines): draw road and rail fills, levees and dam crests; crest
  typed or read from the source DEM across the line. acc and fv, uniform or quadtree.
- QGIS plugin: a breaklines layer (crest_z field), a quadtree option and tolerance, in the dock
  and in "Run a flood study".
- Run times are kept apart for the quadtree solvers (fvq, accq).
- The PDF report's maps (peak depth, arrival, hazard class) sit on the USGS topo or aerial
  basemap, the one picked on the map (or none). The USGS service draws it in the DEM's own
  coordinate system and the PDF takes its PNG as is (no image decoder in the app); offline or
  outside the US the maps keep the terrain shading. The PDF writer also takes pictures with
  transparency.

## 0.3.0

- Boann 11.0.0 (boann repo 5307d4f, an export of DWR_Plugins main 7391759), was 10.9.0.
- Bridges now run on fv and nit as well as acc, so the Final setting (fv) takes bridges. Boann
  11.0 drives bridge pressure flow and the deck weir from the upstream energy level, which
  matches an independent 1-D bridge model within about 1 cm on its test channel.
- A culvert can be set part blocked (0-90 %): sediment on the floor (reduced area) or debris
  at the inlet (energy loss). Written as br= / bm= on its line; the QGIS plugin reads blocked
  (share or %) and block_method fields.
- The app still works out the rain total itself (Boann's mass CSV fix is in 11.0.1).

## 0.2.1

- Up to Boann 11 the DG2 solver used a reconstruction that had to be rewritten clean-room;
  Boann 12.0.0 did that rewrite. Public builds still leave the DG2 solver out until that is
  signed off: `build_bundle.py --no-dg2` and `build_qgis_plugin.py --no-dg2`
  (tools/strip_dg2.py). Tag builds and hand runs marked "public" use it; pull-request builds
  keep DG2.
- The app lists only the solvers its copy of Boann has (engine.solvers(), info "solvers"), hides
  the rest in the solver menu, and refuses a missing one in a study and in the checks.
- The kernel prebuild skips a solver whose source is not in the build.

## 0.2.0

- Download a DEM from USGS 3DEP for a point and area (any cell size from 1 m), saved as a
  GeoTIFF in the study's UTM zone.
- Find watershed: click an outlet and the app traces what drains to it, draws it, and can fit
  the model area to it. Rain runs are checked for an area that cuts the watershed or a
  watershed that runs off the DEM.
- Manning's n from NLCD 2021 land cover, with an editable table of n by class.
- Culverts (acc, fv, nit) and bridges (acc) drawn on the map and sent to Boann, with inverts and
  deck levels from the DEM when not given.
- Hazard classes H1-H6 (ARR 2019) as a map layer, a GeoTIFF and a table in the report (now
  three pages, with the model notes).
- Results in metres or feet.
- The rain total and volume error are worked out by the app for rain runs (Boann 10.9's mass
  CSV counts its running rain volume as a rate).
- GeoTIFFs placed by a ModelTransformation tag read; the app writes GeoTIFFs too.
- Mac bundles are signed and notarized when the repository has the signing secrets.
- A QGIS plugin (qgis_plugin/boann_qgis): a study dock and two Processing tools (run a study,
  find a watershed), studies shared with the app, results loaded as styled layers; built with
  kernels for every system by the qgis-plugin workflow.
- Inside QGIS, Boann runs with QGIS's own Python (engine.python_exe).

## 0.1.0

The first version: study wizard (terrain, area and accuracy, water, gauges, check and run,
results), pre-run checks, runs with progress and cancel, results map with point values, gauges,
volume check, run record and downloads. DEMs in metres or feet (feet run in metres and the
outputs are put back on the DEM's grid). USGS topo / aerial basemap placed in the DEM's
coordinate system. A two-page PDF report per run. Boann 10.9.0 shipped inside (vendor/boann).
Double-click bundles for Windows, Mac and Linux with their own Python and prebuilt kernels.
