# Boann — GPU flood engine

**Boann** (the Irish river goddess) is a 2-D flood engine: GPU compute kernels for the Apple GPU
(Metal) and OpenCL, with a CPU build of the same kernels.

Solvers (`--solver`):

1. **ACC** (`engine_acc9.py`, `kernels_acc9.metal`) — the local-inertial scheme (Bates et al.
   2010, de Almeida et al. 2012), written clean-room for Boann 9.
2. **Shock-capturing FV** (`engine_fv.py`, `kernels_fv.metal`) — a well-balanced,
   positivity-preserving **HLLC finite-volume** solver of the full 2-D shallow-water equations
   (FV1, MUSCL FV2, RKDG2 DG2). It resolves hydraulic jumps and dam-break fronts the ACC scheme
   diffuses, at the cost of a shorter time step.
3. **Sub-grid** — sub-grid FV (`engine_subfv.py`) and NIT (`engine_nit.py`, the sub-grid
   local-inertial scheme; the old `subli` words run it).

It reads a `.par` deck (`.par`, `.dem.asc`, `.bci`, `.bdy`, optional `.n.asc`, `.start`,
`.gauge`, `.rain`, breach file) and writes ESRI ASCII result grids (`.max`, `.maxVc`, `.maxDV`,
`.inittm`, `.maxtm`, `.mxe`, `-NNNN.wd`) plus `.mass`, `.discharge` and, only when a breach file is
set, `.bed` and `.pool`.

On a Mac with a Metal GPU it runs there; elsewhere on OpenCL or the CPU build of the same kernels
(a C++ compiler, or a prebuilt library). `DAMSAFETY_MF_BACKEND=metal|opencl|cpu` forces one.

## Files

| File | What it is |
|---|---|
| `kernels_acc9.metal`, `cpu_kernels_acc9.cpp`, `cpu_kernels_acc9_f32.cpp`, `acc9_backend.py`, `engine_acc9.py` | The ACC (local-inertial) engine: one kernel source for Metal/OpenCL (float32) and the CPU (float64, and float32 to check the GPU arithmetic). See the ACC section below. `engine.py` is an alias of `engine_acc9.py` for old callers. |
| `kernels_fv.metal` | The shock-capturing HLLC finite-volume scheme (FV1/FV2/DG2), as Metal kernels. |
| `mf_shim.h`, `cpu_kernels_fv.cpp` | The CPU build of `kernels_fv.metal`, compiled as C++, and the fast ASCII grid writer. |
| `backends.py` | `MetalBackend` / `CpuBackend`, parameterised by a `Spec`: one Metal/`ctypes` and one C++ build path. |
| `fvdeck.py` | The FV family's deck (boundaries through `bc9.py`) and the terrain breach. |
| `breach_trigger.py` | The breach file's optional level-and-duration start (`trigger_level_m`, `trigger_duration_s`), shared by every solver that cuts the notch. |
| `engine_fv.py`, `engine_fv2.py`, `engine_dg2.py`, `engine_subfv.py`, `engine_nit.py` | The FV1/FV2/DG2, sub-grid FV and NIT drivers: the same deck and result files. |
| `culvert.py`, `culvert_cases.py` | Culverts for the ACC, NIT, FV1, FV2 and DG2 engines: the culvert file reader, HDS-5 rating tables, the patches a culvert draws from and feeds, and the test decks (flat channel, closed box, valley with a road fill). See the culverts section below. |
| `losses.py`, `losses_prep.py` | Rainfall losses for rain on the grid (SCS curve number, Green-Ampt) on ACC, NIT, FV1, FV2 and DG2, and `boann losses`, which writes their grids from land cover and soils. See the rainfall losses section below. |
| `reservoir.py` | A level-pool reservoir with a breach as a boundary (`reservoirfile`): routes the pool through an overtopping, piping or erosion breach and puts the outflow on the grid as point inflows. See the reservoir section below. |
| `hazard.py` | ARR 2019 hazard classes H1-H6 from a run's peak depth, speed and depth x speed (`<resroot>_hazard_arr.tif`, and the ensemble's hazard maps). |
| `case_template.py` | `boann init`: a commented starting TOML case with the recommended settings (everyday = ACC on 4 m cells, final = FV1 on 4 m cells for a result you sign, screen = ACC on 10 m cells). |
| `tomldeck.py` | The TOML case file: tables `[domain]`, `[time]`, `[sources]`, `[output]`, `[solver]` (see its docstring), translated to a `.par` deck and run as one. |
| `bc9.py` | The boundary loader (edges, points, series, gauges, breach notch), written fresh from the Boann 9 spec. |
| `cases.py` | Synthetic valley decks for the tests and the speed test. |
| `bench.py` | The speed test (GPU, CPU build, and another program with `--ref-exe`), with `--profile`. |
| `cli.py`, `boann.py`, `version.py` | The command line (`cli.py`), a legacy flat-folder launcher (`boann.py`; prefer the repo-root `boann.py` / `python -m boann.hydro` / installed `boann`), and Boann's version number. |

Nothing to install on a Mac: Metal compiles the kernel source at run time, and the framework is
called with `ctypes` (no PyObjC, no Xcode). It needs a Mac with a Metal GPU (Apple silicon; no
float atomics are used, so the paravirtual GPU of a macOS virtual machine works too). The CPU build needs a working C++ compiler (`g++`, `clang++` or `c++`, probed with a real
compile smoke so a PATH stub without headers is skipped); it is compiled once into
`~/Library/Caches/DamSafety/metalflood` (macOS) or `~/.cache/DamSafety/metalflood`.

## Run it

**As a program of its own (Runner 3.62.0, Boann 1.0.0)** - no QGIS, only Python 3 and numpy:

```
python3 boann.py run DECK.par [--solver acc|accq|fv|fv2|fvq|dg2|subfv|nit]
                              [--backend auto|metal|cpu|opencl]
                              [--no-limiter] [--progress] [--quiet] [--stats-json stats.json]
                              [--profile]
python3 boann.py run CASE.toml [--solver ...] [--backend ...]   # a TOML case (Boann 10.1.0)
python3 boann.py convert CASE.toml [-o DECK.par]                # the .par a TOML case runs as
python3 boann.py init [CASE.toml] [--preset everyday|final|screen]   # a commented starting case (Boann 10.13.0)
python3 boann.py check        # the device a run would use here
python3 boann.py solvers      # the solvers and the Runner engine words that pick each
python3 boann.py version      # Boann's version (version.py) and each solver's
```

From a Boann checkout use the repo-root `boann.py`, `python -m boann.hydro`, or after
`pip install .` the `boann` command. The `boann.py` beside this README is only the legacy
flat-folder launcher (when this `hydro/` tree is copied alone). Nothing here imports from
outside the package. The sub-grid-channel solver (`sgc`) was retired in Boann 8.8.0;
`--solver sgc` now stops with a pointer to the sub-grid local-inertial solver. Boann's
version is recorded in the Runner's `run_manifest.json` as `software.boann`.

From inside a plugin (and the older ACC-only form):

```
<python with numpy> -m nd_breach_runner.core.metalflood run.par [-backend metal|cpu] [-v]
<python with numpy> -m nd_breach_runner.core.metalflood.engine_fv run.par [-backend metal|cpu] [-v]
<python with numpy> -m nd_breach_runner.core.metalflood.bench [--size small|medium|large]
```

(`nd_breach_runner` is the repository's test alias for `DamSafety_Runner`; inside QGIS it is
`DamSafety_Runner.core.metalflood`.)

## Standalone products (Boann 10.2.0)

`boann.py run` writes these beside the engine's result grids (`outputs.py`, numpy and the standard
library only). The engine's own files do not change.

| File | What it holds |
|---|---|
| `<resroot>_peak_depth.tif`, `_peak_speed.tif`, `_peak_depth_x_velocity.tif`, `_arrival_time.tif`, `_time_of_peak.tif`, `_peak_wse.tif` (and `_final_bed.tif`, `_coarse_*.tif` when the run writes those grids) | Tiled, deflate-compressed float32 GeoTIFF with the coordinate system, nodata -9999 and units; BigTIFF past 4 GB. |
| `<resroot>_mass.csv` | The mass log with headers, running inflow / outflow / rain totals and the cumulative volume error in per cent. |
| `<resroot>_extent.geojson` | Polygons of the peak depth by class (`extent_depths`, default 0.001 0.3 0.6 1 2 3 m). |
| `<resroot>_arrival.geojson` | Polygons of arrival-time bands (`arrival_bands`, default 0.25 0.5 1 2 4 8 12 24 48 h). |
| `<resroot>_results.nc` | Only when asked for (`nc`): the peak grids in one CF-1.8 NetCDF (classic, 64-bit offsets). |
| `<resroot>_run.json` | Always: Boann and solver versions, device, command, the case's settings, every input file with its SHA-256, every output with its SHA-256, the CRS, the mass balance, the smallest time step and when, and warnings (volume error over 1 %, clipped water over 0.1 %, no coordinate system). |

Case keys: `crs` (`EPSG:26914`, `26914`, `ESRI:102003`, WKT, or a path to a .prj; without it a `.prj` beside the
DEM is used), `outputs` (`tif`, `csv`, `geojson`, `nc`, `all` or `none`; default
`tif csv geojson`), `extent_depths`, `arrival_bands`. `--outputs` on the command line overrides
`outputs`. The GeoJSON polygons are traced cell by cell (cells that touch only at a corner are
separate polygons; every ring is simple) in the case's own coordinates, named in the file's `crs`
member. The NetCDF names its CRS with WKT, built in for WGS 84 / NAD83 geographic and their UTM
zones, or taken from the `crs` key's WKT or .prj.

## Units and the coordinate system (Boann 12.5.0, more .prj texts 13.5.1, the deck's declaration 14.1.0)

Boann computes in SI and reads every number of a case as SI: the DEM's cell size and heights in
metres, depths in metres, flows in m3/s (a `.bdy` series in m2/s, per metre of width), Manning's
n in s/m^(1/3), times in seconds in the deck and hours in the arrival grids. Its GeoTIFFs name
their unit (`m`, `m/s`, `m2/s`, `h`).

`boann run` therefore stops before the solver starts when the case's coordinate system is in
feet (a State Plane system in feet, for example EPSG:2265) or in degrees (EPSG:4326, EPSG:4269):
such a grid would run and give a wrong flood, a 10 ft cell read as 10 m. Since Boann 13.5.1 it
also stops when the `.prj` gives the heights in feet (a vertical system in feet, or an ArcInfo
`.prj`'s `Zunits`), on a geographic system wrapped in a compound or bound system, on a bound
system (`BOUNDCRS`) in feet, on Mercator and Plate Carree projections (Web Mercator, EPSG:3857:
a grid metre is about 0.67 m on the ground in North Dakota; in WKT, or by any EPSG or ESRI code
PROJ 9.4 registers for them on the Earth), on a local (site) system in feet, and on an old
ArcInfo keyword `.prj` in feet or degrees; a `.prj` saved with a byte-order mark is read. The
message names the route for the case's system, each followed with GDAL 3.8: rescale a local
system's header (for a local system in metres with heights in feet, convert only the heights);
reproject an ArcInfo grid (its `.prj` saved without a byte-order mark, which GDAL does not read) and then convert its heights; or reproject with
`gdalwarp -s_srs <the .prj>` to a metre system that keeps the `.prj`'s vertical datum in metres
(`EPSG:26914+5703` for NAVD88, `+7968` for NGVD29), which converts heights in feet as it goes
(do not convert them again). For any other vertical system, or none, use `-t_srs EPSG:26914
-novshift` (without it GDAL moves a 3D geographic system's heights to the target's datum); then
multiply heights in feet by 0.3048 (US survey feet 0.3048006), keeping floating point (`-ot Float32`). The unit is read from the WKT (the `crs` key or the `.prj` beside the DEM;
the EPSG code is the horizontal system's own, else a compound system's own), or, for a bare EPSG
code, from the EPSG registry's lists of projected codes that are not in metres, of geographic
codes, of Mercator and Plate Carree codes and (Boann 14.1.0) of compound codes whose horizontal
part those lists stop, with their heights' unit and vertical datum (`crs_units.py`; such as
EPSG:8707, ND North ft + NAVD88 ft, and EPSG:5498, NAD83 + NAVD88), and, since 14.1.0, of ESRI's
projected codes not in metres and geographic codes, from 37000 up and the few below it that EPSG
has no system for (NAD27 Michigan, Hawaii, Puerto Rico and St Croix in feet; a bare `102720`, ND
North ft as ArcGIS shows it, ran in feet before and failed writing its first GeoTIFF). Below
37000 Boann reads a code as EPSG's; `crs ESRI:102003` names an ESRI code outright. An ESRI code in
metres, such as `102003`, now runs, but a GeoKey holds only an EPSG code below 32767: its GeoTIFFs
name `ESRI:102003` in a user-defined GeoKey with none of its parameters, and GDAL reads them as a
local system with no georeference (as it does a WKT with no EPSG code), so `run.json` warns,
and the system is assigned to them before use (`gdal_edit.py -a_srs ESRI:102003 <the .tif>`).
The GeoJSON files name it (`urn:ogc:def:crs:ESRI::102003`). A case with no `crs` and no `.prj` cannot be judged and runs with the "no
coordinate system" warning; a height in feet under a `.prj` that says nothing of heights is not
detected either, so check the DEM's vertical unit yourself.

**The deck's declaration (Boann 14.1.0, the DEM unit contract).** `z_units` and `xy_units` in the
`.par` (`[domain] z_units` / `xy_units` in a TOML case) say what the DEM's heights and coordinates
are in. `metres` runs. A feet unit (`feet`, `ft`, `US survey feet` and the like) stops `boann run`
before the solver starts, with how to convert; any other unit stops too. Left unset, the run warns
and assumes metres. The run's stats and `run.json`'s `units` record the basis (`metres (declared)`
or `metres (assumed; unverified)`), and `run.json`'s `warnings` name an assumed one. No check reads
a grid's unit from its values: a grid in feet declared metres, or left undeclared, runs, with
depths about 3.28 times too deep. Only a `breaklinedem` in metres, compared with the grid, can show
it: its datum warning or stop then says the DEM reads as feet. The coordinate-system check above
runs first, so a case whose coordinate system is in feet or degrees gets the route for that system.
When the deck declares feet too, that stop says what its route does to the heights, so they are
converted once: a reprojection that keeps a NAVD88 or NGVD29 vertical system in feet, in metres,
converts them; one from a vertical system in metres (EPSG:4269+5703, 2265+5703), from none or with
`-novshift`, and a local or ArcInfo system, convert nothing, and they are multiplied by 0.3048
once. A system from the `crs` key is named for `gdalwarp -s_srs`, which does not read the deck. A
bare code comes with `--config OSR_USE_NON_DEPRECATED NO`, as GDAL otherwise reads a deprecated
code as its replacement (EPSG:6871, Pseudo-Mercator + EGM2008, as World Mercator, 21 km off at 47.5
N; EPSG:7408, Amersfoort degrees + NAP, as RD New metres), and an ESRI code as `ESRI:` (PROJ has no
`EPSG:102100`). A bare code of a horizontal system has no vertical datum to keep, so its target has
none and `-novshift` (else GDAL moves a 3D geographic code's heights, EPSG:4957's by 0.8 m, to the
target's datum); a compound code keeps its vertical datum in the target, as a `.prj` does. A file
the key names is saved without a byte-order mark, which GDAL does not read (it refuses a WKT file
with one). An ArcInfo `.prj` the key names is copied beside the DEM first, the only place GDAL
reads one (without it, gdalwarp only relabels the grid). The key is changed after, to the system
gdalwarp wrote (a local system's, in metres, as rescaled), as `boann run` reads it before any
`.prj`. Past that check, the declaration's message says to change only the declaration when the
heights or the grid are in metres, and to convert them once otherwise; it never counts a
reprojection from a vertical system in metres as their conversion, and says that `boann run` reads
no heights from a system with no vertical part, or from an EPSG code newer than its lists. A deck
that says its heights are in feet is stopped even when its coordinate system says nothing of
heights, or there is none, which the check above cannot see. The declaration covers breaklines too
(below).

Gravity: ACC and NIT use g = 9.81 m/s2; FV1, FV2, DG2, the sub-grid FV scheme and the culvert
and bridge rules use 9.80665. The two are 0.03 % apart, far below any other error in a flood
run. They are left as they are because making them equal would move every ACC and NIT result
for no gain in accuracy.

## Time-sampled products (Boann 10.3.0)

While `boann run` writes products, the ACC, FV1 / FV2 / DG2 and NIT engines hand their state to
`tracker.py` at the first batch end at or after every `sampleint` seconds (default 60). Sampling
never shortens a step or a batch, so the engine's own files are byte for byte the same; the times
below are good to the larger of `sampleint` and one batch (at most 64 steps), and run.json gives
the largest gap. Sub-grid FV does not sample.

| File | What it holds |
|---|---|
| `<resroot>_arrival_<d>m.tif`, `_duration_<d>m.tif`, `_recession_<d>m.tif` | For each depth d of `arrival_depths` (default 0.001 0.3 0.6 m): first time at or over d, time spent at or over d (trapezoid between samples), and the time it fell back under d for the last time (NODATA while still over at the end); hours. |
| `<resroot>_results.nc` | With `nc`: depth, water surface, east and north velocity every `ncint` s (default `saveint`, else about 96 frames), plus the peak grids; CF-1.8. |
| `<resroot>_points.csv` | `pointfile` (`name, x, y` per line): depth, water surface, u, v and speed at each point's cell. |
| `<resroot>_flowlines.csv` | `flowlines` (GeoJSON LineStrings with a `name`, or text lines `name x1 y1 x2 y2 ...`): discharge across each line, positive from its left to its right as drawn. The line is snapped to cell edges and sums the engine's own face fluxes, so it books the water the engine moves (on the test valley it matches the engine's section gauge within 0.2 %). NIT's lines follow its coarse cells. |

Velocity is the cell's discharge over its depth (none under 1 cm); NIT's is the coarse cell's,
spread over its fine cells, while depths are the fine grid's.

## Restart files and ensembles (Boann 10.4.0)

`restartint <s>` in the case makes ACC, FV1 / FV2 / DG2 and NIT write `<resroot>.restart.npz`
every that many simulated seconds (written whole, then renamed, so a crash never leaves half a
file). `boann run CASE --restart results/run.restart.npz` (or `restartfile` in the case) picks the
run up there: the result files, the logs and the time-sampled products are byte for byte those of
an uninterrupted run. The file records Boann's version, the solver, the grid and the SHA-256 of
the case file, and is refused for anything else. Runs with a breach file do not write one.

`boann ensemble CASE --vary nscale=0.8,1,1.2 --vary qscale=0.75,1,1.25 --solver fv` runs every
combination (or the rows of `--members members.csv`), each member in `<out>/<name>/` with its own
case file. `nscale` multiplies every Manning n (fpfric and the manningfile grid), `qscale` every
QVAR inflow series; any other key replaces that case key. Then, with every member weighted the
same:

| File | What it holds |
|---|---|
| `ensemble_prob_<d>m.tif` | Share of members whose peak depth reaches d, for each `--depths` (default 0.001 0.3 0.6 m). |
| `ensemble_peak_depth_p10 / p50 / p90 / max.tif` | Percentiles and envelope of peak depth (dry = 0). |
| `ensemble_arrival_p10 / p50 / p90.tif` | Percentiles of arrival time in hours; a member that never wets the cell counts as never (NODATA). |
| `ensemble.json` | The members, their settings, wall time, mass error and wet area, and every map with its SHA-256. |

### Breach ensembles and hazard maps (Boann 13.4.0)

With a `reservoirfile` case (next section) the members can also change the breach: `res_width`,
`res_hours`, `res_bottom`, `res_side_slope`, `res_start_level`, `res_trigger`, `res_weir_c`,
`res_kd`, `res_tau_c`, `res_mode` and `res_progression` replace those entries of the reservoir
file in a copy beside the member. `--sample N --dist KEY=SPEC` adds N members drawn by Latin
hypercube (`--seed`, default 1), one independent draw per key, with SPEC one of
`tri:min,mode,max`, `uniform:min,max`, `lognormal:median,sigma` (sigma of ln x),
`choice:a,b,c` or `fixed:v`:

    boann ensemble dam.toml --sample 50 --dist res_width=tri:20,35,60 \
        --dist res_hours=lognormal:1.0,0.5 --dist res_mode=choice:overtopping,piping

Every ensemble now also writes `ensemble_hazard_ge_H3 / H4 / H5 / H6.tif`, the share of members
whose ARR 2019 hazard class reaches that class, and `ensemble_hazard_max.tif`, the highest class
of any member; `ensemble.json` lists each member's breach peak and its time. A single run writes
`<resroot>_hazard_arr.tif` with its tif products. Breach width and time are the most uncertain
inputs of a dam-break study (FEMA P-946 asks for a sensitivity analysis); 30 to 100 members are a
practical start, and the maps are only as good as the ranges given.

## Level-pool reservoir with a breach (`reservoirfile`, Boann 13.4.0)

For a dam whose reservoir is not in the DEM (lidar shows the water surface, not the bed), put a
`reservoirfile dam.reservoir.json` in the deck (TOML: `[sources] reservoir = ...`). `boann run`
routes the pool through the breach before the solver starts and writes `<deck>.reservoir.par /
.bci / .bdy` beside the deck: the deck's own boundaries plus one QVAR point per valid cell along
the `inject` line, sharing the outflow equally. Every solver that takes point inflows runs it
(acc, fv, fv2, dg2, nit, fvq, accq). The routing is level pool (no wave inside the reservoir),
which USACE guidance finds close to dynamic routing by the time the wave is downstream for most
small reservoirs. The downstream water level drowns the breach through an optional `tailwater`
rating, or with `"tailwater": "grid"` through the grid's own level at `tailwater_point` (Boann 13.5.0) (default
the middle of the inject line): the run is then repeated, each pass routing the pool against the
level the last pass computed (half old, half new, so the passes settle), up to `passes`
(default 4) runs or until the peak outflow moves less than `tol` (default 0.01 = 1 %). The run
stats list the peak of each pass.

```json
{"version": 1,
 "inject": [[512300.0, 5201450.0], [512300.0, 5201610.0]],
 "area": [[300.0, 0.0], [305.0, 200000.0], [312.0, 600000.0]],
 "start_level": 310.5, "crest": 311.0, "inflow_cms": 5.0,
 "spillway": [[310.0, 0.0], [311.0, 20.0]],
 "tailwater": [[0.0, 300.0], [500.0, 303.5], [2000.0, 305.5]],
 "breach": {"mode": "overtopping", "bottom": 302.0, "width": "froehlich2008",
            "hours": "froehlich2008", "start_h": 0.25, "progression": "linear"}}
```

| Key | Meaning |
|---|---|
| `inject` | One `[x, y]` point, or a polyline of points: the cells it passes through take the outflow. |
| `storage` / `area` / `area_m2` + `floor` | Stage-storage `[[level, m3], ...]`, stage-area `[[level, m2], ...]` (volume by the trapezoid rule), or a prism. A string is a CSV path (`level,value` rows). |
| `start_level`, `crest` | Pool level at t = 0 and the top of the dam, m. |
| `inflow` / `inflow_cms` | Inflow to the pool `[[t_h, m3/s], ...]` (or CSV), or a constant. |
| `spillway` | Optional rating `[[level, m3/s], ...]`; its flow is put on the grid with the breach flow. |
| `tailwater` | Optional downstream rating `[[m3/s, level], ...]` that drowns the breach (Villemonte), or `"grid"` for the grid's own level (repeated passes; `tailwater_point`, `passes`, `tol`). |
| `breach.mode` | `overtopping`, `piping` or `erosion`. |
| `breach.bottom`, `width`, `hours`, `side_slope` | Final invert, final bottom width, formation time and side slope (H:V). `froehlich2008` (the default for width and hours) fills them from Froehlich (2008). |
| `breach.start_h` / `trigger_level` | Start at a time, or when the pool first reaches a level (default: the crest; piping starts at t = 0). |
| `breach.progression` | `linear` or `sine` growth over the formation time. |
| `breach.weir_c` | Multiplier (0.3-1.5) on the ideal critical-flow weir: 1.705 b H^1.5 + 1.268 z H^2.5 (SI). |
| `breach.pipe_level`, `pipe_cd` | Piping: pipe invert (default the bottom) and orifice coefficient (0.6). |
| `breach.kd_cm3_per_Ns`, `tau_c_Pa`, `n`, `b0` | Erosion: erodibility, critical shear, Manning n of the opening, starting notch width. |
| `dt_s` | Routing step (RK4, default 2 s). |

The breach is a trapezoid whose invert falls and whose bottom widens over the formation time
(overtopping); a square pipe that flows as an orifice until the pool drops below its top or the
formation ends, then a trapezoid at the pipe invert (piping); or a notch grown by the excess-shear
law eps = kd (tau - tau_c), tau from the opening's flow at critical depth (erosion). The erosion
mode has no headcut or slope failure, so its timing rests on kd, which varies by orders of
magnitude between soils: sweep it with `boann ensemble --dist res_kd=...`. The full equations
are in `reservoir.py`'s notes.

`<resroot>.reservoir.csv` holds the routed pool every step (time, level, volume, inflow, breach
and spillway flow, tailwater, breach invert and bottom width), written once the run has finished
(Boann 14.1.0: a case the engine stops, on a breakline in feet for example, leaves an earlier
run's table as it was; the derived deck is written beside the deck before the engine runs); the run's stats and `run.json`
carry the peak, its time, the volume released and the parameters used (and where Froehlich's
filled them in). The flow series on the grid is thinned to stay within 0.2 % of the peak and
scaled to keep the routed volume.

## Where the time goes (Runner 3.80.0, Boann 5.2.0)

`--profile` on `boann.py run` and on the speed test (or `DAMSAFETY_MF_PROFILE=1` for a run from
the plugin) reports where a run's time went. It changes no result: every result file is byte
for byte the same with it on (`tests/test_boann_profile.py`, on the CPU build and on the GPU).

```
python3 boann.py run DECK.par --profile --stats-json stats.json
python3 -m nd_breach_runner.core.metalflood.bench --size medium --case diagonal --profile
```

| Number | What it is | What it decides |
|---|---|---|
| Python encoding, s and us a step | Wall time building and committing each batch's command buffer. The GPU is idle for it. | Whether to overlap encoding with GPU work, or encode less (fewer dispatches a step). |
| GPU's own time, us a step | `GPUEndTime - GPUStartTime` of each batch's command buffer. | The base every GPU-side change is measured against. |
| GPU time by kernel | The first 2 steps of each batch go one kernel per command buffer (Apple GPUs sample counters at pass boundaries only). Each buffer costs the GPU a fixed time whatever it holds (on the CI Mac, more than a whole batched step), so read the **net** columns: the time above the cheapest one-thread kernel's. | Which kernels a fusion would be worth. |
| The window's share of the grid | The wet bounding box plus its margin, over the grid. | |
| Wet share of the window | Cells holding water, of the cells the kernels run. | How much any dry skip could save at best. |
| Tiles 16 / 32 / 64 | Cells in the tiles that hold water or touch a tile that does. | What a dry-tile skip on the GPU would still run, by tile size. |
| Row ranges | Cells in each row's column range under the CPU dry-cell skip's rule (an estimate from the water alone: 14.6% against the 13.5% the real skip ran on the speed test's small diagonal valley). | What the CPU dry-cell skip would still run, for the solvers that do not have it. |
| Dry-cell skip ran (CPU build, ACC) | The cell updates the kernels really ran, over the window's. | What the skip of Runner 3.76.0 saves on this deck. |

The host's times are kept on every run (`stats["profile"]`, mode `basic`); the GPU's times and the
wet shares only with the profile on (mode `full`), since they cost a little: the split steps add
command buffers, and the wet look reads the window (it is skipped while it would cost more than
2% of the run). The speed test's `--case diagonal` (a corner-to-corner valley: the window is
mostly dry ground) and `--case compact` (a breach on a closed plain: the window is mostly water)
are the two ends.

`DAMSAFETY_MF_TG=WxH` sets the Metal threadgroup size of every kernel in place of the default
(the execution width by up to 8 rows), for A/B speed tests. The kernels use no threadgroup
memory, so the grids do not change; the outflow and clipped totals are summed per SIMD group
before rounding, so the `.mass` file's totals can move by a rounding unit.

## The ACC engine (local inertial, `--solver acc`, Boann 9.0.0)

The ACC engine, written clean-room from the signed Boann 9.0 clean-engine spec, Segais's
clean-room core and the papers it cites (Bates, Horritt & Fewtrell 2010; de Almeida, Bates, Freer &
Souvignet 2012). It came in beside the 8.x ACC as `--solver acc9` (Boann 8.7.0) and replaced it
in Boann 9.0.0, when the 8.x ACC kernels were deleted. `acc9` still names it.
`python3 boann.py run DECK.par [--solver acc] [--backend cpu|metal|opencl]`.

- **One kernel source, three builds.** `kernels_acc9.metal` runs on Metal and OpenCL in float32,
  and is compiled as C++ in float64 (`cpu_kernels_acc9.cpp`), which is the reference and the CPU
  engine, and in float32 (`cpu_kernels_acc9_f32.cpp`) to check the GPU arithmetic without a GPU.
  On the CPU every total is summed per row, then in row order, so a run is the same bit for bit on
  any number of cores. On a GPU the totals use fixed-point atomics. The float→`uint32` conversion
  saturates below `UINT_MAX` so a huge edge/clip total cannot wrap to a tiny value and understate
  the mass-balance *diagnostic*; the per-step atomic can still saturate past roughly 4295 m³ of
  clip in one step. Prefer the CPU build when you need an exact mass ledger (see
  [docs/EMBEDDING.md](../../docs/EMBEDDING.md)).
- **Step** (spec order): dt from the last state, alpha dx / max(sqrt(g h) + |u|), cut to land
  on the next knot, snapshot, bed update or sim_time; every series at mid-step; every face from the
  old state ([A12] weighting, Manning friction on the new discharge, no flow up the surface gradient,
  FREE / HFIX / HVAR edges); the positivity limiter with the step's point inflow and rain counted
  as the cell's water; continuity; point inflows in deck order; rain; the clamp at 0 (reported);
  point levels; maxima and arrival.
- **Friction on the new discharge (Boann 13.0.0; ACC and NIT).** The face update
  `q (1 + c |q|) = q_old - g h dt S`, `c = g dt n^2 h^(-7/3)` (NIT: `g dt n^2 h / K^2`), is solved
  exactly, `q = 2 num / (1 + sqrt(1 + 4 c |num|))`; with 2-D friction a second pass takes the
  transverse mean `q_p` in, `q = num / (1 + c sqrt(q1^2 + q_p^2))`. Before 13.0.0 the denominator
  took the OLD `|q|`. On a thin sheet friction dominates (`c |q| >> 1`), so that form maps
  `q_new = Q^2 / q_old` (Q the steady Manning flow): a two-step cycle that never decays. Rain on a
  1 % plane (200 m, 10 m cells, 36 mm/h) drained in pulses up to 8-11 times the steady flow; it now
  matches an exact 1-D kinematic plane at 2 %, 1 % and 0.2 % (the repository's thin-sheet test).
  Steady flow is the same in both forms; a dam break barely moves (DWR-2801 30 m 24 h: CSI 0.995
  at 3 cm, P99 depth 8 mm).
- **Deck keywords** as the Runner writes them. A deck without `theta` runs theta 1 (the Runner
  writes the line only for theta < 1); cfl defaults to 0.7 and is capped there. `advection` and
  `sourcecfl` are not part of this engine (noted in the log).
- **Window.** Each batch runs on the box of wet cells (plus sources and level edges) grown by the
  batch's step count; it only grows. Rain runs the whole grid.
- **Dry-tile skip** (every backend). The grid is cut into 8 x 8 tiles; `k_obs` stamps a tile
  when one of its cells is wet, and a step runs only the tiles whose 3 x 3 block was wet in the
  step's starting state or the one before it (`k_tiles`). A face carries water only when the cell
  on its higher side is wet, so a skipped tile's faces are the 0 a full step would write: the
  result is the same bit for bit with the skip off (`DAMSAFETY_ACC9_SKIP=0`; tested). Tiles with
  a point source or a level edge always run; rain runs every tile. The CPU build leaves skipped
  tiles out of the loop entirely, hands rows to cores a few at a time, and stores a row total
  only where it is not 0. The friction power h^(-7/3) is a division-free Newton inverse cube
  root. DWR-2801 30 m 24 h on 4 cloud cores: 81 s before, 30 s now (Boann 8.4 `acc` 27 s; acc9
  takes 17 % more steps because its time step counts the flow speed).
- **Six GPU launches a step** (`k_head`, `k_tiles`, `k_faces`, `k_scale`, `k_update`, `k_obs`).
  On an Intel Arc under Windows a launch costs more than the work in it (about 50 us), so the
  step's single-thread end and start share `k_head`, and everything a cell does after the limiter
  (face scaling, continuity, its point inflows, rain, clamp, point levels) is `k_update`; point
  volumes go through `sdh` and are summed in deck order, so the results are the same bits as the
  eleven-launch version. A batch is sized to the next event or mass row, so few steps are
  launched past its end.
- **Checked** (`DamSafety_Runner/tests/test_boann_acc9.py`, and black-box DWR-2801 30 m 24 h
  against Boann 8.4: max depth P99 1 mm, P99 3 mm beyond 300 m of the breach, breach inflow cells
  the same at cfl 0.5 and 0.7).

## Culverts (`culvertfile`; ACC Boann 10.6.0, NIT and FV1 10.7.0, DG2 14.4.0, FV2 14.10.0)

A culvert is a link that moves water from one patch of cells to another; the embankment it runs
under stays in the DEM, so water that tops the embankment flows over it in 2-D as before.
Each culvert's two rating tables are solved when the deck loads (a few seconds per culvert) and
kept in Boann's cache folder (`DAMSAFETY_MF_CACHE`, `culvert_tables/`), so later passes and runs
reuse them (Boann 10.7.1).
Hydraulics from FHWA HDS-5 (inlet control: unsubmerged form 1 / submerged equations with the
straight line between; outlet control: full barrel, or a backwater profile in a part-full
barrel); coupling after Fernandez-Pato, Caviedes-Voullieme & Garcia-Navarro (2020), whose
"model 2" (patches as wide as the opening) keeps the result from depending on the cell size.

- **Deck.** `culvertfile FILE` in the .par; one culvert a line:
  `name x_up y_up x_dn y_dn shape=box|pipe span=.. rise=.. inv_up=.. inv_dn=.. [barrels=1]
  [length=end-to-end] [n=0.013] [ke=from inlet] [inlet=box_wingwall_30_75|...] [wall=0.15]
  [br=0] [tr=0] [bm=area|energy]`
  (metres, map coordinates; the ends are just outside the embankment toes; `rise` is the pipe
  diameter). An empty file changes nothing. Optional .par keys: `culvert_coupling patch|cell`
  (default patch; cell = one cell each end, for comparison only), `culvert_sense` (m from each
  patch to the cells the levels are read on; default the rise, at least one cell; 0 = the
  patches themselves), `culvert_relax` (s, default 10), `culvert_drawcap` (default 0.5),
  `culvert_patch_depth` (m, default one layer), `culvert_eqcap` (default 0, off).
- **Tables.** At load `culvert.py` solves Q for 96 headwater x 48 head-difference nodes (both
  square-root spaced) by bisection on HDS-5, both directions; the kernel interpolates Q^2. The
  head the table implies is within 2 mm of the direct solve.
- **Each step** (`k_head`, one thread): the mean level over the wet level cells at each end, the
  table's Q for that headwater and head difference, Q relaxed toward it over `culvert_relax`
  seconds (the water in the barrel speeds up, slows or turns round no faster: a hard stop when a
  passing wave flips the head for a moment sets the pools ringing), and at most `culvert_drawcap`
  of the water the giving patch holds per step. The giving patch's cells give in proportion to
  their water and the limiter keeps that water in them; the other patch's cells get equal shares.
  Volume moves cell to cell, so mass is exact.
- **Levels one rise out.** Read on the patches themselves the levels include the drawdown at the
  inlet and the mound at the outlet, which the HDS-5 entrance and exit losses already count:
  the flat-channel pool then sits 6-7 cm above the HDS-5 headwater at every cell size. Read one
  rise further out they are the pool levels HDS-5 means: 0.0 cm.
- **Outputs.** `<resroot>.culvert`: per mass row, each culvert's Q (m3/s, + downstream) and the
  two levels; the run log and stats carry each culvert's peak Q and levels.
- **Not yet.** GPU runs (Metal/OpenCL compile the same source but are not yet run against the
  CPU build; `tools/boann_culvert_gpu_check.py` does that on a GPU computer), momentum at the outlet.
  Sub-grid FV runs culverts since 14.11.0 (see "Structures, culverts, bridges and breaklines on
  sub-grid FV"); FV2 since 14.10.0.
- **Blockage scenario (Boann 10.12.0; ACC, NIT, FV1, DG2 14.4.0, FV2 14.10.0; off by default).** After De Vos et al.
  (2026): a blockage ratio (blocked share of the area) per culvert (`br=` on its line) or for all
  (`culvert_blockage BR` in the .par), switched on the first time the inlet headwater reaches a
  trigger (`tr=` / `culvert_blockage_trigger TR`, headwater over rise; 0 = blocked from the
  start), and never cleared. Two methods, after Ollett, Ryan & Syme (2017, J. Hydrol. (NZ) 56)
  and Sellevold et al. (2023, J. Irrig. Drain. Eng. 150):
  - `area` (default; `bm=area` / `culvert_blockage_method area`): the reduced-area method for
    bottom-up blockage (sediment, the whole barrel): the same culvert with rise (1 - BR) on
    inverts raised BR x rise (a pipe: a pipe of the reduced diameter; HDS-5 has no silted-pipe
    inlet form).
  - `energy`: the energy-loss method for blockage at the entrance (debris; the barrel stays
    clear): outlet control takes k'e = ((1 + sqrt(ke)) / (1 - BR) - 1)^2 on the full barrel's
    velocity (Ollett et al. Eq. 10 = Sellevold et al. Eq. 6; reproduces Ollett's Table 2);
    inlet control, which has no energy form, passes (1 - BR) of the open inlet's flow at the same
    headwater (the reduced-area ratio, Sellevold et al. Eq. 8). Sellevold et al. measured lower
    losses than this for bevelled and socket inlets, so it leans conservative.
  The blocked culvert's two rating tables are solved at load on the open culvert's axes, so the
  kernel only swaps table offsets once a sticky state word says so: open culverts and
  untriggered blockages run the same arithmetic as before. Stats and the log say each blocked
  culvert's ratio, method, trigger and whether it blocked.
- **NIT and FV1 (Boann 10.7.0).** The same culvert file, keys, tables and limits.
  - *NIT* places each culvert on its coarse cells: patches and level cells on the coarse grid (a
    coarse cell qualifies when its lowest pixel is below the soffit), the fill height read on the
    deck's own DEM. A culvert whose two ends fall in one coarse cell joins that cell to itself and
    is left out with a note. `k_begin_nit` plans each patch cell's volume (kept in `pval` and, for
    the step, in the cell's `R_LVL` reduction slot; patch cells carry bit 2 of `ok`); the limiter
    sees it through `src`, and `k_cont_nit` adds it with continuity, before the clamp, so nothing
    is clipped and the link is mass-exact; `k_point_nit` books it.
  - *FV1* adds the plan as a source rate (m3/s) in `src`, as the point inflows are; a drawing
    cell's momentum falls with its depth (the water drawn carries its share), the outlet gets
    mass only. Culvert entries follow the sources and level faces in `s_cell` (after a header word
    holding the block's offset in `ser_q`), with one float each at the end of `src`; patch cells
    seed the dry-tile skip and widen the run window.
  - *Checked*: closed box levels both sides, exact mass on NIT (float32 rounding on FV1), still
    at rest; flat channel (FV1, 3.3, 1 and 0.37 m cells: the opening 1 to 9.5 cells wide) within 1 mm of the HDS-5 headwater; road-fill
    valley (2.4 x 1.8 m box, 25 m3/s): peak culvert Q / pool NIT 2 m r = 1 and r = 4 11.27 /
    11.058 m, NIT 4 m r = 2 11.32 / 11.058, FV1 4 m 11.28 / 11.053, ACC 2 m 11.27 / 11.058
    (an independent 2-D model's culvert, 4 m cells: 11.23 / 11.060; see docs/CHANGELOG.md). NIT on the flat 0.008-n channel rings (as ACC does at theta 1; NIT
    has no theta), so its pool there is 8-14 cm above HDS-5: use the valley numbers for NIT.
    Every output of decks without culverts is byte-identical to the base on NIT (float64 and
    float32), FV1, FV2 and DG2.
- **DG2 (Boann 14.4.0).** The same culvert file, keys, tables, limits and blockage as FV1.
  `k_begin_dg2` plans each culvert's rate once a step, at the predictor, from the element
  averages of U^n (`mf_culverts_dg2`), and holds it through both SSP-RK2 stages as it holds the
  point sources, so the Heun blend moves exactly the planned volume. The slope coefficients: a
  receiving cell gets the water in its element average only (a source constant over the cell
  projects to nothing on the slope modes; no momentum, as FV1); a giving cell gives in proportion
  to the depth at each point, so `k_cont_dg2` scales its two depth slopes and six discharge
  coefficients by the share f its average keeps (planar shape kept, edge depths stay >= 0,
  velocity unchanged, the drawn water takes its momentum). Checked: closed box levels both sides
  (float32 rounding) and stays still at rest; flat channel within 1 mm of the HDS-5 headwater at
  1 m and 3.3 m cells; blockage (area and energy) within 1 cm; road-fill valley 4 m: peak culvert
  Q / pool 11.31 / 11.057 m (the independent 2-D model's 11.23 / 11.060). Decks without culverts
  are byte-identical to 14.0.0 on FV1, FV2 and DG2.
- **FV2 (Boann 14.10.0).** The same culvert file, keys, tables, limits, blockage and pumps as FV1,
  on FV1's rule functions copied byte for byte (`mf_ctab` to `mf_culvert_apply`; a test guards
  the copy). `k_culv_rate_fv2` (one thread per culvert) and `k_culv_apply_fv2` (one thread, deck
  order) plan the rates once a step from the cell averages of U^n, after the predictor's
  `k_begin_fv2`, and both SSP-RK2 stages keep them as they keep the point sources, so the Heun
  blend moves exactly the planned volume. An outlet cell gets water only; a giving cell keeps the
  share of its stage momentum its depth keeps (velocity unchanged). The MUSCL slopes need nothing:
  they are rebuilt from the cell averages every stage. Checked: closed box levels both sides
  (float32 rounding) and stays still at rest; flat channel within 1 cm of the HDS-5 headwater and
  within 1 mm of FV1's pool at 1 m and 3.3 m cells; blockage (area and energy) within 1 cm. Decks
  without culverts are byte-identical to 14.7.0 on FV1, FV2 and DG2.
- **Checked** (`DamSafety_Runner/tests/test_boann_culvert.py`): table vs direct solve; reader
  errors; a closed box split by a wall levels both sides with exact mass and stays still at rest
  (float64 and float32); an empty culvert file is bit for bit no file; the flat channel holds the
  HDS-5 headwater within 3 cm at 1 m cells (float32 within 5 mm of float64).

## Rainfall losses (`losses`; ACC, NIT and FV1, Boann 11.2.0; run-on, frozen ground, snowmelt, recovery 13.3.0; DG2 14.8.0; FV2 14.10.0)

Rain on the grid is 100 % runoff unless the deck names a loss method. Off by default: a deck
without `losses` writes the same files as before. Written from the published methods only
(clean-room):

- `losses scs`: SCS curve number, USDA NRCS NEH Part 630 Chapter 10: S = 1000 / CN - 10 (in),
  Ia = `scs_lambda` x S (default 0.2), Q = (P - Ia)^2 / (P - Ia + S) for P > Ia. Words: `cn N`
  and / or `cnfile GRID` (a grid's no-data cells take `cn`, else 100).
- `losses greenampt`: Green-Ampt by the ponding-time method (Chow, Maidment and Mays 1988,
  sections 4.3-4.4): before ponding all the rain soaks in; ponding starts at
  Fp = Ks psi dtheta / (i - Ks); after it F follows the implicit Green-Ampt equation. Words:
  `ga_ks` (mm/h), `ga_psi` (mm), `ga_dtheta` (0-1), each a value or a `...file` grid, and `ga_f0`
  (mm infiltrated at the start, default 0).

How it runs: every `lossint` seconds (default 60) the engine computes each cell's share of the
coming interval's rain that reaches the grid (rainfall excess), and the kernels add rain x share.
After each batch the losses book the rain the kernels actually added, so the cumulative excess
follows the method exactly and the lost volume is gross minus net from the kernels' own totals
(the mass check stays exact). NIT runs the losses on the fine cells and gives each coarse cell the
mean of its fine cells' shares. By default the losses take only the rain (water that runs onto a
cell from upstream does not soak in), the soil does not recover between bursts and water that
soaks in never comes back; 13.3.0 adds these, each off unless asked:

- `runon` (with `losses greenampt`): at the end of every `lossint` the water standing on a cell
  soaks in up to what Green-Ampt lets it over the interval (ponded from the interval's start),
  less what the interval's rain already put in. The engine takes it off the grid (FV1 keeps the
  velocity, DG2 also scales its depth slopes and discharge modes by the share the element average
  keeps, NIT lowers the coarse level through its volume table) and books it, so the mass check
  stays exact (run stat `runon_m3`, inside `loss_m3`). Only cells dry at the start: a river or a
  reservoir does not drain into its bed. The split is first order in `lossint`: on a closed box of
  loam it matches a fine integration of the same supply-limited equation within 1 %.
- `frozen restricted | limited | unlimited` (the three classes of Gray et al. 2001, Hydrol.
  Process. 15): restricted takes nothing, limited takes everything up to `frozen_cap` mm (or
  `frozen_capfile`) in total, unlimited takes everything. Boann does not estimate the limited
  total; give it. `frozen_until H` thaws the ground H hours from the start (default: frozen all
  run); after the thaw the method starts where it was before the frost (the curve number: a new
  storm). With `losses none` (or no method) only the frozen rule runs.
- Snowmelt input: `snowmelt FILE` (a melt-rate series in mm/h, the `.rain` file layout) or
  `snow_tempfile FILE` (air temperature in deg C, same layout) with `snow_ddf D` (mm per deg C per
  day) and `snow_tbase T` (deg C, default 0) for degree-day melt. `swe W` or `swefile GRID` (mm)
  limits each cell's melt (default: no limit). The kernels add rain + potential melt on every
  cell and each cell's share says what it really gets, so melt runs with or without a rainfall
  file and with any method. Output `<resroot>.swe` (snow left, m) when `swe` is given; run stat
  `melt_m3` (inside `rain_gross_m3`).
- Recovery: `scs_dry_h H` (curve number) starts a new storm on a cell that has had no rain or
  melt for H hours; `ga_recover_h T` (Green-Ampt) lets the infiltrated depth relax back toward
  `ga_f0` with an e-folding time of T hours while the cell gets no water (with `runon`, while no
  water stands on it either). No default: the times are the modeller's.
- Return flow: `return_frac B` (or `return_fracfile GRID`, 0..1) with `return_k_h K` (hours).
  Without it water that soaks in never comes back, so a long storm, or one with more than one
  burst, runs low between the bursts and on the falling limb. Godara, Bruland and Alfredsen
  (2024, Frontiers in Water 6:1384205) found this in two rain-on-grid models and traced it to the
  missing return flow: the soil's recovery barely moved the second peak. With return flow each
  cell puts the share B of what soaks in into a store S and lets it back onto its own surface as
  a linear reservoir (outflow S / K, solved exactly per `lossint`: S (1 - exp(-dt / K)) comes back
  each interval); 1 - B goes deep. A lumped stand-in for interflow, not a groundwater model: the
  water comes back on the cell that took it, and the store does not change the soil's
  infiltration state. Needs a rainfall file or snowmelt (the grid then runs every cell). Run
  stats `return_m3` (came back) and `soil_store_m3` (still in the store at the end);
  `loss_m3` stays what soaked in. On a 200 m plane (CN 85, B 0.5, K 1 h) FV1's outflow volume
  matches an independent 1-D kinematic wave with its own store within 0.3 %
  (`tools/validation/losses_checks`). B and K are site choices; Boann has no default for either.

Outputs: `<resroot>.infil` (the lost depth per cell, m); run stats `rain_gross_m3`, `loss_m3`
and `losses` (`rain_m3` and the `.mass` rain column are the rain that reached the grid).
Restart files carry the losses' state. TOML: a `[losses]` table (`method`, `interval`, `cn`,
`cn_file`, `lambda`, `ks`, `ks_file`, `psi`, `psi_file`, `dtheta`, `dtheta_file`, `f0`; 13.3.0:
`runon`, `dry_hours`, `recovery_hours`, `frozen`, `frozen_cap`, `frozen_cap_file`,
`frozen_until`, `snowmelt_file`, `snow_temp_file`, `ddf`, `tbase`, `swe`, `swe_file`,
`return_frac`, `return_frac_file`, `return_hours`).

Grids from land cover and soils (`boann losses`, inputs as ASCII grids on the DEM's grid):

```
boann losses cn --landcover nlcd.asc --hsg hsg.asc --out cn.asc [--table my.csv] [--drained]
boann losses greenampt --texture texture.asc --out ga [--saturation 0.3]
boann losses table
```

`cn` gives each NLCD class the TR-55 cover type nearest to it (USDA SCS 1986 TR-55 Tables
2-2a-c; `boann losses table` prints the choices, which are assumptions to check at a site) and
reads the soil group per cell (1-4 = A-D; 5-7 = A/D, B/D, C/D take D, or their drained group
with `--drained`). `greenampt` maps USDA texture classes 1-11 (sand ... clay) through Rawls,
Brakensiek and Miller (1983) Table 1 means, deficit = effective porosity x (1 - saturation).

## Rain on the grid on DG2 (`rainfall`; FV1 Runner 3.98.0, DG2 Boann 14.8.0)

DG2 adds the `.par` `rainfall` series as FV1 does (the `.rain` file, one rate over every valid
cell, read at each step's start; ACC-matched). `k_begin_dg2` samples the rate once a step, at
the predictor, and holds it through both SSP-RK2 stages, as it holds the point sources' rates;
`k_cont_dg2` adds rate x dt to every valid cell's element average at each stage, so the Heun blend
`U^{n+1} = 1/2 U^n + 1/2 (U* + dt L(U*))` puts it in once. Rain is a source constant over the cell:
its projection on the slope basis functions is zero, so the depth slopes and discharge modes are
left as they are (the rule of a point source and of a culvert's receiving cell, 14.4.0). The batch's
rain depth is in state word 17 (`S_RAIND`, FV1's word, so the run's `rain_m3`, the `.mass` rain
column and the volume check are FV1's); the step's rate is in word 20 (`S_RAIN`; word 16 is DG2's
RK2 stage). The dry-tile skip stays off while it rains. Rainfall losses run on DG2 as on FV1 (the
cell's share in `n2`'s second grid, Params `rain` 2); a loss interval's last step ends on its end
time (FV1 keeps the first step past it), so run-on and return flow get the time they were planned
for. Checks (`test_boann_rain.py`, CPU build): 36 mm/h for 1 h on a closed flat box holds 36 mm x
the area to float32 rounding and is FV1's volume bit for bit; on the 200 m kinematic plane at 2 % and
1 % DG2 drains 0.952 / 0.928 of the rain against FV1's 0.955 / 0.930 and the exact kinematic plane's
0.964 / 0.942, its peak depths within 2 mm of FV1's; a zero rain writes the same files as none; a
rain run with losses resumes from a restart bit for bit; the losses and return-flow tests pass on
DG2. A deck without rain runs as before on FV1, FV2 and DG2 (byte-identical to 14.7.0). FV2 and
sub-grid FV still stop with a message on a rain deck.

## Ice cover, depth-varying n and DG2 eddy viscosity (Boann 14.6.0)

All three are off unless the deck asks for them; a deck without the words writes byte-identical files.

**Static ice cover** (`icefile`, ice.py; every solver). A GeoJSON of polygons where the river is
frozen over. Each feature may carry `thickness` (m) and `n_ice`; the deck words `ice_thickness`,
`ice_n` and `ice_sg` (specific gravity, default 0.916) fill in what a feature leaves out, and the
last feature wins where two overlap. On every covered cell the bed is lifted by `sg * thickness`
(the submerged part of a floating cover) and Manning n becomes the Belokon-Sabaneev composite
`n_c = ((n_bed^1.5 + n_ice^1.5) / 2)^(2/3)`, times `2^(2/3)` because the cover halves the hydraulic
radius (h/2 in place of h). Both are applied to the deck's z and n grids before the solver starts.
The cover is fixed for the run: no break-up, jams or thermal growth. Run stats gain `ice`
(cells, area, mean thickness).

**Depth-varying Manning n** (roughness.py; ACC, FV1, DG2). One curve everywhere,
`ndepth Y1 N1 Y2 N2`, or a curve per land-cover class: `nclassfile` (a class grid on the DEM's grid)
with `ndepthfile`, a text table of `CLASS Y1 N1 Y2 N2` lines (`#` comments and a header row
allowed). n is N1 at or below depth Y1, N2 at or above Y2 and linear between; cells whose class is
not in the table keep the deck's n. A kernel recomputes each cell's n from its depth at the start of
every step (k_ndep, k_ndep_fv, k_ndep_dg2), so there is no lag. Under an ice cover the curve's n is
composed with the cover as above. FV2, NIT, sub-grid FV and the quadtree solvers stop with a message.

**DG2 eddy viscosity** (`visc wu [C3D [C2D]]`, default `wu 6 0`; DG2 only). The Wu
depth-scaled closure as written by Collecutt, Syme and Rogencamp (2020, Eq. 9):
`nu_t = sqrt((C2D lm^2 |S|)^2 + (C3D lm U*)^2)` with `U* = sqrt(g) n |U| / h^(1/6)` and mixing
length `lm = h`, held to dx/2 next to a dry or NoData cell. After each corrector the element-average
momentum takes an explicit diffusion step with face viscosity the mean of h nu_t, capped at
`dx^2 / (8 dt)` so the step stays stable; faces with a dry side carry nothing. It adds the
lateral mixing an inviscid scheme lacks (DG2 under-mixed the Soares-Frazao gauges G1 / G2).
`visc off` or no word leaves DG2 as before; other solvers stop with a message on `visc`.

TOML: `[sources] ice`, `[domain] roughness_classes` / `roughness_depth_table`; `ndepth`, `visc` and
`ice_*` go in `[solver]` as strings or numbers.

Checks (DamSafety_Runner/tests/test_boann_ice_n_visc.py): an ice strip sits at the composite normal
depth and equals a plain-n run at n_eff exactly; depth-n strips sit at the normal depth of their own
n(y) (ACC within 1 %); a flat curve equals no curve; a depth-n restart resumes bit for bit; the DG2
viscosity operator equals a numpy reference to 1e-5 and smooths a two-roughness channel step. On
the 10 m test strip FV1, DG2 and NIT sit 2-6 % below Manning normal depth with any plain n, which is
the solvers' own behaviour on that strip, not these features.

## Before a run: `boann prep` (Boann 10.10.0)

Optional steps that get a case's ground and culverts ready. None of them runs inside a flood:
a case models exactly the DEM and the culvert file it is given. Code in `../grid/crest.py`,
`../grid/crossings.py` and `../grid/prep.py`; vector inputs are GeoJSON in the DEM's
coordinates.

**US units by default.** `--units us` (the default) takes and reports sizes, inverts and
raises in feet and drainage areas in square miles, and writes the culvert file's sizes in
feet (`span_ft`, `rise_ft`, `invert_up_ft`, `invert_dn_ft`, `length_ft`, `"units": "feet"`);
`--units si` gives metres and km2 (`span_m` ...). `deck` and `check` read either. Distances on
the ground follow the DEM's CRS (a US-foot CRS such as EPSG:2266 works), and the DEM's
elevations are taken in its CRS's linear unit unless `--z-unit ft|m` says otherwise. The
deck's `.culvert` file and the engine stay in metres.

- `boann prep crest DEM OUT.tif --lines roads.geojson --fine LIDAR [--keep-open lines]
  [--bridges points] [--max-raise 16.4]`: crest burn. Each cell of 4 m (13 ft) or more that a road or rail line crosses
  is raised to the highest ground of a 2 m or finer DEM inside it (GDAL "max" at full
  resolution), never lowered, never by more than 5 m (16.4 ft), and never within 1.5 cells of a
  `--keep-open` line or a bridge point. A cell's average loses a 1-2 m embankment that the
  real ground holds a flood behind.
- `boann prep culverts DEM OUT.geojson --roads roads.geojson (--channels lines |
  --min-area A) [--known culverts.geojson] [--fine LIDAR]`: the culvert finder. Every
  road / drainage crossing becomes a GUESSED culvert, named "guess: ...", `surveyed` false,
  one 1.2 x 0.9 m (3.9 x 3.0 ft) box along the channel, inverts the lowest ground within
  5 m (16 ft, or the
  opening) of each end. Without `--channels`, the drainage lines are the D4 lines draining
  at least A square miles (km2 with `--units si`; `grid/flow.py`); crossings closer than
  three cells (or 12 m / 39 ft) are one. A guess within 75 m (246 ft) of a `--known` culvert is dropped and the known ones are written first.
  The output is the ONE shared culvert file (GeoJSON LineStrings, upstream end first,
  properties name, shape, span, rise, barrels, n, invert_up, invert_dn, length (in feet or
  metres as above), source, surveyed, note, units): edit it, then hand the same file to every engine.
- `boann prep deck CULVERTS.geojson OUT.culvert [--origin X0 Y0]`: that file as the deck's
  `culvertfile`, coordinates shifted by the deck's origin.
- `boann prep check CULVERTS DEM [--origin X0 Y0]`: what a culvert file (.geojson or
  .culvert) would hit before a run: an end off the grid, no cell under the soffit, inlet and
  outlet patches that overlap or two culverts sharing cells (errors, exit 1), and an invert
  more than 0.5 m (1.6 ft) above the lowest ground at its end (warning).

The Runner calls the same code (its crest burn, culvert guesses, LiDAR inverts and culvert
file writer), so a standalone case and a Runner run burn and guess the same way.

## Bridges (`bridgefile`; ACC 10.8.0, NIT and FV1 10.11.0, DG2 14.4.0, FV2 14.10.0)

A bridge stays a terrain opening (bare-earth LiDAR already leaves the deck out). The faces that
cross the bridge's upstream deck edge, between the abutments, take extra rules (`bridge.py`,
`a9_bridge` in kernels_acc9.metal):

- **Below the low chord:** pier drag as a form loss in the face's implicit friction,
  head loss = Cd (pier frontal area / flow area) V^2 / 2g, i.e. Cd beta' q|q| / (2 h dx) on one
  face (beta' = the piers' share of the opening width, times the share of the depth that is
  below the chord).
- **Above the low chord** (`bridge_rules full`, the default): once the upstream ENERGY level
  E = eta_up + V^2/2g (V the approach velocity: the face's discharge over the upstream depth on
  ACC and NIT, the upstream cell's velocity on FV1; at most critical, V^2/2g <= h/2) reaches the
  low chord, a cap on discharge running from the higher level to the lower: flow through the
  opening under the deck less the piers, free sluice flow Cd_free a sqrt(2g (E - bed - Z/2)) while
  the tailwater is below the low chord, submerged orifice flow Cd_sub a sqrt(2g (E - eta_down))
  once it is above (a straight blend over the first 5 % of Z, so the switch is continuous;
  a = Z (1 - beta), Z = low chord - bed). These are the FHWA (Bradley HDS-1, HDS-7) / UK afflux-report forms;
  10.8-10.12 used eta_up and the smaller of the two, 0.1-0.7 m high against an independent 1D
  steady bridge model (the repository's tools/validation bridge kit);
- **above the deck top**, plus deck weir flow C H^1.5 with H = E - deck top, drowned once the downstream head passes M H
  (q = C H^1.5 min(1, s sqrt(1 - s) / (M sqrt(1 - M))), equal to the free weir at s = M). The cap
  never raises or turns a discharge round, so a pool at rest stays at rest.
  `bridge_rules drag` keeps only the pier drag (design candidate B1).
- **Deck.** `bridgefile FILE`; one bridge a line: `name x1 y1 x2 y2 [deck_top=..]
  [low_chord=..] [deck_depth=1.0] [piers=0] [pier_width=0.6] [pier_cd=1.2] [cd_free=0.5]
  [cd_sub=0.8] [weir_c=1.6] [modular=0.5]`, the line being the upstream deck edge from one
  abutment to the other (map coordinates). No deck_top: the road crest at the approaches (the
  lower of the highest beds within 3 cells of each end). **No low_chord: deck top - 1.0 m,
  marked ASSUMED in the log and in stats["bridges"]** (an engineer's default). The piers' share
  is their total width over the opening the line crosses on the grid. An empty file changes
  nothing.
- **Kernel.** Bridge faces carry bit 8 (x face east) / 16 (y face south) of `ok` on the cell west
  / north of them; their entries (12 reals, sorted by face key) follow the culvert block in
  `ser_ab` at `Params.bbase`, found by binary search. Decks without a bridge file run the same
  arithmetic as before (byte-identical, float64 and float32).
- **Checked** (`DamSafety_Runner/tests/test_boann_bridge.py`, B1 channel 200 x 20 m, 3 piers 1 m,
  low chord 3 m, deck 4 m): low flow (80 m3/s, 2 m tail) extra drop over the open cut = the pier
  loss within 3 mm; pressure flow (160 m3/s, 2.5 m) and overtopping (280 m3/s, 3.5 m) upstream
  levels on the rules' own equations within 2 cm at 2 and 4 m cells; mass exact; a pool over the
  deck stays still; float32 within 1 cm. **Against an independent 1D steady bridge model
  (11.0.0, the repository's tools/validation bridge kit, same coefficients), level 2 m upstream:** low flow within
  2 cm; pressure flow with a free outlet (160, 200 m3/s) within 1 cm on ACC / NIT, +2 to +4 cm on
  FV1; submerged outlet (160 m3/s, 3.5 m) within 1 cm on ACC / NIT, FV1 15 cm low (its downstream
  cell sits in the jet under the deck); deck overtopped (240-320 m3/s) ACC / NIT -10 to +26 cm,
  FV1 -2 to +8 cm: each solver's own tailwater next to the deck sets the orifice head and, near
  the low chord, sluice vs orifice (ACC / NIT are local-inertial, so their tailwater runs low).
- **NIT (10.11.0).** The same rules on the coarse faces the deck line crosses (`nit_bridge` in
  kernels_nit.metal, ok bits 8 / 16, block after the culverts' in `ser_v`): the share of the
  face's wet area below the chord sets the pier drag, the opening (low chord - sill) and the deck
  weir (crest = the higher of the deck top and the sill) are summed over the face's sub-edges, and
  the deck top and the opening are read on the deck's own DEM. B1: ACC's upstream depth within
  5 mm at r 1 and r 2.
- **FV1 (10.11.0).** The cap acts on the HLLC mass flux (`mf_bridge_cap` in kernels_fv.metal): a
  capped face carries the capped flux, the upstream cell gives it at its own face velocity, the
  downstream cell gets it at the opening's velocity, each side keeps its own hydrostatic push and
  the deck takes the rest. The pier drag is an exact implicit loss Cd beta' |u| hu / (4 dx) on
  each of the face's two cells (k_cont_fv), so the pair loses Cd beta' V^2 / 2g of energy (the
  surface drops that over 1 - Fr^2, as a momentum loss does in full shallow water). Params
  `n_bface` / `bbase` were the never-read `src_cfl` / `advect` words.
- **DG2 (14.4.0).** FV1's rules, copied byte for byte into kernels_dg2.metal (a test guards the
  copy). `k_faces_dg2` caps an interior bridge face's HLLC flux on the two cells' element-average
  levels with the reconstruction's face depths and the edge velocities; the hydrostatic push each
  side keeps at a capped face goes into that side's bed terms for both the element-average and
  the slope equation, so both see the same face momentum. The pier drag is FV1's exact implicit
  loss, applied to every discharge mode of the stage state. B1: low-flow pier loss within 0.6 mm
  at 2 and 4 m cells; pressure flow and overtopping within 0.5 cm of the rules; the independent
  1D model's free-outlet pressure flow within 0.4 cm (its submerged-outlet case 16 cm low: the
  downstream cell sits in the jet, as on FV1); a still pool over the deck stays still.
- **FV2 (14.10.0).** FV1's rules, copied byte for byte into kernels_fv2.metal (a test guards the
  copy). `k_faces_fv2` caps an interior bridge face's HLLC flux on the two cells' average levels
  with the MUSCL face depths and velocities, at each SSP-RK2 stage. FV2 keeps one momentum flux
  per face, so the - side's kept push rides that flux and the + side's surplus is a per-face word
  after the cells in `hs` (`mf_fsplit`; allocated only on a bridge or breakline deck), which
  `k_cont_fv2` adds on the cell's west / north face. The pier drag is FV1's exact implicit loss on
  each stage's state. B1: low-flow pier loss within 3 mm at 2 and 4 m cells; pressure flow and
  overtopping within 3 cm of the rules; a still pool over the deck stays still; decks without a
  bridge file are byte-identical.
- **Sub-grid FV (14.11.0)** on its coarse faces: see "Structures, culverts, bridges and
  breaklines on sub-grid FV".
- **Not yet.** blockage.

## Quadtree FV1 (`--solver fvq`, alias `quadtree`; Boann 12.1.0, mesh builder 12.2.0)

The FV1 shock-capturing scheme on a static block quadtree: fine cells where the ground or the
deck needs them, cells of 2, 4 or 8 fine cells a side elsewhere. The deck is the uniform FV1's;
the mesh comes from the `.par`'s `qt_*` words, or a TOML case's `[mesh]` table (Boann 12.2.0,
qtbuild.py). Each tile takes the finest level any rule asks for:

| `.par` word | `[mesh]` key | rule | default |
|---|---|---|---|
| - | `kind = "quadtree"` | run FV1 on the quadtree (solver `fvq`), or ACC with `[solver] name = "acc"` (solver `accq`) | `"uniform"` |
| `qt_finest M` | `finest` | must equal the DEM's cell (checked) | the DEM's cell |
| `qt_coarsest M` | `coarsest` | coarsest cell, m (or `qt_maxlevel K`, 0..3) | 8x finest |
| `qt_tol M` | `tol` | relief: the coarsest level whose leaf mean beds stand within M m of every fine bed | 0.10 |
| `qt_relief plane` | `relief = "plane"` | relief measured from each leaf's least-squares plane, not its mean (an even slope coarsens; Boann 13.7.0) | mean |
| `qt_dryskip 0` | `dry_skip = false` | switch off the dry-tile skip (Boann 13.7.0) | on |
| `qt_channels` | `refine_channels` | main channels (D4 flow accumulation on the filled DEM over `qt_channel_km2`, plus `qt_channel_buffer` m each side) finest | off; 1.0 km2, 20 m |
| `qt_line_buffer M` | `line_buffer` | breakline faces and M m each side finest | 20 |
| `qt_point_radius M` | `point_radius` | inflow points (dam, breach hydrograph) and M m around finest | 300 |
| `qt_areas FILE` | `refine_areas` | GeoJSON polygons, each at its `cell_m` (default finest) | - |
| `qt_blockmap STEM` | `block_map` | where the block map goes | `<resroot>_blocks` |
| `qt_levels FILE` | `levels` | run on a block map (the `.asc` written here, edited) instead of the rules | - |
| `qt_tile T` | `tile` | tile side in fine cells (a power of two) | 16 |

`boann mesh CASE.toml` (or a `.par`) builds the quadtree and writes the block map without running:
`STEM.asc` (cell size in metres per tile; edit it in QGIS and give it back as `levels`), `STEM.tif`
and `STEM.geojson` (one polygon per cell size). Every quadtree run writes it too.

Tiles holding NoData, reaching past the grid's edge, carrying a breakline face, a gauge line or
an inflow cell, or part wet and part dry at the start stay fine (an inflow cell stays fine even
on a given `levels` map), then neighbouring tiles are held within one
level of each other (2:1). A coarse cell's bed is the mean of its fine beds. Each face's flux
leaves one cell and enters the other, so the volume balances to rounding; at a level jump the face
is the Audusse hydrostatic reconstruction, between cells of one size the uniform FV1's surface
reconstruction. One global step, from each cell's own CFL (a coarse cell allows a longer step).

Results are written on the fine grid: a fine cell's own values; a wet coarse cell holds one water
level over the fine beds under it that keeps its volume (its own level where that clears every
fine bed; on a shallow cell over rough ground a lower level, its water poured into the low fine
cells, so the map holds what the mass balance holds). A mesh of fine cells only gives the uniform
FV1's answer bit for bit (test_boann_fvq.py, gate G0). Culverts run (Boann 12.4.0, below). An in-terrain
breach runs (Boann 13.6.0, below). Rainfall losses run (Boann 13.8.0), bridges (Boann 13.9.0,
below) and run-on infiltration (Boann 14.14.0, below). Not on the quadtree yet (refused with a
message): water-level edges, restart files. It runs on Metal, OpenCL or the CPU build, like FV1.

## Quadtree ACC (`--solver accq`, alias `acc-quadtree`; Boann 12.3.0)

The local-inertial ACC solver on the same quadtree and mesh words as `fvq` (quadtree design phase
Q5; engine_accq.py, kernels_accq.metal). The uniform ACC's face, edge and step functions are
copied word for word (a test keeps them so); what the quadtree changes: a face's slope is taken
over its centre-to-centre distance (half the two cells' sides), the discharges the face update
reads around it (behind, ahead, and the transverse ones for the friction speed) are each side's
length-weighted mean, continuity and the positivity limiter use the cell's own side and area, and
the wave speed that sets the global step is divided by the cell's side in fine cells. Gauge
sections and places where an edge boundary changes kind (free / water level / wall) stay fine.

A mesh of fine cells only gives the uniform ACC's answer bit for bit (test_boann_accq.py, gate
G0, including water-level edges, point levels, theta < 1 and 1-D friction); water-level edges and
point levels run on the quadtree ACC. Use it for subcritical floodplain and storm flow; on steep
fast dam-break fronts the local-inertial scheme itself rings (no advection term), and the
quadtree's level jumps damp that ringing, so peaks come out lower than the uniform ACC's there:
use `fvq` or FV1 for those. Culverts and bridges run (Boann 12.4.0, below). An in-terrain breach
runs (Boann 13.6.0, below). Rainfall losses run (Boann 13.8.0) and run-on infiltration
(Boann 14.14.0, below). Not on the quadtree ACC yet: no restart files or tracker products.
CPU (float64, the reference), Metal and OpenCL (float32).

## In-terrain breach on the quadtree (`breachfile`: `fvq` and `accq`; Boann 13.6.0)

The same breach file and notch as the uniform engines: FV1's (fvdeck.TerrainBreach) on `fvq`,
ACC's (bc9.Breach, on the same bed-update times) on `accq`, word for word. Every breach cell is
kept a fine cell (its tile goes to level 0, then the 2:1 rule; also on a block map given back with
`qt_levels`), so the notch lowers that cell's own bed between batches as on the uniform grid, and
the `.bed`, `.mxe` and run-record breach entry are written as there. The `.pool` file counts a
leaf as pool when half or more of its fine cells are under the pool mask (a fine leaf: its own
cell): its water is the pool volume, and on `accq` the outflow is the net discharge across the
faces round those leaves. A mesh of fine cells only runs a breach deck to the uniform engine's
bits (pool file to 1e-9 on `accq`, which sums the same faces in another order); with 20 m leaves
everywhere but the breach (a 10 m pool and basin, test_boann_qt_breach.py) the flooded area is
the uniform engine's within CSI 0.96 and the peak pool outflow within 7 %. Keep the reservoir's
shoreline fine (the default mesh does: tiles part wet at the start stay fine), or a leaf that
straddles it holds wall and water in one level.

## Breach trigger: start on a water level held for a time (Boann 14.13.0)

Two optional keys in the breach file (`breachfile`, version 1; hydro/breach_trigger.py), read by
every solver that cuts the notch (FV1 / FV2 / DG2, ACC, `fvq`, `accq`):

| key | meaning |
| --- | --- |
| `trigger_level_m` | water surface (m, the DEM's datum) that starts the breach |
| `trigger_duration_s` | how long it must stand at or above that level first (s, default 0) |

Without `trigger_level_m` nothing changes. With it, `start_s` becomes the earliest time the
breach may start, and the level is checked at `start_s`, `start_s + update_s`, ... (the bed-update
times the run already lands on). The level read is the highest water surface over the wet cells
among the breach cells and their four neighbours, so it sees the pool against the embankment
before it overtops; a level at the crest means "fail once overtopped". The breach starts at the
first check where the level has stood at or above `trigger_level_m` for `trigger_duration_s`
(resolved to `update_s`; a dip below resets the clock), then forms exactly as a fixed-start
breach from that time. A check that falls on `sim_time` counts in every solver (the FV family
makes it after its last step). A level never reached leaves the bed alone; the run record's breach entry
(FV family) or `breach_trigger` (ACC family) gives `triggered_at_s` (null when never met) and the
highest level checked. After Shustikova (2020, PhD thesis, Bologna, ch. 4: levee breach on a
threshold level held for a duration). The level-pool reservoir (`reservoirfile`) has its own
`trigger_level` (no duration). Gates (test_boann_breach_trigger.py, all four solver families): a
trigger met at the first check is the plain breach file byte for byte; a 9 s hold is the breach
file started at the firing time (peak depths 0 mm apart, while starting at once moves them up to
0.63 m); a trigger never met leaves the bed and keeps the water behind the ridge.

## Quadtree speed: the dry-tile skip and plane relief (Boann 13.7.0)

**Dry-tile skip (on by default, `fvq` and `accq`).** A step wets at most one more cell across a
face (two dry cells carry no flow), so water in a tile reaches a tile two tiles away only after
2 x 16 / s steps, s the largest cell's side in fine cells. Every 2 x 16 / s steps the host marks
the tiles that held water in the last chunk (the kernels flag them) plus the tiles that always run
(inflow points, culvert cells, breach cells, water-level edges), widens that by two tiles, and the
kernels skip every other cell and every face between two skipped cells. A skipped tile holds no
water and gets none, so the skip changes no bit against the same run with the kernels' skip off
(test_boann_fvq.py, test_boann_accq.py). A batch ends at each redraw, so against `qt_dryskip 0`
the batch clocks add up in other pieces: FV1 within 2 mm and 0.001 h on the test valley, ACC the
same under a 2 m dam-break wall. Under a 4 m wall the ACC's first minutes are chaotic on the
quadtree and on the uniform grid alike: any rounding change (another batch length, with or without
the skip) moves a few peak depths by 0.1-0.5 m. Off with rain on the grid, `qt_dryskip 0`, or
DAMSAFETY_MF_TILES=0. Soukup at 16 m on the cloud CPU (3 h, the mesh 1.00x fewer cells): `fvq`
5.8 -> 2.1 min, `accq` 8.8 -> 2.7 min, peak depths and arrival unchanged. The uniform ACC (7.5 s
here) still runs far faster: the quadtree kernels still look at every cell and face each step to
skip it, where the uniform ACC dispatches only its active tiles. A list of the active tiles' cells
and faces is the next step.

**Plane relief (`qt_relief plane`, opt-in).** The default rule keeps a tile fine when any fine bed
stands more than `qt_tol` off the leaf's mean bed, so on a ravine's sloping sides almost nothing
coarsens (Soukup 16 m: 1.001x fewer cells at 0.10 m, 1.03x at 0.25 m). Measured from each leaf's
least-squares plane instead, an even slope coarsens and a ditch cut across it keeps its tile fine.
It drops the coarse leaf's tilt, so keep the flow paths fine with it: Soukup 16 m against the
uniform FV1, CSI at 0.5 ft: plane 0.25 m alone 0.69 (2.2x fewer cells, the ravine's floor lost);
plane 0.25 m with `qt_channels` 0.90 (1.7x fewer); mean 0.25 m with `qt_channels` 0.997 (1.02x).

## Rainfall losses on the quadtree (`fvq` and `accq`; Boann 13.8.0)

The same losses words as the uniform ACC and FV1 (`losses scs|greenampt`, frozen ground, snowmelt,
soil recovery, return flow; losses.py). The losses run on the fine grid, cell by cell, exactly as
there; each leaf takes the mean of its fine cells' shares of the rain (so the net rain is the
uniform engine's to rounding), and return flow lands on a leaf as its fine cells' volume over its
area. Recovery reads the fine depths (a coarse leaf's water poured into its own fine ground).
Run-on (`runon`, Boann 14.14.0) runs too: each fine cell soaks the water standing on it at its own
pour depth (the leaf's one level spread over its fine beds, lowest first) and the volume comes back
off the one leaf level, the mass check exact and `runon_m3` reported. On a mesh of fine cells only
it matches the uniform engine bit for bit; on coarse leaves the pour concentrates a leaf's water
into its low fine beds, a one-level-per-leaf sub-grid closure, not a mass error — localise run-on
to a fine sub-mesh to shrink the gap. Which way the closure errs depends on the ground
(Boann 14.14.1; 14.14.0 said a coarse leaf always soaks less, which is wrong). Where the leaf's
remaining capacity is one number — every one of its cells dry at the start and sharing one `ga_ks`
and one `ga_psi` x `ga_dtheta`, or under `frozen limited` one `frozen_cap` — `min(depth, room)` is
concave in depth and pouring soaks **less** than spreading: the run comes out deeper than the
uniform grid, the safe direction. Where that capacity is not one number — the soil differs inside
the leaf, or only some of its cells were dry at the start and the rest hold poured water they
cannot soak — the pour can land the leaf's whole column on the cells that drink fastest and the
leaf soaks **more**, so peak depths come out **lower** than the same deck on a uniform grid — on a
32 x 32 pitted test with `ga_ksfile` permeable only on the pits, 1.11x the run-on and 12 mm off the
peak. `losses.runon_subgrid` counts the leaves run-on actually soaked over such ground (a leaf
that never saw water cannot soak too much, and on a wide DEM under a soils grid most leaves are of
that kind), `run.json` warns about them, and the remedy is a uniform-grid check run or a lower
`qt_tol` over that ground. It is the deck's part of the question: each cell's infiltrated depth `F`
also drifts apart inside a leaf — run-on itself makes it drift — but `room` falls as `F` rises, so
that feedback is self-limiting and errs the conservative way. A mesh
of fine cells only runs a losses deck to the uniform engine's bits; on the test valley with coarse
cells (1.8x fewer) the net rain, loss and returned volume are the uniform engine's within 0.1 % and
peak depths within 2 cm (test_boann_qt_losses.py). Rain on the grid switches the dry-tile skip off.

## Culverts and bridges on the quadtree (`culvertfile`: `fvq` and `accq`; `bridgefile`: `accq` 12.4.0, `fvq` 13.9.0)

The same culvert file and links as the uniform ACC and FV1 (culvert.py; HDS-5 tables, patch
coupling, relaxation, equalisation and draw limits, blockage). Every culvert inlet and outlet patch
cell and every level cell is kept a fine cell (the tiles holding them go to level 0, then the 2:1
rule; also on a block map given back with `qt_levels`), so the link's functions are the uniform
engines' word for word (a test keeps them so) and read and feed exactly the cells they do there.
A mesh of fine cells only runs a culvert deck to the uniform engine's bits; on the X1 valley (a
road fill with a box culvert, 4 m cells, coarse cells away from the fill) the culvert's flow is
the uniform engine's and the flooded area within CSI 0.99 (test_boann_qt_structures.py). The run
writes `<resroot>.culvert` and the stats' `culverts` list as the uniform engines do.

Bridges run on the quadtree ACC: both cells of every bridge face are kept fine, so the face's
update is the uniform ACC's bridge update word for word (slope over dx, pier drag, the energy-level
sluice / orifice / deck weir cap of 11.0.0), the face found by its quadtree face index. On the B1
channel the pools up- and downstream of the bridge match the uniform ACC within 1 cm in pressure
flow and overtopping with 2 m leaves away from the bridge (theta 0.7; at theta 1 the uniform ACC
itself rings on that 14 m2/s inflow).

Bridges run on the quadtree FV1 (`fvq`, Boann 13.9.0) the same way: both cells of every bridge face
kept fine, the uniform FV1's bridge functions (the face list, the energy-level cap on the HLLC
flux, the implicit pier drag) copied word for word and keyed on the quadtree face index. A mesh of
fine cells only runs the B1 channel (free outfall) to the uniform FV1's bits; on a sloped B1
channel at 1 m with coarse cells away from the bridge, the steady depths along the channel match
the uniform FV1's within a few cm in pressure flow (test_boann_qt_structures.py).

## Breaklines (`breaklinefile`; ACC and FV1 Boann 11.1.0, DG2 14.5.0, FV2 14.10.0)

A model cell holds the mean ground under it, so a road, rail, levee or dam crest narrower than a
cell is averaged away and a flood sheets across a fill the real ground holds it behind (the
Absaraka / Casselton gap). A breakline puts the crest on the cell EDGES: each face the line runs
along gets a crest elevation, and water crosses it only above the crest. The cells keep their own
ground, so storage does not change. This is phase Q1 of the quadtree design; it needs no quadtree.

```
breaklinefile fills.geojson     # LineString / MultiLineString features, or text lines name x1 y1 x2 y2 ...
breaklinedem lidar1m.asc        # optional: where crests come from when the lines carry no z
breakline_width 6               # m: the transect across the line searched for the top (default 6)
breakline_heights metres        # optional: keep heights that are metres but read as feet (Units)
```

- **Snapping.** The line becomes a staircase of cell edges from corner to corner (the walk the
  flow lines use), so it is watertight at any angle.
- **Crest of a face**, in this order: z on the line's vertices (GeoJSON `[x, y, z]`), a `crest_z`
  property, or the `breaklinedem`: points every quarter cell along the line each take the highest
  ground across a `breakline_width` transect (a line drawn a few metres off the crest still finds
  the top), and a face takes the LOWEST of its points, so a gap in the fill wider than the point
  spacing (a bridge opening, a low spot) stays open. Where two lines share a face the higher crest
  wins. A face whose crest is not above both cells changes nothing and is dropped.
- **ACC.** The face's flow depth is measured from the crest (`a9_zface`), and a crest face passes
  at most critical flow over a broad crest, q = 1.705 H^1.5 with H the upstream level over the
  crest, drowned past a downstream head of 0.67 H (the bridge deck's weir form; `a9_crest_cap`).
- **FV1.** The face is reconstructed on the crest (Audusse et al. 2004 with z_face = crest), with
  the Audusse bed terms on each side; the surface reconstruction is not used on a crest face.
  The ACC's broad-crest cap acts on the HLLC flux (`mf_crest_cap`): where the mass flux runs
  downhill faster than 1.705 H^1.5 (drowned past 0.67 H), the mass and both momentum fluxes are
  scaled by one ratio. A lake under the crest meets a wall; a lake over it stays at rest (no mass
  flux, no cap). Steady 1 m2/s over a 1 m crest: upstream energy level 1.667 m against the weir's
  1.701 m (1.602 m without the cap; ACC 1.742 m).
- **DG2 (Boann 14.5.0).** The same crest rules, byte for byte. A crest face is reconstructed on
  the crest (`mf_crest`, `mf_crest_cap`, copies of FV1's, guarded by a test) from the two
  element-average depths, not the modal edge depths — a crest is a step, not a resolved slope, so
  the surface reconstruction and the cells' slopes do not act across it. The HLLC flux takes the
  crest face depths and the element-average velocities, then the broad-crest cap; the crest's
  Audusse bed terms replace the surface-reconstruction terms for both the element-average equation
  and the slope equation. Gate G5 (a 1 m road fill on a 10 m grid): the crest holds the 1 m-grid
  pool within 3 cm and the flood's arrival within 13 %.
- **FV2 (Boann 14.10.0).** The same crest rules, byte for byte (`mf_zfind`, `mf_crest`,
  `mf_crest_cap`, guarded by a test). `k_faces_fv2` reconstructs a crest face on the crest from the
  two cells' average depths and velocities, not the MUSCL edge values, then takes the broad-crest
  cap, at each SSP-RK2 stage; `k_cont_fv2` uses the same crest face depth in the cell's Audusse
  terms (-g/2 h*^2 at that face), so a lake below the crest meets a wall and one above it stays at
  rest. Steady 1 m2/s over a 1 m crest: upstream energy level 1.669 m (FV1 1.667 m). Gate G5: the
  pool within 2.9 cm of the 1 m grid's, arrival 14 % early.
- **Sub-grid FV (14.11.0)**: the crest raises its coarse face's sub-edge sills (see "Structures,
  culverts, bridges and breaklines on sub-grid FV").
- **Other engines.** NIT stops with a message on a breakline deck.
- **Units** (Boann 14.1.0, the DEM unit contract). The deck's `z_units` / `xy_units` cover the
  breaklines. Crest heights (vertex z, `crest_z`, the `breaklinedem`) are metres on the DEM's
  datum, and the coordinates are in the DEM's CRS.
  - **Stops:**
    - a crest face reads as feet: as metres it stands more than 100 m above the ground under it,
      and the same heights in feet would put it between 50 m below and 300 m above that ground.
      Each line's own faces are tested, whatever their source, so a high fill and a
      `breaklinedem` only partly in feet stop too;
    - a vertex height reads as feet the same way. Each vertex that shapes the crest on the grid
      is tested: on a valid cell against the ground there; off the grid or on NoData (at the end
      of a segment that meets the grid, however far off) against the median ground under the
      line, against a neighbouring vertex whose height fits the ground (2.5 to 4.5 times its
      height and more than 100 m above it reads as feet), and by the walls it raises: more than
      100 m above a neighbouring vertex, whether or not that one fits the ground (an upland
      vertex off a sloping grid may not), with the crest of its segment climbing more than 50 m
      above the ground on the grid toward it, where with the vertex in feet it would not. So one
      vertex in feet among vertices in metres stops however far off it lies, and in a valley
      below the line unless the valley is very deep (Not caught, below);
    - the `breaklinedem` reads as feet over its overlap with the grid, or is more than 350 m from
      the model DEM over nine tenths of it (another unit, such as centimetres), when 100 of its
      cells or more meet the grid;
    - a crest face from the `breaklinedem` stands more than 350 m above the ground under it (no
      embankment is that tall): a part of it in another unit under the line, however small
      (decimetres, centimetres or millimetres where they do not read as feet: Not caught,
      below), or a no-data value its header does not declare;
    - no line of the file meets the grid and some line lies far off it: more than 50 km away,
      or twice the grid's size if that is more, but never more than 100 km. That happens with
      another CRS (State Plane feet beside a UTM grid, the next UTM zone, longitude and
      latitude, the DEM's own CRS in feet), or a file for another part of the state; the
      message says when the lines fit the grid as feet or look like longitude and latitude;
    - the `breaklinedem`'s extent misses the grid;
    - a coordinate, a vertex height or a `crest_z` is not a finite number, or a feature's
      geometry is missing or is not a LineString or MultiLineString of `[x, y]`, `[x, y, z]` or
      `[x, y, z, m]` numbers (m is ignored), or the file is not UTF-8 text (a byte-order mark
      is read);
    - `breakline_heights` is anything but metres (Boann does not convert).
  - **Runs:** lines that miss the grid but lie within that reach of it (a roads file may cover
    several models; it warns when none meets the grid); a line on the grid that gives no face
    (its ends snap to the same cell corner, or it runs along the border); a `breaklinedem`
    clipped to strips along the lines; a level crest standing high above the ground, such as a
    dam crest on a DEM with the dam taken out (unless it reads as feet, below).
  - **Heights that are metres but read as feet:** a wall meant never to overtop takes
    `crest_z 9999` (or vertex z 9999), which never reads as feet and does not warn, whatever the
    ground (`crest_z 1000` on 265 m ground reads as feet; a crest above (ground + 300) / 0.3048
    runs too, and warns when it stands over 350 m above the ground); otherwise add
    `breakline_heights metres` to the deck (`[solver] breakline_heights = "metres"` in a TOML
    case), which skips the feet tests and the 350 m face tests. A metre crest reads as feet when
    it stands more than 100 m above the ground and more than 2.28 times the ground less 164 m
    above it: any crest over 100 m tall on ground below about 116 m, over about 180 m on 150 m
    ground, over about 290 m on 200 m ground. A tall dam there needs the deck word. Every feet
    stop also says to divide the heights by 10, 100 or 1000 instead if they are in decimetres,
    centimetres or millimetres, which can read as feet as well: a line wholly in one of them on
    low ground (Not caught, below), and a vertex in one among vertices in metres on any ground.
    The stop does not guess which unit it is.
  - **Warns:**
    - lines far off the grid beside lines on it (named), or no line on the grid and all of them
      near it (past 50 km the warning asks to check the coordinate system);
    - the `breaklinedem` is more than 15 m from the model DEM over nine tenths of their overlap
      (another vertical datum, or ellipsoidal heights). One clipped to a fill's whole footprint,
      toes included, does not warn, as its toes meet the ground; one that leaves out the lower part
      of a fill the model DEM leaves out (a strip along the crest of a fill over about 15 m tall)
      warns once nine tenths of its cells stand more than 15 m above the model DEM;
    - a crest from `crest_z` or vertex z stands more than 350 m above the ground under it, unless
      it is 9999: it never overtops, and decimetres or centimetres read as metres look the same;
    - the `breaklinedem`'s datum warning, and its stop, say when the model DEM reads as feet
      against it (more than 100 m above it, so on ground above about 44 m, with its heights times
      0.3048 within 50 m below to 40 m above the `breaklinedem`'s in the median): this is where
      a DEM in feet declared metres can show;
    - a line's crest lies more than 15 m below the ground under it in the median, whatever its
      source (its own heights or the `breaklinedem`) and whether or not it gives faces. The
      warning names the source, and vertex z that are all 0 (placeholders from a 3-D export,
      which come before `crest_z`).
  - The warnings are in the run's stats (`breaklines.warnings`) on every engine that runs the
    deck: ACC and FV1 (uniform and on the quadtree), FV2, DG2 and sub-grid FV when the lines
    give no crest face (it stops on one). They are in `run.json`'s `warnings` too, and
    `boann mesh` prints them.
  - **Not caught:** a line in decimetres on ground below about 11 m (less under a high fill): a
    crest in decimetres stands 9 times the ground plus 10 times its own height above it, short of
    the 100 m the feet test needs, and runs ten times too high (centimetres below about 1 m,
    millimetres below about 0.1 m). Higher, it does not run unremarked: up to about 146 m of
    ground a line in decimetres reads as feet and stops (centimetres up to about 10 m,
    millimetres up to about 1 m), the message naming the smaller units; above that its vertex z
    and `crest_z` warn (more than 350 m above the ground) and run, and a `breaklinedem` stops.
    Heights that lie below the ground (another datum, within the 50 m the feet test allows) move
    these ranges up: 50 m below it, decimetres read as feet on ground from about 67 to 221 m,
    centimetres about 52 to 62 m, millimetres about 50 to 51 m. A line that mixes one of these
    units with metres can stop as feet on any ground. Also not caught: on ground below
    about 44 m, a crest in feet near grade, which stands less than 100 m above it; a file in UTM
    zone 13N that happens to land on a zone 14N grid (the zones' coordinates repeat); a file in
    North Dakota's other State Plane zone (shifted 148 km in y) whose lines all lie more than
    about 48 km (148 less the 100 km reach) from the grid edge it is shifted toward, the north
    edge for a South-zone file on a North-zone grid: that needs a grid over about 50 km tall, and
    it only warns (any line nearer that edge stops the file). On a grid over 148 km tall, lines
    within (its height - 148) km of the other edge land on it, and the file runs with at most a
    warning; a patch of `breaklinedem` on another datum under part of a long line (the line's
    median hides it); a vertex in feet off the grid in a valley deeper below the line than 50 m or
    a quarter of the line's height, whichever is more, when it stands less than 100 m above its
    neighbour or the crest on the grid stays within 50 m of the ground.
  - **Tests:** tests/test_boann_breakline_units.py.
- **Tests** (tests/test_boann_breakline.py): watertight diagonal; still water held, lake at rest
  above a crest, levelling over it (ACC, float32 ACC, FV1); a crest below ground is bit for bit no
  file; crest from a fine DEM with a gap; gate G5: a 1 m road fill (4 m top, 1:3 sides) in a
  1000 m channel on a 10 m grid holds the pool within 5 cm of the 1 m grid (ACC 0-5 cm, flood at
  x = 700 m on time; FV1 3-4 cm, 21 % early, which the cap does not change), where the 10 m grid without the line drains it
  half a metre too low.
- TOML: `[sources] breaklines` and `breakline_dem`; `breakline_width` goes in `[solver]`.

## Weirs, roads, gates and pumps (`structurefile`; ACC, NIT and FV1, Boann 14.3.0; DG2, Boann 14.9.0; FV2, Boann 14.10.0)

One GeoJSON file, one feature per structure, the `type` property saying what it is. Weir, road and
gate lines are snapped to cell edges like breaklines and their law sets the flow on those faces;
a pump is a culvert link that runs on a level switch. Written clean-room from Henderson (1966,
ch. 6), Chow (1959), Villemonte (1947) and FHWA HDS-5.

```
structurefile works.geojson
```

| type | properties | law per metre of width |
|---|---|---|
| `weir` | `crest_z` (or line z, or `breaklinedem`), `c` (1.705), `n` (1.5) | q = C H^1.5 (1 - (Hd/H)^n)^0.385, linear to 0 past Hd/H 0.95 |
| `road` | as weir, `c` 1.656 (HDS-5 Cr in SI), `culvert` (name in the culvert file) | the weir law; reported with its culvert as one crossing |
| `gate` | `sill` (or the face bed), `opening` (m, or [[hours, m], ...]), `cc` / `cs` (0.61), `width` | the sill weir while H <= a; above it the smaller of the weir and the gate: free Cc a sqrt(2gH)/sqrt(1+Cc a/H), submerged Cs a sqrt(2g(H-Hd)), blended over 5 % of a |
| `pump` | line from intake to outlet; `on`, `off`, `curve` [[lift m, Q m3/s], ...] or `q`, `radius` | Q from the curve at the static lift while running |

- **Head.** H is on the upstream energy level (level + approach velocity head, at most half the
  depth), as for bridges; Hd is the downstream level, each over the crest or sill.
- **ACC, NIT.** The solver's face discharge stands unless it exceeds the law, then it is the law
  (a cap). NIT sums the law over each coarse face's sub-edges, each on the higher of the
  structure's crest and its own sill.
- **FV1.** The face mass flux is the law (HLLC on a step passes too little to reach a cap), from
  the levels one cell further out, at most critical flow of the giving cell; the momentum flux is
  the law's jet, each side keeping its own pressure.
- **DG2** (Boann 14.9.0). FV1's face law (a byte-for-byte copy of `mf_structure`, guarded by a
  test) on the modal state: the face is reconstructed on its crest or sill from the two
  element-average depths and velocities, as a DG2 breakline crest (a structure is a step, not a
  resolved slope), the law replaces the HLLC flux, and each side's kept hydrostatic push enters
  both the element-average and the slope equation's bed terms, as the DG2 crest and bridge cap do.
  Pumps ride the DG2 culvert link (FV1's `mf_pump`): planned once a step at the predictor from the
  element averages and held through both SSP-RK2 stages, water into the outlet cell's element
  average only, the intake cell's slopes and discharge modes scaled by the share its average
  keeps. The `.structure` face flow is the last stage's face flux.
- **FV2 (Boann 14.10.0).** FV1's laws, byte for byte (a test guards the copy), at each SSP-RK2
  stage: the structure face is reconstructed on its crest or sill from the two cells' averages,
  the law sets the mass flux and each side's momentum, the - side's push rides the face flux and
  the + side's surplus the face's `hs` word (as bridges), and `k_cont_fv2` takes the crest face
  depth back out of each side's Audusse terms. Pumps ride FV2's culvert link. Weir free and
  drowned within 0.8 % of the law, submerged gate within 0.3 %, a closed gate holds, the pump
  stops at its off level, still water over a crest stays still. The `.structure` Q is the last
  stage's face flux.
- **Share.** A line drawn at an angle runs along more cell edges than its own length; each face's
  law is scaled by (line length) / (staircase length), and a gate by `width` / staircase length.
- **Output.** `<resroot>.structure`: each structure's signed Q at every mass row, and for a road
  that names a culvert, a `<name>_crossing_Q` column (culvert + overtopping); run stats
  `structures`. Pumps are in `<resroot>.culvert` with `pump: true`.
- **Checks** on 2 m channels: weir free and drowned (q 0.5-2 m2/s) ACC and NIT within 1 % of the
  law, FV1 within 1.5 %; submerged gates within 0.5 %; closed gate passes nothing; pump stops at
  its off level, mass exact. A road + culvert crossing reports the culvert and overtopping flow
  summing to the inflow. NIT on a bare 2 m drop surges with or without a gate (a NIT property).
  DG2: free and drowned weirs within 1.2 % of the law at its own levels, the free weir's upstream
  level within 1.4 mm of FV1's (drowned, 4 cm lower: DG2's jet runs further, its tailwater next to
  the weir stands 15 cm lower and drowns the weir less); submerged gate within 0.3 %; closed and
  shut series gates pass nothing; a pump into a closed channel moves its water with a 6e-5 m3 mass
  error; still pools stay still; a road + culvert crossing sums to the inflow within 0.6 %.
- **Sub-grid FV (14.11.0)** on its coarse faces, as NIT: see "Structures, culverts, bridges and
  breaklines on sub-grid FV".
- **Other engines.** `fvq` and `accq` stop with a message on a structure deck. Decks
  without a structure file run bit for bit as before.
- **Tests:** tests/test_boann_structure.py. TOML: `[sources] structures`.

## Structures, culverts, bridges and breaklines on sub-grid FV (`--solver subfv`, Boann 14.11.0)

The same `structurefile`, `culvertfile`, `bridgefile` and `breaklinefile` as FV1, placed on the
COARSE grid as NIT places them: faces and culvert / pump patches are coarse faces and cells (on
the coarse bed, each cell's lowest sub-cell); crests, road crests, bridge openings and culvert fill
heights are read on the deck's own (fine) DEM. A culvert or pump whose two ends share a coarse cell
is left out with a note in the run's stats.

- **Weirs, roads, gates.** The face's HLLC flux is replaced by FV1's law (`mf_structure`, a
  byte-for-byte copy) on the two coarse cells' levels, summed over the face's r sub-edges, each on
  its own sub-sill: the crest (or a gate's sill) is the higher of the structure's and the
  sub-edge's. Each side keeps its own normal momentum flux (its hydrostatic push on the face), so a
  pool against a weir stays still. The cells read one further out give the upstream energy level,
  as on FV1.
- **Bridges.** FV1's cap and pier drag (`mf_bridge`, `mf_bridge_drag`) on the coarse face, summed
  over its sub-edges; the drag acts on the coarse cells beside the face, its share of the section
  below the low chord taken from the face's sub-edge profile.
- **Culverts and pumps.** FV1's parallel planning (`k_culv_rate`, `k_culv_apply`, 14.7.0) on the
  coarse cells' volumes: levels from the patch cells' water surface, the draw from each giving
  cell in proportion to its volume, the receiving cells in equal shares; the positivity limit
  counts the draw. Mass exact to float32 rounding.
- **Breaklines.** A crest face has each of its sub-edge sills raised to the crest (the higher of
  the two): FV1's hydrostatic reconstruction on the crest, sub-edge by sub-edge, so a lake at rest
  stays at rest and water below the crest meets a wall; FV1's broad-crest cap is summed over the
  raised sub-edges. A weir / road / gate on the same face wins, as on FV1.
- **Checks** (`tests/test_boann_subfv_structures.py`): at r 1 each runs as FV1 does on the same
  deck (weir pool within 2 mm, bridge levels within 1 mm, breakline within the `.wd`'s last
  digit); at r 2 and 4 a weir and a gate pass their law within 3 % and B1's bridge afflux is FV1's
  within 10 %; a pump and a culvert keep the volume of a closed box to float32 rounding; still
  water over a weir, a bridge and a breakline stays still. A deck without these files keeps its
  kernel plan and buffers and runs bit for bit as before.
- **Still refused on sub-grid FV:** rainfall, an in-terrain breach (the sub-grid tables are built
  from the starting bed) and water-level boundaries (HFIX / HVAR).

## NIT, the sub-grid local-inertial scheme (`--solver nit`, Boann 8.6.0)

The local-inertial scheme run on **coarse cells that keep the DEM's detail**, after Nithila Devi
and Kuiry (2024, *Water Resources Research* 60, e2023WR035334), written clean-room from the Boann
9.0 clean-engine spec and Segais's NIT. It replaced the 3.79-8.4 sub-grid local inertial in 8.6.0:
`--solver subli` and the Runner's `gpu-subli` now run NIT (the CLI prints a deprecation note).
The deck's DEM is the fine grid; `subgrid <r>` (1 to 16, default 4) makes each solver cell r x r
DEM cells.

- **Volume tables.** A cell's volume is `a_f sum max(eta - s_k, 0)` over its sorted fine beds; the
  level is the exact inverse (no fit), so a lake at rest stays at rest bit for bit in float64.
- **Faces.** Each of a face's r sub-edges has a sill, the higher of the two pixels across it. The
  face level is the higher cell level, lowered on a slope by half the upstream cell's mean-bed fall
  (`facerule slope`, default; `facerule subedge` = no drop). Conveyance is the sum over the
  sub-edges, `K = sum d^(5/3) w / dx`, with Manning friction on the new discharge (below).
- **Clamp after the rain (Boann 13.0.0).** The positivity limiter counts the step's point inflow
  and rain as the cell's water, so the clamp at 0 comes after they are added (continuity, point
  inflows, rain, clamp). Before 13.0.0 NIT clamped before the rain and then added it, so a cell
  that drained its own rain got it twice: on a 2 % rain plane with `facerule subedge`, 90 m3 of
  clipped water on 216 m3 of rain and 142 % of the rain leaving.
- **Thin sheets and `facerule slope`.** The slope rule lowers the face level by half the
  mean-bed fall, but the sills sit at the higher pixel across the face, so on a smooth slope the
  face loses about `dx_f S / 2` of depth: a sheet thinner than that does not move (rain on a 1 %
  plane at r 1: 5 % of the rain leaves; r 4: 48 %; `subedge` at r 1 matches the kinematic plane,
  at r 4 drains too fast). **`nitfloor 1` (13.2.0, off by default)** holds the drop so the face
  is at least as deep, over its mean sill, as the upstream cell's mean depth V / dx^2: at r 1 the
  slope rule becomes `subedge` exactly, and the plane drains like the kinematic plane at r 1 and
  r 4 (1 % plane: 93.3 / 93.8 % vs 94.2 %). Off by default because it moves dam-break maps
  (DWR-2801 30 m 24 h: CSI 0.70 against the slope rule, 27 % more wet cells). It does not undo the
  shallow water a coarse cell holds behind face sills higher than its own low ground (David &
  Schmalz 2021: sub-grid cells of 10 m or more delay rain runoff); for rain-on-grid ACC or FV1 at
  5 m or finer stay the first choice.
- **Hidden barriers** (on; `nitcrests 0` turns it off): a road or levee crest a sub-cell path
  climbs over between two coarse cells is raised into the face sills when it stands 0.15 m or more
  above the lowest path (`nitcrestheight`).
- **Channel sinuosity** (off; `nitsinuosity 1`): n x sinuosity^1.5 in channel cells. Off by default
  because on Lake Delhi it raised the surveyed marks by 0.45 ft (the fine pixels already hold the
  meander).
- **Face options** (off; Boann 10.5.0, from Segais's clean-room NIT): `nittheta T` blends the
  upstream face's old discharge into each inner face's update, theta = 1 - (dt/dx) min(|q|/h,
  sqrt(g h)) held at or above T (Segais uses 0.7); `nitslopegate LO HI` weights the slope rule's
  drop by the two cells' mean-bed slope, 0 at or below LO and 1 at or above HI (Segais uses
  0.002 0.005), so gentle faces fall back toward `subedge`. Off is bit-identical to 10.3.0. They
  stay off (2026-12-08 check against FV1): the gate alone is neutral at Lake Delhi (+0.56 vs
  +0.57 ft) and on the Soukup ravine, but worse on the Absaraka valley at every cell size (CSI
  30 m 0.747 -> 0.738, 60 m 0.684 -> 0.664, 90 m 0.683 -> 0.642, front earlier); theta 0.7 helps
  against FV1 (Soukup 16 m 0.543 -> 0.569, Absaraka 30 m 0.747 -> 0.773) but misses the surveyed
  Lake Delhi marks by much more (+1.46 ft vs +0.57 ft), and the marks are field data. A 0.05 m crest cutoff instead of
  0.15 m raises CSI against FV1 a little (Soukup 16 m +0.004, Absaraka 30 / 60 / 90 m +0.005 /
  +0.028 / +0.004) but moves the Lake Delhi marks 0.02 ft the wrong way, so the default stays.
- **Known bias: thin sheet flow on sloping ground.** A coarse cell holds one flat level, so water
  that FV1 spreads as a 3-15 cm sheet across sloping fields fills the cell's lowest sub-cells
  (ditches, furrows) and runs down them. The flood edge is narrower and the front early: Soukup
  ravine, 16 m cells on 4 m DEM, against FV1 4 m: 85 % of the wet area, CSI 0.54, about 10 min
  early; most missed pixels are under 0.15 m deep in FV1, and FV1's peak surface varies by a median
  0.11 m inside one 16 m cell. Smaller cells are the lever (8 m >> 16 m); a finer DEM under the
  same cells is not (12-07 1 m test), and interpolating the coarse peak level between cell centres
  gains only 0.02-0.03 CSI. On the flat Absaraka valley the bias goes the other way (30 m wets
  1.17x FV1 10 m's area, 23 min early).
- **Conveyance ladders** (off; Boann 13.1.0, after Segais's conveyance tables): `nitconvtable L`
  (bare `nitconvtable` = 32) gives every face an L-level depth ladder built once at the start
  (after the crests): node k at `z0 + span (k / (L - 1))^2` from the face's lowest sill, span = its
  sill spread + `nitconvpad` (default 10 m), storing `sum d` and `(sum d^(5/3))^(3/5)`. A face is
  then one square root and two interpolations instead of r powers. Soukup ravine, 16 m cells on
  the 1 m DEM (r = 16): 1.74x faster at L = 32, CSI 0.9993 against the sums, largest depth
  difference 3 cm; at r = 4 it is slower (each face reads 2L + 2 more words), so use it at r >= 8.
  Above the top node the last segment extrapolates (exact for `sum d` once every sub-edge is wet).
- **Per-sub-edge roughness** (off; Boann 14.2.0, after the face tables of van Ormondt et al. 2025,
  GMD 18:843): `nitsubn 1` gives every face sub-edge its own Manning n (the mean of the two fine
  pixels across it) and weights its conveyance term by n_face / n_k, so the face conveys as the
  compound section sum d^(5/3) / n_k says instead of at the two cells' mean n. It lives in the
  conveyance ladders (it turns them on, 32 levels); the kernels are unchanged and equal the
  float64 reference to 1e-10 m with it on; a uniform n is the ladder run bit for bit. Checked on a
  12 m channel (n 0.03) in a 320 m wooded floodplain (n 0.12), 80 m3/s, against the exact compound
  normal depth: straight channel, 8 m cells +0.20 m -> +0.01 m, 16 m cells +0.26 m -> 0.00 m.
  **But on a meandering channel against FV1 at 2 m it is worse** (8 m cells -0.16 -> -0.21 m,
  16 m cells stage error 0.06 -> 0.29 m mean size, front 14 min late): a coarse face conveys the
  channel straight across at the valley slope, ignoring the longer channel path, so NIT already
  over-conveys a meander and the cell-mean n happens to offset it. Use it on straight channels
  and leveed reaches with very different channel and bank n; leave it off on meanders.
- **Not added:** a wet-fraction face table (SFINCS's) is the same update as the compound face here
  (the fraction cancels; Segais 2026-12-05, to 7e-15), and equal-volume cell tables approximate
  the exact sorted-bed inverse NIT already uses.
- **Fine-terrain downscaling** (off; Boann 14.2.0, `downscale.py`, after Bryant et al. 2024 HESS
  28:575 and Schumann et al. 2014): `nitdownscale` (bare = `bilinear`; or `costgrow`, `nearest`)
  also writes `<resroot>.ds.max` / `.ds.mxe`. The peak surface of the wet coarse cells is
  interpolated bilinearly between their centres (dry centres take no weight, so it reaches half a
  cell into a dry neighbour), laid over the fine DEM (pixels at or above it dry) and kept only
  where it connects to pixels the run wet itself. `costgrow` also carries the level `nitdsgrow`
  (default 1) coarse cells into the low fringe of dry neighbours; unlike Bryant's published
  method it stops there, because on a dam break an unlimited growth runs a flat level down the
  whole dry valley ahead of the front (2.3x the Soukup reference area, 31x Absaraka). The `.max`
  and every other file are unchanged, and the downscaled map does not hold the run's volume.
  `boann downscale COARSE.asc FINE_DEM.asc OUT.asc [--coarse-dem DEM.asc] [--method ...]` does the
  same for any coarse result (a depth grid with its coarse DEM, or a water-surface grid) on any
  fine DEM. Checked against FV1 at the fine cell (CSI at 0.1 ft): NIT Soukup ravine 16 m 0.577 ->
  0.598, 32 m 0.378 -> 0.385; Absaraka 30 / 60 / 90 m 0.728 / 0.683 / 0.689 -> 0.732 / 0.691 /
  0.701 (`costgrow` 0.593 at Soukup 16 m, but lower than `.max` on Absaraka, which over-wets).
  Plain ACC on block-mean DEMs, blocky coarse depth -> `boann downscale`: Absaraka 30 m 0.531 ->
  0.537, 90 m 0.441 -> 0.465; Soukup 16 m 0.476 -> 0.501, 32 m 0.390 -> 0.428; depth RMSE 20-30 %
  lower. A small gain: the coarse run's cell size matters far more (NIT at 30 m 0.73 against ACC
  at 30 m 0.54 on Absaraka), and NIT's `.max` is already drawn on the fine terrain.
- **Time step** `alpha dx / max(sqrt(g h) + |u|)`, alpha = min(cfl, 0.7), also held by each wet
  face's storage; the step's inflow counts as available water, so a breach cell's depth does not
  depend on cfl. Not for in-terrain breaches (`breachfile` is refused).
- One kernel source (`kernels_nit.metal`) runs float32 on the Apple GPU and float64 on the CPU
  (`cpu_kernels_nit.cpp`; `cpu_kernels_nit_f32.cpp` is the float32 CPU build the tests compare).
  Reductions run row by row, so the CPU build equals one core bit for bit at any thread count.

| File | What it is |
|---|---|
| `nit_tables.py` | Volume tables, face sills and crests from the fine DEM; the opt-in conveyance ladders (13.1.0) and their per-sub-edge roughness weights (14.2.0). |
| `downscale.py` | Fine-terrain downscaling of a coarse peak surface (14.2.0): `nitdownscale` and `boann downscale`. |
| `score.py` | Map skill scores (14.13.0, `boann score`): CSI, F1, MCC and the rest against a reference grid, labelled points or building footprints; no run changes. |
| `nit_ref.py` | The float64 reference step (the kernels equal it to 1e-10 m). |
| `kernels_nit.metal`, `cpu_kernels_nit.cpp`, `cpu_kernels_nit_f32.cpp` | The kernels. |
| `nit_backend.py` | Params, buffer layout, dispatch plan; Metal float32, CPU float64. |
| `nit_terrain.py`, `cpu_nit_flow.cpp` | Hidden-barrier scan and channel sinuosity. |
| `engine_nit.py` | The driver: reads an ordinary deck, writes the usual result files at the DEM cell. |

**Outputs** are the usual files at the deck's own cell: depth and level per fine pixel from the
coarse cell's highest level; arrival per fine pixel (the first time the coarse level stands
`inittm_depth` over that pixel); velocity and time of peak of the coarse cell. `nitcoarse` also
writes the coarse `.coarse.max` / `.coarse.inittm`.

**Checks (cloud, CPU build, 2026-12-04).** Lake Delhi 2010, 30 m deck, r = 4, n 0.06, 48 h,
observed breach; model minus surveyed at the 8 marks below the dam (feet):

| Run | Mean | Mean size | Largest |
|---|---|---|---|
| old SGC | +1.20 | | |
| old sub-grid local inertial (8.4) | +1.60 | 1.60 | +3.29 |
| NIT (8.6.0 defaults) | +1.39 | 1.43 | +3.20 |
| NIT with sinuosity on | +1.84 | 1.93 | +3.82 |
| NIT, crests and sinuosity off, `subedge` | +1.18 | 1.26 | +2.89 |

At n 0.05 (the CI gate's case) NIT scores +0.56 mean, 0.86 mean size (old: +0.76, 0.94).

DWR-2801 (Absaraka) 30 m deck, 12 h, against Boann FV1 on the same 30 m deck (CSI at 0.1 ft /
1 ft, median arrival difference): plain ACC 0.742 / 0.865, +21 min; old sub-grid local inertial
r = 4 0.657 / 0.731, -52 min; NIT r = 4 0.611 / 0.718, +7 min; NIT `subedge` 0.689 / 0.776,
-69 min. NIT wets less than FV1 at 30 m (1,904 vs 2,472 ha) where the old engine wet more
(2,653). FV1 at 30 m over-wets this plain about twice against FV1 at 10 m (Segais, 2026-12-04),
so the 10 m reference is the one to judge by; it has not been run for NIT yet.

The
spec gates are tests in `DamSafety_Runner/tests/test_boann_nit.py`: lake at rest with every edge
kind, closed-box mass, FREE / HFIX / HVAR / inflow / rain balance, breach cell depth at cfl 0.5 vs
0.7, Manning normal depth at r = 1, kernel = reference, 1 vs 4 cores bit for bit, float32 within
1 cm of float64, and the Metal GPU against the CPU build (macOS CI).

## Not done (phase 2 and later)

- Speed: one command buffer per batch, six dispatches per step encoded from Python; an
  indirect command buffer or kernel fusion would cut the host cost on small grids.
- The CPU build runs on several cores with OpenMP where the compiler has it (on a Mac, the
  performance cores only by default, Runner 3.89.0; `DAMSAFETY_MF_THREADS=N` picks N, 0 = every
  core). The thread count never changes a result. It exists to run the kernels where there is no
  Apple GPU.
- Shock-capturing finite-volume scheme for steep dam-break fronts.

## The shock-capturing FV scheme

The full 2-D shallow-water equations in conserved form (`h`, `hu`, `hv`), first order in space,
forward Euler in time:

- **Audusse et al. (2004) hydrostatic reconstruction** at each face
  (`h*_L = max(0, η_L − z_face)`, `h*_R = max(0, η_R − z_face)`, `z_face = max(z_L, z_R)`): this is
  what keeps a lake at rest and keeps depths non-negative across a wet/dry front.
- **HLLC** approximate Riemann flux (Toro) with Einfeldt-style wave speeds; the tangential
  momentum rides the contact (HLL would smear the shear).
- The **Audusse bed source** `½ g (h² − h*²)` added per face so still water stays still.
- **Surface reconstruction for thin films on slopes (FV1, Boann 10.0.0)**, the surface
  reconstruction method of Xia, Liang, Ming & Hou (2017, *Water Resources Research* 53:3730,
  section 4.2), written clean-room from the paper (`mf_srm`, `mf_srm_bed`). At each face the lower
  water level is lifted toward the higher one by at most the part of the bed step the two cells'
  minmod-limited bed slopes explain (eq. 24), so a sheet thinner than the bed step between two
  cells meets its neighbour at full depth instead of dropping off a cliff (the paper's "waterfall
  effect"). The face bed stays `max(z_L, z_R)`; the bed term of the lifted side is
  `½ g (h + h*)(z_face − Δb − z)`, where the local face-bed lowering `Δb` cuts a genuine step (a
  road fill, a bank) at the side's own surface and leaves a smooth slope's force alone (eqs. 32-34).
  Project rules on top: the lift fades out in still deep water (shallower side 3-6 face bed steps
  deep and Froude 0.1-0.05), so float32 rounding cannot random-walk a still pond over pits; below a
  bank the bed term blends from the paper's wet-neighbour form to the wall form by the depth ratio
  (a lake against a thin beach film meets a wall, sheet flow keeps the slope force), easing in over
  the other side's depth below the face bed so the term has no step there (Boann 12); a flat face, a
  lake at rest and any side the reconstruction leaves alone take the Audusse float form bit for
  bit; a film at or below `MF_HVEL` takes no slope force. A sheet down a 2 % or 30 % plane sits at
  Manning normal depth to 0.1 % (plain Audusse: −43 % to +159 %); a pond whose surface is below a
  neighbour's bed still meets a wall. The face kernel stores both sides' normal momentum flux plus
  bed term (`fxhu`/`fxs` on x faces, `fyhv`/`fys` on y faces).
- **Implicit Manning friction (Boann 8.9.0)**, also in FV2, DG2 and sub-grid FV: the friction
  factor solves `cf² − cf = a` with `a = g n² dt |u*| / h^(4/3)`, i.e. `cf = (1 + √(1 + 4a))/2`.
  The old semi-implicit `cf = 1 + a` took the speed from the friction-free predictor, so it
  over-damped whenever friction was strong (thin films on slopes, long steps). Unconditionally
  stable as before. A velocity desingularisation floor far finer than the 1 mm output "dry" keeps
  a dam-break film's momentum at the front.
- **Rainfall on FV2 (Boann 14.10.0)**: FV1's single-rate series, sampled at the step start, adds
  rate x dt of depth to every valid cell at each SSP-RK2 stage (so the blend books rate x dt),
  times each cell's share under `losses`. A flat closed box matches ACC within 1e-6 m. DG2 and
  sub-grid FV stop with a message on a rainfall deck.
- **FV2 friction inside each RK2 stage (Boann 8.11.0)**: `U* = F(U^n + dt L(U^n))`,
  `U^{n+1} = ½ U^n + ½ F(U* + dt L(U*))`. With friction only on the blended step, the frictionless
  predictor drove a thin sheet on a slope 10–20× past its steady speed and the corrector's fluxes
  broke the CFL limit: an inflow-fed sheet of 1–50 mm sat 50–85 % too shallow and never settled.
  Now within 0.1 % of Manning normal depth on 2 % and 30 % planes (1, 5 and 10 m cells).
- **DG2 surface reconstruction and friction per stage (Boann 12.0.0)**: DG2 calls the same
  `mf_srm` at each interior face (a byte-identical copy in `kernels_dg2.metal`; a test checks the
  two copies match), fed with each side's modal edge depth instead of a cell average. Its face
  depths go to HLLC; its bed terms enter only the element-average momentum equation; the slope
  (first-moment) equations take the Audusse form `½ g (h_edge² − s²)` with the reconstructed face
  depth `s`, so the reconstruction never forces a uniform sheet's discharge slope. `k_faces_dg2`
  stores each face's four bed terms in the face buffer `fs` (the last free Metal slot), so
  `k_cont_dg2` never reads a neighbour's state while the neighbours are being updated. Manning
  friction acts inside each SSP-RK2 stage, piecewise planar (as FV2). An inflow-fed sheet on 2 %
  and 30 % planes sits within 0.45 % of normal depth with the default limiter (was −45 % to
  +266 %); without the limiter the 5 and 10 m cases hold too, while 1 m cells and 50 mm sheets hit
  unlimited DG2's float32 slope noise, as before.
- `dt = min(initial_tstep, cfl · dx / max_cell(|u|+c, |v|+c))`, `cfl` capped at 0.45 (the 2-D
  explicit stability limit), computed on the GPU every step. FREE edges let water out only, and
  (14.0.0) the ground and the water go on past them: the edge face is solved like an interior face
  against a ghost one cell out whose bed keeps the bed's fall to the edge and whose surface falls
  by that or by the surface's own fall into the edge cell, whichever is more; the edge cell keeps
  its inward bed slope; the Manning outflow floor's slope is capped by the bed fall (on the
  surface fall alone it fed itself and backed a river up from the edge, 2.6-4.7 m over a 1.42 m
  normal depth). A river leaves at its normal depth on every edge and cell size
  (`test_boann_free_edge.py`). Closed edges are reflective walls.

Same float32 care as the ACC scheme (bed relative to the lowest cell; host volumes in float64),
same wet-window batching, same fixed-point atomic reductions.

**Validation (CPU build of the kernels, 2026-11-18):**

| Case | Result |
|---|---|
| Lake at rest, 20×20 bumpy bed, closed, 200 s | surface drift 7×10⁻⁷ m, spurious velocity 2×10⁻⁶ m/s (float32 round-off): well balanced |
| Ritter dry-bed dam break, 801 cells, 8 s | matches a textbook float64 HLLC bit-close; depth at the dam 0.458 m (Ritter 4h₀/9 = 0.444); front a few cells behind the exact h=0 front, as any first-order scheme |
| Closed valley with inflow | mass error under 10⁻³ of the volume injected |

## Not done (phase 2 and later)

- Speed: one command buffer per batch, dispatches per step encoded from Python; an indirect
  command buffer or kernel fusion would cut the host cost on small grids.
- The CPU build runs on several cores with OpenMP where the compiler has it (on a Mac, the
  performance cores only by default, Runner 3.89.0; `DAMSAFETY_MF_THREADS=N` picks N, 0 = every
  core). The thread count never changes a result. It exists to run the kernels where there is no
  Apple GPU.
- FV: a head-to-head of the FV scheme against an independent FV code on a steep dam-break.
