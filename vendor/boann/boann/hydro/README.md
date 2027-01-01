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

A `.bci` edge line opens the edge cells whose centres it covers and no others; the rest of the side
is a wall. (FV1, FV2, `fv2h`, DG2, the quadtree FV1 and sub-grid FV opened a whole side for one FREE cell up
to 16.1.0.) The quadtree keeps the cells at the ends of an opening fine; sub-grid FV closes the
others' share of a coarse edge face; NIT goes by the centres of its coarse cells. A line may say
`CLOSED`, a wall: it takes its cells back from the lines before it. A comment line starts with `#`
(NIT also passes over lines that start with `;`, `//`, `!` or `*`).

A pool that stands level at a FREE edge drains on some solvers and stands on others, where the ground
falls toward the edge. FV1, DG2, the quadtree FV1 and sub-grid FV take the water past the edge to fall
as the ground does, so the pool runs out; FV2, ACC, the quadtree ACC and NIT go by the slope of the water
surface, which is 0. With 32,000 m3 standing on a 0.5 % slope, 20 m3/s let in and the E and S sides
FREE, 400 s let out 29,099 m3 on FV1 and the quadtree FV1, 29,059 on DG2 and 30,848 on sub-grid FV, but
56 on FV2 and none on ACC, the quadtree ACC and NIT.

Where a flood reaches a FREE edge while it still speeds up (a dam break down a steep or a smooth slope), FV1,
DG2, the quadtree FV1 and sub-grid FV up to 17.0.4 stood a false spike of water behind the edge: 12.35 m for
5.02 on FV1 and 15.04 for 5.06 on DG2 with 8 m let go on a 2 % slope at n 0.015. FV2 had the same up to 16.1.8.
Rerun such a case if its depths near the edge matter.

On a Mac with a Metal GPU it runs there. On Windows with an Intel Arc, ACC, FV1, FV2, `fv2h`, DG2 and
sub-grid FV run on the Arc through OpenCL (Boann 14.19.0). Everything else runs on the CPU build of
the same kernels (a C++ compiler, or a prebuilt library); another OpenCL GPU runs when asked for.
`--backend` or `DAMSAFETY_MF_BACKEND=metal|opencl|cpu` forces one: `cpu` brings back the
float64 ACC, which can differ by more than round-off where ACC rings at a wet-dry front (theta 1).

`--precision single|double` (Boann 16.1.0; `precision` in the deck, `DAMSAFETY_MF_PRECISION`) sets the
numbers any solver computes in, on the CPU or a GPU:

| Solver | CPU, `auto` | GPU, `auto` | `single` | `double` |
|---|---|---|---|---|
| `acc`, `accq`, `nit` | double | single | CPU, Metal, OpenCL | CPU, OpenCL |
| `fv`, `fv2`, `fv2h`, `dg2`, `fvq`, `subfv` | single | single | CPU, Metal, OpenCL | CPU, OpenCL |

Single is right for most flood maps. Double is for a small inflow or light rain on deep water, for a
mass balance that must close, and for checking whether a result depends on rounding. It needs an OpenCL
GPU with double precision (`boann check` says which has it); no Apple GPU has, so there `--backend metal`
stops and `auto` runs the CPU build. On Windows `auto` keeps to the Intel Arc in double as in single. A run never falls back to single by itself, and `run.json` records
what ran.

What double costs, on a valley of 1.1 million cells: next to nothing on the CPU (ACC 1.09, FV2 0.96, DG2 1.02
times the single run). On an Intel Arc 140T: ACC 1.25, `accq` 1.4, FV1 1.7,
`fvq` 1.9, NIT 2.1, sub-grid FV 3.0, FV2 3.6 and DG2 3.7 times, and its kernels take about twice as long to
compile. (Measured with other programs running: take them as a guide.)

## Files

| File | What it is |
|---|---|
| `kernels_acc9.metal`, `cpu_kernels_acc9.cpp`, `cpu_kernels_acc9_f32.cpp`, `acc9_backend.py`, `engine_acc9.py` | The ACC (local-inertial) engine: one kernel source for Metal/OpenCL (float32) and the CPU (float64, and float32 to check the GPU arithmetic). See the ACC section below. `engine.py` is an alias of `engine_acc9.py` for old callers. |
| `kernels_fv.metal` | The shock-capturing HLLC finite-volume scheme (FV1/FV2/DG2), as Metal kernels. |
| `mf_shim.h`, `cpu_kernels_fv.cpp` | The CPU build of `kernels_fv.metal`, compiled as C++, and the fast ASCII grid writer. |
| `backends.py` | `MetalBackend` / `CpuBackend`, parameterised by a `Spec`: one Metal/`ctypes` and one C++ build path. |
| `precision.py` | `--precision`: the words, and the double text of the finite-volume kernels, made from their float source. |
| `fvdeck.py` | The FV family's deck (boundaries through `bc9.py`) and the terrain breach. |
| `breach_trigger.py` | The breach file's optional level-and-duration start (`trigger_level_m`, `trigger_duration_s`), shared by every solver that cuts the notch. |
| `engine_fv.py`, `engine_fv2.py`, `engine_fv2h.py`, `engine_dg2.py`, `engine_subfv.py`, `engine_nit.py` | The FV1/FV2/DG2, sub-grid FV and NIT drivers: the same deck and result files. |
| `culvert.py`, `culvert_cases.py` | Culverts for the ACC, NIT, FV1, FV2 and DG2 engines: the culvert file reader, HDS-5 rating tables, the patches a culvert draws from and feeds, and the test decks (flat channel, closed box, valley with a road fill). See the culverts section below. |
| `losses.py`, `losses_prep.py` | Rainfall losses for rain on the grid (SCS curve number, Green-Ampt) on ACC, NIT, FV1, FV2 and DG2, and `boann losses`, which writes their grids from land cover and soils. See the rainfall losses section below. |
| `reservoir.py` | A level-pool reservoir with a breach as a boundary (`reservoirfile`): routes the pool through an overtopping, piping or erosion breach and puts the outflow on the grid as point inflows. See the reservoir section below. |
| `hazard.py` | ARR 2019 hazard classes H1-H6 from a run's peak depth, speed and depth x speed (`<resroot>_hazard_arr.tif`, and the ensemble's hazard maps). |
| `case_template.py` | `boann init`: a commented starting TOML case with the recommended settings (everyday = ACC on 4 m cells, final = FV1 on 4 m cells for a result you sign, screen = ACC on 10 m cells). |
| `tomldeck.py` | The TOML case file: tables `[domain]`, `[time]`, `[sources]`, `[output]`, `[solver]` (see its docstring), translated to a `.par` deck and run as one. In `[solver]`, `false` or `0` turns an on/off word off (Boann 16.1.6: `nitcrests = false` writes `nitcrests 0`; `nolimitslopes = 0` leaves the word out), and a whole number is written as typed (`subgrid = 4`). |
| `deckwords.py` | The words of a `.par` deck: stops on a misspelt one, names the others a run did not use. See the deck words section below. |
| `bc9.py` | The boundary loader (edges, points, series, gauges, breach notch), written fresh from the Boann 9 spec. |
| `cases.py` | Synthetic valley decks for the tests and the speed test. |
| `bench.py` | The speed test (GPU, CPU build, and another program with `--ref-exe`), with `--profile`. |
| `cli.py`, `boann.py`, `version.py` | The command line (`cli.py`), a legacy flat-folder launcher (`boann.py`; prefer the repo-root `boann.py` / `python -m boann.hydro` / installed `boann`), and Boann's version number. |

Nothing to install on a Mac: Metal compiles the kernel source at run time, and the framework is
called with `ctypes` (no PyObjC, no Xcode). It needs a Mac with a Metal GPU (Apple silicon; no
float atomics are used, so the paravirtual GPU of a macOS virtual machine works too). The CPU build needs a working C++ compiler (`g++`, `clang++` or `c++`, probed with a real
compile smoke so a PATH stub without headers is skipped); it is compiled once into
`~/Library/Caches/DamSafety/metalflood` (macOS) or `~/.cache/DamSafety/metalflood`. Runs started
together in one process build it one at a time and share the one copy; a second process that finds
the library open in the first uses that copy (16.1.4).

## Run it

**As a program of its own (Runner 3.62.0, Boann 1.0.0)** - no QGIS, only Python 3 and numpy:

```
python3 boann.py run DECK.par [--solver acc|accq|fv|fv2|fv2h|fvq|dg2|subfv|nit]
                              [--backend auto|metal|cpu|opencl]
                              [--precision auto|single|double]
                              [--no-limiter] [--progress] [--quiet] [--stats-json stats.json]
                              [--profile]
python3 boann.py run CASE.toml [--solver ...] [--backend ...]   # a TOML case (Boann 10.1.0)
python3 boann.py convert CASE.toml [-o DECK.par]                # the .par a TOML case runs as
python3 boann.py init [CASE.toml] [--preset everyday|final|screen]   # a commented starting case (Boann 10.13.0)
python3 boann.py check        # the device a run would use here
python3 boann.py solvers      # the solvers and the Runner engine words that pick each
python3 boann.py version      # Boann's version (version.py) and each solver's
python3 boann.py DECK.par [--solver ...] [--backend ...] [-v]   # the old short form of run: no other option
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
| `<resroot>_mass.csv` | The mass log with headers, running inflow / outflow / rain totals (from the rates at the rows, so rough where the flow changes fast) and the cumulative volume error, in per cent of all the water the run held. |
| `<resroot>_extent.geojson` | Polygons of the peak depth by class (`extent_depths`, default 0.001 0.3 0.6 1 2 3 m). |
| `<resroot>_arrival.geojson` | Polygons of arrival-time bands (`arrival_bands`, default 0.25 0.5 1 2 4 8 12 24 48 h). |
| `<resroot>_results.nc` | Only when asked for (`nc`): the peak grids in one CF-1.8 NetCDF (classic, 64-bit offsets). |
| `<resroot>_run.json` | Always: Boann and solver versions, device, command, the case's settings, every input file with its SHA-256, every output with its SHA-256, the CRS, the mass balance, the smallest time step and when, and warnings (volume error over 1 % of the water, or over 5 % of the rain that fell and 0.01 % of the water, clipped water over 0.1 %, no coordinate system). |

Case keys: `crs` (`EPSG:26914`, `26914`, `ESRI:102003`, WKT, or a path to a .prj; without it a `.prj` beside the
DEM is used), `outputs` (`tif`, `csv`, `geojson`, `nc`, `all` or `none`; default
`tif csv geojson`), `extent_depths`, `arrival_bands`. `--outputs` on the command line overrides
`outputs`. The GeoJSON polygons are traced cell by cell (cells that touch only at a corner are
separate polygons; every ring is simple) in the case's own coordinates, named in the file's `crs`
member. The NetCDF names its CRS with WKT, built in for WGS 84 / NAD83 geographic and their UTM
zones, or taken from the `crs` key's WKT or .prj.

A run in a folder that already holds results of the same `resroot` writes over the files it makes
and leaves the rest (it deletes nothing). The ones it did not write are an earlier run's: `run.json`'s
`warnings` and the console name them, and none goes into this run's products or its list of outputs.
A resumed run does the same (Boann 14.19.1). The files its own earlier sessions left are its own and are
not named: the restart file records the depth snapshots written before it, and `run.json` (its
`run_sha256`) the products of a run that had finished, also those a later resume with fewer products
does not write again. Of these, the ones made under another coordinate system (a `.prj` corrected since)
are named as not this result, and the ones that miss the time before a restart keep their warning; their
entry in `run.json`'s `outputs` has `begins_s`, the time their samples start.

## Units and the coordinate system (Boann 12.5.0, more .prj texts 13.5.1, the deck's declaration 14.1.0)

Boann computes in SI and reads every number of a case as SI: the DEM's cell size and heights in
metres, depths in metres, flows in m3/s (a `.bdy` series in m2/s, per metre of width), Manning's
n in s/m^(1/3), times in seconds in the deck and hours in the arrival grids. Its GeoTIFFs name
their unit (`m`, `m/s`, `m2/s`, `h`).

A series (`.bdy`, `.rain`, snowmelt or temperature file, a gate's opening) is linear between its
knots and held at its end values outside them. Two knots at one time are a sudden step: the first
value holds up to that time and the last from then on. Every solver ends a time step there.

ACC, `accq` and NIT take a series' exact integral over each step. FV1, FV2, DG2, `fvq` and `subfv`
read it once per time step (at the step's start, `subfv` at its end), so on a ramp they are off by up
to half a step of the change. On dry ground a step is `initial_tstep` long (shorter where a point
inflow enters it: FV2 and DG2 from 15.0.1, the others from 16.0.2; and on ACC, `accq` and NIT where
a water level stands outside it, from 17.0.2): a 10 minute storm in
one-minute rain data lost 4 % of its rain with `initial_tstep` 60, 1.6 to 1.9 % with 30, and 0.2 % or
less with the default 10. Give these solvers an `initial_tstep` well under the spacing of the data,
and write a sudden change as two knots at one time. They land on both knots of a lone jump written
over a moment too (0 to 60 mm/h between 1800 and 1801 s), and on those of blocks with such edges: the
jump shorter than `initial_tstep` and at most a tenth of its block, the block at least `initial_tstep`
or 10 s long, whichever is less. Any other burst shorter than `initial_tstep`, such as one of 5 s with
edges of 1 s, can fall between two steps and be missed whole.
The knots of a series that is fine throughout, such as a flume's 100 Hz record, do not set the time
step. `run.json` warns when the rain or the inflow that a run took differs from its series' exact
integral by more than 1 % (and by more than 0.01 % of the run's water; the inflow only without
water-level edges, whose water is counted with it).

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

**The deck's words (Boann 14.16.0, `deckwords.py`).** A `.par` word that is a slip of one Boann
reads stops the run, in every engine, in `boann mesh` and in `boann run` before anything is solved,
and the stop names the word it takes it for: `rainfal` or `rain_fall` for `rainfall`, `breach` for
`breachfile`, `cfl=0.5` for `cfl 0.5`, the short names some programs take (`bci`, `bdy`, `nfile`,
`nfp`, `simtime`, `start`) and TOML names such as `rain` and `roughness`. So does a word
standing alone without the value it needs: every input file, and every number but the few whose
default is then used, which is said in a warning (`crs`, the units, the `culvert_` options,
`bridge_rules`, `outputs`, `lossint`, `restartint` and the lists of map depths). Flags such as `padaptive` and `runon` stand alone as before; one given `0`, `no`, `false` or `off` is off (Boann 16.2.1: `nolimitslopes 0` was read as the bare word and ran DG2 without its limiter). A `.par` is read as UTF-8, and in the computer's own code page where it is not UTF-8 (16.2.1; before, the code page only, so on Windows a TOML case or an ensemble in a folder with an accented letter stopped with "No such file"). Before 14.16.0 most such lines did nothing, in silence. Any other word that no Boann
solver reads is named in `run.json`'s `warnings` and on the console, and the run goes on: words of
other programs that can change the water (sub-grid channels, weirs, infiltration), words Boann does
not know, a line commented out with a mark other than `#`, and `fv1`, `fv2` or `dg2` in a deck run
with another solver (the solver comes from `--solver` or the TOML case, never from the deck). Other
programs' output, logging and GPU switches pass in silence. To keep a line the check stops on, put a
`#` before it. Not covered: a word Boann reads that the chosen solver has no use for (`qt_tol`
without a quadtree), a word given twice (the last line counts), and a deck run with
`--solver external`. `boann ensemble` stops on a `--vary` or `--dist` key Boann does not read and on
a misspelt `--members` column, and on a blank cell under a deck word, `nscale`, `qscale` or a `res_` key, on any member that could not run
(below), and `ensemble.json`'s `warnings` name the deck's unused words, the
members file's other columns, an ensemble whose members all came out the same, and what the members' own
`run.json` files warn of: one line for each kind, with the members and the words of the worst; each
member's own list is under `members`.

**Outflow of the FV family where little water passes a cell.** FV1, FV2, DG2, `fvq` and `subfv` add up
the outflow over an open edge in steps of 1e-4 m3/s per cell face. Where a face passes less than about
1e-3 m3/s (cells of 1 to 5 cm, or a thin sheet of rain water on cells of about 1 m), `outflow_m3`,
the `.mass` outflow and the volume error can be well off, up to 90 % and more in tests. Depths and speeds
do not use that sum. `run.json` warns when the error passes 1 % of the water. ACC on the CPU does not have
this limit; on a GPU it adds the outflow up in the same steps. Since 16.0.0 FV1, FV2, DG2 and `fvq` add in
steps of 6e-8 m3/s where rain or melt falls, and plots of 1 to 10 m cells whose volume error read up to 18 % close
to 0.02 %. Cells of 1 to 5 cm still read 2 to 100 % under rain. Without rain they add as before, so that no `.mass` file moves. There the sum also
begins again from 0 past 429,000 m3/s of outflow, in FV2 and DG2 past 215,000: a dam break past that has
`outflow_m3` far too low and a warning of a volume error (35 % in a test), and right depths.

**0 for an interval.** An interval in the deck is in seconds of simulated time. A negative one, or
one that is not a number, stops the run. `sampleint` and `ncint` longer than the run, or `inf`, count as 0;
0 means:

| Word | 0 | Left out |
|---|---|---|
| `saveint` | no depth snapshots (`-NNNN.wd`) | no snapshots |
| `massint` | one row of `<resroot>.mass`, at the end of the run | 300 s; NIT one row, at the end |
| `restartint` | no restart files | no restart files |
| `sampleint` | the default, with a warning in `run.json` | 60 s; a 96th of a run shorter than that |
| `ncint` | the default, with a warning in `run.json` | `saveint`, else about 96 frames |

FV1, FV2, DG2 and `fvq` pass over up to 2 ms of simulated time before each `saveint`, `massint` or
`lossint` event and each bed update of a breach (`update_s`), with its inflow and rain. That is
nothing at ordinary intervals. An interval under 0.003 s stops the run, and `run.json` warns, naming
the interval, when the time passed over is more than 0.1 % of the run, or the water due in it more than
0.1 % of the run's inflow and rain (a short surge in a long run). Nothing is passed over at a sudden
step of a series, however close the steps come.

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
`tracker.py` every `sampleint` seconds (default 60). Sampling never shortens a step, so the engine's
own files are byte for byte the same. ACC and NIT halt inside a batch of steps for each sample, so
their times are good to `sampleint` and the step that reaches it. FV1, FV2 and DG2 sample at the
first batch end after it, so theirs are good to the larger of `sampleint` and one batch (at most 64
steps). run.json gives the largest gap. On 160 000 cells (PoCL) a sample took ACC about 10 ms:
nothing to notice at the default, and 60 % more time where `sampleint` 1 sampled nearly every step.
The quadtree engines (`accq`, `fvq`) and the sub-grid FV do not sample.

| File | What it holds |
|---|---|
| `<resroot>_arrival_<d>m.tif`, `_duration_<d>m.tif`, `_recession_<d>m.tif` | For each depth d of `arrival_depths` (default 0.001 0.3 0.6 m): first time at or over d, time spent at or over d (trapezoid between samples), and the time it fell back under d for the last time (NODATA while still over at the end); hours. |
| `<resroot>_results.nc` | With `nc`: depth, water surface, east and north velocity every `ncint` s (default `saveint`, else about 96 frames), plus the peak grids; CF-1.8. |
| `<resroot>_points.csv` | `pointfile` (`name, x, y` per line; a first line with no number in its last two fields is a header): depth, water surface, u, v and speed at each point's cell. At a cell an in-terrain breach has cut, the water surface here and in the NetCDF frames stands on the bed as cut at that time (Boann 16.1.6; before, on the bed the run began with, so too high by the depth cut). |
| `<resroot>_flowlines.csv` | `flowlines` (GeoJSON LineStrings with a `name`, or text lines `name x1 y1 x2 y2 ...`): discharge across each line, positive from its left to its right as drawn. The line is snapped to cell edges and sums the engine's own face fluxes, so it books the water the engine moves (on the test valley it matches the engine's section gauge within 0.2 %). NIT's lines follow its coarse cells. |

Velocity is the cell's discharge over its depth (none under 1 cm); NIT's is the coarse cell's,
spread over its fine cells, while depths are the fine grid's. ACC, accq and NIT show no speed over
twice the wave speed `sqrt(g h)`, unless the surface falls down the flow on both sides of the cell
steeply enough to drive steady (Manning) flow faster; then that speed is the bound (Boann 17.0.7; on NIT the depth is that over the lowest ground of the face since 17.0.10). They
carry a discharge, which follows late where water thins within a few steps, and `q / h` read hundreds
of m/s there for a moment. The same holds for `.maxVc` and `.maxDV`. Depths and the time step do not
use the bound.

## Restart files and ensembles (Boann 10.4.0)

`restartint <s>` in the case makes ACC, FV1 / FV2 / DG2 and NIT write `<resroot>.restart.npz`
every that many simulated seconds (written whole, then renamed, so a crash never leaves half a
file). `boann run CASE --restart results/run.restart.npz` (or `restartfile` in the case) picks the
run up there: the result files, the logs and the time-sampled products are byte for byte those of
an uninterrupted run. The file records Boann's version, the solver, the grid, DG2's limiter setting
(`--no-limiter`) and the SHA-256 of the case's lines and of every input file it names (also those a
reservoir file names, and a `.prj` or WKT file the `crs` key names; not the `.prj` beside the DEM,
which moves no water), and is refused, with the name of what differs,
for anything else: a run that has begun cannot take a new inflow, DEM or structure. It is also refused
when a member is missing. Where the files lie does not count, so a case folder that has moved, `.par`
or TOML, resumes, and a `restartfile` line may be added to the case. A run started from a depth snapshot in its own
results folder (`startfile results/run-0002.wd`) writes over that file when it gets to its own snapshot of
that number and cannot be resumed after that; it warns. Start from a copy under another
name instead. A reservoir case with tailwater `"grid"` stops on such a start file, because its first pass
would write over it. Runs with a breach file do not
write one. Sub-grid
FV and the quadtree solvers (`accq`, `fvq`) have no restart files: they stop on `restartfile` or
`--restart`, and say on the console and in `run.json` that `restartint` does nothing. A reservoir
case with tailwater `"grid"` is run in several passes, which write over the restart file, so it
cannot be resumed either (`passes` 1 can).
A reservoir case may be begun with `boann run` and resumed through `reservoir.prepare` and an engine's
`run_par`, or the other way round. The resumed run does not write the depth snapshots from before the
restart again: the restart file holds their checksums, and run.json warns when one is no longer in the
results folder or is another run's (Boann 14.19.1).
A resume that writes the NetCDF product needs the first run's `<resroot>_results.nc` in the results
folder: a cancelled run keeps it once a restart file counts its frames, and the resume stops if it is
missing, short or laid out differently (Boann 14.16.2), or holds another run's frames (their checksums
are in the restart file). If the run before it wrote no NetCDF there is
nothing to go on from: the resume starts a new file, without the frames before the restart, and
run.json warns of it. Until a run finishes it, the file reads as
zero time steps with peak grids of no data. The other time-sampled products need their samples from the
start too: when the first run was asked for none (`--outputs none`, or an engine called without
`boann run`), a resume that is asked for them samples from the restart on, and run.json warns that the
arrival, duration and recession maps, points and flow lines miss the time before (arrivals read late).
The engine's own grids, `<resroot>.max` and `<resroot>.inittm` among them, are always whole.

`boann ensemble CASE --vary nscale=0.8,1,1.2 --vary qscale=0.75,1,1.25 --solver fv` runs every
combination (or the rows of `--members members.csv`), each member in `<out>/<name>/` with its own
case file. `nscale` multiplies every Manning n (fpfric, the manningfile grid, and the n of `ndepth` and the
ndepthfile table), `qscale` every
QVAR inflow series; any other key replaces that case key. Members' grids must line up (same
shape, corner and cell size), and the maps cover the cells every member has data for (Boann
16.2.1; before, grids were compared by shape only and the first member's no-data cells were
used for all). The case's input files are
read as the case names them. A file a member's own value names is read from the member's folder
`<out>/<name>/` when you put it there, else from the case's folder (a TOML case's is the folder of the
`.toml`). When both folders hold one of that name and they differ, or a file they name in turn does (a
reservoir's tables, a breach's `pool_mask`), the ensemble stops and names both. What
an ensemble writes in a member's folder (`member.*` and `results/`) is never taken for its input, so
`startfile=results/run-0002.wd` is the case's own snapshot however often the command is run. Then,
with every member weighted the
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

Before the first member runs, every member's deck and files are read as its run would read them. A value
outside the range a run takes (a curve number of 103 drawn from `cn=lognormal:90,0.06`, a soil value that a
grid's no-data cells take, a reservoir start level below its storage table) stops the ensemble there, with
the members, the key, the value and the range. Nothing is clipped to its range: draw such a key from
`tri` or `uniform`. When the case cannot run whatever the members change, the ensemble says only why. The
members run in order, so a later one may start from an earlier one's result (`startfile` with the full path
of `<out>/<name>/results/run.max`): that file is read when its turn comes. A `restartfile` only goes on
with the case that wrote it, so a member that differs from the one it resumes is refused, for a changed input file only at its turn. A member that
takes any other input from an earlier one's results is not checked before the first run, and NIT finds an
inflow point off the grid, a culvert it cannot place, or a structure or bridge it cannot read or place,
only at that member's turn. A `cfl` above 0.7 on ACC, `accq`
or NIT, which run it as 0.7, is named in a warning.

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
stats list the peak of each pass. Put `tailwater_point` on the stream bed just below the dam: while the
point is dry its ground counts as the tailwater. From 17.0.5 a point on ground as high as the pool stops
the case (the breach shut, and the run ended with no flood and no warning), and one on ground that alone
holds back a tenth of the breach's flow or more is named in `run.json`.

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

Give the storage table down to the breach bottom, with 0 m3 from the pool's floor down. A pool given by
`area`, or by `area_m2` and `floor`, is empty below its first level or its floor: go further down only if it
does hold water there. The level of a pool below the table's lowest row is
not known: Boann holds it at that row until the row's volume has run out too, an empty pool lets out only
its inflow, and `run.json` warns that the end of the outflow is approximate.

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

`DAMSAFETY_MF_METAL_MEM=private` keeps the grids in the GPU's own memory (`auto`: only on a GPU
that has its own, such as an Intel Mac's AMD card; default `shared`); no result changes, and
`tools/mac_gpu_profile.py` times the two. `DAMSAFETY_MF_TG=WxH` sets the Metal threadgroup size of every kernel in place of the default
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
- **Step** (spec order): dt from the last state, alpha dx / max(sqrt(g h) + |u|) (at most 0.98 of the
  limit at cfl 0.7), held as the next item says; a step lands on every knot (a gate
  opening's too), snapshot, bed update and sim_time; every series at mid-step; every face from the old state ([A12] weighting, Manning
  friction on the new discharge, no flow up the surface gradient, FREE / HFIX / HVAR edges); the
  positivity limiter with the step's point inflow and rain counted as the cell's water; continuity;
  point inflows in deck order; rain; the clamp at 0 (reported); point levels; maxima and arrival.
- **A level that fills its edge (Boann 17.0.2; ACC, ACC quadtree and NIT).** The step also counts the
  wave speed sqrt(g H) of the water outside a level edge (HFIX / HVAR), H deep over the edge cell's bed,
  where H is over 1.25 times the depth in the cell (`a9_outside`; NIT counts the storage of the cell too).
  Before, a level against dry ground met a step `initial_tstep` long and put g H dt^2 / dx^2 times H in
  the cell: 325 m of water from a 2 m level on 2 m cells, which then ran over a levee above that level. A
  stage that rises at once over shallow water did the same later in a run. A tide on standing water
  never comes to 1.25, and its steps are as they were.
- **Deep water and the wave limit (Boann 15.0.0; ACC, ACC quadtree and NIT).**
  *What was wrong.* Up to 14.19.1 (seen in 10.3.0, the oldest version tried, and in 14.16.2; the ACC
  quadtree since it exists) these three solvers could set a deep pool ringing, mostly at the default cfl, and
  the peak depths then read metres too high, with no sign of it in the mass balance. The scheme carries
  every wave on the grid while 2 g h dt^2 / dx^2 < 1; cfl 0.7 is 2 % inside that, and at theta 1 nothing
  damps a wave at rest. At a constant step that is enough, but every change of the step feeds the short
  waves, and the step was cut to land on each snapshot, series knot and bed update, and followed the
  pool's own ripples. Runoff into a 5 m pool (level 9 m) read 18 m; a 10 m pool of 90 m cells with
  rain knots every 10 s and a snapshot a minute read 14 m too high; and a breach with a
  `trigger_level_m` 0.6 m above the pool fired at 993 s in a run where the pool rises 3 cm. A lower cfl
  did not rule it out: at cfl 0.3, with a snapshot a minute, 14.19.1 let that 10 m pool rise 5.30 m
  (rain knots every 10 s) or 1.81 m (every 20 s) instead of 0.17 m, and a 5 m pool of 30 m cells 0.34 m
  instead of 0.20 m. FV1, FV2, DG2 and `subfv` are not concerned.
  *What the step does now* (`a9_step`, `nit_step`). (1) The faces are always updated once over one held
  full step, and from its start to its end the state goes in a straight line: the volumes move at the
  step's discharges, and the discharges go from the old to the new in the same proportion. An event
  inside it only stops it on the way; the rest follows, and at its end the state is the same as without
  the event. So the waves see a constant step however many events there are, or how close together.
  (2) The held step changes only when the wave limit falls below it or rises 1.2 times above it, and the
  step before a change ends half way, once per change. That takes more energy out of a short wave than
  the change can put in. While the held step stays, nothing is damped. (3) The rest of a full step is
  dropped if the limit falls below it on the way, which takes energy out too. (4) ACC and its quadtree:
  a theta below 1 lowers the wave limit to 2 g h dt^2 / dx^2 < theta, so a face's weight stays above
  2.2 g h dt^2 / dx^2 (1 in the deepest water at cfl 0.7, theta as given in shallow water). (5) A level
  edge's faces, too, are updated once a full step. Where knots split it they see the level's mean about
  the step's middle, under a triangle two steps wide (`a9_hat`, `nit_hat`), and a point level's cell goes
  straight to that mean, so swell finer than the step averages out instead of folding into slow waves.
  With 0.5 m of swell of 5 to 15 s, a reading a second, on a 1.5 m surge at the end of a
  10 m deep channel of 90 m cells, ACC's highest level is within 7 cm of FV1's (11.55 to 11.59 m). Such a
  swell itself is not on the grid: add its run-up separately. Random noise in a gauge's record does not
  average out, as part of it is slower than the step: 0.2 m of it (standard deviation, a reading a second)
  on that surge raised the highest level by 0.38 to 0.53 m in ACC, at cfl 0.3 too, by 0.38 to 0.51 m in
  NIT and by 0.15 to 0.20 m in FV1. Smooth such a record before the run. (6) The full step ends where a
  gate moves suddenly, by over a tenth of its largest opening within 10 s (`structure.sudden_times`), and the faces
  are updated anew. A gate that moves slower acts from the next full step.
  *What moves.* Pools that rang: the three above now read 9.1 m, 0.17 m of rise (as cfl 0.3 does), and
  no breach. On the six standard cases (cases.py) peak depths move as follows, against 14.16.2:

  | Setting | Largest change | Cells moved over 1 cm |
  |---|---|---|
  | theta 1 (ACC, NIT), cfl 0.7 and 0.3, five cases | 7 mm | none |
  | theta 1, `level_pool_lake`: first splash on a dry bed | -0.06 m | 4 to 8 round the source |
  | theta 0.7, cfl 0.7: cell, lake, diagonal | -0.18 m | 1 to 9, nearly all round the source |
  | theta 0.7, valley, cfl 0.7 and 0.3 | -0.11 m at the source | 97 and 122, the rest within 3 cm, more up than down |
  | theta 0.7, cfl 0.7: `compact` | -0.13 m | 275 (RMSE to FV1 0.015 -> 0.013 m) |
  | theta 0.7, cfl 0.7: `nested`, which rang | -0.49 m | 216 (RMSE to FV1 0.049 -> 0.002 m) |
  | theta 0.7, cfl 0.3, the other five | -0.13 m | 0 to 6, nearly all round the source |

  Peak speed (`.maxVc`, m/s) and peak depth x speed (`.maxDV`, m2/s) move more, against 14.19.1 at cfl
  0.7. They fall at the first splash of a source on a dry bed, and in the basin that rang:

  | Setting | Largest change of `.maxVc` | Largest change of `.maxDV` |
  |---|---|---|
  | ACC, theta 1 | lake 5.44 -> 3.18, nested 6.33 -> 5.42, valley 5.27 -> 4.98, the others under 0.01 | lake 5.67 -> 4.44, nested 1.62 -> 0.93, valley 1.39 -> 1.29, the others under 0.01 |
  | ACC, theta 0.7 | lake 3.78 -> 2.32, nested 1.72 -> 0.36, the others under 0.3 | nested 9.32 -> 0.08, lake 5.67 -> 4.44, diagonal 10.71 -> 9.98, valley and compact 0.44, cell 0.09 |
  | NIT | 0.05 (diagonal), the others under 0.01 | 0.06 (diagonal), the others under 0.01 |

  At theta 1 14 to 25 cells of the lake, the nested basin and the valley move by over 0.1 m/s.

  The lower peaks round a source at theta 0.7 were the depth of the one step cut short at an event: in
  the diagonal valley 3.08 m for a step or two amid 2.86 m, now 2.90 m amid 2.87 m.
  Behind a dam-break front at theta 1 the peaks are near the solver's own small-step ones, and mostly a
  little below 14.16.2's: 200 m down from 6 m on a dry bed ACC reads 5.44 m (5.82 before, 5.67 at cfl
  0.1, FV1 2.84); down a rough valley of 30 m cells, 10 m behind the dam, NIT reads 7.21 and 5.45 m
  (7.59 and 5.62 before, 7.48 and 5.54 at cfl 0.1, FV1 5.08 and 4.43).
  Not every such run is that tame. Where a sudden dam break several metres deep runs over rough ground
  with a low n (11.6 m of water, n 0.04 and 10.5 m, n 0.03, on a dry bed with 0.1 m of roughness, 10 m
  cells), the snapshot interval alone moves ACC's theta 1 peaks by over a metre in 5 to 11 % of the
  wet cells (up to 5.7 m; 3 to 5 % of them before) and NIT's by up to 1 m (4.5 m before). ACC's mean
  peak over the flooded land is then not its own cfl 0.1 run's either: 0.6 to 1.1 m lower in a channel, 0.4
  to 0.5 m lower down a 0.3 % slope, up to 0.2 m lower through a gap or from a round pool, and from
  0.2 m lower to 0.5 m higher where the roughness is normally distributed (sd 0.1 m). Against 14.19.1 the
  peaks behind such fronts come down by 0.35 to 0.8 m in the channel, 0.4 to 0.5 m on the slope and 0.2 m
  through the gap, and go up by 0.1 to 0.35 m in the other two. All of these peaks are far too high (12 to
  14 m where FV1 reads 5.8 m). With n 0.06 no cell moved by a metre. Use FV1 for a sudden dam break.
  *Rain and inflow in float32* (ACC, its quadtree and NIT on a GPU, and the float32 CPU builds). Up to
  14.19.1 a depth was rounded at each step, and at a constant step a cell rounds the same few micrometres
  the same way each time. Rain of which a step is less than half the spacing of float32 numbers at the depth
  was lost whole, with no warning: a reservoir 90 m deep rose 0 m in 300 mm of rain, and its breach waiting
  on `trigger_level_m` never fired. A pool that also takes the runoff of its banks lost 41 % of the rain at
  theta 1 (10 m cells; up to 20 mm/h on 70 m of water, up to 5 mm/h on 20 m), up to 88 % on 300 m, and
  gained 39 % in one case; at theta 0.7 it lost up to 87 % on 150 m and 95 % on 300 m. ACC and its quadtree
  now keep, for each cell, what rounding left over of its depth, and add it at the next step (`a9_add`:
  rain, the flow between cells and inflows alike; one more number a cell, saved in restart files). Measured
  over two hours of rain in float32:

  | Case | Error of the rain or inflow booked |
  |---|---|
  | still pools 0 to 300 m deep, 2 to 100 mm/h, 10 and 90 m cells | 0.1 % at most |
  | pools 5 to 300 m deep with runoff, 1 to 100 mm/h, theta 1 | 0.01 % at most |
  | the same, theta 0.7 and 0.5 | 0.12 % at most, under 0.02 mm on the pool |
  | 1 to 10 m3/s for an hour into a closed lake of 13 km2, 20 to 70 m deep, 90 m cells, theta 1 and 0.7 | 0.2 % at most |
  | the same, 0.1 m3/s | 2 % at most (all of it lost at theta 0.7 in 14.19.1, and 89 to 99 % of 1 m3/s) |
  | the same, 0.01 m3/s (36 m3 in all) | 1 % at theta 1, up to 71 % at 0.7 |

  What is left is under half the spacing of float32 numbers per cell (4 micrometres at 70 m), which a cell
  still keeps when the run ends. The mass balance shows it. Every float32 result of ACC and its quadtree
  moves by a rounding for it, with or without rain; the float64 ones do not. NIT keeps a volume per coarse
  cell and had it too: 5 mm/h on 17 m of water was lost whole at 5 m coarse cells and came out two thirds
  too much at 10 m, and on 40 m or more it was lost whole. There each cell now takes its rain in parcels its
  volume adds without rounding, and keeps the rest, less than one parcel (under 0.03 mm of rain on 100 m of
  water), for its next step: still pools up to 300 m deep, and one with runoff and losses, hold all the rain
  booked to 1 part in 10^5. The float64 CPU engines did not have this and add rain as before.
  NIT's inflows are not kept so. In float32 it still loses a small one into a large deep lake (13 km2, 90 m
  coarse cells, an hour): of 0.1 m3/s 5 % at 40 m, 8 % at 70 m and all at 150 m; of 0.01 m3/s (36 m3 in all)
  all from 40 m on. 1 m3/s came within 1.5 % and 10 m3/s within 0.15 %.
  Return flow (`return_frac`) was lost too, in every float32 solver, and nothing showed it: what comes back in
  one `lossint` is a few micrometres, and on 150 m of water 10 and 15 mm of it came to 0, on 70 m 44 mm
  to 17 (ACC). Each cell is now owed what has not landed, and gets it with the next interval's: 1 to
  12.5 mm/h on 5 to 300 m come back to 0.02 mm in ACC, `accq` and NIT, and FV1 no longer loses it on deep water.
  *The finite-volume solvers (Boann 16.0.0).* FV1, FV2, DG2 and `fvq` compute in float32 on every backend, the
  CPU included, and up to 15.0.0 lost rain on deep water, or made it, and not only a light one. What a flat
  closed pool gained of half an hour's rain then, on cells of 10, 30 and 90 m (FV2 and `fvq` as FV1):

  | Rain | FV1, 15.0.0 | DG2, 15.0.0 | all four, 16.0.0 |
  |---|---|---|---|
  | 2 mm/h on 5 m of water | 134, 89, 104 % | 180, 120, 100 % | 100.0 % |
  | 5 mm/h on 20 m | 0, 143, 95 % | 0, 192, 128 % | 100.0 % |
  | 20 mm/h on 70 m | 0, 0, 89 % | 0, 0, 120 % | 100.0 % |
  | 100 mm/h on 70 m | 160, 107, 107 % | 0, 72, 96 % | 100.0 % |
  | 100 mm/h on 90 m | 181, 121, 101 % | 0, 82, 109 % | 100.0 % |

  Of 300 mm in a day the 90 m deep reservoir rose 0 m on 30 m cells in FV1 and DG2; it now rises 0.300 m in all
  four, on 30 and 90 m cells, and a breach waiting on `trigger_level_m` fires. In a run where rain falls each
  cell keeps what rounding leaves over of its depth and adds it at the next step (`mf_add`; `mf_add_rk` through
  FV2's and DG2's two stages): rain, its share under `losses`, the flow between cells and inflows alike. On
  still pools 0 to 300 m deep, cells of 2 to 90 m and 1 to 200 mm/h for up to half an hour, with and without losses
  and run-on, the CPU build and OpenCL were off by no more than half the spacing of float32 numbers a cell
  (4 micrometres at 70 m), which a cell still keeps when the run ends, and 0.1 % of the rain. The runoff of a pool's
  banks, of which FV1 lost up to 94 %, and an inflow while it rains are kept too. On rain decks
  without deep water peak depths move by up to 1 mm and speeds by up to 0.001 m/s. With a pool 20 or 90 m deep in
  the grid (1 to 300 mm/h for 15 minutes, cells of 5 and 30 m) the pool's level moved by the rain regained or no
  longer made, up to 0.05 m, depths elsewhere by a few mm, and speeds by up to 0.02 m/s, in DG2 0.04 m/s. It
  takes one more number a cell in FV1 and `fvq`, two in FV2 and DG2 (2 to 9 % of the grids' memory), and no run
  time that could be measured. Restart files hold them.
  *Without rain*, in runs whose rain or melt series is never above 0, these four compute as before, bit for bit
  (a melt series above 0 counts even where there is no snow to melt), and so *still lose a small inflow, or thin
  runoff, into deep water*. FV1 kept, of an hour's inflow at one cell of a closed lake of 3.2 km2 (90 m cells): of
  0.1 m3/s 5 % at 20 m and none at 70 m; of 1 m3/s 95 % at 20 m, 2 % at 70 m and 1 % at 150 m; of 10 m3/s 101, 105
  and 72 %. FV2 kept 62 % of 1 m3/s at 20 m and 2 % of 10 m3/s at 150 m. Of 12 hours' inflow into
  the same lake:

  | Inflow | FV1, `fvq` | FV2 | DG2 | ACC |
  |---|---|---|---|---|
  | 1 m3/s, 20 m deep | 94.9 % | 57.9 % | 42.8 % | 100.0 % |
  | 3 m3/s, 20 m | 97.6 % | 106.8 % | 98.1 % | 100.0 % |
  | 1 m3/s, 70 m | 0.2 % | 0.1 % | 0.1 % | 100.0 % |
  | 3 m3/s, 70 m | 4.5 % | 0.5 % | 0.3 % | 100.0 % |

  Use ACC for these. `run.json` and the console warn where the volume error is over 5 % of the rain, or since
  16.0.0 of the inflow (and over 0.01 % of all the water: 9 mm on 90 m), in any solver. They cannot where the
  pool is a small part of a grid whose other cells keep their water, and an inflow under 0.01 % of the water is
  too small to be named.
  *NIT in float32* also keeps its clock to the time the steps add up to: it rounded each constant step the
  same way and ran up to 1.6 % fast or slow over days, and an inflow's volume with it (now under 0.001 %
  over 72 h). And it lands on snapshots and a `sim_time` float32 cannot hold exactly, 600.1 s say, where
  it stopped with "made no progress".
  *Cost.* Up to 11 % more steps on the standard cases and one-hour dam breaks (a quarter fewer where the
  old run rang); up to 30 % more on dam breaks of a minute or two; and up to about 90 % more where events
  are closer together than the step, since each one stops it.
  *What is still not cured.* Where a second, fast and uneven flow on the same grid makes the wave limit
  flutter, the held step keeps changing, and each change takes something out of a short wave elsewhere: a
  hump 3 cells wide that ran 120 cells down a 10 m deep lake beside a steep stream rose 0.70 m at the far
  wall in ACC and 0.75 m in NIT (0.82 and 0.87 in 14.19.1; 0.85 and 0.92 without the stream), and after 300
  cells 0.56 and 0.63 m (0.66 and 0.75; 0.72 and 0.84). At cfl 0.3 it is 0.75 and 0.80, and 0.60 and 0.68 m.
  A hump 8 cells wide lost 4 %. For a landslide wave or a short surge on a lake use cfl 0.3 and put the
  stream on a grid of its own, or use FV1. Behind a dam-break front the scheme itself overshoots at theta 1, at any
  cfl (it has no advection term): use FV1 there. At theta below 1 the depth of an inflow cell still
  depends on the step (2.0 m at cfl 0.7, 2.7 m at cfl 0.3, FV1 2.6 m in `breach_inflow_cell`). A shock
  over rough ground at theta 1 can still grow a rounding to decimetres, and in the cases above to metres:
  a run with a series that varies can differ so from the same run cut into
  other batches. And a true breach is found when ACC's own runoff fills the pool, which over a flat
  plateau is 9 to 14 % later than FV1's, as it was.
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
  diameter, and a pipe's `span` must equal it, to within 1 %, or the run stops (16.1.1)). Every
  number must be finite, `length` and `n` above 0, `ke` and `wall` 0 or more; any other value
  stops the run with the file, the line and the key (16.0.1). An empty file changes nothing.
  Optional .par keys: `culvert_coupling patch|cell`
  (default patch; cell = one cell each end, for comparison only), `culvert_sense` (m from each
  patch to the cells the levels are read on; default the rise, at least one cell; 0 = the
  patches themselves; an end with none below its soffit there reads its own patch, the other end stays
  on its cells), `culvert_relax` (s, default 10), `culvert_drawcap` (default 0.5),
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
- **Links that share a cell.** Several culverts or pumps may draw from one cell. Each keeps its own
  draw cap; together they are held to the water the cell really has in the step: what it holds, what
  its faces, point sources and rain bring it, and what other links deliver to it. Where they ask for
  more, every one of them is scaled on that cell by the same factor to just that, so no water is
  made and the cell ends the step at empty at worst; where they do not, the run is what it would be
  with nothing held. A link so cut delivers, and reports as its Q, what it draws. How much each
  asked for and was cut is in its entry of the stats' culverts (`shared_asked_m3`,
  `shared_cut_m3`), and a run where a link lost more than 0.1 % of what it asked for warns in
  run.json and names it. On FV1, FV2, DG2 and the quadtree FV1 a `culvert_drawcap` above 0.5 holds
  a link on its own cells the same way. Who shares what is worked out once, at load, so a step costs
  what the shared patch cells number, however many links there are. What is left: at a flood front on a dry
  bed FV1, FV2 and the quadtree FV1 can take more through a cell's own faces than it holds, links or
  not; the clip fills that, and the stats report it as clipped volume (FV1, the quadtree FV1).
  Up to 16.1.0 the links could deliver water no cell gave: ACC booked it as inflow or lost the pool
  to NaN, NIT stopped as unstable, the FV solvers reported it as clipped volume.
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
    (an independent 2-D model's culvert, 4 m cells: 11.23 / 11.060; see docs/CHANGELOG.md). On the flat 0.008-n
    channel NIT's pool is 1.5 cm (r = 1) and 4.6 cm (r = 2) above HDS-5 and ACC's at theta 1 1.1 cm; up
    to 14.19.1, where the channel rang, 14, 10 and 14 cm.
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
  and / or `cnfile GRID` (a grid's no-data cells take `cn`, else 100). A curve number outside 1-100
  on a cell of the DEM stops the run.
- `losses greenampt`: Green-Ampt by the ponding-time method (Chow, Maidment and Mays 1988,
  sections 4.3-4.4): before ponding all the rain soaks in; ponding starts at
  Fp = Ks psi dtheta / (i - Ks); after it F follows the implicit Green-Ampt equation. Words:
  `ga_ks` (mm/h), `ga_psi` (mm), `ga_dtheta` (0-1), each a value or a `...file` grid, and `ga_f0`
  (mm infiltrated at the start, default 0). A `ga_dtheta` outside 0-1 (a per cent), or a negative
  `ga_ks` or `ga_psi`, stops the run.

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
  each interval); 1 - B goes deep. FV1, FV2, fv2h and the quadtree FV1 run the first step past each
  interval's end, and count that time too (Boann 16.2.1; before, the time between was dropped
  from run-on, return flow and recovery: 2 % low return flow at the default `lossint` on a test
  slope, 41 % low at `lossint 5`). A lumped stand-in for interflow, not a groundwater model: the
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
DG2. Since 16.0.0 rain on deep water is kept (see "Rain and inflow in float32"). A deck without rain
runs as before on FV1, FV2 and DG2 (byte-identical to 14.7.0). Only sub-grid FV still stops with a
message on a rain deck.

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
allowed; the header is the first row, when it does not begin with a number, and any other row
that is not numbers stops the run: Boann 16.1.6, before which a first row with a slip in it, or
after a byte-order mark, was dropped as a header and its class ran on the deck's n). n is N1 at or below depth Y1, N2 at or above Y2 and linear between; cells whose class is
not in the table keep the deck's n. A kernel recomputes each cell's n from its depth at the start of
every step (k_ndep, k_ndep_fv, k_ndep_dg2), so there is no lag. Under an ice cover the curve's n is
composed with the cover as above. FV2, NIT, sub-grid FV and the quadtree solvers stop with a message.

**DG2 eddy viscosity** (`visc wu [C3D [C2D]]`, default `wu 6 0`; DG2 only). The Wu
depth-scaled closure as written by Collecutt, Syme and Rogencamp (2020, Eq. 9):
`nu_t = sqrt((C2D lm^2 |S|)^2 + (C3D lm U*)^2)` with `U* = sqrt(g) n |U| / h^(1/6)` and mixing
length `lm = h`, held to dx/2 next to a dry or NoData cell or a shut face. After each corrector the element-average
momentum takes an explicit diffusion step with face viscosity the mean of h nu_t, capped at
`dx^2 / (8 dt)` so the step stays stable; faces with a dry side carry nothing, nor do shut faces: a breakline, weir
or road crest above both water levels, or a closed gate (no velocity gradient is taken across one). A face
such a crest or gate closes in part carries the share of the flux that its open depth is of the shallower
cell's: the higher water level over the crest, and at a gate no more than its opening. `lm` and the
velocity gradients beside it go from the open face's to the shut one's with that share. It adds the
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
the ground follow the DEM's CRS (a US-foot CRS such as EPSG:2266 works). The DEM's elevations are
in the unit `--z-unit ft|m` gives (`--fine-z-unit` for the fine DEM), else the one its band or its
vertical coordinate system names; when nothing names one, in feet in a foot CRS, with a warning, and
in metres otherwise. Each command prints the unit it took. The deck's `.culvert` file and the engine
stay in metres.

- `boann prep crest DEM OUT.tif --lines roads.geojson --fine LIDAR [--keep-open lines]
  [--bridges points] [--max-raise 16.4]`: crest burn. Each cell of 4 m (13 ft) or more that a road or rail line crosses
  is raised to the highest ground of a 2 m or finer DEM inside it (GDAL "max" at full
  resolution), never lowered, never by more than 5 m (16.4 ft), and never within 1.5 cells of a
  `--keep-open` line or a bridge point. A cell's average loses a 1-2 m embankment that the
  real ground holds a flood behind. The output's band names the DEM's elevation unit. Where both DEMs name
  what their heights are above and it differs (NAVD88, the ellipsoid ...), the fine heights are shifted from
  the one to the other. Cells PROJ knows no shift for, mostly as its geoid grid is not installed, are
  compared as they are, with a warning; a DEM that names no vertical datum is never shifted.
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
  `shape` is box or pipe in any case, box when left out; any other word is refused (a round culvert
  is a pipe; give an arch as a box of its span and rise). A pipe may have span or rise alone, its
  diameter; a box needs both, or `prep deck` and `prep check` refuse it (16.1.2). `prep culverts`
  fills a size that a `--known` culvert lacks with the guess, warns with its name, sets `surveyed`
  false and says so in its `note`. The names shape, barrels and the sizes are read in any case,
  except a "Shape" that holds the geometry's type (Polyline) (16.1.3).
- `boann prep deck CULVERTS.geojson OUT.culvert [--origin X0 Y0]`: that file as the deck's
  `culvertfile`, coordinates shifted by the deck's origin. A culvert the run would refuse stops it
  with the reason, and no file is written (16.1.1).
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
and `STEM.geojson` (one polygon per cell size). Every quadtree run writes it too. Where the map would
go over a file the deck names (the edited `STEM.asc` given back under its own name), it is written as
`STEM_run` instead, the log says so, and the file given stays as it is.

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
times the run already lands on). The level read is the highest water surface at the breach cells
and their four neighbours, so it sees the pool against the embankment before it overtops; a level
at the crest means "fail once overtopped".

Once rain or snowmelt starts to fall every cell is wet, and the film on a dry crest or abutment used
to start the breach. From then on only standing water counts (Boann 14.16.2). Neighbouring cells with
0.05 m of water or more, the surface of each above the bed of the other, make a body of water; it is
standing water where it is 0.3 m deep or covers 1000 m2 (and 5 cells), counted within 200 m of the
breach cells (5 cells if that is more). Its level is read where it reaches the breach cells or their
neighbours, whatever their bed. A body that covers 1000 m2 or is 1 m deep is also followed over the
sheet it runs onto, 0.01 m deep or more, at a level that never rises on the way, so shallow
overtopping of a wide crest is seen. The breach starts early in three cases: rain ponded 0.3 m deep in
a hollow at the breach; a pond of 1000 m2 or more, however shallow (0.05 m, such as a rutted crest
road holds in a heavy storm), or 1 m deep, within 200 m and joined to the breach by water 0.01 m
deep or more; and, for a trigger below the crest, rain ponded on the land side. It starts late, or
never where the water stays under these depths, in three:

- the water over the crest is under 0.01 m deep;
- the pool covers less than 1000 m2 (on cells over 14 m, less than 5 cells) and is under 0.3 m deep, or
  is under 1 m deep with less than 0.05 m over the crest;
- the flood beside the bank is under 0.3 m deep (1 m where no breach cell touches it) and runs down ground that drops more from cell to cell
  than the water is deep (0.25 m of water on 20 m cells: slopes over about 1.2 %). Each step then counts
  as a body of its own, however large the flood is.

List every cell higher than `invert_final_m` that the notch has to cut: the crest and the slopes on
both sides of it. Only listed cells are lowered, with no warning for one left out. Those on the river
side meet the pool itself, which avoids most late starts.
Look in `run.json`: it warns when a trigger never fired. For the third case use smaller cells, or a breach
without a trigger that starts at a set time.

The breach starts at the first check where the level has stood at or above `trigger_level_m` for
`trigger_duration_s` (resolved to `update_s`; a dip below resets the clock), then forms exactly as a fixed-start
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

## Automatic crests (`autocrest`; ACC, FV1, FV2, DG2 and sub-grid FV, Boann 17.1.0)

A breakline needs a line somebody drew. `autocrest` reads the crests from finer ground alone.
Off unless the deck names the DEM; without the word every result is bit for bit as before.

```
autocrest lidar1m.asc     # a DEM of finer cells than the model's, in its CRS, in metres
autocrest_rise 0.1        # the least rise that makes a crest, m (default 0.1)
```

For each face between two cells the run takes the **lowest pass**: of all the ways over the fine
ground from the lowest point of one cell to the lowest point of the other, inside those two cells,
the one whose highest point is lowest. Water cannot cross the face below it. Where the pass stands
more than `autocrest_rise` over the ground the solver already has there (the higher of the two
cells; on sub-grid FV the lowest sub-edge of the coarse face), the face gets it as a crest, and
from there on it is a breakline's crest. Where a drawn line gives the same face a crest, the higher
one holds.

- **What it is for.** A road or bank narrower than a cell is averaged away by the cell's mean
  ground (a 1 m fill is a quarter of its height in 4 m cells). On sub-grid FV a bank that runs
  through a coarse cell holds nothing back whatever its height, for the cell has one level: a 6 m
  bank with no opening across a 1.6 km valley on 2 m ground held everything where it lay on a face
  of the 8 m cells (r 4) and let 72 % of the pond through two cells along, or at r 8.
- **The DEM.** A whole number of its cells, 2 or more, must fit a model cell, edges on edges
  (resample it to the model's origin otherwise). For sub-grid FV the model cell is the coarse one,
  so the deck's own DEM can be named (`autocrest dem.asc`); 1 m lidar under a 2 m deck reads a thin
  berm at its full height.
- **Gaps stay open.** A low spot in the fill sets the pass, so a creek or a gap in the fill passes
  water as before. Steps go to the four neighbours, so a fill one fine cell wide at a slant holds.
- **Culverts.** Bare ground shows a road over a culvert, or a bridge's approach fill, as a dam.
  Give the culverts (`culvertfile`) and bridges, or cut the openings in the DEM named here;
  otherwise the crest shuts them.
- **Sub-grid FV keeps one level a cell.** The crest stands on a face, so the cell a fill cuts
  still has the same water on both sides of it, and the map can show a strip up to a cell wide
  behind a fill that held. Cells near the fill's own width hold best: of a 1.2 m pool behind a
  1 m fill at a slant, 590 m3 in a closed box, none got past the cells the fill cuts at r 2 in
  20 min, 0.7 % at r 4 and 3 % at r 8; a 6 m bank on 8 m and 16 m cells let none past.
- **Checks** (`tests/test_boann_autocrest.py`, `tests/test_boann_autocrest_valley.py`): a slanted
  fill 1 m wide and 2 m high that 4 m cells average away holds a 1.2 m pool on ACC, FV1, FV2 and
  DG2 (572 m3 crossed without, none with) and on sub-grid FV, and a gap in it lets the pool
  through; on a valley a bank inside one coarse cell holds all of the pond at r 4 and r 8, and a
  1 m berm read on 1 m ground holds where the deck's 2 m ground lets it over. On 1.6 km valleys a
  bank at 45 degrees held all of it too, and winding channels 17 m and 8 m wide, in bank and over
  it, kept their peak depths (to the last digit at r 4, within 4 cm at r 8).
- **Not on** NIT, the quadtree ACC or the quadtree FV1: they stop on the word. NIT's own
  hidden-barrier scan (`nitcrests`) is a different rule and does not hold a thin fill at a slant.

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
breakline_weir_c 1.35           # optional: C of the lines that give no weir_c (default 1.7046)
```

- **Snapping.** The line becomes a staircase of cell edges from corner to corner (the walk the
  flow lines use), so it is watertight at any angle.
- **Crest of a face**, in this order: z on the line's vertices (GeoJSON `[x, y, z]`), a `crest_z`
  property, or the `breaklinedem`: points every quarter cell along the line each take the highest
  ground across a `breakline_width` transect (a line drawn a few metres off the crest still finds
  the top), and a face takes the LOWEST of its points, so a gap in the fill wider than the point
  spacing (a bridge opening, a low spot) stays open. Where two lines share a face the higher crest
  wins. A face whose crest is not above both cells changes nothing and is dropped. A line may run
  past the grid's edge or along its border: its crest out there does not touch the faces on the
  grid. A line that comes back along itself after a ring, or whose end laps its start, has the crest
  read there on both passes. Where the `breaklinedem` has no height (NoData) the crest read before the
  gap, in the direction the line is drawn, carries on along the line, and the faces before the first
  crest read are open at ground level; `run.json` warns with the count and place of both, and when a
  line has no crest at all.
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
- **Weir coefficient (14.17.0).** A `weir_c` property on a feature, or `breakline_weir_c` for every
  line without one, replaces 1.7046 (the 1.705 above) in the cap: metric, 0.5 to 2.3. A rough 6 m
  levee passes about 1.35 at 0.35 m of head. Set it where the cells are wider than the embankment;
  on finer cells the terrain already holds part of the bank. A value above 2.3 (US customary road
  weirs) stops, one above 1.7046 warns. Where two lines share a face the higher crest keeps its own.
  ACC, FV1, FV2, DG2 and sub-grid FV run it; `boann mesh` and the quadtree engines stop. On the FV
  family the upstream cell then keeps the full water pressure where the cap binds
  (`mf_crest_push`), so any value but exactly 1.7046 also moves the pool up about 2 cm (1 m2/s over
  a 1 m crest, 2 m cells). H is the water level, not the energy level, so a river along a levee does
  not raise the flow over it as it does over a `weir` in the structurefile.
- **With a breach** (`breachfile`; ACC, FV1, FV2, DG2, `accq`, `fvq`). A crest face on an edge of a
  breach cell falls with the notch: it never stands above the notch reached so far at that cell (the
  lower of the two where both its cells are breach cells). Before the breach starts, and where the
  notch stays above the crest, the line holds. Only faces on an edge of a listed cell are cut, so list
  the cells beside the line; `run.json` warns when the breach touches no line and one within 3 cells
  of it stands above the finished notch, and when a second line (the other shoulder of a road) stands
  above it within 3 cells in front of the faces it opens, unless the breach cuts that line too and
  more than half as many separate ways lead through both lines as faces open in the first. A line that
  ends close to the notch, or high ground there, is not weighed, nor is a second line of the
  `structurefile`. Faces of a weir, road or gate (`structurefile`) are never cut, and `run.json` warns when they stand in the notch. The run record's `breaklines.breach` holds the
  number of faces cut and the lowest crest. Before, the bed fell and the crest stayed, so the breach
  stayed shut (tests/test_boann_breach_breakline.py).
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
- TOML: `[sources] breaklines` and `breakline_dem`; `breakline_width` and `breakline_weir_c`
  go in `[solver]`.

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
| `gate` | `sill` (or the face bed), `opening` (m, or [[hours, m], ...]; two entries at one time are a sudden step, in the order written), `cc` / `cs` (0.61), `width` | the sill weir while H <= a; above it the smaller of the weir and the gate: free Cc a sqrt(2gH)/sqrt(1+Cc a/H), submerged Cs a sqrt(2g(H-Hd)), blended over 5 % of a |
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
- **Crest of a weir or road.** As for breaklines; with neither z, `crest_z` nor a `breaklinedem`, the
  model DEM's own ground. A `breaklinedem` the crest comes from is checked as for breaklines (one
  that misses the grid, or reads as feet, stops). Where it has no height between two places where it
  has, the crest runs straight from the one to the other, but stands no higher above the model ground along
  the line than it does at the two. A road at grade between two levees the lidar was clipped to stays at
  grade if the lidar reaches the foot of each: clipped to the top, what the model DEM lacks of the levee's
  height is carried across the plain as a wall. A level levee stays level if the model DEM shows it as well
  in the gap as beside it; where it shows it lower the crest is lower too. A level crest over a low spot
  needs heights of its own. A gap of one or two faces, or a line that ends one face past the last crest
  read, has the crest next to it, with a warning when that is over 0.3 m more than the ground gives. A gap
  narrower than a face (a coarse one on NIT and sub-grid FV) is not noticed: the face has the lowest crest
  read on it, the bank's where the lidar has none over a stream, and a road at grade there is a dam. Where
  the line runs on further past the last crest read it is at the model ground. Both warn when a face
  is more than one face from a crest read (`structure_warnings` in the run's stats, and run.json). A
  line with no readable crest at all stops, and so does a `crest_z` or `sill` that is used and is not
  a finite number (in a gate a `crest_z` of NaN counts as not given).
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

## Memory of a sub-grid FV run on a large fine grid (Boann 17.1.1)

Sub-grid FV steps on the coarse cells but keeps the deck's fine grid, so its memory goes by the
fine cells. From 17.1.1, at grouping 4 in single precision, count about **56 bytes per fine cell
plus 0.15 GB at the peak**, which comes while the peak grids are written at the end of the run:
about 8 GB for 144 million 2 m cells. 17.1.0 took 138 bytes per fine cell there and 148 in
run.json's step after it, about 21 GB for the same grid.

| bytes per fine cell | 17.1.0 | 17.1.1 |
|---|---|---|
| reading the deck | 48 | 50 |
| building the engine | 117 | 48 |
| stepping, with `.mass` rows and `.wd` grids | 100 | 42 to 46 |
| writing the peak grids | 138 | 62 |
| run.json's step after the run, `--outputs none` | 148 | 14 |

Measured as the process's memory over what it held at the start, through `boann run --outputs
none` on the CPU build: 17.1.0 on 6 million fine cells, 17.1.1 on 24 million (on 6 million its
peak is 80, since about 0.15 GB of it does not grow with the grid). A GPU that shares the
computer's memory (an Intel Arc, an Apple GPU) holds the same grids, not copies of them; that was
not measured.

No result moves: every file a run writes is the same byte for byte
(`tests/test_boann_subfv_memory.py`). What was done is in `version.py`'s note. With a GeoTIFF,
NetCDF or GeoJSON product asked for, the step after the run still holds every result grid it
makes them from (8 bytes per fine cell each), so on a grid this size run with `--outputs none`.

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
  Where the DEM has no data, or ends short of a whole coarse cell, the cell holds no water and takes
  no rain on that part of it.
- **Faces.** Each of a face's r sub-edges has a sill, the higher of the two pixels across it. The
  face level is the higher cell level, lowered on a slope by half the upstream cell's mean-bed fall
  (`facerule slope`, default; `facerule subedge` = no drop; the mean is of the cell's pixels inside
  the DEM). Conveyance is the sum over the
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
- **Rain** falls on a coarse cell's valid fine cells only (Boann 16.1.6). Before, a coarse cell
  that is partly no-data, or partly past the grid's edge where the grid is not a multiple of
  `subgrid`, took rain over its whole area: 19 % too much on a round 48-cell-wide watershed at
  r 4, with the mass balance at 0 %. A grid of whole coarse cells is unchanged.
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
  fine DEM. Fine ground past the coarse grid's edge stays dry (Boann 16.1.6; before, `bilinear`
  and `costgrow` ran the edge cells' level over it as far as the fine DEM went). Checked against FV1 at the fine cell (CSI at 0.1 ft): NIT Soukup ravine 16 m 0.577 ->
  0.598, 32 m 0.378 -> 0.385; Absaraka 30 / 60 / 90 m 0.728 / 0.683 / 0.689 -> 0.732 / 0.691 /
  0.701 (`costgrow` 0.593 at Soukup 16 m, but lower than `.max` on Absaraka, which over-wets).
  Plain ACC on block-mean DEMs, blocky coarse depth -> `boann downscale`: Absaraka 30 m 0.531 ->
  0.537, 90 m 0.441 -> 0.465; Soukup 16 m 0.476 -> 0.501, 32 m 0.390 -> 0.428; depth RMSE 20-30 %
  lower. A small gain: the coarse run's cell size matters far more (NIT at 30 m 0.73 against ACC
  at 30 m 0.54 on Absaraka), and NIT's `.max` is already drawn on the fine terrain.
- **Time step** `alpha dx / max(sqrt(g h) + |u|)`, alpha = min(cfl, 0.7), also held by each wet face's
  storage. The full step is held through events, which only stop it on the way (15.0.0; see "Deep
  water and the wave limit" under the ACC engine). The step's inflow counts as available water, so a
  breach cell's depth does not depend on cfl. Not for in-terrain breaches (`breachfile` is refused).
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
`inittm_depth` over that pixel, 1 mm by default since Boann 16.2.1; it was 0, so rain made every
pixel arrive at the first wet step); velocity and time of peak of the coarse cell. `nitcoarse` also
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

## FV2 in one stage (`--solver fv2h`, Boann 16.2.0)

FV2 makes two sweeps of the grid a step (SSP-RK2). `fv2h` makes one: each cell's own state is taken half a
step ahead with its limited slopes, the bed and the friction (MUSCL-Hancock), and one set of HLLC fluxes
between those states makes the whole step. The reconstruction, the time step, the walls, the edges and the
crest, bridge, structure and culvert rules are FV2's; the update is FV1's, one kernel's text (a test guards
the copy). It takes FV2's decks and options and writes its files, and stops on what FV2 stops on (`visc`,
`ndepth`). `fv2` itself is unchanged.

- **Speed.** 1.38 times FV2 on the Intel Arc 140T (two dam-break floods of 5 hours on 10 m cells; FV1 is 1.9 times).
- **Accuracy.** Two North Dakota dam breaks on 10 m cells against DG2 on 5 m: the flooded areas overlap by
  0.955 and 0.969, FV2's by 0.954 and 0.969. On the same cells `fv2h` and FV2 overlap by 0.998 and 0.999.
- **Where no half step is taken**, so that part of the step is first order in time: films under 0.01 mm, the
  cells beside a crest, structure or bridge face (the slopes across one are no flow), and a cell that takes in
  water from a point source or culvert, with its four neighbours. With a half step there the source cell stood
  a third too deep, by the length of the step.
- **Edges.** FREE edges and water levels (HFIX, HVAR) follow FV2's rules of 16.1.9: the outflow floor stops at the
  wave speed, a cell under a level takes no FREE edge's slope, and water comes in through a level no faster than
  its own waves; from 17.0.1 a level above the conjugate depth comes in against a supercritical outflow. One rule is FV1's: a point inflow on a FREE edge whose ground falls outward shortens the step, so
  it makes no water there.
- **A sudden inflow on dry ground** (full rate from the first moment) peaks 4 to 9 % above FV2 in the source cell
  and its neighbours, in the first few steps only. One that rises over some seconds does not.
- **A small inflow into deep water** in single precision is rounded away less than by the other finite-volume
  solvers (3 m3/s on a lake 70 m deep, 90 m cells: a tenth lost, FV2 98 %), but a smaller one still is.
- The slopes are those of the step's start. Taken again from the half-time state the scheme is unstable above
  a Courant number of 0.35.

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
  times each cell's share under `losses`. A flat closed box matches ACC within 1e-6 m. Only
  sub-grid FV stops with a message on a rainfall deck.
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
  stores each face's four bed terms, with its normal-momentum flux added, in the face buffer `fs` (the last free Metal slot), so
  `k_cont_dg2` never reads a neighbour's state while the neighbours are being updated. Manning
  friction acts inside each SSP-RK2 stage, piecewise planar (as FV2). An inflow-fed sheet on 2 %
  and 30 % planes sits within 0.45 % of normal depth with the default limiter (was −45 % to
  +266 %); without the limiter the 5 and 10 m cases hold too, while 1 m cells and 50 mm sheets hit
  unlimited DG2's float32 slope noise, as before.
- `dt = min(initial_tstep, cfl · dx / max_cell(|u|+c, |v|+c))`, `cfl` capped at 0.45 (the 2-D
  explicit stability limit), computed on the GPU every step. That is the speed of the water already
  there. Where a point source would more than double the depth of its cell in the step, the wave
  speed of the depth it reaches counts too (`mf_src_dt`; FV2 and DG2 from 15.0.1, FV1, `fvq` and
  sub-grid FV from 16.0.2): the first step of an inflow on dry ground used to be `initial_tstep`
  long whatever the inflow. The peak in the source cell was then too high (22 m for 5.3 m on FV1 in
  `test_boann_first_step.py`'s case at `initial_tstep` 10), and the depth clip could make water: on
  FV2 and DG2 with any large sudden inflow, on FV1 and `fvq` less, and most where it then fell at
  once. Where the source cell is on a FREE edge whose ground falls outward, FV1, `fv2h` and `fvq` count the
  outflow speed too, also after the inflow stops (several times the steps on a steep edge); FV2 needs
  no such step from 16.1.9 where one side is open and the ground falls straight to it, as its outflow
  floor there stops at the wave speed; in a corner between two open sides, or where the ground also
  falls along the edge, it can still make some water at a large `initial_tstep` (the mass error shows
  it): keep the inflow well inside, or `initial_tstep` at 0.5 s or less. On DG2 keep a point
  inflow a cell or more inside such an edge, or it can make water there. A water level (HFIX / HVAR)
  lets water in no faster than its own waves (FV1 and DG2 from 16.1.7, FV2 from 16.1.9, `fv2h`; see
  the water-level edge below).
  Sub-grid FV
  takes the rule by volume, on the wet part of the cell, and for the largest inflow in the step
  (`mf_src_dt_sub`, `mf_series_max`); while its source cell is still dry it takes short steps from
  up to `initial_tstep` before the inflow starts. A peak shorter than its step can still be missed
  (the run warns). On steep ground its later
  steps can still be coarse: on a 20 % slope under 40 and 80 m cells (r = 4 and 8) peaks well below
  the source were 0.8 and 1.6 m off; `cfl` 0.2 or `initial_tstep` 1 brought both within 0.4 m.
  FREE edges let water out only, and
  (14.0.0) the ground and the water go on past them: the edge face is solved like an interior face
  against a ghost one cell out whose bed keeps the bed's fall to the edge and whose surface falls
  by that or by the surface's own fall into the edge cell, whichever is more; the edge cell keeps
  its inward bed slope; the Manning outflow floor's slope is capped by the bed fall (on the
  surface fall alone it fed itself and backed a river up from the edge, 2.6-4.7 m over a 1.42 m
  normal depth). A river leaves at its normal depth on every edge and cell size
  (`test_boann_free_edge.py`). Closed edges are reflective walls.
  A water-level edge (HFIX / HVAR) is a ghost cell at the level that takes the edge cell's
  Riemann invariant. In FV1 and DG2 (16.1.7), FV2 (16.1.9) and `fv2h` water comes in through it no faster than the level's
  own waves, which is critical flow at the level's depth: with the edge cell's speed alone a level
  along the side of a slope that drains out of an open edge let in more at every step, without end
  (a river held at its level along its side on a 0.2 % slope: 5.6 times its flow in FV1), and onto
  dry flat ground it let in 1.35 (FV1) to 1.6 (DG2) times the critical flow at first. So a dry basin
  now fills later than in 16.1.4 (a flat one behind a 1 m level is half full 12 to 25 % later), to
  the same level, and the stage of a supercritical flood wave lets in too little water (16 to 38 %
  short for a dam-break wave's stage, in FV2 12 to 55 %): give such a wave as a discharge
  (`test_boann_water_level.py`). Water that runs out faster than its own waves takes no notice of a
  level below its conjugate depth, the depth a hydraulic jump would throw it up to. A level above that
  comes in against it (from 17.0.1; before, it was ignored however high it stood: a tide that rose to
  1.7 m never came in against a river 0.12 m deep at 1.7 m/s).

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
