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
| `engine_fv.py`, `engine_fv2.py`, `engine_dg2.py`, `engine_subfv.py`, `engine_nit.py` | The FV1/FV2/DG2, sub-grid FV and NIT drivers: the same deck and result files. |
| `culvert.py`, `culvert_cases.py` | Culverts for the ACC, NIT and FV1 engines: the culvert file reader, HDS-5 rating tables, the patches a culvert draws from and feeds, and the test decks (flat channel, closed box, valley with a road fill). See the culverts section below. |
| `losses.py`, `losses_prep.py` | Rainfall losses for rain on the grid (SCS curve number, Green-Ampt) on ACC, NIT and FV1, and `boann losses`, which writes their grids from land cover and soils. See the rainfall losses section below. |
| `case_template.py` | `boann init`: a commented starting TOML case with the recommended settings (everyday = ACC on 4 m cells, final = FV1 on 4 m cells for a result you sign, screen = ACC on 10 m cells). |
| `tomldeck.py` | The TOML case file: tables `[domain]`, `[time]`, `[sources]`, `[output]`, `[solver]` (see its docstring), translated to a `.par` deck and run as one. |
| `bc9.py` | The boundary loader (edges, points, series, gauges, breach notch), written fresh from the Boann 9 spec. |
| `cases.py` | Synthetic valley decks for the tests and the speed test. |
| `bench.py` | The speed test (GPU, CPU build, and another program with `--ref-exe`), with `--profile`. |
| `cli.py`, `boann.py`, `version.py` | The standalone command line, its launcher, and Boann's own version number. |

Nothing to install on a Mac: Metal compiles the kernel source at run time, and the framework is
called with `ctypes` (no PyObjC, no Xcode). It needs a Mac with a Metal GPU (Apple silicon; no
float atomics are used, so the paravirtual GPU of a macOS virtual machine works too). The CPU build needs a C++ compiler that can link (`$CXX`, then `c++`, `clang++` or
`g++`; each is smoke-tested, so a broken `c++` on PATH falls through to `g++`); it is compiled once into `~/Library/Caches/DamSafety/metalflood` (macOS) or
`~/.cache/DamSafety/metalflood`.

## Run it

**As a program of its own (Runner 3.62.0, Boann 1.0.0)** - no QGIS, only Python 3 and numpy:

```
python3 boann.py run DECK.par [--solver acc|fv|fv2|dg2|subfv|nit] [--backend auto|metal|cpu]
                              [--no-limiter] [--progress] [--quiet] [--stats-json stats.json]
                              [--profile]
python3 boann.py run CASE.toml [--solver ...] [--backend ...]   # a TOML case (Boann 10.1.0)
python3 boann.py convert CASE.toml [-o DECK.par]                # the .par a TOML case runs as
python3 boann.py init [CASE.toml] [--preset everyday|final|screen]   # a commented starting case (Boann 10.13.0)
python3 boann.py check        # the device a run would use here
python3 boann.py solvers      # the solvers and the Runner engine words that pick each
python3 boann.py version      # Boann's version (version.py) and each solver's
```

`boann.py` loads this folder as a package named `boann`; nothing here imports from outside it
(`cli.py`, `tests/test_boann_cli.py`). The sub-grid-channel solver (`sgc`) was retired in Boann
8.8.0; `--solver sgc` now stops with a pointer to the sub-grid local-inertial solver. Boann's version is recorded in the Runner's `run_manifest.json`
as `software.boann`.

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

Case keys: `crs` (`EPSG:26914`, `26914`, WKT, or a path to a .prj; without it a `.prj` beside the
DEM is used), `outputs` (`tif`, `csv`, `geojson`, `nc`, `all` or `none`; default
`tif csv geojson`), `extent_depths`, `arrival_bands`. `--outputs` on the command line overrides
`outputs`. The GeoJSON polygons are traced cell by cell (cells that touch only at a corner are
separate polygons; every ring is simple) in the case's own coordinates, named in the file's `crs`
member. The NetCDF names its CRS with WKT, built in for WGS 84 / NAD83 geographic and their UTM
zones, or taken from the `crs` key's WKT or .prj.

## Units and the coordinate system (Boann 12.5.0)

Boann computes in SI and reads every number of a case as SI: the DEM's cell size and heights in
metres, depths in metres, flows in m3/s (a `.bdy` series in m2/s, per metre of width), Manning's
n in s/m^(1/3), times in seconds in the deck and hours in the arrival grids. Its GeoTIFFs name
their unit (`m`, `m/s`, `m2/s`, `h`).

`boann run` therefore stops before the solver starts when the case's coordinate system is in
feet (a State Plane system in feet, for example EPSG:2265) or in degrees (EPSG:4326, EPSG:4269):
such a grid would run and give a wrong flood, a 10 ft cell read as 10 m. Reproject the DEM to a
metre system first (`gdalwarp -t_srs EPSG:26914 -tr 10 10 in.tif out.tif`) and convert heights in
feet to metres. The unit is read from the WKT (the `crs` key or the `.prj` beside the DEM), or,
for a bare EPSG code, from the EPSG registry's list of projected codes that are not in metres
and of geographic codes (`crs_units.py`). A case with no `crs` and no `.prj` cannot be judged
and runs with the "no coordinate system" warning; a height in feet in a metre system is not
detected either, so check the DEM's vertical unit yourself.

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
  any number of cores. On a GPU the totals use fixed-point atomics.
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

## Culverts (`culvertfile`; ACC Boann 10.6.0, NIT and FV1 10.7.0)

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
  CPU build; `tools/boann_culvert_gpu_check.py` does that on a GPU computer), FV2, DG2 and
  sub-grid FV (they stop with a message on a culvert deck), momentum at the outlet.
- **Blockage scenario (Boann 10.12.0; ACC, NIT, FV1; off by default).** After De Vos et al.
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
- **Checked** (`DamSafety_Runner/tests/test_boann_culvert.py`): table vs direct solve; reader
  errors; a closed box split by a wall levels both sides with exact mass and stays still at rest
  (float64 and float32); an empty culvert file is bit for bit no file; the flat channel holds the
  HDS-5 headwater within 3 cm at 1 m cells (float32 within 5 mm of float64).

## Rainfall losses (`losses`; ACC, NIT and FV1, Boann 11.2.0; run-on, frozen ground, snowmelt, recovery 13.3.0)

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
  velocity, NIT lowers the coarse level through its volume table) and books it, so the mass check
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

## Bridges (`bridgefile`; ACC 10.8.0, NIT and FV1 10.11.0)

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
- **Not yet.** FV2, DG2 and sub-grid FV (they stop with a message on a bridge deck), blockage.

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
FV1's answer bit for bit (test_boann_fvq.py, gate G0). Culverts run (Boann 12.4.0, below). Not on
the quadtree yet (refused with a message): bridges, rainfall losses, water-level edges, an
in-terrain breach, restart files. It runs on Metal, OpenCL or the CPU build, like FV1.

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
use `fvq` or FV1 for those. Culverts and bridges run (Boann 12.4.0, below). Not on the quadtree
ACC yet (refused with a message): rainfall losses, an in-terrain breach; no restart files or tracker products.
CPU (float64, the reference), Metal and OpenCL (float32).

## Culverts and bridges on the quadtree (`culvertfile`: `fvq` and `accq`; `bridgefile`: `accq`; Boann 12.4.0)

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
itself rings on that 14 m2/s inflow). FV1 bridges stay on the uniform FV1 for now.

## Breaklines (`breaklinefile`; ACC and FV1, Boann 11.1.0)

A model cell holds the mean ground under it, so a road, rail, levee or dam crest narrower than a
cell is averaged away and a flood sheets across a fill the real ground holds it behind (the
Absaraka / Casselton gap). A breakline puts the crest on the cell EDGES: each face the line runs
along gets a crest elevation, and water crosses it only above the crest. The cells keep their own
ground, so storage does not change. This is phase Q1 of the quadtree design; it needs no quadtree.

```
breaklinefile fills.geojson     # LineString / MultiLineString features, or text lines name x1 y1 x2 y2 ...
breaklinedem lidar1m.asc        # optional: where crests come from when the lines carry no z
breakline_width 6               # m: the transect across the line searched for the top (default 6)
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
- **Other engines.** FV2, DG2, sub-grid FV and NIT stop with a message on a breakline deck.
- **Tests** (tests/test_boann_breakline.py): watertight diagonal; still water held, lake at rest
  above a crest, levelling over it (ACC, float32 ACC, FV1); a crest below ground is bit for bit no
  file; crest from a fine DEM with a gap; gate G5: a 1 m road fill (4 m top, 1:3 sides) in a
  1000 m channel on a 10 m grid holds the pool within 5 cm of the 1 m grid (ACC 0-5 cm, flood at
  x = 700 m on time; FV1 3-4 cm, 21 % early, which the cap does not change), where the 10 m grid without the line drains it
  half a metre too low.
- TOML: `[sources] breaklines` and `breakline_dem`; `breakline_width` goes in `[solver]`.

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
- **Time step** `alpha dx / max(sqrt(g h) + |u|)`, alpha = min(cfl, 0.7), also held by each wet
  face's storage; the step's inflow counts as available water, so a breach cell's depth does not
  depend on cfl. Not for in-terrain breaches (`breachfile` is refused).
- One kernel source (`kernels_nit.metal`) runs float32 on the Apple GPU and float64 on the CPU
  (`cpu_kernels_nit.cpp`; `cpu_kernels_nit_f32.cpp` is the float32 CPU build the tests compare).
  Reductions run row by row, so the CPU build equals one core bit for bit at any thread count.

| File | What it is |
|---|---|
| `nit_tables.py` | Volume tables, face sills and crests from the fine DEM; the opt-in conveyance ladders (13.1.0). |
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
  explicit stability limit), computed on the GPU every step. FREE edges are transmissive; closed
  edges are reflective walls.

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
