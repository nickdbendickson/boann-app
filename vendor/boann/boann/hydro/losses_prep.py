"""`boann losses`: loss grids for a rain-on-grid run (losses.py) from land cover and soils grids.

    boann losses cn --landcover nlcd.asc --hsg hsg.asc --out cn.asc [--table cn.csv] [--drained]
    boann losses greenampt --texture tex.asc --out ga [--saturation 0.0]

The inputs are ASCII grids on the DEM's grid (resample them to it first, nearest neighbour); the
outputs are ASCII grids on the same grid, for the deck words cnfile / ga_ksfile / ga_psifile /
ga_dthetafile.

Curve number: an NLCD land-cover class and a hydrologic soil group per cell (1-4 = A-D;
5-7 = A/D, B/D, C/D, which take D, the undrained condition, unless --drained). The default table
gives each NLCD class the TR-55 cover type that most nearly describes it (USDA SCS 1986, Technical
Release 55, "Urban Hydrology for Small Watersheds", Tables 2-2a to 2-2c); the cover chosen is in
the table below. That choice is an assumption, so a run should check it against the site; --table
replaces it with the user's own (a CSV: class,A,B,C,D). Cells with no class, no group or a class
not in the table are written as no-data, and the deck's single `cn` value fills them.

Green-Ampt: a USDA texture class per cell (1-11 in the order of TEXTURES below) and the Rawls,
Brakensiek and Miller (1983) Table 1 mean values (reprinted in Chow, Maidment and Mays 1988, Table
4.3.1): Ks (mm/h), wetting-front suction (mm) and moisture deficit = effective porosity x (1 -
initial effective saturation) (Chow et al. 1988 Eq. 4.3.13). Writes <out>_ks.asc, <out>_psi.asc,
<out>_dtheta.asc.
"""
import argparse
import csv
import os
import sys

import numpy as np

from . import deckio as dio

NODATA = -9999.0

# NLCD class: (TR-55 cover type used, CN for HSG A, B, C, D)
NLCD_CN = {
    11: ("open water (no TR-55 row; all rain runs off)", 100, 100, 100, 100),
    12: ("perennial ice / snow (no TR-55 row; all rain runs off)", 100, 100, 100, 100),
    21: ("open space, good condition (grass cover > 75%), Table 2-2a", 39, 61, 74, 80),
    22: ("residential, 1-acre lots (20% impervious), Table 2-2a", 51, 68, 79, 84),
    23: ("residential, 1/4-acre lots (38% impervious), Table 2-2a", 61, 75, 83, 87),
    24: ("commercial and business (85% impervious), Table 2-2a", 89, 92, 94, 95),
    31: ("newly graded areas (pervious only), Table 2-2a", 77, 86, 91, 94),
    41: ("woods, good condition, Table 2-2c", 30, 55, 70, 77),
    42: ("woods, good condition, Table 2-2c", 30, 55, 70, 77),
    43: ("woods, good condition, Table 2-2c", 30, 55, 70, 77),
    52: ("brush, good condition, Table 2-2c", 30, 48, 65, 73),
    71: ("pasture, grassland or range, good condition, Table 2-2c", 39, 61, 74, 80),
    81: ("meadow, continuous grass mowed for hay, Table 2-2c", 30, 58, 71, 78),
    82: ("row crops, straight row, good condition, Table 2-2b", 67, 78, 85, 89),
    90: ("woody wetland (no TR-55 row; treated as near-saturated)", 98, 98, 98, 98),
    95: ("emergent herbaceous wetland (no TR-55 row; treated as near-saturated)", 98, 98, 98, 98),
}

# USDA texture: (Ks cm/h, suction cm, total porosity, effective porosity), Rawls et al. 1983 Table 1
TEXTURES = (
    ("sand", 11.78, 4.95, 0.437, 0.417),
    ("loamy sand", 2.99, 6.13, 0.437, 0.401),
    ("sandy loam", 1.09, 11.01, 0.453, 0.412),
    ("loam", 0.34, 8.89, 0.463, 0.434),
    ("silt loam", 0.65, 16.68, 0.501, 0.486),
    ("sandy clay loam", 0.15, 21.85, 0.398, 0.330),
    ("clay loam", 0.10, 20.88, 0.464, 0.309),
    ("silty clay loam", 0.10, 27.30, 0.471, 0.432),
    ("sandy clay", 0.06, 23.90, 0.430, 0.321),
    ("silty clay", 0.05, 29.22, 0.479, 0.423),
    ("clay", 0.03, 31.63, 0.475, 0.385),
)


def _read(path, shape=None):
    a, xll, yll, dx, nod = dio._load(os.path.basename(path), dio._read_asc, path, shape)
    a = np.asarray(a, np.float64)
    good = np.isfinite(a) & ~np.isclose(a, nod, atol=1e-4)
    return np.where(good, a, np.nan), (xll, yll, dx)


def _write(path, a, geo, fmt):
    xll, yll, dx = geo
    dio._write_asc(path, np.where(np.isfinite(a), a, NODATA), xll, yll, dx, fmt=fmt)


def read_table(path):
    """{class: (A, B, C, D)} from a CSV with a header class,A,B,C,D."""
    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            k = {c.strip().lower(): v for c, v in row.items() if c}
            out[int(float(k["class"]))] = tuple(float(k[g]) for g in ("a", "b", "c", "d"))
    return out


def curve_numbers(landcover, hsg, table=None, drained=False):
    """CN per cell (NaN where there is no answer) from NLCD classes and soil groups 1-7."""
    tab = table if table is not None else {k: v[1:] for k, v in NLCD_CN.items()}
    lc = np.asarray(landcover, np.float64)
    g = np.asarray(hsg, np.float64)
    gi = np.where(np.isfinite(g), np.round(g), 0).astype(int)
    if drained:
        gi = np.where(gi >= 5, gi - 4, gi)          # A/D -> A, B/D -> B, C/D -> C
    else:
        gi = np.where(gi >= 5, 4, gi)               # dual groups take D (undrained)
    out = np.full(lc.shape, np.nan)
    ok_g = (gi >= 1) & (gi <= 4)
    lci = np.where(np.isfinite(lc), np.round(lc), -1).astype(int)
    for cls, cns in tab.items():
        m = (lci == cls) & ok_g
        if m.any():
            out[m] = np.asarray(cns, np.float64)[gi[m] - 1]
    return out


def green_ampt(texture, saturation=0.0):
    """(Ks mm/h, suction mm, dtheta) per cell (NaN where there is no class) from texture 1-11."""
    if not 0.0 <= saturation <= 1.0:
        raise ValueError("the initial effective saturation must be in [0, 1]")
    t = np.asarray(texture, np.float64)
    ti = np.where(np.isfinite(t), np.round(t), 0).astype(int)
    ks = np.full(t.shape, np.nan)
    psi = np.full(t.shape, np.nan)
    dth = np.full(t.shape, np.nan)
    for k, (_n, k_cmh, psi_cm, _por, eff) in enumerate(TEXTURES, start=1):
        m = ti == k
        ks[m] = k_cmh * 10.0
        psi[m] = psi_cm * 10.0
        dth[m] = eff * (1.0 - saturation)
    return ks, psi, dth


def main(argv=None):
    p = argparse.ArgumentParser(prog="boann losses", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="what")
    c = sub.add_parser("cn", help="a curve-number grid from NLCD land cover and soil groups")
    c.add_argument("--landcover", required=True, help="NLCD class grid (ASCII, on the DEM grid)")
    c.add_argument("--hsg", required=True, help="hydrologic soil group grid: 1-4 = A-D, "
                   "5-7 = A/D, B/D, C/D")
    c.add_argument("--out", required=True, help="the CN grid to write (deck word cnfile)")
    c.add_argument("--table", help="CSV class,A,B,C,D replacing the TR-55 table")
    c.add_argument("--drained", action="store_true", help="dual groups take their drained group")
    g = sub.add_parser("greenampt", help="Green-Ampt grids from a soil texture grid")
    g.add_argument("--texture", required=True, help="texture grid, 1-11: " + ", ".join(
        "{} {}".format(k, t[0]) for k, t in enumerate(TEXTURES, start=1)))
    g.add_argument("--out", required=True, help="prefix: writes PREFIX_ks/_psi/_dtheta.asc")
    g.add_argument("--saturation", type=float, default=0.0,
                   help="initial effective saturation, 0 (dry) to 1 (default 0)")
    sub.add_parser("table", help="print the land cover -> curve number table")
    a = p.parse_args(argv)
    if a.what == "table":
        print("NLCD  A   B   C   D   TR-55 cover type used")
        for k, v in NLCD_CN.items():
            print("{:<4}  {:<3} {:<3} {:<3} {:<3} {}".format(k, *v[1:], v[0]))
        return 0
    try:
        if a.what == "cn":
            lc, geo = _read(a.landcover)
            hsg, _ = _read(a.hsg, lc.shape)
            tab = read_table(a.table) if a.table else None
            cn = curve_numbers(lc, hsg, tab, a.drained)
            _write(a.out, cn, geo, "%.1f")
            n = int(np.isfinite(cn).sum())
            print("wrote {}: {} of {} cells (the rest no-data: the deck's cn fills them); "
                  "mean CN {:.1f}".format(a.out, n, cn.size, float(np.nanmean(cn)) if n else 0.0))
            return 0
        if a.what == "greenampt":
            tex, geo = _read(a.texture)
            ks, psi, dth = green_ampt(tex, a.saturation)
            for name, arr, fmt in (("ks", ks, "%.3f"), ("psi", psi, "%.2f"),
                                   ("dtheta", dth, "%.4f")):
                _write("{}_{}.asc".format(a.out, name), arr, geo, fmt)
            print("wrote {0}_ks.asc, {0}_psi.asc, {0}_dtheta.asc: {1} of {2} cells".format(
                a.out, int(np.isfinite(ks).sum()), ks.size))
            return 0
    except (OSError, ValueError, KeyError, dio.EngineError) as e:
        print("ERROR: {}".format(e), file=sys.stderr)
        return 2
    p.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
