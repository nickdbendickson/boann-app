"""`boann ensemble`: run one case many times with some inputs changed, and map the spread.

    python3 boann.py ensemble CASE.par|CASE.toml --vary nscale=0.8,1,1.2 --vary qscale=0.75,1,1.25 \\
                              [--members members.csv] [--solver fv] [--out ensemble]

Each member is the case with some keys replaced: any case key (fpfric, sim_time, ...), or
* nscale: every Manning n (fpfric and the manningfile grid) times this factor,
* qscale: every point inflow series (QVAR in the .bci) times this factor.
--vary lists make every combination; a members CSV (a header of keys, one member per row, an
optional `name` column) gives the members directly.

Each member runs in <out>/<name>/ (its own case file, the inputs read from the case's folder).
Then, over the members (equal weights), on the case's grid:
* <out>/ensemble_prob_<d>m.tif: the share of members whose peak depth reaches d, for each d of
  --depths (default 0.001 0.3 0.6 m),
* <out>/ensemble_peak_depth_p10 / p50 / p90 / max.tif: percentiles and envelope of peak depth
  (a dry cell counts as 0),
* <out>/ensemble_arrival_p10 / p50 / p90.tif: percentiles of arrival time in hours, counting a
  member that never wets the cell as never (NODATA where the percentile is never),
* <out>/ensemble.json: the members, their settings, run statistics and the files written.
Peak-depth percentiles are linear between the sorted members; arrival percentiles take the
member at or below the rank, so never-wet members stay never. With few members both are rough.
"""
import csv
import itertools
import math
import json
import os
import re

import numpy as np

from . import outputs
from .deckio import read_par, read_bdy, _read_asc, _write_asc

PSEUDO = ("nscale", "qscale")
FILE_KEYS = ("demfile", "startfile", "manningfile", "bcifile", "bdyfile", "gaugefile",
             "rainfall", "breachfile", "pointfile", "flowlines", "crs", "restartfile")


class EnsembleError(RuntimeError):
    pass


def parse_vary(items):
    """[(key, [values])] from --vary key=v1,v2,... strings."""
    out = []
    for it in items or ():
        if "=" not in it:
            raise EnsembleError("--vary {}: expected key=v1,v2,...".format(it))
        k, v = it.split("=", 1)
        vals = [s for s in re.split(r"[,;\s]+", v.strip()) if s]
        if not vals:
            raise EnsembleError("--vary {}: no values".format(it))
        out.append((k.strip().lower(), vals))
    return out


def members_from(vary, members_csv=None):
    """[{name, key: value...}]"""
    out = []
    if members_csv:
        with open(members_csv, encoding="utf-8", newline="") as f:
            for i, row in enumerate(csv.DictReader(f)):
                m = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
                m.setdefault("name", "m{:03d}".format(i + 1))
                out.append(m)
    if vary:
        keys = [k for k, _v in vary]
        for i, combo in enumerate(itertools.product(*[v for _k, v in vary])):
            m = dict(zip(keys, combo))
            m["name"] = "m{:03d}_".format(len(out) + 1) + "_".join(
                "{}{}".format(k, v) for k, v in zip(keys, combo))
            out.append(m)
    if not out:
        raise EnsembleError("no members: give --vary key=v1,v2 or --members file.csv")
    for m in out:
        m["name"] = re.sub(r"[^A-Za-z0-9_.-]+", "_", m["name"])
    if len({m["name"] for m in out}) != len(out):
        raise EnsembleError("two members have the same name")
    return out


def _abs(base, v):
    return v if os.path.isabs(v) else os.path.join(base, v)


def write_member(case, member, folder):
    """The member's case file in folder: the case's lines with keys replaced, input paths made
    absolute, nscale / qscale applied to copies of the inputs. Returns its path."""
    base = os.path.dirname(os.path.abspath(case))
    par = read_par(case)
    os.makedirs(folder, exist_ok=True)
    over = {k: v for k, v in member.items() if k != "name" and k not in PSEUDO}
    lines, seen = [], set()
    with open(case, encoding="utf-8") as f:
        for line in f:
            body = line.split("#", 1)[0].strip()
            if not body:
                continue
            p = body.split(None, 1)
            k = p[0].lower()
            v = p[1].strip() if len(p) > 1 else None
            if k in ("dirroot", "resroot", "restartfile"):
                continue
            if k in over:
                v = over[k]
                seen.add(k)
            elif k in FILE_KEYS and v and not (k == "crs" and re.match(r"^(EPSG:)?\d+$", v, re.I)):
                v = _abs(base, v)
            lines.append([p[0], v])
    for k, v in over.items():
        if k not in seen:
            lines.append([k, v])
    ns = float(member.get("nscale", 1) or 1)
    qs = float(member.get("qscale", 1) or 1)
    if ns != 1.0:
        for ln in lines:
            if ln[0].lower() == "fpfric":
                ln[1] = repr(float(ln[1]) * ns)
            elif ln[0].lower() == "manningfile":
                g, xll, yll, dx, nd = _read_asc(ln[1])
                out = os.path.join(folder, "member.n.asc")
                _write_asc(out, np.where(g == nd, nd, g * ns), xll, yll, dx, fmt="%.6f")
                ln[1] = out
        if "fpfric" not in par and "manningfile" not in par:
            lines.append(["fpfric", repr(0.05 * ns)])
    if qs != 1.0:
        bci = par.get("bcifile")
        bdy = par.get("bdyfile")
        if not bci or not bdy:
            raise EnsembleError("qscale needs a bcifile with QVAR points and a bdyfile")
        qvar = set()
        with open(_abs(base, bci), encoding="utf-8") as f:
            for line in f:
                p = line.split()
                if len(p) >= 5 and p[0].upper() == "P" and p[3].upper() == "QVAR":
                    qvar.add(p[4])
        series = read_bdy(_abs(base, bdy))
        out = os.path.join(folder, "member.bdy")
        with open(out, "w", encoding="utf-8") as f:
            f.write("ensemble member {}\n".format(member["name"]))
            for name, (ts, vs) in series.items():
                k = qs if name in qvar else 1.0
                f.write("{}\n{} seconds\n".format(name, len(ts)))
                for t, v in zip(ts, vs):
                    f.write("{!r} {!r}\n".format(float(v) * k, float(t)))
        for ln in lines:
            if ln[0].lower() == "bdyfile":
                ln[1] = out
    lines += [["dirroot", "results"], ["resroot", "run"]]
    path = os.path.join(folder, "member.par")
    with open(path, "w", encoding="utf-8") as f:
        for k, v in lines:
            f.write("{} {}\n".format(k, v) if v not in (None, True) else "{}\n".format(k))
    return path


def run(case, vary=(), members_csv=None, solver=None, backend=None, out_dir=None,
        depths=None, quiet=False, log=print):
    from . import cli
    say = (lambda m: None) if quiet else log
    case = os.path.abspath(case)
    base = os.path.dirname(case)
    out_dir = os.path.abspath(out_dir or os.path.join(base, "ensemble"))
    if case.lower().endswith(".toml"):          # a TOML case: its deck, written beside the maps
        from . import tomldeck
        os.makedirs(out_dir, exist_ok=True)
        par = os.path.join(out_dir, "case.par")
        try:
            name, t_backend, _notes = tomldeck.write_par(case, par)
        except tomldeck.TomlError as e:
            raise EnsembleError(str(e))
        solver = solver or name
        backend = backend or t_backend
        case, base = par, out_dir
    solver = solver or "acc"
    backend = backend or "auto"
    members = members_from(parse_vary(vary), members_csv)
    depths = tuple(depths) if depths else (0.001, 0.3, 0.6)
    par = read_par(case)
    crs = outputs.case_crs(par, base)
    os.makedirs(out_dir, exist_ok=True)
    peaks, arrs, info, grid = [], [], [], None
    for k, m in enumerate(members):
        folder = os.path.join(out_dir, m["name"])
        p = write_member(case, m, folder)
        say("member {}/{}: {}".format(k + 1, len(members), m["name"]))
        st = cli.run(p, solver=solver, backend=backend, quiet=True, products="none")
        mx, xll, yll, dx = outputs.read_grid(os.path.join(folder, "results", "run.max"))
        ar = outputs.read_grid(os.path.join(folder, "results", "run.inittm"))[0]
        if grid is None:
            grid = (mx.shape, xll, yll, dx)
        elif grid[0] != mx.shape:
            raise EnsembleError("member {} wrote a {} grid, the first a {}".format(
                m["name"], mx.shape, grid[0]))
        peaks.append(np.nan_to_num(mx, nan=0.0))
        arrs.append(np.where(np.isfinite(ar) & (ar >= 0), ar, np.inf))
        info.append({"name": m["name"], "settings": {k2: v for k2, v in m.items() if k2 != "name"},
                     "case": p, "wall_s": st.get("wall_s"),
                     "mass_error_m3": st.get("mass_error_m3"),
                     "wet_area_m2": float(np.count_nonzero(peaks[-1] > outputs.DRY)) * dx * dx})
    shape, xll, yll, dx = grid
    P = np.stack(peaks)
    A = np.stack(arrs)
    valid = np.isfinite(outputs.read_grid(os.path.join(out_dir, members[0]["name"], "results",
                                                       "run.max"))[0])
    written = []

    def tif(name, a, units, desc):
        path = os.path.join(out_dir, "ensemble_{}.tif".format(name))
        outputs.write_geotiff(path, np.where(valid, a, np.nan), xll, yll, dx, crs, units=units,
                              description=desc, metadata={"members": len(members)})
        written.append(path)

    for d in depths:
        tif("prob_{:g}m".format(d), np.mean(P >= d, axis=0), "1",
            "share of members with peak depth >= {:g} m".format(d))
    for q in (10, 50, 90):
        tif("peak_depth_p{}".format(q), np.percentile(P, q, axis=0), "m",
            "P{} of peak depth over the members".format(q))
    tif("peak_depth_max", P.max(axis=0), "m", "largest peak depth of any member")
    A_sorted = np.sort(A, axis=0)        # "lower" percentile, any NumPy (inf sorts last)
    for q in (10, 50, 90):
        a = A_sorted[int(math.floor((len(members) - 1) * q / 100.0))]
        tif("arrival_p{}".format(q), np.where(np.isfinite(a), a, np.nan), "h",
            "P{} of arrival time over the members (never = no data)".format(q))
    summary = {"case": case, "solver": solver, "members": info, "depths_m": list(depths),
               "crs": crs.as_dict(), "outputs": [{"path": w, "sha256": outputs.sha256(w)}
                                                 for w in written]}
    js = os.path.join(out_dir, "ensemble.json")
    with open(js, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, default=str)
    say("ensemble of {} members written to {}".format(len(members), out_dir))
    summary["_path"] = js
    return summary
