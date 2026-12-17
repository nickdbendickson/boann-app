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

Boann 13.4.0, breach ensembles (a case with a reservoirfile, reservoir.py):
* res_width, res_hours, res_bottom, res_side_slope, res_start_level, res_trigger, res_weir_c,
  res_kd, res_tau_c, res_mode, res_progression replace the breach (or pool) entries of the
  reservoir file for that member (a copy of the file goes into the member's folder);
* --sample N --dist KEY=SPEC draws N members by Latin hypercube (reproducible with --seed), one
  independent draw per key: SPEC is tri:min,mode,max | uniform:min,max |
  lognormal:median,sigma (sigma of ln x) | choice:a,b,c | fixed:v. A drawn key can be any case
  key, nscale, qscale or a res_ key. Sampled members follow the --vary / --members ones;
* every ensemble also writes ensemble_hazard_ge_H<k>.tif (k = 3..6): the share of members whose
  ARR 2019 hazard class (hazard.py, from each member's peak depth, speed and depth x speed)
  reaches Hk, and ensemble_hazard_max.tif, the highest class of any member.
"""
import csv
import itertools
import json
import math
import os
import re

import numpy as np

from . import outputs
from .hazard import arr_classes
from .deckio import read_par, read_bdy, _read_asc, _write_asc

RES_KEYS = {"res_width": ("breach", "width"), "res_hours": ("breach", "hours"),
            "res_bottom": ("breach", "bottom"), "res_side_slope": ("breach", "side_slope"),
            "res_trigger": ("breach", "trigger_level"), "res_weir_c": ("breach", "weir_c"),
            "res_kd": ("breach", "kd_cm3_per_Ns"), "res_tau_c": ("breach", "tau_c_Pa"),
            "res_mode": ("breach", "mode"), "res_progression": ("breach", "progression"),
            "res_start_level": (None, "start_level")}
PSEUDO = ("nscale", "qscale") + tuple(RES_KEYS)
RES_PATH_KEYS = ("storage", "area", "inflow", "spillway", "tailwater")
FILE_KEYS = ("demfile", "startfile", "manningfile", "bcifile", "bdyfile", "gaugefile",
             "rainfall", "breachfile", "pointfile", "flowlines", "crs", "restartfile",
             "reservoirfile", "culvertfile", "bridgefile", "breaklinefile", "breaklinedem")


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


def parse_dist(items):
    """[(key, kind, params)] from --dist KEY=SPEC strings (module notes)."""
    out = []
    for it in items or ():
        if "=" not in it or ":" not in it.split("=", 1)[1]:
            raise EnsembleError("--dist {}: expected KEY=kind:values".format(it))
        k, spec = it.split("=", 1)
        kind, vals = spec.split(":", 1)
        kind = kind.strip().lower()
        vals = [v for v in re.split(r"[,;\s]+", vals.strip()) if v]
        need = {"tri": 3, "uniform": 2, "lognormal": 2, "fixed": 1}
        if kind == "choice":
            if not vals:
                raise EnsembleError("--dist {}: choice needs values".format(it))
            out.append((k.strip().lower(), kind, vals))
            continue
        if kind not in need:
            raise EnsembleError("--dist {}: kind must be tri, uniform, lognormal, choice or "
                                "fixed".format(it))
        try:
            nums = [float(v) for v in vals]
        except ValueError:
            raise EnsembleError("--dist {}: values must be numbers".format(it))
        if len(nums) != need[kind]:
            raise EnsembleError("--dist {}: {} takes {} values".format(it, kind, need[kind]))
        if kind == "tri" and not nums[0] <= nums[1] <= nums[2]:
            raise EnsembleError("--dist {}: tri needs min <= mode <= max".format(it))
        if kind == "uniform" and not nums[0] <= nums[1]:
            raise EnsembleError("--dist {}: uniform needs min <= max".format(it))
        if kind == "lognormal" and not (nums[0] > 0 and nums[1] >= 0):
            raise EnsembleError("--dist {}: lognormal needs median > 0 and sigma >= 0".format(it))
        out.append((k.strip().lower(), kind, nums))
    return out


def _norm_inv(u):
    """Standard normal quantile by bisection on the CDF 0.5 (1 + erf(x / sqrt 2))."""
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0))) < u:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _inv(kind, p, u):
    """Value of a distribution at probability u in (0, 1)."""
    if kind == "fixed":
        return p[0]
    if kind == "uniform":
        return p[0] + u * (p[1] - p[0])
    if kind == "tri":
        a, c, b = p
        if b == a:
            return a
        fc = (c - a) / (b - a)
        if u < fc:
            return a + math.sqrt(u * (b - a) * (c - a))
        return b - math.sqrt((1.0 - u) * (b - a) * (b - c))
    if kind == "lognormal":
        return p[0] * math.exp(p[1] * _norm_inv(u))
    if kind == "choice":
        return p[min(int(u * len(p)), len(p) - 1)]
    raise EnsembleError("unknown distribution " + kind)


def sample_members(dists, n, seed=1):
    """n members by Latin hypercube: each key's strata (k + U)/n shuffled independently."""
    if n < 1:
        raise EnsembleError("--sample must be 1 or more")
    rng = np.random.default_rng(seed)
    cols = {}
    for k, kind, p in dists:
        u = (rng.permutation(n) + rng.random(n)) / n
        cols[k] = [_inv(kind, p, float(x)) for x in u]
    out = []
    for i in range(n):
        m = {"name": "s{:03d}".format(i + 1)}
        for k, _kind, _p in dists:
            v = cols[k][i]
            m[k] = v if isinstance(v, str) else "{:.6g}".format(v)
        out.append(m)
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
            elif k in FILE_KEYS and v and not (k == "crs" and outputs.is_crs_code(v)):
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
    res = {k: v for k, v in member.items() if k in RES_KEYS}
    if res:
        rf = par.get("reservoirfile")
        if not rf:
            raise EnsembleError("{} need a case with a reservoirfile".format(", ".join(sorted(res))))
        rf = _abs(base, rf)
        with open(rf, encoding="utf-8") as f:
            spec = json.load(f)
        rbase = os.path.dirname(rf)
        for k in RES_PATH_KEYS:                     # CSV paths stay right from the new folder
            if isinstance(spec.get(k), str):
                spec[k] = _abs(rbase, spec[k])
        for k, v in res.items():
            table, key = RES_KEYS[k]
            try:
                v = float(v)
            except (TypeError, ValueError):
                v = str(v)
            if table is None:
                spec[key] = v
            else:
                spec.setdefault(table, {})[key] = v
        out = os.path.join(folder, "member.reservoir.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(spec, f, indent=1)
        for ln in lines:
            if ln[0].lower() == "reservoirfile":
                ln[1] = out
    lines += [["dirroot", "results"], ["resroot", "run"]]
    path = os.path.join(folder, "member.par")
    with open(path, "w", encoding="utf-8") as f:
        for k, v in lines:
            f.write("{} {}\n".format(k, v) if v not in (None, True) else "{}\n".format(k))
    return path


def run(case, vary=(), members_csv=None, solver=None, backend=None, out_dir=None,
        depths=None, quiet=False, log=print, dists=(), sample=0, seed=1):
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
    members = []
    if vary or members_csv:
        members = members_from(parse_vary(vary), members_csv)
    if sample:
        d = parse_dist(dists) if isinstance(dists[0] if dists else None, str) else list(dists)
        if not d:
            raise EnsembleError("--sample needs at least one --dist KEY=SPEC")
        drawn = sample_members(d, int(sample), seed)
        names = {m["name"] for m in members}
        for m in drawn:
            if m["name"] in names:
                m["name"] = "sample_" + m["name"]
        members += drawn
    elif dists:
        raise EnsembleError("--dist needs --sample N")
    if not members:
        raise EnsembleError("no members: give --vary key=v1,v2, --members file.csv or "
                            "--sample N with --dist")
    depths = tuple(depths) if depths else (0.001, 0.3, 0.6)
    par = read_par(case)
    crs = outputs.case_crs(par, base)
    os.makedirs(out_dir, exist_ok=True)
    # A member whose solver diverges completes without raising (FV/ACC write NaN over the blown-up
    # region) and its peak grid was silently coerced to 0 = dry, biasing exceedance probability
    # DOWN -- the hazard-understating direction (Boann audit M4). Gate each member: drop one whose
    # mass balance is non-finite or over MASS_TOL of its water budget, record why, and build the
    # maps only from the members that passed. A dropped member counts in neither direction.
    MASS_TOL = 0.05
    peaks, arrs, info, grid, hz = [], [], [], None, []
    valid = None
    dropped = []
    for k, m in enumerate(members):
        folder = os.path.join(out_dir, m["name"])
        p = write_member(case, m, folder)
        say("member {}/{}: {}".format(k + 1, len(members), m["name"]))
        st = cli.run(p, solver=solver, backend=backend, quiet=True, products="none")
        # Boann 14.13.2: a member that wrote no readable peak-depth grid (an external plugin that
        # produced nothing, or a corrupt grid) must be dropped like any other unusable member, not
        # crash the whole ensemble on the read below. cli.run returns normally in that case.
        try:
            mx, xll, yll, dx = outputs.read_grid(os.path.join(folder, "results", "run.max"))
            ar = outputs.read_grid(os.path.join(folder, "results", "run.inittm"))[0]
        except (OSError, ValueError) as e:
            reason = "the member wrote no readable peak-depth grid ({})".format(e)
            ext = st.get("external_unverified")
            if ext:
                reason += "; " + ("; ".join(str(x) for x in ext)
                                  if isinstance(ext, (list, tuple)) else str(ext))
            info.append({"name": m["name"],
                         "settings": {k2: v for k2, v in m.items() if k2 != "name"},
                         "case": p, "wall_s": st.get("wall_s"),
                         "mass_error_m3": st.get("mass_error_m3"), "dropped": reason})
            dropped.append(m["name"])
            say("  member {} dropped from the ensemble: {}".format(m["name"], reason))
            continue
        if grid is None:
            grid = (mx.shape, xll, yll, dx)
        elif grid[0] != mx.shape:
            raise EnsembleError("member {} wrote a {} grid, the first a {}".format(
                m["name"], mx.shape, grid[0]))
        held_m = (float(st.get("injected_m3") or 0.0) + float(st.get("rain_m3") or 0.0)
                  + float(st.get("initial_volume_m3") or 0.0))
        me = st.get("mass_error_m3")
        ext = st.get("external_unverified")
        reason = None
        if ext:
            # Boann 14.13.2: an external-solver member Boann could not confirm (no stats or mass
            # balance, or a non-finite/negative peak-depth grid) must not feed the probability maps
            # as if it were sound; drop it and record why, like any diverged member.
            reason = "the external solver result is unverified: {}".format(
                "; ".join(str(x) for x in ext) if isinstance(ext, (list, tuple)) else str(ext))
        elif me is None or not np.isfinite(float(me)):
            reason = "the mass balance is not a finite number (the run diverged)"
        elif held_m > 0 and abs(float(me)) > MASS_TOL * held_m:
            reason = ("mass error {:.3g} m3 is over {:.0f}% of the {:.3g} m3 water budget".format(
                float(me), 100.0 * MASS_TOL, held_m))
        pk = np.nan_to_num(mx, nan=0.0)
        info.append({"name": m["name"], "settings": {k2: v for k2, v in m.items() if k2 != "name"},
                     "case": p, "wall_s": st.get("wall_s"),
                     "reservoir_peak_m3s": st.get("reservoir_peak_m3s"),
                     "reservoir_peak_h": st.get("reservoir_peak_h"),
                     "mass_error_m3": me, "dropped": reason,
                     "wet_area_m2": float(np.count_nonzero(pk > outputs.DRY)) * dx * dx})
        if reason is not None:
            dropped.append(m["name"])
            say("  member {} dropped from the ensemble: {}".format(m["name"], reason))
            continue
        if valid is None:
            valid = np.isfinite(mx)
        peaks.append(pk)
        vp = os.path.join(folder, "results", "run.maxVc")
        if os.path.isfile(vp):
            dvp = os.path.join(folder, "results", "run.maxDV")
            dv = outputs.read_grid(dvp)[0] if os.path.isfile(dvp) else None
            hz.append(arr_classes(mx, outputs.read_grid(vp)[0], dv))
        arrs.append(np.where(np.isfinite(ar) & (ar >= 0), ar, np.inf))
    if not peaks:
        raise EnsembleError("every member diverged (non-finite or large mass error); no maps "
                            "written. Narrow the parameter ranges or check the case")
    if dropped:
        say("{} of {} members diverged and were dropped: {}".format(
            len(dropped), len(members), ", ".join(dropped)))
    n_used = len(peaks)
    # Soft understatement: if too many (often high-flow) members diverge, the maps are built
    # from a milder subset. Refuse by default when more than DROP_FRAC of the members drop
    # (DAMSAFETY_ENSEMBLE_DROP_FRAC, default 0.25). Set to 1 to keep writing maps anyway.
    try:
        drop_frac = float(os.environ.get("DAMSAFETY_ENSEMBLE_DROP_FRAC", "0.25"))
    except ValueError:
        drop_frac = 0.25
    if len(members) >= 4 and len(dropped) > drop_frac * len(members) + 1e-12:
        raise EnsembleError(
            "{}/{} members diverged (over {:.0%} of the ensemble, limit DAMSAFETY_ENSEMBLE_DROP_FRAC="
            "{:g}): maps would understate the attempted scenarios. Narrow the ranges or raise the "
            "limit explicitly".format(len(dropped), len(members), len(dropped) / len(members),
                                      drop_frac))
    shape, xll, yll, dx = grid
    P = np.stack(peaks)
    A = np.stack(arrs)
    written = []

    def tif(name, a, units, desc):
        path = os.path.join(out_dir, "ensemble_{}.tif".format(name))
        # record how many members this map was built from AND how many diverged and were dropped,
        # so a map made from a subset of the scenarios is self-documenting -- a reader of the .tif
        # alone can see the tail may be under-sampled, not just a reader of the run log (audit
        # follow-up 2026-12-15).
        outputs.write_geotiff(path, np.where(valid, a, np.nan), xll, yll, dx, crs, units=units,
                              description=desc,
                              metadata={"members": n_used, "members_total": len(members),
                                        "members_dropped": len(dropped)})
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
        a = A_sorted[int(math.floor((n_used - 1) * q / 100.0))]
        tif("arrival_p{}".format(q), np.where(np.isfinite(a), a, np.nan), "h",
            "P{} of arrival time over the members (never = no data)".format(q))
    if len(hz) == n_used:
        H = np.stack(hz)
        for k in (3, 4, 5, 6):
            tif("hazard_ge_H{}".format(k), np.mean(H >= k, axis=0), "1",
                "share of members whose ARR 2019 hazard class reaches H{}".format(k))
        tif("hazard_max", H.max(axis=0).astype(np.float64), "1",
            "highest ARR 2019 hazard class of any member (0 dry, 1-6 = H1-H6)")
    summary = {"case": case, "solver": solver, "members": info, "depths_m": list(depths),
               "members_used": n_used, "members_dropped": dropped,
               "crs": crs.as_dict(), "outputs": [{"path": w, "sha256": outputs.sha256(w)}
                                                 for w in written]}
    js = os.path.join(out_dir, "ensemble.json")
    with open(js, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, default=str)
    say("ensemble of {} members ({} used) written to {}".format(
        len(members), n_used, out_dir))
    summary["_path"] = js
    return summary
