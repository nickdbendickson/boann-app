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

No member runs until every member can (check_members): a drawn value outside the range Boann takes,
a curve number of 103 from cn=lognormal:90,0.06 say, stops the ensemble at once, naming the members,
the key, the value and the range. Nothing is clipped to its range. The members run in order, so a later
one may start from an earlier one's result: that file is read when its turn comes.
"""
import csv
import importlib
import itertools
import json
import math
import os
import re
import tempfile
import time
import warnings

import numpy as np

from . import deckio, deckwords, outputs, precision as pr, restart, roughness
from .hazard import arr_classes
from .deckio import NODATA, deck_text, read_par, read_bdy, _read_asc, _write_asc

RES_KEYS = {"res_width": ("breach", "width"), "res_hours": ("breach", "hours"),
            "res_bottom": ("breach", "bottom"), "res_side_slope": ("breach", "side_slope"),
            "res_trigger": ("breach", "trigger_level"), "res_weir_c": ("breach", "weir_c"),
            "res_kd": ("breach", "kd_cm3_per_Ns"), "res_tau_c": ("breach", "tau_c_Pa"),
            "res_mode": ("breach", "mode"), "res_progression": ("breach", "progression"),
            "res_start_level": (None, "start_level")}
# columns that name an input in a deck and mostly describe a member in a members file (low, high)
PLAIN = ("breach", "bridge", "culvert", "dem", "friction", "gauge", "ice", "manning", "output",
         "rain", "reservoir", "roughness", "start", "structure", "units")
PSEUDO = ("nscale", "qscale") + tuple(RES_KEYS)
RES_PATH_KEYS = ("storage", "area", "inflow", "spillway", "tailwater")
FILE_KEYS = deckwords.FILES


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
        with open(members_csv, encoding="utf-8-sig", newline="") as f:
            for i, row in enumerate(csv.DictReader(f)):
                extra = [v for v in row.pop(None, None) or () if v.strip()]
                if extra:                       # 0,02 in a comma file is two cells
                    raise EnsembleError("{}: member row {} has more cells than the header ({}). A "
                                        "decimal comma?".format(members_csv, i + 1, ", ".join(extra)))
                if not any((v or "").strip() for v in row.values()):
                    continue                    # a spreadsheet's trailing row of commas
                m = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
                m["name"] = m.get("name") or "m{:03d}".format(i + 1)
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


def _ensemble_wrote(p, folder):
    """True for a file the ensemble or a member's run writes: member.* and results/ of a member's
    folder (this one, or one that holds a member.par)."""
    folder = os.path.realpath(folder)
    d, n = os.path.split(os.path.realpath(p))

    def member(d):
        return d == folder or os.path.isfile(os.path.join(d, "member.par"))
    if n.lower().startswith("member.") and member(d):
        return True
    while os.path.dirname(d) != d:
        d, n = os.path.split(d)
        if n.lower() == "results" and member(d):
            return True
    return False


def _own_file(member, k, v, folder, base):
    """The file a member's own value v of deck word k names: the user's in the member's folder, else
    the one in the case's folder. What the ensemble or an earlier run left in the member's folder is
    never taken: the same command would start from another state the second time (Boann 14.19.1)."""
    mine, case = _abs(os.path.abspath(folder), v), _abs(base, v)
    if os.path.isabs(v) or not os.path.isfile(mine):
        return case
    if _ensemble_wrote(mine, folder):
        if not os.path.isfile(case):
            raise EnsembleError("member {}: {} {} is not in the case's folder ({}), and {} is a file "
                                "the ensemble writes itself, not an input. Give the input's full path, "
                                "or copy it under another name".format(member["name"], k, v, base, mine))
        return case
    if os.path.isfile(case) and not os.path.samefile(mine, case):
        a, b = _with_inner(k, mine), _with_inner(k, case)
        if a != b:
            raise EnsembleError("member {}: {} {} could be {} or {}, which are not the same{}. Rename "
                                "one, or give the full path of the one that is meant".format(
                                    member["name"], k, v, mine, case, "" if a[""] != b[""] else
                                    " input (the {} beside each differs)".format(
                                        ", ".join(n for n in a if a[n] != b[n]))))
    return mine


def _with_inner(k, path):
    """The checksums of an input file of deck word k and of the files it names in turn, None for one
    that is not there."""
    return {n: outputs.sha256(p) if os.path.isfile(p) else None
            for n, p in dict({"": path}, **outputs.inner_files(k, path)).items()}


def check_keys(asked, members, say=lambda m: None):
    """Stop on a member key that Boann does not read from a deck (Boann 14.16.0): it went into every
    member's deck unread, so the members came out as copies of one run and the maps showed no
    spread, which reads as certainty. `asked` are the --vary / --dist keys. A --members file may
    carry columns that only describe a member (a note, a probability): those are left out of the
    members' decks and returned, unless they are a misspelling of a key Boann reads."""
    reads = {re.sub("[^a-z0-9]", "", k): k for k in deckwords.READ.union(PSEUDO)}

    def slip(k):
        if k in PLAIN and k not in asked:
            return None
        got = deckwords.meant(k)
        if got is None and k not in deckwords.KNOWN and k not in deckwords.DESCRIBES:
            n = deckwords.near(re.sub("[^a-z0-9]", "", k), [b for b, w in reads.items()
                                                            if w in PSEUDO])
            got = reads[n[1]] if n else None
        return got
    keys = set(asked).union(*members)
    bad = sorted(k for k in keys if k not in PSEUDO and k not in deckwords.READ
                 and not (k == "name" and k not in asked))
    for m in members:                           # it ran with the line empty: no rain, no inflow
        blank = sorted(k for k in m if (k in deckwords.READ or k in PSEUDO)
                       and str(m[k]).strip() == "")
        if blank:
            raise EnsembleError("member {} gives no value for {}: give every member a value".format(
                m["name"], ", ".join(blank)))
    # a column beside the one it looks like is a description of it (fpfric, fpfric_)
    stop = [k for k in bad if k in asked or (slip(k) and slip(k) not in keys)]
    if stop:
        raise EnsembleError("Boann reads no member key {}{}".format(", ".join(
            "'{}'{}".format(k, " (did you mean '{}'?)".format(slip(k)) if slip(k) else "")
            for k in stop), "" if set(stop) <= set(asked) else
            "; if the column only describes the members, give it another name"))
    if bad:
        say("note: the members file's column(s) {} are no word Boann reads and change nothing in "
            "the runs".format(", ".join(bad)))
    return bad


# keys whose sign or finiteness no solver looks at: 0 or more
NOT_NEGATIVE = ("nscale", "qscale", "fpfric", "inittm_depth", "sim_time")
# values a solver runs as another, and which solvers do: a cfl above 0.7, a part of a whole number
HELD = {"cfl": ("acc", "accq", "nit"), "subgrid": ("nit",), "nitconvtable": ("nit",),
        "qt_tile": ("accq", "fvq"), "qt_maxlevel": ("accq", "fvq")}


def _outside(member, leave=()):
    """[(key, why)] of the member's values that no solver refuses though none can mean them."""
    out = []
    for k, v in member.items():
        if k == "name" or k in leave or k in FILE_KEYS:
            continue
        try:
            x = float(v)
        except (TypeError, ValueError):
            if k in NOT_NEGATIVE:
                out.append((k, "{} {!r} is not a number".format(k, v)))
            continue
        if math.isnan(x):
            out.append((k, "{} {} is not a number".format(k, v)))
        elif k in NOT_NEGATIVE and not 0.0 <= x < math.inf:
            out.append((k, "{} {} is outside the valid range, 0 or more".format(k, v)))
    return out


def _held(members, solver, leave=()):
    """What to say of values a solver does not run as they stand."""
    out = []
    for k in (k for k, by in HELD.items() if solver in by):
        got = []
        for m in members:
            try:
                x = float(m[k]) if k in m and k not in leave else 0.0
            except ValueError:                  # check_members stops on it
                continue
            if x > 0.7 if k == "cfl" else x % 1.0 > 0.0:
                got.append("{} {}".format(m["name"], m[k]))
        if got:
            out.append("solver {} runs {}: {}{}".format(
                solver, "a cfl above 0.7 as 0.7" if k == "cfl" else
                "{} as the whole number below it".format(k), ", ".join(got[:8]),
                " and {} more".format(len(got) - 8) if len(got) > 8 else ""))
    return out


def _would_run(path, member, solver, precision=None):
    """Read a member's deck and its files as its run will, up to the first step, and raise what the
    run would stop with. The solver's own reader judges, so a value it has no use for stops nothing
    and one it lays on a grid (the ga_ks of a ga_ksfile's no-data cells) is judged where it counts."""
    from . import cli, fvdeck, reservoir
    par, wd = read_par(path), os.path.dirname(path)
    why = deckwords.refusal(par)
    if why:
        raise EnsembleError(why)
    pr.wanted(precision, par)
    deckio.enforce_si({k: v for k, v in par.items() if k != "reservoirfile"}, wd)
    if par.get("reservoirfile"):
        res = reservoir.load(_abs(wd, par["reservoirfile"]))
        low, held = float(res.storage.z[0]), float(res.storage.v[0])
        if "res_start_level" in member and res.start_level < low and held > 0.0:
            raise EnsembleError("start_level {:g} is outside the valid range, {:g} or more: the reservoir's "
                                "storage table starts there, with {:g} m3".format(res.start_level, low, held))
    rst = par.get("restartfile")
    if rst not in (None, True, ""):
        if solver in deckwords.NO_RESTART:
            raise EnsembleError("restartfile works with acc, fv, fv2, dg2 and nit, not {}".format(solver))
        if not os.path.isfile(_abs(wd, rst)):
            raise EnsembleError("restartfile: no restart file {}".format(_abs(wd, rst)))
    module = cli.solver_module(solver)
    deck = getattr(module, "Deck", None) or importlib.import_module(
        ".engine_acc9", __package__).Deck       # accq reads the ACC deck
    d = deck(path)
    if solver != "dg2":
        roughness.refuse_visc(par, solver)
        fvdeck.refuse_padaptive(d, solver)
    if solver == "subfv":
        for refuse in (fvdeck.refuse_rain, fvdeck.refuse_breach, fvdeck.refuse_levels):
            refuse(d, "sub-grid FV")
    if solver == "nit" and d.culvert_path:          # its Model reads them, and places them on its own grid
        from . import culvert
        culvert.Settings.from_par(par)
        culvert.read_culverts(d.culvert_path)
    if solver in ("accq", "fvq"):
        from . import qtbuild
        module.refuse(d)
        qtbuild.options(d)


def _plain(text, path):
    """What a run of the deck at path stops with, less its paths: a file the deck names goes by its deck
    word, so two members' words for one fault are the same, and a key is not found in a folder's name."""
    try:
        par = read_par(path)
    except ValueError:
        par = {}
    text, wd = text.replace("\\\\", "\\"), os.path.dirname(path)     # an OSError doubles them
    for k in FILE_KEYS:
        if par.get(k) not in (None, True, ""):
            p = _abs(wd, par[k])
            text = re.sub(r"(?<![A-Za-z0-9_]){}(?![A-Za-z0-9_])".format(re.escape(os.path.basename(p))),
                          lambda _m: "<{}>".format(k), text.replace(p, "<{}>".format(k)))
    return text.replace(wd, "<folder>")


def _case_stop(case, base, solver, precision):
    """(message, _plain of it) of what stops the case with nothing replaced; None: it runs."""
    with tempfile.TemporaryDirectory() as tmp:
        path = write_member(case, {"name": "case"}, tmp, base=base)
        try:
            _would_run(path, {}, solver, precision)
        except (RuntimeError, ValueError, OSError) as e:
            return str(e), _plain(str(e), path)


def _from_earlier(path, out_dir, earlier):
    """{deck word: name} of the member's deck at path whose file lies in the results folder of a member
    that runs before it (names in earlier): there is no such file yet, or it is an older run's."""
    top, wd, out = os.path.normcase(os.path.realpath(out_dir)), os.path.dirname(path), {}
    for k, v in read_par(path).items():
        if k in FILE_KEYS and v is not True:
            p = os.path.normcase(os.path.realpath(_abs(wd, v)))
            if p.startswith(top + os.sep):
                part = p[len(top) + 1:].split(os.sep)
                if len(part) > 2 and part[0] in earlier and part[1] == "results":
                    out[k] = part[0]
    return out


def _resumes(path, other, name, solver):
    """Stop when the member's deck at path cannot go on from the restart file of the member `name`, whose
    deck is at other: restart.py would refuse it, after that member has run."""
    if solver in deckwords.NO_RESTART:
        raise EnsembleError("restartfile works with acc, fv, fv2, dg2 and nit, not {}".format(solver))
    if restart._case_sha(path, FILE_KEYS) != restart._case_sha(other, FILE_KEYS):
        raise EnsembleError("restartfile is that of member {}, which is another case, and a restart file only "
                            "goes on with the case that wrote it: start from that member's result with "
                            "startfile instead".format(name))


def _needs(text, word):
    """Whether a message speaks of the input of the deck word `word`: bdyfile of "the .bdy file"."""
    return re.search(r"(?<![a-z_]){}(?:file)?(?![a-z_])".format(re.escape(re.sub("file$", "", word))),
                     text.lower()) is not None


def check_members(members, cases, solver, leave=(), case=None, base=None, precision=None,
                  say=lambda m: None):
    """Stop before the first run when a member cannot run (its deck in cases; None before the decks are
    written, for what no solver would refuse). A solver stops on such a value too, but only when that
    member's turn comes: a curve number of 103 drawn for the last of 20 members threw 19 runs away.
    A start or restart file that an earlier member is still to write is left out of the check."""
    bad, judged, told, earlier, decks = [], 0, time.monotonic(), set(), {}
    for i, m in enumerate(members):
        if cases is None:
            found = _outside(m, leave)
            if found:
                bad.append((m, [k for k, _w in found], "; ".join(w for _k, w in found), None))
            continue
        if time.monotonic() - told > 30.0:
            told = time.monotonic()
            say("  {} of {} members' decks checked".format(i, len(members)))
        path = cases[i]
        later = _from_earlier(path, os.path.dirname(os.path.dirname(path)), earlier)
        earlier.add(os.path.normcase(m["name"]))
        decks[os.path.normcase(m["name"])] = path
        if set(later) - {"startfile", "restartfile"}:
            continue                                        # nothing to judge the rest by
        judged += 1
        try:
            with warnings.catch_warnings(), tempfile.TemporaryDirectory() as tmp:
                warnings.simplefilter("ignore")             # the run gives them
                if later:
                    with open(path, "rb") as f:
                        keep = [ln for ln in f if ln.split()[0].lower().decode() not in later]
                    path = os.path.join(tmp, "member.par")
                    with open(path, "wb") as f:
                        f.writelines(keep)
                _would_run(path, m, solver, precision)
                if "restartfile" in later:
                    _resumes(cases[i], decks[later["restartfile"]], later["restartfile"], solver)
        except (RuntimeError, ValueError, OSError) as e:
            plain = _plain(str(e), cases[i])
            bad.append((m, [k for k in m if k != "name" and k not in leave and re.search(
                r"(?<![A-Za-z0-9_]){}(?![A-Za-z0-9_])".format(
                    re.escape(RES_KEYS[k][1] if k in RES_KEYS else k)), plain)], str(e), plain))
    if not bad:
        return
    if cases is not None and len(bad) == judged:
        # no member can run: is it what they change, or the case?
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            own = _case_stop(case, base, solver, precision)
        par = read_par(case)

        def theirs(m, named):
            """Whether the fault may lie in a file of the member's own: one the message names, or one it
            speaks of that the case leaves to its members."""
            return any(k in FILE_KEYS and (k in named or k not in par and _needs(own[1], k)) for k in m)
        same = [b for b in bad if own and b[3] == own[1] and not theirs(b[0], b[1])]    # the case's fault
        if same and (len(same) == len(bad) or not all(b[1] for b in same)):
            raise EnsembleError("the case itself cannot run: {}. No member has been run".format(
                own[0].rstrip(". ")))
    bad = [(m, named or [k for k in m if k != "name" and k not in leave], w) for m, named, w, _p in bad]

    def has(m, keys):
        return "{} ({})".format(m["name"], ", ".join("{} {}".format(k, m[k]) for k in keys[:6])) \
            if keys else m["name"]
    m, keys, why = bad[0]
    raise EnsembleError(
        "member {} cannot run: {}. {}No member has been run. Give {} only "
        "values a run takes: a --dist that keeps to the range (tri:min,mode,max or uniform:min,max; "
        "lognormal has no upper bound), or other --vary or --members values".format(
            has(m, keys), why.rstrip(". "), "" if len(bad) == 1 else "{} of {} members cannot run: {}{}. ".format(
                len(bad), len(members), ", ".join(has(b, k) for b, k, _w in bad[:8]),
                " and {} more".format(len(bad) - 8) if len(bad) > 8 else ""),
            " and ".join(keys[:6]) if keys else "the case"))


def write_member(case, member, folder, leave=(), base=None):
    """The member's case file in folder: the case's lines with keys replaced, input paths made
    absolute, nscale / qscale applied to copies of the inputs. `leave` are the member's columns
    that are no deck word (check_keys); base: the folder the member's own values start from (a TOML
    case's, whose deck lies elsewhere; else the deck's). Returns its path."""
    deck = os.path.dirname(os.path.abspath(case))       # the deck's own paths start here
    base = os.path.abspath(base or deck)
    par = read_par(case)
    os.makedirs(folder, exist_ok=True)
    over = {k: v for k, v in member.items()
            if k != "name" and k not in PSEUDO and k not in leave}
    lines, seen = [], set()

    def found(k, v):
        """An input's path made absolute; a crs that is a code or WKT text stays as it is."""
        if k not in FILE_KEYS or v in (None, True, "") or k == "crs" and outputs.is_crs_code(v):
            return v
        p = _own_file(member, k, v, folder, base) if k in over else _abs(deck, v)
        return v if k == "crs" and not os.path.isfile(p) else p
    for line in deck_text(case).splitlines():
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
        lines.append([p[0], found(k, v)])
    for k, v in over.items():
        if k not in seen:
            lines.append([k, found(k, v)])
    now = {k.lower(): v for k, v in lines}      # the member's own files, not the case's
    ns = float(member.get("nscale", 1) or 1)
    qs = float(member.get("qscale", 1) or 1)

    def scaled(row, what):
        y1, n1, y2, n2 = row
        if not max(n1, n2) * ns < 1.0:
            raise EnsembleError("member {}: nscale {:g} takes the Manning n of {} from {:g} to {:g}, and "
                                "it must stay under 1. Narrow the range of nscale".format(
                                    member.get("name"), ns, what, max(n1, n2), max(n1, n2) * ns))
        return y1, n1 * ns, y2, n2 * ns
    if ns != 1.0:
        for ln in lines:
            if ln[0].lower() == "fpfric":
                ln[1] = repr(float(ln[1]) * ns)
            elif ln[0].lower() == "manningfile":
                g, xll, yll, dx, nd = _read_asc(ln[1])
                out = os.path.join(folder, "member.n.asc")
                # the copy declares NODATA (-9999), so its no-data cells must hold that: the source's
                # own mark, 0 or 9999 say, would be read as an n
                hole = ~np.isfinite(g) | np.isclose(g, nd, rtol=1e-5, atol=0.0)
                _write_asc(out, np.where(hole, NODATA, g * ns), xll, yll, dx, fmt="%.6f")
                ln[1] = out
            elif ln[0].lower() == "ndepth":
                ln[1] = "{!r} {!r} {!r} {!r}".format(*scaled(roughness._four(ln[1], "ndepth"), "ndepth"))
            elif ln[0].lower() == "ndepthfile":
                out = os.path.join(folder, "member.ndepth.txt")
                with open(out + ".new", "w", encoding="utf-8") as f:
                    for c, row in sorted(roughness.read_table(ln[1]).items()):
                        f.write("{} {!r} {!r} {!r} {!r}\n".format(c, *scaled(row, "ndepthfile class {}".format(c))))
                os.replace(out + ".new", out)
                ln[1] = out
        if "fpfric" not in now and "manningfile" not in now:
            lines.append(["fpfric", repr(0.05 * ns)])
    if qs != 1.0:
        bci = now.get("bcifile")
        bdy = now.get("bdyfile")
        if not bci or not bdy:
            raise EnsembleError("qscale needs a bcifile with QVAR points and a bdyfile")
        qvar, first = set(), ""
        with open(_abs(folder, bci), encoding="utf-8-sig") as f:       # -sig: NIT drops the mark too
            for line in f:
                p = line.split()
                if len(p) >= 5 and p[0].upper() == "P" and p[3].upper() == "QVAR":
                    qvar.add(p[4])
                elif not first and not line.lstrip().startswith("#") and re.search("QVAR|QFIX", line, re.I):
                    first = ". Its first inflow line reads '{}'".format(line.strip())
        if not qvar:
            raise EnsembleError("member {}: qscale {:g} scales nothing: {} has no point inflow "
                                "('P <x> <y> QVAR <series>'){}. Correct the file's inflow lines, or leave "
                                "qscale out if it has none".format(
                                    member.get("name"), qs, _abs(folder, bci), first))
        series = read_bdy(_abs(folder, bdy))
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
        rf = now.get("reservoirfile")
        if not rf:
            raise EnsembleError("{} need a case with a reservoirfile".format(", ".join(sorted(res))))
        rf = _abs(folder, rf)
        with open(rf, encoding="utf-8") as f:
            spec = json.load(f)
        rbase = os.path.dirname(rf)
        for k in RES_PATH_KEYS:                     # CSV paths stay right from the new folder
            if isinstance(spec.get(k), str) and not (
                    k == "tailwater" and spec[k].strip().lower() == "grid"):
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


def _member_warnings(folder):
    """The warnings of a member's run.json: members run quiet, so no one sees them there. Not the
    one on the coordinate system, which the ensemble's own maps take from the case."""
    try:
        with open(os.path.join(folder, "results", "run_run.json"), encoding="utf-8") as f:
            found = json.load(f).get("warnings") or []
    except (OSError, ValueError):
        return []
    return [str(w) for w in found if not str(w).startswith("no coordinate system")]


def _in_common(said):
    """One line for each kind of warning in said, [(member, its warnings)]: which members gave it,
    and the words of the one with the largest per cent in them. Warnings that differ only in their
    figures are of one kind."""
    kinds = {}
    for name, ws in said:
        for w in ws:
            kinds.setdefault(re.sub(r"[-+]?\d[\d.e+-]*", "#", w), {}).setdefault(name, w)

    def worst(name, by):
        return max([abs(float(x)) for x in re.findall(r"([-+]?\d+(?:\.\d+)?)\s?%", by[name])] or [0.0])
    out = []
    for by in kinds.values():
        names = list(by)
        top = max(names, key=lambda n: worst(n, by))        # the first of equals
        out.append("{} of {} members warn ({}{}). Member {}: {}".format(
            len(names), len(said), ", ".join(names[:8]),
            " and {} more".format(len(names) - 8) if len(names) > 8 else "", top, by[top]))
    return out


def run(case, vary=(), members_csv=None, solver=None, backend=None, out_dir=None,
        depths=None, quiet=False, log=print, dists=(), sample=0, seed=1, precision=None):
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
        case = par
    solver = solver or "acc"
    backend = backend or "auto"
    members = []
    if vary or members_csv:
        members = members_from(parse_vary(vary), members_csv)
    if sample:
        d = parse_dist(dists) if isinstance(dists[0] if dists else None, str) else [
            (str(v[0]).strip().lower(),) + tuple(v[1:]) for v in dists]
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
    if pr.word(precision) != "auto" and any("precision" in m for m in members):
        raise EnsembleError("--precision {} would run every member in {}, and the members set `precision` "
                            "themselves: give one or the other".format(precision, pr.word(precision)))
    warned, leave = [], []
    if cli.solver_key(solver) != "external":
        d = parse_dist(dists) if isinstance(dists[0] if dists else None, str) else dists
        leave = check_keys([v[0] for v in parse_vary(vary)] +
                           [str(v[0]).strip().lower() for v in d], members, say)
        if leave:
            warned.append("the members file's column(s) {} are no word Boann reads and changed "
                          "nothing in the runs".format(", ".join(leave)))
        given = {w: v for w, v in read_par(case).items()    # not what every member replaces
                 if not all(w in m for m in members)}
        for w in deckwords.unread(given, cli.solver_key(solver)):  # members run quiet
            warned.append(w)
            say("warning: " + w)
        for w in _held(members, cli.solver_key(solver), leave):
            warned.append(w)
            say("warning: " + w)
    ours = cli.solver_key(solver) != "external"         # a plugin's words are its own to judge
    check_members(members, None, None, leave if ours else {k for m in members for k in m if k not in PSEUDO})
    depths = tuple(depths) if depths else (0.001, 0.3, 0.6)
    par = read_par(case)
    crs = outputs.case_crs(par, os.path.dirname(case))
    os.makedirs(out_dir, exist_ok=True)
    # A member whose solver diverges completes without raising (FV/ACC write NaN over the blown-up
    # region) and its peak grid was silently coerced to 0 = dry, biasing exceedance probability
    # DOWN -- the hazard-understating direction (Boann audit M4). Gate each member: drop one whose
    # mass balance is non-finite or over MASS_TOL of its water budget, record why, and build the
    # maps only from the members that passed. A dropped member counts in neither direction.
    MASS_TOL = 0.05
    peaks, arrs, info, grid, hz = [], [], [], None, []
    valid = None
    dropped, said = [], []
    # all before the first run: a value that stops one stops the ensemble now, not hours later
    if ours:
        say("checking the decks of {} member(s) before the first run".format(len(members)))
    cases = [write_member(case, m, os.path.join(out_dir, m["name"]), leave, base) for m in members]
    if ours:
        with deckio.grids_kept():
            check_members(members, cases, cli.solver_key(solver), leave, case, base, precision, say)
    for k, m in enumerate(members):
        folder = os.path.join(out_dir, m["name"])
        p = cases[k]
        say("member {}/{}: {}".format(k + 1, len(members), m["name"]))
        st = cli.run(p, solver=solver, backend=backend, quiet=True, products="none",
                     precision=precision)
        own = _member_warnings(folder)
        said.append((m["name"], [w for w in own if w not in warned]))
        # Boann 14.13.2: a member that wrote no readable peak-depth grid (an external plugin that
        # produced nothing, or a corrupt grid) must be dropped like any other unusable member, not
        # crash the whole ensemble on the read below. cli.run returns normally in that case.
        try:
            mx, xll, yll, dx = outputs.read_grid(os.path.join(folder, "results", "run.max"))
            ar = outputs.read_grid(os.path.join(folder, "results", "run.inittm"))[0]
        except (OSError, ValueError, KeyError) as e:
            # (KeyError, 16.2.1: an empty grid file, or one with no header, has no nrows to read;
            # it stopped the whole ensemble with a traceback after every member had run)
            reason = "the member wrote no readable peak-depth grid ({})".format(
                "no {} in its header".format(e) if isinstance(e, KeyError) else e)
            ext = st.get("external_unverified")
            if ext:
                reason += "; " + ("; ".join(str(x) for x in ext)
                                  if isinstance(ext, (list, tuple)) else str(ext))
            info.append({"name": m["name"],
                         "settings": {k2: v for k2, v in m.items() if k2 != "name"},
                         "case": p, "precision": st.get("precision"), "wall_s": st.get("wall_s"),
                         "mass_error_m3": st.get("mass_error_m3"), "dropped": reason,
                         "warnings": own})
            dropped.append(m["name"])
            say("  member {} dropped from the ensemble: {}".format(m["name"], reason))
            continue
        if grid is None:
            grid = (mx.shape, xll, yll, dx)
        elif grid[0] != mx.shape:
            raise EnsembleError("member {} wrote a {} grid, the first a {}".format(
                m["name"], mx.shape, grid[0]))
        elif (max(abs(xll - grid[1]), abs(yll - grid[2])) > 1e-6 * grid[3]
              or abs(dx - grid[3]) > 1e-9 * grid[3]):
            # 16.2.1: grids of one shape at another place, or of another cell size, were
            # combined cell by cell as if they lined up
            raise EnsembleError(
                "member {} wrote a grid at ({:.10g}, {:.10g}) with {:.10g} m cells, the first at "
                "({:.10g}, {:.10g}) with {:.10g} m cells: their cells do not line up".format(
                    m["name"], xll, yll, dx, grid[1], grid[2], grid[3]))
        held_m = outputs.water_budget_m3(st)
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
                     "case": p, "precision": st.get("precision"), "wall_s": st.get("wall_s"),
                     "reservoir_peak_m3s": st.get("reservoir_peak_m3s"),
                     "reservoir_peak_h": st.get("reservoir_peak_h"),
                     "mass_error_m3": me, "dropped": reason, "warnings": own,
                     "wet_area_m2": float(np.count_nonzero(pk > outputs.DRY)) * dx * dx})
        if reason is not None:
            dropped.append(m["name"])
            say("  member {} dropped from the ensemble: {}".format(m["name"], reason))
            continue
        # the maps cover the cells every member has data for (16.2.1: the first member's cells,
        # so with unlike DEMs a later member's no-data counted as dry, or its flood was cut)
        if valid is None:
            valid = any_valid = np.isfinite(mx)
        else:
            valid, any_valid = valid & np.isfinite(mx), any_valid | np.isfinite(mx)
        peaks.append(pk)
        vp = os.path.join(folder, "results", "run.maxVc")
        if os.path.isfile(vp):
            dvp = os.path.join(folder, "results", "run.maxDV")
            dv = outputs.read_grid(dvp)[0] if os.path.isfile(dvp) else None
            hz.append(arr_classes(mx, outputs.read_grid(vp)[0], dv))
        arrs.append(np.where(np.isfinite(ar) & (ar >= 0), ar, np.inf))
    for w in _in_common(said):
        warned.append(w)
        say("warning: " + w)
    if peaks and int(np.count_nonzero(any_valid & ~valid)):
        warned.append("the members do not have data on the same cells (their DEMs differ): the "
                      "maps leave out the {} cells that some member has no data for".format(
                          int(np.count_nonzero(any_valid & ~valid))))
        say("warning: " + warned[-1])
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
    if n_used > 1 and all(np.array_equal(a, g[0]) for g in (peaks, arrs, hz) for a in g[1:]):
        warned.append("every member gave the same depths, arrival times and hazard, so these maps "
                      "show no spread: what the members vary changes nothing they hold")
        say("warning: " + warned[-1])
    summary = {"case": case, "solver": solver, "members": info, "depths_m": list(depths),
               "members_used": n_used, "members_dropped": dropped,
               "warnings": warned, "crs": crs.as_dict(), "outputs": [{"path": w, "sha256": outputs.sha256(w)}
                                                 for w in written]}
    js = os.path.join(out_dir, "ensemble.json")
    with open(js, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, default=str)
    say("ensemble of {} members ({} used) written to {}".format(
        len(members), n_used, out_dir))
    summary["_path"] = js
    return summary
