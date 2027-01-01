"""The words of a .par deck, and what happens to a word Boann does not read (Boann 14.16.0).

deckio.read_par keeps every word verbatim, and until 14.16.0 nothing looked at the ones no solver
reads: a deck with `rainfal storm.rain` ran to the end with no rain on the grid, no message and a
clean mass balance. Three things happen now:

* ``check(par)``, called as every engine and `boann mesh` read their deck, and (as ``refusal``) by `boann
  run` before anything is solved, REFUSES a word that is a slip of one Boann reads (a letter or two
  off, an underscore or `file` more or less, `word=value`) or another name for it, naming the word
  it takes it for, and a word that stands without the value it needs (all but FLAGS and DEFAULTED);
* ``unread(par, solver)`` lists the other words no Boann solver reads, for run.json's warnings and
  the console (outputs.post_run) and for ensemble.json: the run goes on, since decks written for
  other programs carry words that never meant anything to Boann;
* an interval in seconds (INTERVALS) that is negative or not a number is refused too: it has no
  meaning, and some solvers never got past t = 0 with one. 0 has one, in ZERO;
* a word in QUIET (another program's output or GPU switches, or a word that asks for what Boann
  does anyway) passes in silence, as in every earlier version.

Not covered: a word Boann reads that this solver has no use for (qt_tol without a quadtree), a word
given twice (the last line counts), and the deck of an external solver.

The words of other programs come before the slip test, underscores and a plural s aside. That order
matters: `voutput` is two letters from `outputs`, `stagefile` two from `startfile`, and `limit_slopes`
two from `nolimitslopes`, its opposite.

A new deck word must be added to READ (and to FLAGS if it may stand alone); tests/test_boann_deckwords.py scans the package for words
read from a deck and fails on one that is missing here.
"""
import math
import re

# every word some Boann solver or tool reads from a deck, or answers with a message of its own
READ = frozenset("""
1dfriction advection arrival_bands arrival_depths autocrest autocrest_rise bcifile bdyfile breachfile breakline_heights
breakline_weir_c breakline_width breaklinedem breaklinefile bridge_rules bridgefile cfl cn cnfile
crs culvert_blockage culvert_blockage_method culvert_blockage_trigger culvert_coupling culvert_drawcap
culvert_eqcap culvert_patch_depth culvert_relax culvert_sense culvertfile demfile depthoff dirroot
extent_depths facerule flowlines fpfric frozen frozen_cap frozen_capfile frozen_until ga_dtheta
ga_dthetafile ga_f0 ga_ks ga_ksfile ga_psi ga_psifile ga_recover_h gaugefile ice_n ice_sg
ice_thickness icefile initial_tstep inittm_depth losses lossint manningfile massint ncint
nclassfile ndepth ndepthfile nitcoarse nitconvpad nitconvtable nitcrestheight nitcrests
nitdownscale nitdsgrow nitfloor nitsinuosity nitslopegate nitsubn nittheta nolimitslopes outputs
padapt_deta padapt_fr padaptive padaptive_all pointfile precision qt_areas qt_blockmap qt_channel_buffer
qt_channel_km2 qt_channels qt_coarsest qt_dryskip qt_finest qt_levels qt_line_buffer qt_maxlevel
qt_point_radius qt_relief qt_tile qt_tol rainfall reservoirfile resroot restartfile restartint
return_frac return_fracfile return_k_h runon sampleint saveint scs_dry_h scs_lambda sim_time
snow_ddf snow_tbase snow_tempfile snowmelt sourcecfl startfile structurefile subgrid swe swefile
theta upwind visc xy_units z_units
""".split())

# READ words that name an input file: ensemble.py makes their paths absolute in a member's deck and
# outputs.py hashes the files into run.json. A new one belongs here (tests/test_boann_deckwords.py
# compares this list with the TOML case's). qt_blockmap names files a run writes
FILES = ("demfile", "startfile", "manningfile", "bcifile", "bdyfile", "gaugefile", "rainfall",
         "breachfile", "pointfile", "flowlines", "restartfile", "crs", "reservoirfile",
         "culvertfile", "bridgefile", "breaklinefile", "breaklinedem", "autocrest", "structurefile", "icefile",
         "nclassfile", "ndepthfile", "cnfile", "ga_ksfile", "ga_psifile", "ga_dthetafile",
         "frozen_capfile", "return_fracfile", "snowmelt", "snow_tempfile", "swefile", "qt_areas",
         "qt_levels")

# READ words that are an interval in seconds, and what 0 asks for; one longer than the run asks for
# the same
ZERO = {"saveint": "no snapshots", "massint": "one row, at the end of the run",
        "restartint": "no restart files", "sampleint": "the default", "ncint": "the default"}
INTERVALS = tuple(sorted(ZERO))
# lists of numbers, read only once the run is over (17.0.5: a slip in one cost the run its run.json)
LISTS = {"arrival_depths": ("depths in m", "0.001 0.3 0.6"), "extent_depths": ("depths in m", "0.001 0.3 0.6 1 2 3"),
         "arrival_bands": ("hours", "0.25 0.5 1 2 4")}

# the solvers that neither write nor read a restart file
NO_RESTART = ("accq", "fvq", "subfv")

# words that name one Boann reads: the short names other programs take, and the names Boann's own TOML
# case uses for a deck word it could not be found from by spelling
ALIASES = {"simtime": "sim_time", "nfp": "fpfric", "nfile": "manningfile", "bci": "bcifile",
           "bdy": "bdyfile", "start": "startfile", "friction": "fpfric", "roughness": "fpfric",
           "rain": "rainfall", "rainfile": "rainfall", "roughness_file": "manningfile",
           "roughness_classes": "nclassfile", "roughness_depth_table": "ndepthfile",
           "arrival_depth": "inittm_depth", "dtheta": "ga_dtheta", "ks_file": "ga_ksfile",
           "psi_file": "ga_psifile"}

# words that only describe a run and lie a letter or two from one Boann reads
DESCRIBES = frozenset("depth end_time run_id run_no runname runno sim_title start_date "
                      "start_time".split())

# a known word with one of these after it (rainfall_mm, storm_id) is a word of its own, not a slip
QUALIFIERS = frozenset("cm date ft h hr hrs id in label m min mm name no note num s sec "
                       "time".split())

# READ words that mean something standing alone
FLAGS = frozenset("""
1dfriction advection depthoff nitcoarse nitconvtable nitcrests nitdownscale nitfloor nitsinuosity
nitsubn nolimitslopes padaptive padaptive_all qt_channels qt_dryskip runon sourcecfl upwind
""".split())

# READ words that standing alone leave Boann's own default in place, which the run then uses: named
# in a warning. Every other READ word with no value stops the run. `rainfall # storm.rain` ran with
# no rain, a bare `cnfile` or `swefile` lost the runoff or the melt, and some engines took a number
# with no value as 1, all as silently as a misspelt word
DEFAULTED = frozenset("""
arrival_bands arrival_depths bridge_rules crs culvert_blockage culvert_blockage_method
culvert_blockage_trigger culvert_coupling culvert_drawcap culvert_eqcap culvert_patch_depth
culvert_relax culvert_sense extent_depths lossint outputs restartint xy_units z_units
""".split())

# the solver a deck written for another program asks for. Boann takes its solver from --solver or
# the TOML case, never from these, so an fv1 deck run without --solver runs ACC
SCHEMES = {"fv1": ("fv", "fvq", "subfv"), "fv2": ("fv2", "fv2h"), "dg2": ("dg2",), "mwdg2": ("dg2",)}

# words with nothing to say: output, logging and GPU switches of other programs, the scheme word of
# the inertial decks every solver is given, the DG2 limiter Boann has on by default, and the note a
# TOML case may carry about its fine DEM
QUIET = frozenset("""
acceleration ascheader ascii_out binary_out calcarea calcmeandepth calcvolume checkpoint comp_out cuda
debug dx_fine elevoff gzip hazard limitslopes log maxdepthonly metal mint_hk nch netcdf_out
output_precision overpass overpassfile physicalinflow profiles qloutput qoutput routing_mass_check sgcvoutput
stagefile standard_extensions_out toutput v voutput voutput_max voutput_stage vtkoff
""".split())

# words of other programs that can change the water, the timing or what a grid holds, and that
# Boann does not read. Listed so they are never taken for a slip of a word it does read
FOREIGN = frozenset("""
acc_nugrid adaptoff binarystartfile ch_dynamic ch_start_h chainageoff chanmask damfile
dammask depththresh dg2depththresh dg2thindepth_tstep dhlin diffusive diffusive_froude_thresh dir
dist_routing drain_nodata drycheckoff dynamicrainfile dynsw epsilon evaporation gravity htol hwfv1
inf infilfile infiltration kill krivodonovathresh l latlong linklist loadcheck max_froude maxint
momentumthresh multiriverfile nodata_elevation porfile qfile qlimfact rainfallmask
rainfallrouting resettimeinit restart riverfile roe roe_slow routesfthresh routing routingspeed
saveint_max sgc2 sgc_enable sgca sgca_mode sgcbank sgcbed sgcbfh_mode sgccat_area sgcchan
sgcchangroup sgcchanprams sgcd8 sgcdirnfile sgclevee sgcm sgcmanningfile sgcn sgcp sgcr sgcs
sgcwidth startelev startq startq2d steady steadytol trackfile tracker ts_multiple tstart weir
weirfile
""".split())

KNOWN = READ | QUIET | FOREIGN | frozenset(SCHEMES)


NEEDS_VALUE = READ - FLAGS - DEFAULTED
CHOICES = {"losses": "a method: scs, greenampt or none",
           "frozen": "a class: restricted, limited or unlimited",
           "visc": "a model: wu [C3D [C2D]], or off"}


def _bare(w):
    return re.sub(r"[^a-z0-9]", "", w)


_BARE_READ = {_bare(w): w for w in sorted(READ)}
_BARE_OTHER = {_bare(w): w for w in sorted(KNOWN - READ)}
_BARE_KNOWN = frozenset(_BARE_READ) | frozenset(_BARE_OTHER)
_BARE_ALIAS = {_bare(w): m for w, m in ALIASES.items()}
_BARE_DESCRIBES = frozenset(_bare(w) for w in DESCRIBES)
_COMMENTED = re.compile(r"//|/\*|--|[%!;'\"]")      # comment marks of other languages


def distance(a, b):
    """Edits from a to b: insert, delete, replace, or swap two neighbours (one edit each)."""
    p2, p1 = None, list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        row = [i]
        for j, cb in enumerate(b, 1):
            d = min(p1[j] + 1, row[j - 1] + 1, p1[j - 1] + (ca != cb))
            if i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                d = min(d, p2[j - 2] + 1)
            row.append(d)
        p2, p1 = p1, row
    return p1[-1]


def _other(b):
    """The word of another program whose letters b has (stage_file, voutputs), or None."""
    return _BARE_OTHER.get(b) or (_BARE_OTHER.get(b[:-1]) if b.endswith("s") else None)


def _limit(b, known):
    """How many edits still make b a slip of `known`: one in a word of 4 to 7 letters, two in a
    longer one. The `file` that ends so many words is not counted, or `tidefile` would be a slip
    of `icefile`; a three-letter word is one edit from too much, unless it carries that ending."""
    if not known.endswith("file"):
        return 0 if len(known) < 4 else 1 if len(known) < 8 else 2
    stem = len(known) - 4
    if b.endswith("file") and stem < 3:         # infile is not cnfile
        return 0
    return 1 if stem < 8 else 2


def near(b, words):
    """(edits, word) of the nearest of `words` (letters and digits only) that b is a slip of."""
    best = None
    for k in sorted(words):
        if abs(len(k) - len(b)) <= 2:
            d = distance(b, k)
            if d <= _limit(b, k) and (best is None or d < best[0]):
                best = (d, k)
    return best


def meant(word):
    """The word Boann reads that `word` is a slip of, or None (also for a word it knows)."""
    w = word.lower()
    if w in KNOWN or _COMMENTED.match(w):
        return None
    head = re.split(r"[=:,]", w, maxsplit=1)[0]
    if head != w and head:                      # cfl=0.5, cfl:0.5
        return head if head in READ else meant(head)
    b = _bare(w)
    if b in _BARE_READ:                         # rain_fall
        return _BARE_READ[b]
    if b in _BARE_ALIAS:
        return _BARE_ALIAS[b]
    if _other(b) or b in _BARE_DESCRIBES:
        return None
    stem, _sep, last = w.rpartition("_")
    if last in QUALIFIERS and _bare(stem) in _BARE_KNOWN | _BARE_DESCRIBES:
        return None
    one = b[:-1] if b.endswith("s") else b      # Manning-file, breach, culverts, rainfallfile
    for form in (b + "file", one, one + "file", b[:-4] if b.endswith("file") else ""):
        if form in _BARE_READ:
            return _BARE_READ[form]
    got = near(b, _BARE_READ)
    if got is None:
        return None
    other = near(b, _BARE_OTHER)                # stagefil is stagefile, not startfile
    return None if other and other[0] < got[0] else _BARE_READ[got[1]]


def slips(par):
    """[(word, the word it is taken for)] of a deck's words."""
    return [(w, m) for w, m in ((w, meant(w)) for w in par) if m]


def slip_message(found):
    says = []
    for w, m in found:
        joined = re.match(r"[^=:,]+([=:,])", w)
        if _bare(w) in ("friction", "manning", "mannings", "roughness"):
            hint = "fpfric' for one value or 'manningfile' for a grid?"
        elif _bare(w) == "arrivaldepth":
            hint = ("inittm_depth' for the depth that counts as arrived, or 'arrival_depths' for "
                    "the depths of the maps?")
        else:
            hint = "{}'{}?".format(m, ", with a space, not '{}', before its value".format(
                joined.group(1)) if joined else "")
        says.append("'{}' (did you mean '{})".format(w, hint))
    return ("the deck has {} Boann does not read: {}. Boann stops rather than run the case "
            "without {}; correct the deck, or put a # before the line to leave it out".format(
                "a word" if len(found) == 1 else "words", ", ".join(says),
                "it" if len(found) == 1 else "them"))


def refusal(par):
    """Why a deck's words stop the run, or None: a slip of a word Boann reads, or one with no
    value that asks for nothing without it."""
    found = slips(par)
    if found:
        return slip_message(found)
    empty = [w for w in par if w in NEEDS_VALUE and par[w] is True]
    if empty:
        return ("the deck gives no value for {}. Boann stops rather than run the case without {}; "
                "give the value, or put a # before the line to leave it out".format(
                    " and ".join("'{}'{}".format(w, " (it needs {})".format(CHOICES[w])
                                             if w in CHOICES else "") for w in empty),
                    "it" if len(empty) == 1 else "them"))
    for w in INTERVALS:
        v = _seconds(par, w)
        if v is not None and not v >= 0.0:
            return "the deck's {} is {}: give an interval in seconds, or 0 for {}".format(
                w, par[w], ZERO[w])
    why = bad_list(par)
    if why:
        return why
    v = _seconds(par, "initial_tstep")
    if v is not None and not v > 0.0:
        return "the deck's initial_tstep is {}: give a time step in seconds, over 0".format(
            par["initial_tstep"])
    return None


def bad_list(par, words=tuple(LISTS)):
    """What to say of a list of depths or hours that is not one, or None."""
    from .outputs import parse_list
    for w in words:
        try:
            got = parse_list(par.get(w), (0.0,))
        except ValueError:
            got = ()
        if not got or not all(math.isfinite(v) for v in got):
            return "the deck's {} is {}: give {} as numbers only, such as {}".format(w, par[w], *LISTS[w])
    return None


def _seconds(par, w):
    """The number a deck gives for w, NaN for a word that is none; None without a value."""
    try:
        return None if par.get(w) in (None, True) else float(par[w])
    except ValueError:
        return math.nan


def wants(par, w):
    """True when a deck gives an interval w that is one."""
    return 0.0 < (_seconds(par, w) or 0.0) < math.inf


def restart_note(par, solver):
    """What to say of restartint in a deck run with a solver that has no restart files, or None."""
    if solver in NO_RESTART and wants(par, "restartint"):
        return ("the deck's restartint does nothing: solver {} writes no restart file, so this run "
                "cannot be picked up if it stops (acc, fv, fv2, fv2h, dg2 and nit write them)".format(
                    solver))
    return None


def check(par):
    """Stop (EngineError) on a deck whose words Boann must not run past (refusal)."""
    why = refusal(par)
    if why:
        from .deckio import EngineError
        raise EngineError(why)


def unread(par, solver=None):
    """Warnings, for run.json, on the deck's words that no Boann solver reads. None for an external
    solver, whose own words Boann cannot know."""
    if solver == "external":
        return []
    out = []
    asked = [w for w in par if w in SCHEMES]
    if asked and solver and not any(solver in SCHEMES[w] for w in asked):
        out.append("the deck asks for {} but this is a run of solver {}: Boann takes its solver "
                   "from --solver (or [solver] name in a TOML case), not from the deck".format(
                       " and ".join(asked), solver))
    foreign, unknown, out_of_use = [], [], []
    for w in sorted(par):
        if w in READ or w in SCHEMES or meant(w):
            continue
        if _COMMENTED.match(w):
            out_of_use.append(w)
            continue
        other = w if w in KNOWN else _other(_bare(w))
        if other is None:
            unknown.append(w)
        elif other in FOREIGN:
            foreign.append(w)
    if foreign:
        out.append("the deck has {} of another program that Boann does not read, so this run is "
                   "without what {} for: {}".format(
                       "a word" if len(foreign) == 1 else "words",
                       "it asks" if len(foreign) == 1 else "they ask", ", ".join(foreign)))
    if unknown:
        out.append("the deck has {} Boann does not know and did not use: {} (check the "
                   "spelling)".format("a word" if len(unknown) == 1 else "words",
                                      ", ".join(unknown)))
    empty = sorted(w for w in par if w in DEFAULTED and par[w] is True)
    if empty:
        out.append("the deck gives no value for {}: Boann's default was used".format(
            ", ".join(empty)))
    zero = [w for w in INTERVALS if ZERO[w] == "the default" and _seconds(par, w) == 0.0]
    if zero:
        out.append("the deck gives 0 for {}, which is no interval: Boann's default was used".format(
            " and ".join(zero)))
    sim = _seconds(par, "sim_time") or math.inf
    longer = [w for w in INTERVALS if ZERO[w] == "the default" and
              ((_seconds(par, w) or 0.0) > sim or _seconds(par, w) == math.inf)]
    if longer:
        out.append("the deck's {} longer than the run: Boann's default was used".format(
            " and ".join("{} ({} s)".format(w, par[w]) for w in longer) +
            (" is" if len(longer) == 1 else " are")))
    note = restart_note(par, solver)
    if note:
        out.append(note)
    limit = {w: str(v).strip().lower() for w, v in par.items() if w == "limitslopes"}
    if solver == "dg2" and "nolimitslopes" not in par and set(limit.values()) & {
            "0", "0.0", "off", "no", "false"}:          # a word of QUIET, whose value no one reads
        out.append("the deck's 'limitslopes {}' does not turn DG2's slope limiter off: the word that does is "
                   "nolimitslopes".format(par["limitslopes"]))
    if out_of_use:
        out.append("the deck has {} that look{} commented out and {} left out: {} (Boann's comment "
                   "mark is #)".format("a line" if len(out_of_use) == 1 else "lines",
                                       "s" if len(out_of_use) == 1 else "",
                                       "was" if len(out_of_use) == 1 else "were",
                                       ", ".join(out_of_use)))
    return out
