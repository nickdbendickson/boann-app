"""Single or double precision for every solver, on the CPU build and on a GPU (Boann 16.1.0).

`--precision single|double` (`precision` in a .par deck or a TOML case's [solver] table, or
DAMSAFETY_MF_PRECISION) sets the numbers a run computes in: single is 32-bit (float32), double 64-bit
(float64). `auto`, the default, is what each solver has always run in:

              CPU build     GPU (Metal, OpenCL)
  acc, accq   double        single
  nit         double        single
  fv, fv2, fv2h, dg2, fvq, subfv   single everywhere

One kernel source per solver serves both. ACC, accq and NIT name their number type in the kernels
(`real`, `nreal`). The finite-volume kernels are written in float; to_double() makes their double text from
that source as the OpenCL text is made (opencl_backend.translate), so the two cannot drift apart and the
single build's source is untouched.

Double needs 64-bit arithmetic in the device. The CPU has it, and so has an OpenCL GPU that lists
cl_khr_fp64. No Apple GPU has it (the Metal language has no double type): asked for by name, Metal in
double stops with a message; under `--backend auto` the CPU build runs. A run never drops to single
on its own.
"""
import os
import re

import numpy as np

ENV = "DAMSAFETY_MF_PRECISION"
WORDS = {"auto": "auto", "single": "single", "double": "double", "f32": "single", "f64": "double",
         "float32": "single", "float64": "double", "32": "single", "64": "double",
         "32.0": "single", "64.0": "double"}        # a TOML case's 64 is written to its deck as 64.0


def word(value, what="precision"):
    """'auto', 'single' or 'double' from a user's word (None and '' are auto); ValueError otherwise."""
    if value is None or value is True or str(value).strip() == "":
        return "auto"
    w = WORDS.get(str(value).strip().lower())
    if w is None:
        raise ValueError("unknown {} {!r} (auto, single or double)".format(what, value))
    return w


def wanted(value=None, par=None):
    """The precision of a run: the caller's word (--precision), else the deck's, else the
    environment's, else auto. auto leaves it to the next of them."""
    w = word(value)
    if w == "auto" and par is not None:
        w = word(par.get("precision"), "precision in the deck")
    if w == "auto":
        w = word(os.environ.get(ENV), ENV)
    return w


def from_argv(argv):
    """(the word after --precision or None, argv without them), for the engines' own command lines."""
    left, w, words = [], None, iter(argv)
    for x in words:
        k, eq, v = x.partition("=")
        if k not in ("--precision", "-precision"):
            left.append(x)
            continue
        w = v if eq else next(words, "")                # given twice, the last one counts
        try:
            if not w:
                raise ValueError("--precision needs a word: auto, single or double")
            word(w)
        except ValueError as e:                         # the deck's name, where the word was left out
            raise SystemExit("ERROR: " + str(e))
    return w, left


def name(real):
    """'float32' or 'float64', as the stats and restart files name it."""
    return "float64" if np.dtype(real) == np.float64 else "float32"


# -- the double text of a kernel file written in float ---------------------------------------------

# a floating literal: 1.0f, 1.0e-3f, 3.0e38f; not the tail of a hex number or a name
_LITERAL = re.compile(r"(?<![\w.])((?:\d+\.\d*|\.\d+|\d+(?=[eE]))(?:[eE][-+]?\d+)?)[fF]\b")

# as_type<uint>(x) on a double: the kernels take the bits of a wave speed for an atomic max on a 32-bit
# word, which stays single (it only sets the time step, and is rounded the same way everywhere)
_BITS = """
inline uint mf_bits32(double v) {
    float f = (float)v;
    return as_type<uint>(f);
}
"""


def to_double(text):
    """A finite-volume kernel file, or its cpu_kernels_*.cpp, in double.

    - every float is a double and every literal loses its f;
    - st, the state words, is a buffer of 32-bit words some of which hold a float: those move to
      doubles after the S_WORDS words (backends.real_layout makes the room, fvdeck._f reads them);
      the integer words, the atomics and the two wave speeds held as float bits stay where they are;
    - the flow booked at the grid's edge takes the two-word form the kernels use where it rains
      (mf_book), 6e-8 m3/s in place of 1e-4; the sub-grid kernels, which take no rain, have MF_FINE
      for it."""
    s = text.replace("\r\n", "\n")
    s = s.replace("as_type<float>(", "as_type<@f@>(").replace("as_type<uint>(", "mf_bits32(")
    s = re.sub(r"\(device float\s*\*\)\s*st\b", "(device double*)(st + S_WORDS)", s)
    s = re.sub(r"(\bmf_book(?:ed)?\([^;]*?)p\.rain != 0u\)", r"\1true)", s)
    s = s.replace("#define MF_FINE false", "#define MF_FINE true")
    s = re.sub(r"\bfloat\b", "double", s)
    s = _LITERAL.sub(r"\1", s)
    s = s.replace("as_type<@f@>(", "as_type<float>(")
    if "mf_bits32(" in s:
        m = re.search(r"(?m)^struct Params \{", s)
        s = s[:m.start()] + _BITS.lstrip("\n") + "\n" + s[m.start():]
    return s
