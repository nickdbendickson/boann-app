"""Restart files: a run's whole state every `restartint` seconds of simulated time, and a run
that picks up from one (`restartfile` in the case, or `boann run --restart FILE`).

A restart file (`<resroot>.restart.npz`, replaced each time) holds every engine buffer, the run
loop's counters, the text of the result logs written so far and the product samplers' state.
On the CPU build a resumed run writes the same result files, byte for byte, as a run that never
stopped (tests/test_boann_restart.py); on a GPU it continues the same state. Checkpoints are
taken at batch ends, so taking them changes no result.

A restart file is refused for a different case file (its SHA-256), solver, Boann version, grid
or backend precision. A run with an in-terrain breach file cannot write or use one yet.
"""
import hashlib
import json
import os

import numpy as np

from .version import BOANN_VERSION

# set by `boann run --restart` while it runs (cli.py); a case's restartfile key also works
RESUME = None


class RestartError(RuntimeError):
    pass


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Checkpoints(object):
    """One run's restart files. engine: the solver's name; shape: its grid."""

    def __init__(self, par_path, par, root, engine, shape, precision, breach=False):
        self.root = root
        base = os.path.dirname(os.path.abspath(par_path))
        v = par.get("restartint")
        self.interval = float(v) if v not in (None, True, "") else 0.0
        self.next_t = self.interval if self.interval > 0 else float("inf")
        rf = RESUME or par.get("restartfile")
        self.resume_path = None
        if rf not in (None, True, ""):
            self.resume_path = rf if os.path.isabs(rf) else os.path.join(base, rf)
        self.meta = {"boann_version": BOANN_VERSION, "engine": engine,
                     "case_sha256": _sha(par_path), "shape": list(shape),
                     "precision": str(np.dtype(precision))}
        if breach and (self.interval > 0 or self.resume_path):
            raise RestartError("restart files do not cover an in-terrain breach yet: remove "
                               "restartint / restartfile, or the breach file")
        self.path = root + ".restart.npz"
        self.written = 0

    @property
    def active(self):
        return self.interval > 0 or self.resume_path is not None

    def due(self, t):
        return t >= self.next_t - 1e-9 * max(1.0, t)

    def save(self, t, arrays, state, logs=None, tracker=None):
        """Write the restart file for time t (atomically: a crash mid-write keeps the last)."""
        # by key, so a backend that copies on demand reads each buffer back first
        blob = {"a__" + k: np.array(arrays[k], copy=True) for k in list(arrays.keys())}
        st = dict(state)
        st["t"] = float(t)
        meta = dict(self.meta, t=float(t))
        blob["meta"] = np.frombuffer(json.dumps(meta).encode(), np.uint8)
        blob["state"] = np.frombuffer(json.dumps(st, default=_jsonable).encode(), np.uint8)
        for k, text in (logs or {}).items():
            blob["log__" + k] = np.frombuffer(text.encode("utf-8"), np.uint8)
        if tracker is not None:
            for k, v in tracker.state().items():
                blob["trk__" + k] = np.asarray(v)
        tmp = self.path + ".part.npz"
        np.savez(tmp, **blob)
        os.replace(tmp, self.path)
        self.written += 1
        while self.next_t <= t + 1e-9 * max(1.0, t):
            self.next_t += self.interval

    def load(self):
        """(t, arrays, state, logs, tracker state) of the restart file to resume from."""
        p = self.resume_path
        if not os.path.isfile(p):
            raise RestartError("no restart file {}".format(p))
        with np.load(p, allow_pickle=False) as z:
            meta = json.loads(bytes(z["meta"]).decode())
            for k in ("engine", "case_sha256", "shape", "precision", "boann_version"):
                if meta.get(k) != self.meta[k]:
                    raise RestartError("restart file {} is for a different {} ({} here, {} in "
                                       "the file)".format(p, k.replace("_", " "), self.meta[k],
                                                          meta.get(k)))
            state = json.loads(bytes(z["state"]).decode())
            arrays = {k[3:]: z[k].copy() for k in z.files if k.startswith("a__")}
            logs = {k[5:]: bytes(z[k]).decode("utf-8") for k in z.files if k.startswith("log__")}
            trk = {k[5:]: z[k].copy() for k in z.files if k.startswith("trk__")}
        t = float(state["t"])
        if self.interval > 0:
            self.next_t = self.interval
            while self.next_t <= t + 1e-9 * max(1.0, t):
                self.next_t += self.interval
        return t, arrays, state, logs, trk


def restore_arrays(dst, saved):
    """Copy saved buffers into the engine's (in place, so a GPU / OpenCL backend sees them)."""
    for k, v in saved.items():
        a = dst[k]
        if a.shape != v.shape or a.dtype != v.dtype:
            raise RestartError("restart buffer {} is {} {}, the engine's {} {}".format(
                k, v.shape, v.dtype, a.shape, a.dtype))
        a[...] = v


def _jsonable(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    raise TypeError("not JSON: {!r}".format(type(o)))


def for_run(par_path, root, engine, shape, precision, breach=False):
    """Checkpoints for this run, or None when it neither writes nor resumes a restart file."""
    from .deckio import read_par
    par = read_par(par_path)
    if RESUME is None and par.get("restartint") in (None, True, "") and \
            par.get("restartfile") in (None, True, ""):
        return None
    ck = Checkpoints(par_path, par, root, engine, shape, precision, breach)
    return ck if ck.active else None
