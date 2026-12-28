"""Speed test of the GPU flood engine: one synthetic dam-break valley run on the Apple GPU,
on the CPU build of the same kernels, and through another program given with --ref-exe (run as
`EXE run.par` in the deck folder), with the floods compared. Prints a table and writes metalflood_bench.json.

    <QGIS python> -m DamSafety_Core.boann.hydro.bench [--size small|medium|large]
        [--case valley|diagonal|compact] [--solver acc|fv|fv2|dg2|subfv] [--profile]
        [--ref-exe PATH] [--ref-threads N] [--no-cpu] [--out DIR]

small: 300 x 500 cells (10 m), 2 h.   medium: 800 x 1400 (5 m), 2 h.   large: 1600 x 2800
(2.5 m), 1 h (4.5 M cells; the CPU build is skipped there unless --cpu).

--case (Boann 5.2.0): valley, the meandering west-to-east valley (the default, as before);
diagonal, a narrow corner-to-corner valley whose wet window is mostly dry ground; compact, a
breach onto a flat closed plain whose window is mostly water. --solver runs another Boann
solver on the same deck (a --ref-exe program is run for acc only). --profile prints where each
Boann run's time went (cli.profile_lines: GPU time per step and per kernel, Python's encoding
time, the wet share of the window) and writes it into the JSON; it changes no result. For a real
deck (Lake Delhi), use `boann.py run DECK.par --profile --stats-json stats.json` instead."""
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

from . import backends as be
from . import precision as pr
from . import cli
from . import score

SIZES = {"small": dict(ny=300, nx=500, dx=10.0, peak_cms=800.0, sim_s=7200.0),
         "medium": dict(ny=800, nx=1400, dx=5.0, peak_cms=1200.0, sim_s=7200.0),
         "large": dict(ny=1600, nx=2800, dx=2.5, peak_cms=1200.0, sim_s=3600.0)}


CASES = ("valley", "diagonal", "compact")


def _spec(solver, precision="auto"):
    """The kernel Spec whose CPU library the solver runs on."""
    if solver == "subfv":
        from . import subfv_backend
        return be.double_spec(subfv_backend.SUBFV_SPEC) if precision == "double" else subfv_backend.SUBFV_SPEC
    if solver in ("nit", "subli"):
        from . import nit_backend
        return nit_backend.NIT_SPEC_F32 if precision == "single" else nit_backend.NIT_SPEC
    if solver in ("acc", "acc9"):
        from . import acc9_backend
        return acc9_backend.ACC9_GPU_SPEC if precision == "single" else acc9_backend.ACC9_SPEC
    spec = {"fv": be.FV_SPEC, "fv2": be.FV2_SPEC, "fv2h": be.FV2H_SPEC, "dg2": be.DG2_SPEC}[solver]
    return be.double_spec(spec) if precision == "double" else spec


def _deck(folder, size, case="valley"):
    from . import cases
    s = SIZES[size]
    extra = ["hazard", "inittm_depth 0.003"]
    if case == "valley":
        return cases.valley_deck(folder, ny=s["ny"], nx=s["nx"], dx=s["dx"],
                                 peak_cms=s["peak_cms"], sim_s=s["sim_s"], hole=False,
                                 extra=extra)
    make = cases.diagonal_valley_deck if case == "diagonal" else cases.compact_deck
    return make(folder, ny=s["ny"], nx=s["nx"], dx=s["dx"], peak_cms=s["peak_cms"],
                sim_s=s["sim_s"], extra=extra)


def _read(path):
    with open(path) as f:
        for _ in range(6):
            f.readline()
        return np.loadtxt(f, ndmin=2)


def _compare(ref_dir, dir_):
    out = {}
    for ext in ("max", "maxVc", "inittm"):
        a = _read(os.path.join(ref_dir, "results", "run." + ext))
        b = _read(os.path.join(dir_, "results", "run." + ext))
        if ext == "inittm":
            m = (a >= 0) & (b >= 0)
        else:
            m = (a > 0.003) | (b > 0.003)
        d = np.abs(a - b)[m]
        out[ext] = {"mean_abs": round(float(d.mean()), 4) if d.size else 0.0,
                    "p95_abs": round(float(np.percentile(d, 95)), 4) if d.size else 0.0}
    a = _read(os.path.join(ref_dir, "results", "run.max")) > 0.1
    b = _read(os.path.join(dir_, "results", "run.max")) > 0.1
    out["csi_0.1m"] = round(float((a & b).sum() / max((a | b).sum(), 1)), 4)
    sc = score.score(b, a)                       # 14.13.0: F1 and MCC beside CSI (score.py)
    for k in ("f1", "mcc"):
        out[k + "_0.1m"] = None if sc[k] is None else round(sc[k], 4)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", choices=sorted(SIZES), default="medium")
    ap.add_argument("--case", choices=CASES, default="valley",
                    help="valley (default), diagonal (mostly dry window) or compact (mostly wet)")
    ap.add_argument("--solver", default="acc", help="acc (default), fv, fv2, dg2 or subfv")
    ap.add_argument("--precision", default=None, type=str.lower, choices=("auto", "single", "double"),
                    help="as for boann run")
    ap.add_argument("--profile", action="store_true",
                    help="print and save where each Boann run's time went (no result changes)")
    ap.add_argument("--ref-exe", default=None,
                    help="another program that reads the same .par deck, to time and compare with")
    ap.add_argument("--ref-threads", type=int, default=0,
                    help="OMP_NUM_THREADS for --ref-exe (0 = leave it unset)")
    ap.add_argument("--no-cpu", action="store_true", help="skip the one-core CPU build")
    ap.add_argument("--cpu", action="store_true", help="run the CPU build even for 'large'")
    ap.add_argument("--out", default=".")
    args = ap.parse_args(argv)

    work = tempfile.mkdtemp(prefix="metalflood_bench_")
    s = SIZES[args.size]
    try:
        solver = cli.solver_key(args.solver)
        mod = cli.solver_module(solver)
        precision = pr.wanted(args.precision)
    except (cli.CliError, ValueError) as e:
        ap.error(str(e))
    info = {"size": args.size, "case": args.case, "solver": solver,
            "boann": cli.BOANN_VERSION, "cells": s["ny"] * s["nx"], "cell_m": s["dx"],
            "precision": precision,
            "sim_h": s["sim_s"] / 3600.0, "machine": platform.machine(),
            "system": platform.platform(), "python": sys.version.split()[0],
            "engine": mod.VERSION, "runs": {}}
    ok, why = be.metal_available()
    if ok and precision == "double":
        ok, why = False, be.NO_METAL_DOUBLE
    info["metal"] = why
    print("GPU flood engine speed test: {} {} ({:,} cells of {:g} m, {:g} h of flood), solver {}"
          .format(args.size, args.case, info["cells"], s["dx"], info["sim_h"], solver))
    print("Metal: " + (why if ok else "not available ({})".format(why)))

    runs = []
    if ok:
        runs.append("metal")
    # Boann 6.8.1: a prebuilt library counts as well as a compiler (a Windows install has the
    # first and not the second)
    if not args.no_cpu and (args.size != "large" or args.cpu) and be.cpu_available(_spec(solver, precision)):
        runs.append("cpu")
    ref_exe = args.ref_exe
    if ref_exe and solver == "acc":
        runs.append("ref")
    try:
        for name in runs:
            d = os.path.join(work, name)
            par = _deck(d, args.size, args.case)
            print("running {} ...".format(name), flush=True)
            t0 = time.time()
            if name == "ref":
                env = dict(os.environ)
                if args.ref_threads:
                    env["OMP_NUM_THREADS"] = str(args.ref_threads)
                argv = [ref_exe, "run.par"]
                r = subprocess.run(argv, cwd=d, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-tainted-env-args.dangerous-subprocess-use-tainted-env-args -- local speed test: fixed argv list, no shell, the user's own program
                wall = time.time() - t0
                info["runs"][name] = {"wall_s": round(wall, 2), "exe": ref_exe,
                                      "threads": args.ref_threads or os.cpu_count(),
                                      "exit": r.returncode}
            else:
                st = cli.run(par, solver=solver, backend=name, quiet=True, profile=args.profile,
                             precision=args.precision)
                wall = time.time() - t0
                info["runs"][name] = {"wall_s": round(wall, 2), "device": st["device"],
                                      "steps": st["steps"],
                                      "mass_error_pct": round(100.0 * st["mass_error_m3"]
                                                              / max(st["injected_m3"], 1.0), 6)}
                if st.get("profile"):
                    info["runs"][name]["profile"] = st["profile"]
                    if args.profile:
                        for line in cli.profile_lines(st):
                            print("  " + line)
            print("  {}: {:.1f} s".format(name, wall), flush=True)
        ref = "ref" if "ref" in runs else ("cpu" if "cpu" in runs else None)
        for name in runs:
            if ref and name != ref:
                info["runs"][name]["vs_" + ref] = _compare(os.path.join(work, ref),
                                                           os.path.join(work, name))
    finally:
        shutil.rmtree(work, True)

    print("\n{:<10} {:>10} {:>9}   {}".format("engine", "wall (s)", "speed-up", "notes"))
    base = info["runs"].get("cpu") or info["runs"].get("ref")
    for name, r in info["runs"].items():
        sp = base["wall_s"] / r["wall_s"] if base and r["wall_s"] > 0 else float("nan")
        note = r.get("device") or "{}, {} threads".format(os.path.basename(r.get("exe", "")), r.get("threads"))
        print("{:<10} {:>10.1f} {:>8.1f}x   {}".format(name, r["wall_s"], sp, note))
        for k, v in sorted(r.items()):
            if k.startswith("vs_"):
                print("{:<10} {} {}".format("", k, json.dumps(v)))
    os.makedirs(os.path.abspath(args.out), exist_ok=True)     # Boann 6.8.1: --out need not exist
    out = os.path.join(os.path.abspath(args.out), "metalflood_bench.json")
    with open(out, "w") as f:
        json.dump(info, f, indent=1)
    print("\nwritten: " + out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
