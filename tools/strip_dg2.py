"""Take the DG2 solver out of a copy of vendored Boann, for public builds.

Up to Boann 11 its DG2 solver (engine_dg2.py, kernels_dg2.metal, cpu_kernels_dg2.cpp) used a
reconstruction that had to be rewritten clean-room; Boann 12.0.0 did that rewrite, so the DG2
in this copy is the clean-room one. Public builds still leave DG2 out until that is signed off:

    python tools/build_bundle.py --no-dg2
    python tools/build_qgis_plugin.py --no-dg2

This works on the COPY a build makes, never on vendor/boann itself. The app sees the missing
engine file and stops offering dg2 (engine.solvers()).
"""
import os
import sys

DG2_FILES = ("engine_dg2.py", "kernels_dg2.metal", "cpu_kernels_dg2.cpp")
NOTE = ("This copy of Boann was built without the DG2 solver (public build). The other solvers\n"
        "(acc, fv, fv2, nit) are complete. Up to Boann 11 the DG2 solver used a reconstruction\n"
        "that had to be rewritten clean-room; Boann 12.0.0 did that rewrite. Public builds still\n"
        "leave DG2 out until that is signed off.\n")


def strip(boann_root):
    """Remove DG2 from boann_root (the folder holding the boann package). Returns the paths
    removed."""
    hydro = os.path.join(boann_root, "boann", "hydro")
    if not os.path.isfile(os.path.join(hydro, "cli.py")):
        raise RuntimeError("{} holds no boann package".format(boann_root))
    gone = []
    for n in DG2_FILES:
        p = os.path.join(hydro, n)
        if os.path.isfile(p):
            os.remove(p)
            gone.append(p)
    gone += strip_prebuilt(os.path.join(hydro, "prebuilt"))
    _guard_init(os.path.join(hydro, "__init__.py"))
    for init in (os.path.join(hydro, "__init__.py"), os.path.join(boann_root, "boann", "__init__.py")):
        _drop_dg2_names(init)
    for d, _dirs, names in os.walk(hydro):      # cached bytecode of the engine
        for n in names:
            if "dg2" in n.lower() and n.endswith(".pyc"):
                os.remove(os.path.join(d, n))
                gone.append(os.path.join(d, n))
    _verify(boann_root)
    with open(os.path.join(boann_root, "NO_DG2.txt"), "w", encoding="utf-8") as f:
        f.write(NOTE)
    return gone


def _verify(boann_root):
    """Fail loudly if any DG2 code could still ship. DG2 is held out of public builds for a
    licensing reason and the vendored Boann keeps changing, so a silent miss is not acceptable:
    a DG2-named source, kernel, prebuilt library or bytecode file that DG2_FILES did not list, or
    a surviving DG2 re-export in boann/__init__.py (which would also break `import boann`), must
    stop the build rather than pass unnoticed."""
    pkg = os.path.join(boann_root, "boann")
    stray = []
    for d, _dirs, names in os.walk(pkg):
        for n in names:
            if "dg2" in n.lower():
                stray.append(os.path.relpath(os.path.join(d, n), boann_root))
    if stray:
        raise RuntimeError("strip_dg2: DG2 files remain after stripping: {}. The vendored Boann "
                           "added or renamed a DG2 file; update DG2_FILES in strip_dg2.py."
                           .format(", ".join(sorted(stray))))
    top = os.path.join(pkg, "__init__.py")
    if os.path.isfile(top):
        with open(top, encoding="utf-8") as f:
            text = f.read()
        leaked = [t for t in ("engine_dg2", "DG2_NAME", "DG2_VERSION", "run_par_dg2") if t in text]
        if leaked:
            raise RuntimeError("strip_dg2: boann/__init__.py still references {} after stripping. "
                               "The vendored Boann's re-exports changed; update strip_dg2.py."
                               .format(", ".join(leaked)))


def _guard_init(path):
    """boann/hydro/__init__.py imports engine_dg2 by name; make that import optional (Boann's
    command line already says "not in this copy" for a missing solver)."""
    with open(path, encoding="utf-8") as f:
        lines = f.read().split("\n")
    out, found = [], False
    for ln in lines:
        if ln.startswith("from .engine_dg2 import"):
            found = True
            out += ["try:  # DG2 left out of this build (boann-app tools/strip_dg2.py)",
                    "    " + ln, "except ImportError:", "    pass"]
        else:
            out.append(ln)
    if not found:
        raise RuntimeError("strip_dg2: no 'from .engine_dg2 import' line in {}; the vendored "
                           "Boann's layout changed, so DG2 may not be stripped cleanly. Update "
                           "strip_dg2.py.".format(path))
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out))


def _drop_dg2_names(path):
    """The re-exports of DG2's names (boann/__init__.py imports them from hydro, both list them in
    __all__) go too, so `import boann` works without engine_dg2."""
    if not os.path.isfile(path):
        return
    with open(path, encoding="utf-8") as f:
        lines = f.read().split("\n")
    out = [ln for ln in lines
           if ln.strip() not in ("DG2_NAME, DG2_VERSION, run_par_dg2,",
                                 '"DG2_NAME", "DG2_VERSION", "run_par_dg2",')]
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out))


def strip_prebuilt(folder):
    """Remove prebuilt DG2 kernel libraries anywhere under folder."""
    gone = []
    if not os.path.isdir(folder):
        return gone
    for d, _dirs, names in os.walk(folder):
        for n in names:
            if "dg2" in n.lower():
                os.remove(os.path.join(d, n))
                gone.append(os.path.join(d, n))
    return gone


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: strip_dg2.py BOANN_ROOT   (a COPY of vendor/boann)")
        sys.exit(2)
    for p in strip(sys.argv[1]):
        print("removed", p)
