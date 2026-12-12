#!/usr/bin/env python3
"""Legacy flat-folder launcher (when this `hydro/` tree is copied alone and named `boann`).

Preferred entry points for this repository and for `pip install .`:

    python3 boann.py run DECK.par [...]          # repo-root launcher
    python3 -m boann.hydro run DECK.par [...]
    boann run DECK.par [...]                     # console script after install

This file still works when the hydro folder is the package root (vendored metalflood layout):
it loads this folder as package `boann` and hands over to cli.main. Prefer the root launcher
above in a normal Boann checkout.
"""
import importlib.util
import os
import sys


def _load():
    here = os.path.dirname(os.path.abspath(__file__))
    if __package__:                       # imported or run with -m inside a plugin: use the package
        return importlib.import_module(__package__ + ".cli")
    # run as a script: Python put this folder first on sys.path, where engine.py / cases.py ...
    # could shadow other modules' imports; take it off and load the folder as package `boann`.
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.curdir) != here]
    if "boann" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "boann", os.path.join(here, "__init__.py"), submodule_search_locations=[here])
        mod = importlib.util.module_from_spec(spec)
        sys.modules["boann"] = mod
        spec.loader.exec_module(mod)
    return importlib.import_module("boann.cli")


if __name__ == "__main__":
    sys.exit(_load().main(["boann"] + sys.argv[1:]))
