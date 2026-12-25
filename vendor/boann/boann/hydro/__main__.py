"""python -m boann.hydro run DECK.par [--solver ...] [--backend metal|cpu|opencl]  (see cli.py)

The older form `python -m boann.hydro run.par [--solver ...] [-backend metal|cpu|opencl] [-v]`
runs ACC, or the solver --solver names. Same entry as the repo-root `boann.py` and the installed `boann` command.
"""
import sys

from .cli import main

sys.exit(main(sys.argv))
