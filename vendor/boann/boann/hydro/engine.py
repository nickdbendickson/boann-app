"""Boann's local-inertial (ACC) engine, the default solver: this name is the engine_acc9 module.

The Runner and older scripts name the ACC engine by this file; since Boann 9.0.0 the engine behind
it is the clean-room local-inertial engine written from the Boann 9 spec (engine_acc9.py,
kernels_acc9.metal), so `from boann.hydro import engine` gets that module itself."""
import sys

from . import engine_acc9 as _acc

sys.modules[__name__] = _acc
