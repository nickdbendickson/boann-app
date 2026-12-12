"""Flood hazard classes from a run's peak grids (Boann 13.4.0).

ARR 2019 H1-H6: the combined hazard curves of Australian Rainfall and Runoff (2019), Book 6
chapter 7 (Smith et al. 2014). A cell is in the first class whose depth, speed and depth x speed
limits it is within; H6 is everything beyond H5. Peak depth, peak speed and the engine's own peak
of depth x speed (taken at one step) are used, as the Boann app does, so the class is a
conservative envelope of the run. Cells under DRY_M deep are 0 (dry).
"""
import numpy as np

DRY_M = 0.03
# class, depth max (m), speed max (m/s), depth x speed max (m2/s), meaning
ARR2019 = (
    (1, 0.3, 2.0, 0.3, "generally safe for people, vehicles and buildings"),
    (2, 0.5, 2.0, 0.6, "unsafe for small vehicles"),
    (3, 1.2, 2.0, 0.6, "unsafe for vehicles, children and the elderly"),
    (4, 2.0, 2.0, 1.0, "unsafe for people and vehicles"),
    (5, 4.0, 4.0, 4.0, "unsafe for people and vehicles; buildings need engineering design"),
    (6, None, None, None, "unsafe for people and vehicles; all buildings vulnerable to failure"),
)


def arr_classes(depth, speed, dv=None):
    """uint8 class 1-6 per cell, 0 dry (under DRY_M) or no data."""
    d = np.nan_to_num(np.asarray(depth, np.float64))
    v = np.nan_to_num(np.asarray(speed, np.float64))
    p = d * v if dv is None else np.nan_to_num(np.asarray(dv, np.float64))
    out = np.full(d.shape, 6, np.uint8)
    for k, dm, vm, pm, _t in reversed(ARR2019[:-1]):
        out[(d <= dm) & (v <= vm) & (p <= pm)] = k
    out[d < DRY_M] = 0
    return out
