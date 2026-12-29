"""NIT backend definitions (Boann 9.0.0): kernels_nit.metal's Params, buffer layout and dispatch
plan, as Specs for the generic Metal / CPU backend in backends.py.

Two Specs over the one kernel source:
  NIT_SPEC      the CPU build in float64 (cpu_kernels_nit.cpp): the CPU path and source of truth.
  NIT_SPEC_F32  float32: what Metal runs (the GPU compiles kernels_nit.metal with nreal = float),
                and its CPU build (cpu_kernels_nit_f32.cpp) for testing the GPU's arithmetic on a
                computer without one.

    from . import backends as be, nit_backend as nb
    bk = nb.make_backend("auto", log=say)       # Metal (float32) on a Mac with a GPU, else CPU f64
    a = bk.allocate(nb.layout(ny, nx, ..., real=nb.real_dtype(bk)))
"""
import ctypes
import os
import sys

import numpy as np

from . import backends as be

HERE = os.path.dirname(os.path.abspath(__file__))
NIT_KERNEL_SOURCE = os.path.join(HERE, "kernels_nit.metal")
NIT_CPU_SOURCE = os.path.join(HERE, "cpu_kernels_nit.cpp")
NIT_CPU_SOURCE_F32 = os.path.join(HERE, "cpu_kernels_nit_f32.cpp")
NIT_KERNELS = ("k_begin_nit", "k_faces_nit", "k_limit_nit", "k_scale_nit", "k_draw_nit",
               "k_cont_nit", "k_point_nit", "k_eta_nit", "k_track_nit", "k_rows_nit", "k_end_nit")

# cst slots, red / mx widths (kernels_nit.metal)
C = dict(T=0, TEND=1, DT=2, DTMAX=3, ALPHA=4, DX=5, DXF=6, ASUB=7, ARR=8, WSIG=9, RATE=10,
         STEPS=11, MINDT=12, LASTDT=13, VIN=14, VOUT=15, VRAIN=16, VCLIP=17, RAIN=18, QIN=19,
         HMAX=20, VMAX=21, TNEXT=22, EPS=23, THMIN=24, GLO=25, GHI=26, RAIND=27, FLOOR=28,
         HOLD=29, FULL=30, PART=31, W=32, REST=33, LEFT=34, GRAIN=35, OWED=36, SOFT=37,
         WALL=38)
C_WORDS = 40
NR = 9
NM = 5
M_ETA, M_TMAX, M_VMAX, M_DV, M_H = range(5)


class NitParams(ctypes.Structure):
    """struct Params of kernels_nit.metal, field for field. Every real-valued constant is in the cst
    buffer (in the kernels' precision), so this struct is the same for float and double builds."""
    _fields_ = [(n, ctypes.c_uint32) for n in (
        "nx", "ny", "r", "m", "n_p", "n_series", "rain1", "rule", "gate", "theta", "n_culv", "cblk",
        "n_bface", "bbase", "loss", "nlev", "sw", "n_sface", "sbase")]


def face_words(r, nlev=0):
    """Words per face in sx / sy: the r sills, then (13.1.0) the 2 nlev + 2 ladder words when the
    run has conveyance ladders (nit_tables.conv_ladders)."""
    return int(r) + (2 * int(nlev) + 2 if nlev else 0)


def layout(ny, nx, r, n_p, n_series, n_values, real=np.float64, loss=False, nlev=0, rain=False,
           n_share=0):
    """[(name, dtype, count)] in the order of kernels_nit.metal's buffer indices 0..29 (Params at
    30). qo (10.5.0) holds the discharge each face starts its next full step from, x faces then y faces
    (kernels_nit.metal nit_keep), then the same faces' update before the limiter while an event splits
    the full step (15.0.0). real is the kernels' nreal: float64 for the CPU build, float32 for Metal.
    With rain, src in float32 holds after the cells' inflow the rain each has still to take (15.0.0,
    kernels_nit.metal nit_rain).
    ssamp: each series at the step's middle, then as a level edge's faces see it, then as a point
    level's cell takes it (15.0.0, kernels_nit.metal nit_hat).
    nlev > 0 (13.1.0) widens each face in sx / sy by its conveyance ladder (face_words).
    n_share: the words after the points in pval for links that share cells (culvert.share_words)."""
    cells = ny * nx
    m = r * r
    xf, yf = ny * (nx + 1), (ny + 1) * nx
    ne = 2 * (nx + ny)
    f, u = real, np.uint32
    sw = face_words(r, nlev)
    carry = rain and np.dtype(real) == np.float32
    return [("s", f, cells * m), ("sx", f, xf * sw), ("sy", f, yf * sw), ("zb", f, 2 * cells),
            ("nf", f, cells * (2 if loss else 1)), ("V", f, cells), ("eta", f, cells), ("qx", f, xf), ("qy", f, yf),
            ("lim", f, cells), ("ok", np.uint8, cells), ("src", f, cells * (2 if carry else 1)), ("ekind", u, ne),
            ("elev", f, ne), ("eser", u, ne), ("pcell", u, n_p), ("pkind", u, n_p),
            ("pser", u, n_p), ("pval", f, n_p + n_share), ("ser_off", u, n_series + 1),
            ("ser_t", f, n_values), ("ser_v", f, n_values), ("lvl", u, cells),
            ("cst", f, C_WORDS), ("red", f, cells * NR), ("rowr", f, ny * NR),
            ("mx", f, cells * NM), ("arr", f, cells * m), ("ssamp", f, 3 * n_series),
            ("qo", f, 2 * (xf + yf))]


def _plan(p):
    one = (1, 1, 1)
    faces = (p.nx + 1, p.ny + 1, 1)
    cells = (p.nx, p.ny, 1)
    return [("k_begin_nit", one), ("k_faces_nit", faces), ("k_limit_nit", cells),
            ("k_scale_nit", faces)] + be.draw_plan(p, "k_draw_nit") + [
            ("k_cont_nit", cells), ("k_point_nit", one),
            ("k_eta_nit", cells), ("k_track_nit", cells), ("k_rows_nit", (1, p.ny, 1)),
            ("k_end_nit", one)]


NIT_SPEC = be.Spec("nit", NIT_KERNEL_SOURCE, be.SHIM, NIT_CPU_SOURCE, NIT_KERNELS, NitParams, _plan,
                   real=np.float64, ocl_prelude="#define NIT_REAL double")
NIT_SPEC_F32 = be.Spec("nit32", NIT_KERNEL_SOURCE, be.SHIM, NIT_CPU_SOURCE_F32, NIT_KERNELS,
                       NitParams, _plan)


def make_backend(which="auto", log=None, precision=None):
    """The backend for a NIT run. 'auto': Metal (float32) on a Mac whose GPU works, else the
    float64 CPU build. precision (precision.py): 'auto' is float64 on the CPU build and float32 on
    a GPU; 'single' ('f32') and 'double' ('f64') run that on either. Metal has no double."""
    which, prec = be.choose(which, precision)
    cpu = NIT_SPEC_F32 if prec == "single" else NIT_SPEC
    if which == "cpu":
        return be.CpuBackend(cpu, log)
    if which == "metal":
        return be.MetalBackend(NIT_SPEC_F32, log)
    if which == "opencl":
        from .opencl_backend import OpenCLBackend
        return OpenCLBackend(NIT_SPEC if prec == "double" else NIT_SPEC_F32, log)
    if sys.platform == "darwin" and prec == "double":
        if log:
            log("Metal not used (it has no double precision); the CPU build runs instead.")
    elif sys.platform == "darwin":
        try:
            return be.MetalBackend(NIT_SPEC_F32, log)
        except be.BackendError as e:
            if log:
                log("Metal not used ({}); the CPU build runs instead.".format(e))
    return be.CpuBackend(cpu, log)


def real_dtype(bk):
    """The numpy dtype of the kernels' nreal on this backend."""
    return bk.spec.real
