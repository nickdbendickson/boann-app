"""Where Boann 9's local-inertial (ACC) kernels run: kernels_acc9.metal through the generic
backends (Metal, OpenCL, CPU).

Two builds of one kernel source:

ACC9_SPEC      float64, C++ with OpenMP (cpu_kernels_acc9.cpp): the reference the spec calls the
               source of truth, and the CPU engine. Bit-identical at any thread count.
ACC9_GPU_SPEC  float32: the Metal and OpenCL kernels, and their C++ build
               (cpu_kernels_acc9_f32.cpp) so the GPU's arithmetic can be checked without a GPU.

make(which) picks: "cpu" -> float64 CPU; "metal" / "opencl" -> float32 GPU; "cpu32", or "cpu" in
single precision -> the float32 CPU build; "opencl" in double -> the float64 kernels on the GPU; "auto" -> Metal on a Mac that has it, an Intel Arc on Windows (float32;
backends.auto_arc; not the quadtree), else the float64 CPU build.
"""
import ctypes
import os
import sys

import numpy as np

from . import backends as be

HERE = os.path.dirname(os.path.abspath(__file__))
KERNEL_SOURCE = os.path.join(HERE, "kernels_acc9.metal")
CPU_SOURCE = os.path.join(HERE, "cpu_kernels_acc9.cpp")
CPU32_SOURCE = os.path.join(HERE, "cpu_kernels_acc9_f32.cpp")

KERNELS = ("k_head", "k_tiles", "k_ndep", "k_faces", "k_scale", "k_draw", "k_update", "k_obs")

# words of st (kernels_acc9.metal S_*)
S_T, S_DT, S_TMID, S_SMAX, S_DONE, S_LAST, S_RDEPTH = 0, 1, 2, 3, 4, 5, 6
S_VIN, S_VOUT, S_CLIP, S_RAIN, S_STEPS, S_MINDT, S_LASTDT = 7, 8, 9, 10, 11, 12, 13
S_QIN, S_QOUT, S_QSRC, S_HOLD, S_FULL, S_PART, S_TO, S_W, S_LEFT = 14, 15, 16, 17, 18, 19, 20, 21, 23
# carried from one batch to the next
S_KEEP = (S_SMAX, S_HOLD, S_FULL, S_PART, S_TO, S_LEFT)
S_WORDS = 24
U_NSTEP = 4                  # ust word: steps taken + 2 (the dry-tile skip's state index)
U_WORDS = 8
TSH = 3                      # tiles of 2**TSH cells a side (A9_TSH)
TILE_ALWAYS = 0xFFFFFFFF     # a tile stamp that keeps the tile running every step
RW = 8                       # row accumulator words (A9_RW)

CLOSED, FREE, LEVEL = 0, 1, 2          # edge kinds (A9_CLOSED / A9_FREE / A9_LEVEL)
QVAR, PLEVEL, CULV, CSTATE = 0, 1, 2, 3  # point kinds (A9_QVAR .. A9_CSTATE)
OK_VALID, OK_QVAR, OK_LEVEL = 1, 2, 4  # bits of ok (A9_OK_*); bridge.OK_BX / OK_BY 8, 16;
#                                       breakline.OK_CX / OK_CY 32, 64


def _params_cls(real):
    class Params(ctypes.Structure):
        """struct Params of kernels_acc9.metal, field for field."""
        _fields_ = [(n, ctypes.c_uint32) for n in (
            "nx", "ny", "r0", "c0", "wr", "wc", "n_src", "n_series", "fric2d", "rain", "mode",
            "n_culv", "n_bface", "bbase", "n_zface", "zbase", "loss", "ndep",
            "lbase", "lrow")] + [(n, real) for n in (
                "dx", "dt_max", "alpha", "g", "h_dry", "h_vel", "h_max", "theta", "arr_depth",
                "t_end", "t_soft", "t_base")]
    return Params


Params64 = _params_cls(ctypes.c_double)
Params32 = _params_cls(ctypes.c_float)


def layout(ny, nx, n_src, n_series, real, n_cblock=0, loss=False, ndep=False, n_share=0):
    """[(name, dtype, count)] in the order of kernels_acc9.metal's buffer indices 0..26.
    n_cblock: reals of the culvert block that follows the series in ser_ab. loss: nm carries a
    second grid, each cell's rainfall factor (losses.py; Params.loss). ndep (Boann 14.6.0): five
    more grids after those, the depth-varying n curves (roughness.kernel_grids; Params.ndep).
    In float32 inq holds after the cells' inflow what rounding left over of each depth, and sdh
    after the point sources the level each point level's cell takes this step (15.0.0). n_share: the
    words after those for links that share cells (culvert.share_words)."""
    cells = ny * nx
    xf, yf = ny * (nx + 1), (ny + 1) * nx
    f, u = real, np.uint32
    return [("z", f, cells), ("nm", f, cells * (2 if loss else 1) + (5 * cells if ndep else 0)), ("ok", np.uint8, cells), ("h", f, cells),
            ("qx", f, xf), ("qy", f, yf), ("qxn", f, xf), ("qyn", f, yf), ("fac", f, cells),
            ("inq", f, cells * _carry(real)), ("hmax", f, cells), ("tmax", f, cells), ("arr", f, cells),
            ("vmax", f, cells), ("dvmax", f, cells), ("emax", f, cells),
            ("s_cell", u, n_src), ("s_kind", u, n_src), ("s_ser", u, n_src),
            ("ser_ab", f, 2 * n_series + n_cblock), ("ekind", u, 2 * (nx + ny)),
            ("eser", u, 2 * (nx + ny)), ("st", f, S_WORDS), ("ust", u, U_WORDS),
            ("rows", f, (ny + 1) * RW), ("tile", u, 2 * n_tiles(ny, nx)),
            ("sdh", f, 2 * n_src + n_share)]


def _carry(real):
    """grids of inq: in float32 a second one (kernels_acc9.metal a9_add)"""
    return 2 if np.dtype(real) == np.float32 else 1


def n_tiles(ny, nx):
    """Tiles of the dry-tile skip: they cover every face, row ny and column nx included."""
    return ((ny >> TSH) + 1) * ((nx >> TSH) + 1)


def _plan(p):
    """One step's dispatches (mode 0), the t = 0 sample (mode 1), a batch's end (mode 2) or
    the level edges' wave speed before a batch (mode 3)."""
    one = (1, 1, 1)
    faces = (p.wc + 1, p.wr + 1, 1)
    cells = (p.wc, p.wr, 1)
    if p.mode in (1, 3):
        return [("k_obs", cells), ("k_head", one)]
    if p.mode == 2:
        return [("k_head", one)]
    tiles = (((p.c0 + p.wc) >> TSH) - (p.c0 >> TSH) + 1,
             ((p.r0 + p.wr) >> TSH) - (p.r0 >> TSH) + 1, 1)
    return [("k_head", one), ("k_tiles", tiles)] + ([("k_ndep", cells)] if p.ndep else []) + [
        ("k_faces", faces), ("k_scale", cells)] + be.draw_plan(p, "k_draw") + [
        ("k_update", cells), ("k_obs", cells)]


ACC9_SPEC = be.Spec("acc9", KERNEL_SOURCE, be.SHIM, CPU_SOURCE, KERNELS, Params64, _plan,
                    real=np.float64, ocl_prelude="#define A9_F64 1")
ACC9_GPU_SPEC = be.Spec("acc9g", KERNEL_SOURCE, be.SHIM, CPU32_SOURCE, KERNELS, Params32, _plan)

# -- the quadtree ACC (Boann quadtree phase Q5; kernels_accq.metal, engine_accq.py) -------------
ACCQ_KERNEL_SOURCE = os.path.join(HERE, "kernels_accq.metal")
ACCQ_CPU_SOURCE = os.path.join(HERE, "cpu_kernels_accq.cpp")
ACCQ_CPU32_SOURCE = os.path.join(HERE, "cpu_kernels_accq_f32.cpp")
ACCQ_KERNELS = ("k_head", "k_faces", "k_scale", "k_fscale", "k_draw", "k_cont", "k_obs")
ACCQ_GW = 256                # threads a row of the list dispatches (Params.gw)


def _accq_params_cls(real):
    class Params(ctypes.Structure):
        """struct Params of kernels_accq.metal, field for field."""
        _fields_ = [(n, ctypes.c_uint32) for n in (
            "nx", "ny", "r0", "c0", "wr", "wc", "n_src", "n_series", "fric2d", "rain", "mode",
            "n_culv", "n_bface", "bbase", "n_zface", "zbase", "nc", "nf", "gw", "skip", "nt",
            "loss", "lbase", "lrow")] + [
                (n, real) for n in ("dx", "dt_max", "alpha", "g", "h_dry", "h_vel", "h_max",
                                    "theta", "arr_depth", "t_end", "t_soft", "t_base")]
    return Params


AccqParams64 = _accq_params_cls(ctypes.c_double)
AccqParams32 = _accq_params_cls(ctypes.c_float)


def accq_rows(nc, nf, gw=ACCQ_GW):
    """rows of the largest list dispatch (the row accumulators hold one more)"""
    return max(-(-max(nc, 1) // gw), -(-max(nf, 1) // gw))


def accq_layout(nc, nf, nside, n_src, n_series, real, n_cblock=0, nt=1, loss=False,
                n_share=0):
    """[(name, dtype, count)] in the order of kernels_accq.metal's buffer indices 0..29 (Params
    at 30, Metal's last buffer slot). n_cblock: reals of the culvert block that follows the
    series in ser_ab; nt: the mesh's tiles (tsk, the dry-tile skip: the tiles' run and
    held-water flags, then each leaf's tile). loss: nm carries a second list, each leaf's
    rainfall factor (losses.py; Params.loss). n_share: as layout's."""
    f, u = real, np.uint32
    return [("z", f, nc), ("nm", f, nc * (2 if loss else 1)), ("ok", np.uint8, nc),
            ("h", f, nc), ("qf", f, nf),
            ("qfn", f, 2 * nf), ("fac", f, nc), ("inq", f, nc * _carry(real)), ("hmax", f, nc), ("tmax", f, nc),
            ("arr", f, nc), ("vmax", f, nc), ("dvmax", f, nc), ("emax", f, nc),
            ("s_cell", u, n_src), ("s_kind", u, n_src), ("s_ser", u, n_src),
            ("ser_ab", f, 2 * n_series + n_cblock), ("st", f, S_WORDS), ("ust", u, U_WORDS),
            ("rows", f, (accq_rows(nc, nf) + 1) * RW),
            ("sdh", f, 2 * n_src + n_share), ("sz", f, nc),
            ("fcn", u, 4 * nf), ("finfo", u, nf), ("flen", f, nf), ("fzc", f, nf),
            ("coff", u, 4 * nc + 1), ("cface", u, nside),
            ("tsk", u, 2 * max(nt, 1) + nc)]


def _accq_plan(p):
    one = (1, 1, 1)
    faces = (p.gw, -(-max(p.nf, 1) // p.gw), 1)
    cells = (p.gw, -(-max(p.nc, 1) // p.gw), 1)
    if p.mode in (1, 3):
        return [("k_obs", cells), ("k_head", one)]
    if p.mode == 2:
        return [("k_head", one)]
    return [("k_head", one), ("k_faces", faces), ("k_scale", cells), ("k_fscale", faces)
            ] + be.draw_plan(p, "k_draw") + [("k_cont", cells), ("k_obs", cells)]


ACCQ_SPEC = be.Spec("accq", ACCQ_KERNEL_SOURCE, be.SHIM, ACCQ_CPU_SOURCE, ACCQ_KERNELS,
                    AccqParams64, _accq_plan, real=np.float64,
                    ocl_prelude="#define A9_F64 1")
ACCQ_GPU_SPEC = be.Spec("accqg", ACCQ_KERNEL_SOURCE, be.SHIM, ACCQ_CPU32_SOURCE, ACCQ_KERNELS,
                        AccqParams32, _accq_plan)


class Backend:
    """One of the generic backends with this engine's spec, and the real type it runs in."""

    def __init__(self, inner, spec, real):
        self.inner = inner
        self.spec = spec
        self.real = real
        self.kind = getattr(inner, "kind", "gpu")
        if spec.name in ("acc9g", "accqg") and isinstance(inner, be.CpuBackend):
            self.kind = "cpu32"
        self.device = getattr(inner, "device", "?")
        if self.kind == "cpu":
            self.device = self.device.replace("C++ build of the Metal kernels",
                                              "float64 C++ build of the ACC kernels")

    @property
    def arrays(self):
        return self.inner.arrays

    def params(self):
        return self.spec.params_cls()

    def allocate(self, lay):
        return self.inner.allocate(lay)

    def run_batch(self, params, nsteps):
        """nsteps steps, then the last step's end (each step's first dispatch ends the step
        before it, which saves a GPU launch a step)."""
        self.inner.run_batch(params, nsteps, 0)
        if params.mode == 0:
            params.mode = 2
            try:
                self.inner.run_batch(params, 1, 0)
            finally:
                params.mode = 0

    def profile(self):
        try:
            return self.inner.profile()
        except Exception:
            return {}

    def close(self):
        self.inner.close()


def make(which="auto", log=None, quadtree=False, prec=None):
    """quadtree: the quadtree ACC's kernels (kernels_accq.metal) in place of the grid's.
    prec: 'single' or 'double' (precision.py); 'auto' is float64 on the CPU build, float32 on a GPU"""
    s64, s32 = (ACCQ_SPEC, ACCQ_GPU_SPEC) if quadtree else (ACC9_SPEC, ACC9_GPU_SPEC)
    which, prec = be.choose(which, prec)
    gpu, cpu = (s64 if prec == "double" else s32), (s32 if prec == "single" else s64)
    if which == "auto":
        if sys.platform == "darwin" and gpu is s64:
            if log:
                log("Metal not used (it has no double precision); the CPU build runs instead.")
        elif sys.platform == "darwin":
            try:
                return Backend(be.MetalBackend(s32, log), s32, np.float32)
            except be.BackendError as e:
                if log:
                    log("Metal not used ({}); the CPU build runs instead.".format(e))
        arc = be.auto_arc(gpu, log)
        if arc is not None:
            return Backend(arc, gpu, gpu.real)
        which = "cpu"
    if which == "cpu":
        return Backend(be.CpuBackend(cpu, log), cpu, cpu.real)
    if which in ("metal", "opencl"):
        return Backend(be.make_backend(which, log, spec=gpu, prec=prec), gpu, gpu.real)
    raise be.BackendError("unknown backend {!r} (auto, cpu, cpu32, metal or opencl)".format(which))
