"""Boann on a GPU that is not Apple's, through OpenCL: Intel Arc, AMD and NVIDIA on Windows and
Linux. No package to install: the GPU driver ships the OpenCL runtime (OpenCL.dll on Windows,
libOpenCL.so.1 on Linux), called here with ctypes, as MetalBackend calls Metal.

The kernels are the .metal files themselves. translate() puts ocl_shim.h in front of one and
rewrites the four Metal (C++) forms a macro cannot reach, so Metal, the CPU build and OpenCL
all compile the same source. The OpenCL driver compiles the result at run time (OpenCL C 1.2,
IEEE division and square root, no fused multiply-add).

Each "SIMD group" is one work-item (see ocl_shim.h), so the answers follow the CPU build to
float round-off: the same tolerance the Metal backend is held to (test_boann_opencl.py).

The host's numpy arrays stay the engine's view of the grids, so an engine reads and writes them
between batches exactly as it does with the other backends. How they reach the GPU:

- zero-copy (a GPU that shares the computer's memory: Intel Arc/Iris integrated graphics, AMD
  APUs, a CPU OpenCL such as PoCL; CL_DEVICE_HOST_UNIFIED_MEMORY). Each grid is one block of
  page-aligned host memory the buffer is made over (CL_MEM_USE_HOST_PTR), mapped while the host
  holds it and unmapped for the batch, as Metal's shared storage on Apple silicon: one copy of
  each grid, nothing copied.
- copies on demand (a discrete GPU with its own memory). After a batch only the state words
  (st) and the tile flags come back. Every other grid a kernel writes is read back the first
  time the engine looks it up (backend.arrays[name] / .get(name)) and not before; before the
  next batch only the grids the engine looked up since are written to the GPU (all of them
  the first time). An engine reads its grids through that lookup each time (the mass row, a
  snapshot, the gauge, the breach notch, the results), so it sees the numbers the GPU holds.

DAMSAFETY_MF_CL_ZEROCOPY=0 / 1 turns zero-copy off / insists on it (default: when the device
shares host memory). DAMSAFETY_MF_CL_SYNC=full reads every grid back after every batch (the
copies-on-demand path, as before; for checking). Neither changes a result.

DAMSAFETY_MF_CL_DEVICE=N picks the N-th OpenCL device (as `boann.py devices` lists them);
by default the first GPU, else the first device of any kind.

DAMSAFETY_MF_CL_FAST=1 is the opt-in fast mode: the kernels build without
-cl-fp32-correctly-rounded-divide-sqrt, so the driver's own divide and square root (a few ulp off
IEEE) run instead. On an Intel Arc that is about a quarter faster for FV1. Results move by float
round-off, within the tolerance the GPU is held to against the CPU build, but are no longer the
same bits as the default build; the log's device line says "fast divide/sqrt". Off by default.

The full profile (DAMSAFETY_MF_PROFILE=1, --profile) times each kernel on the GPU: the queue
records OpenCL profiling events for the first steps of every batch (each kernel's start to end)
and for the rest of the batch as one span. The same kernels run in the same order."""
import ctypes
import os
import re
import sys
import time

import numpy as np

from . import backends as be

HERE = os.path.dirname(os.path.abspath(__file__))
OCL_SHIM = os.path.join(HERE, "ocl_shim.h")
BUILD_OPTIONS = b"-cl-std=CL1.2 -cl-fp32-correctly-rounded-divide-sqrt"
EXACT_DIVIDE_SQRT = b" -cl-fp32-correctly-rounded-divide-sqrt"

# -- translation of a .metal file to OpenCL C ------------------------------------------------

_GID = "const uint2 gid = (uint2)((uint)get_global_id(0), (uint)get_global_id(1)); (void)gid;"


def translate(metal_text, shim_text=None):
    """OpenCL C for one Boann .metal kernel file: ocl_shim.h, then the source with
    `constant Params& p` passed by value, the thread position from get_global_id,
    as_type<T>(x) as as_T(x), C++ casts T(x) as (T)(x), the Params struct typedef'd, and every
    helper `static inline`."""
    if shim_text is None:
        with open(OCL_SHIM, encoding="utf-8") as f:
            shim_text = f.read()
    s = metal_text
    # the thread position: out of the kernels' argument-list macros, into the top of each body
    s, n = re.subn(r",\s*\\\s*\n\s*uint2 gid GID\s*\n", "\n", s)
    if n < 1:
        raise be.BackendError("OpenCL translation: no `uint2 gid GID` in the kernel arguments")
    s = re.sub(r"(kernel void \w+\(\w+\)\s*\{)", r"\1 " + _GID, s)
    s = s.replace("constant Params& p", "const Params p")
    s = re.sub(r"as_type<(\w+)>\(", r"as_\1(", s)
    s = re.sub(r"(?<![\w.])(uint|int|float|double)\(", r"(\1)(", s)
    # 64-bit integers (ACC's double seed): OpenCL C has ulong, and no `long long` or ull
    s = s.replace("unsigned long long", "ulong").replace("as_a9_u64(", "as_ulong(")
    s = re.sub(r"\b(0x[0-9A-Fa-f]+|\d+)ull\b", r"\1ul", s)
    s = re.sub(r"(?m)^inline ", "static inline ", s)
    # struct T {...}; -> typedef struct T {...} T; (C++ names a struct without the tag)
    out, pos = [], 0
    for m in re.finditer(r"(?m)^struct (\w+) \{", s):
        if m.start() < pos:
            continue
        depth, end = 1, m.end()
        while depth:
            depth += {"{": 1, "}": -1}.get(s[end], 0)
            end += 1
        # s[end - 1] is the closing brace; the struct's ';' follows it
        semi = s.index(";", end)
        out.append(s[pos:m.start()] + "typedef " + s[m.start():end] + " " + m.group(1) + ";")
        pos = semi + 1
    s = "".join(out) + s[pos:]
    return shim_text + "\n#line 1\n" + s


# -- the OpenCL runtime through ctypes --------------------------------------------------------

CL_SUCCESS = 0
CL_DEVICE_TYPE_GPU = 1 << 2
CL_DEVICE_TYPE_ALL = 0xFFFFFFFF
CL_PLATFORM_NAME = 0x0902
CL_DEVICE_NAME = 0x102B
CL_DEVICE_VERSION = 0x102F
CL_DEVICE_EXTENSIONS = 0x1030
CL_DEVICE_OPENCL_C_VERSION = 0x103D
CL_DEVICE_OPENCL_C_ALL_VERSIONS = 0x1066
CL_DEVICE_OPENCL_C_FEATURES = 0x106F
CL_DEVICE_NON_UNIFORM_WORK_GROUP_SUPPORT = 0x1069
CL_DEVICE_TYPE = 0x1000
CL_DEVICE_VENDOR_ID = 0x1001
CL_DEVICE_GLOBAL_MEM_SIZE = 0x101F
CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002
CL_PROGRAM_BUILD_LOG = 0x1183
CL_DEVICE_HOST_UNIFIED_MEMORY = 0x1035
CL_DEVICE_DOUBLE_FP_CONFIG = 0x1032
CL_MEM_READ_WRITE = 1 << 0
CL_MEM_USE_HOST_PTR = 1 << 3
CL_MAP_READ = 1 << 0
CL_MAP_WRITE = 1 << 1
CL_TRUE = 1
CL_FALSE = 0
# zero-copy wants the host block page-aligned and its size a whole number of cache lines
# (Intel's rule; it does no harm elsewhere)
ZC_ALIGN = 4096
ZC_SIZE_ALIGN = 64
CL_QUEUE_PROFILING_ENABLE = 1 << 1
CL_PROFILING_COMMAND_START = 0x1282
CL_PROFILING_COMMAND_END = 0x1283

_c = ctypes
_vp = _c.c_void_p
_u32 = _c.c_uint32
_sz = _c.c_size_t


def _load():
    names = (["OpenCL.dll"] if os.name == "nt" else
             ["/System/Library/Frameworks/OpenCL.framework/OpenCL"] if sys.platform == "darwin"
             else ["libOpenCL.so.1", "libOpenCL.so"])
    env = os.environ.get("DAMSAFETY_MF_OPENCL_LIB")
    if env:
        names.insert(0, env)
    err = None
    for n in names:
        try:
            lib = _c.CDLL(n)
            break
        except OSError as e:
            err = e
    else:
        raise be.BackendError("no OpenCL runtime here ({}); a GPU driver installs it".format(err))
    sig = {
        "clGetPlatformIDs": (_c.c_int, [_u32, _c.POINTER(_vp), _c.POINTER(_u32)]),
        "clGetPlatformInfo": (_c.c_int, [_vp, _u32, _sz, _vp, _c.POINTER(_sz)]),
        "clGetDeviceIDs": (_c.c_int, [_vp, _c.c_uint64, _u32, _c.POINTER(_vp), _c.POINTER(_u32)]),
        "clGetDeviceInfo": (_c.c_int, [_vp, _u32, _sz, _vp, _c.POINTER(_sz)]),
        "clCreateContext": (_vp, [_vp, _u32, _c.POINTER(_vp), _vp, _vp, _c.POINTER(_c.c_int)]),
        "clCreateCommandQueue": (_vp, [_vp, _vp, _c.c_uint64, _c.POINTER(_c.c_int)]),
        "clCreateProgramWithSource": (_vp, [_vp, _u32, _c.POINTER(_c.c_char_p),
                                            _c.POINTER(_sz), _c.POINTER(_c.c_int)]),
        "clBuildProgram": (_c.c_int, [_vp, _u32, _c.POINTER(_vp), _c.c_char_p, _vp, _vp]),
        "clGetProgramBuildInfo": (_c.c_int, [_vp, _vp, _u32, _sz, _vp, _c.POINTER(_sz)]),
        "clCreateKernel": (_vp, [_vp, _c.c_char_p, _c.POINTER(_c.c_int)]),
        "clSetKernelArg": (_c.c_int, [_vp, _u32, _sz, _vp]),
        "clCreateBuffer": (_vp, [_vp, _c.c_uint64, _sz, _vp, _c.POINTER(_c.c_int)]),
        "clEnqueueWriteBuffer": (_c.c_int, [_vp, _vp, _u32, _sz, _sz, _vp, _u32, _vp, _vp]),
        "clEnqueueReadBuffer": (_c.c_int, [_vp, _vp, _u32, _sz, _sz, _vp, _u32, _vp, _vp]),
        "clEnqueueMapBuffer": (_vp, [_vp, _vp, _u32, _c.c_uint64, _sz, _sz, _u32, _vp, _vp,
                                     _c.POINTER(_c.c_int)]),
        "clEnqueueUnmapMemObject": (_c.c_int, [_vp, _vp, _vp, _u32, _vp, _vp]),
        "clEnqueueNDRangeKernel": (_c.c_int, [_vp, _vp, _u32, _c.POINTER(_sz), _c.POINTER(_sz),
                                              _c.POINTER(_sz), _u32, _vp, _vp]),
        "clFinish": (_c.c_int, [_vp]),
        "clGetEventProfilingInfo": (_c.c_int, [_vp, _u32, _sz, _vp, _c.POINTER(_sz)]),
        "clReleaseEvent": (_c.c_int, [_vp]),
        "clReleaseMemObject": (_c.c_int, [_vp]),
        "clReleaseKernel": (_c.c_int, [_vp]),
        "clReleaseProgram": (_c.c_int, [_vp]),
        "clReleaseCommandQueue": (_c.c_int, [_vp]),
        "clReleaseContext": (_c.c_int, [_vp]),
    }
    for name, (res, args) in sig.items():
        fn = getattr(lib, name)
        fn.restype = res
        fn.argtypes = args
    return lib


def _check(code, what):
    if code != CL_SUCCESS:
        raise be.BackendError("OpenCL {} failed (error {})".format(what, code))


def _info(cl, fn, obj, key):
    n = _sz(0)
    fn(obj, key, 0, None, _c.byref(n))
    buf = _c.create_string_buffer(max(n.value, 1))
    fn(obj, key, n.value, buf, None)
    return buf


def devices(cl=None):
    """Every OpenCL device here: [(platform name, device handle, device name, version,
    is_gpu, memory bytes, compute units)], in the order DAMSAFETY_MF_CL_DEVICE counts them."""
    cl = cl or _load()
    n = _u32(0)
    if cl.clGetPlatformIDs(0, None, _c.byref(n)) != CL_SUCCESS or n.value == 0:
        return []
    plats = (_vp * n.value)()
    cl.clGetPlatformIDs(n.value, plats, None)
    out = []
    for p in plats:
        pname = _info(cl, cl.clGetPlatformInfo, p, CL_PLATFORM_NAME).value.decode(errors="replace")
        nd = _u32(0)
        if cl.clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, 0, None, _c.byref(nd)) != CL_SUCCESS:
            continue
        devs = (_vp * nd.value)()
        cl.clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, nd.value, devs, None)
        for d in devs:
            name = _info(cl, cl.clGetDeviceInfo, d, CL_DEVICE_NAME).value.decode(errors="replace")
            ver = _info(cl, cl.clGetDeviceInfo, d, CL_DEVICE_VERSION).value.decode(errors="replace")
            typ = _c.c_uint64.from_buffer_copy(
                _info(cl, cl.clGetDeviceInfo, d, CL_DEVICE_TYPE).raw[:8]).value
            mem = _c.c_uint64.from_buffer_copy(
                _info(cl, cl.clGetDeviceInfo, d, CL_DEVICE_GLOBAL_MEM_SIZE).raw[:8]).value
            cu = _c.c_uint32.from_buffer_copy(
                _info(cl, cl.clGetDeviceInfo, d, CL_DEVICE_MAX_COMPUTE_UNITS).raw[:4]).value
            out.append((pname.strip(), d, name.strip(), ver.strip(),
                        bool(typ & CL_DEVICE_TYPE_GPU), int(mem), int(cu)))
    return out


def opencl_available():
    """(True, device name) when an OpenCL device is here, else (False, why)."""
    try:
        ds = devices()
    except be.BackendError as e:
        return False, str(e)
    if not ds:
        return False, "the OpenCL runtime lists no device"
    return True, _pick(ds)[2]


def arc_available():
    """(True, device name) when the device OpenCL would use here is an Intel Arc GPU, else
    (False, why). 'auto' uses only such a device on Windows (backends.auto_arc)."""
    try:
        ds = devices()
        d = _pick(ds) if ds else None
    except (be.BackendError, OSError) as e:
        return False, str(e)
    if d is None:
        return False, "the OpenCL runtime lists no device"
    if not (d[4] and re.search(r"\bIntel\b.*\bArc\b", d[2], re.I)):
        return False, "{} is not an Intel Arc GPU".format(d[2])
    return True, d[2]


def has_double(cl, dev):
    """True when the device computes in double precision (cl_khr_fp64, or its OpenCL 1.2+ form:
    a double floating-point configuration that is not 0)."""
    ext = _info(cl, cl.clGetDeviceInfo, dev, CL_DEVICE_EXTENSIONS).value.decode(errors="replace")
    if "cl_khr_fp64" in ext.split():
        return True
    raw = _info(cl, cl.clGetDeviceInfo, dev, CL_DEVICE_DOUBLE_FP_CONFIG).raw
    return len(raw) >= 8 and _c.c_uint64.from_buffer_copy(raw[:8]).value != 0


def _pick(ds):
    v = os.environ.get("DAMSAFETY_MF_CL_DEVICE", "").strip()
    if v:
        try:
            return ds[int(v)]
        except (ValueError, IndexError):
            raise be.BackendError("DAMSAFETY_MF_CL_DEVICE={} but {} OpenCL device(s) here".format(
                v, len(ds)))
    gpus = [d for d in ds if d[4]]
    return (gpus or ds)[0]


def _c_versions(cl, dev):
    """The OpenCL C versions the device compiles, as (major, minor) pairs. An OpenCL 3.0 device
    lists them in CL_DEVICE_OPENCL_C_ALL_VERSIONS: CL_DEVICE_OPENCL_C_VERSION stays "OpenCL C
    1.2" on such a device (Intel's driver does that), which hid OpenCL C 3.0 from Boann."""
    cver = _info(cl, cl.clGetDeviceInfo, dev, CL_DEVICE_OPENCL_C_VERSION).value.decode(
        errors="replace")
    m = re.search(r"OpenCL C (\d+)\.(\d+)", cver)
    out = {(int(m.group(1)), int(m.group(2)))} if m else {(1, 2)}
    dver = _info(cl, cl.clGetDeviceInfo, dev, CL_DEVICE_VERSION).value.decode(errors="replace")
    if dver.startswith("OpenCL 3"):
        raw = _info(cl, cl.clGetDeviceInfo, dev, CL_DEVICE_OPENCL_C_ALL_VERSIONS).raw
        for i in range(0, len(raw) // 68 * 68, 68):           # cl_name_version: uint + char[64]
            v = _c.c_uint32.from_buffer_copy(raw[i:i + 4]).value
            if v:
                out.add((v >> 22, (v >> 12) & 0x3FF))
    return out


def _c_features(cl, dev):
    """The OpenCL C 3.0 optional features the device has (CL_DEVICE_OPENCL_C_FEATURES)."""
    raw = _info(cl, cl.clGetDeviceInfo, dev, CL_DEVICE_OPENCL_C_FEATURES).raw
    return {raw[i + 4:i + 68].split(bytes(1))[0].decode(errors="replace")
            for i in range(0, len(raw) // 68 * 68, 68)}


def _subgroups_wanted(cl, dev):
    """The -cl-std the subgroup build uses ("CL2.0" / "CL3.0"), or "" for the one-work-item
    build: the device compiles OpenCL C 2.0 or newer and has subgroups (cl_khr_subgroups or
    cl_intel_subgroups; OpenCL C 3.0 also needs the __opencl_c_subgroups feature).
    DAMSAFETY_MF_CL_SUBGROUPS=0 / 1 turns it off / insists on it.

    Boann 14.13.0: by default only a GPU gets the subgroup build. On a CPU OpenCL (PoCL 5 to 7,
    the CI device) its subgroup reductions give a wrong time-step minimum: the ACC test valley
    took 7,119 steps for 300 s against the CPU build's 94 (with them off: 94), so every run was
    ~75x slower and a few drifted. A CPU device gains nothing from subgroups; GPUs (Intel Arc,
    checked against the CPU build) keep them."""
    want = os.environ.get("DAMSAFETY_MF_CL_SUBGROUPS", "auto").strip().lower()
    if want in ("0", "no", "off", "false"):
        return ""
    if want not in ("1", "yes", "on", "true"):
        typ = _c.c_uint64.from_buffer_copy(
            _info(cl, cl.clGetDeviceInfo, dev, CL_DEVICE_TYPE).raw[:8]).value
        if not typ & CL_DEVICE_TYPE_GPU:
            return ""
    ext = _info(cl, cl.clGetDeviceInfo, dev, CL_DEVICE_EXTENSIONS).value.decode(errors="replace")
    has = "cl_khr_subgroups" in ext.split() or "cl_intel_subgroups" in ext.split()
    vers = _c_versions(cl, dev)
    if has and (3, 0) in vers and "__opencl_c_subgroups" in _c_features(cl, dev):
        return "CL3.0"
    if has and any(v[0] == 2 for v in vers):
        return "CL2.0"
    if want in ("1", "yes", "on", "true"):
        raise be.BackendError("DAMSAFETY_MF_CL_SUBGROUPS=1 but this device has no subgroups "
                              "(OpenCL C {}; {})".format(
                                  ", ".join("{}.{}".format(*v) for v in sorted(vers)),
                                  "subgroup extension" if has else "no subgroup extension"))
    return ""


# the 2-D work-group shape an Intel GPU gets by default: the fastest of 16x8, 32x4, 64x2, 16x16
# and the driver's own choice for ACC and FV1 on an Arc 140T (medium test valley, Boann 6.11.0;
# every shape gives the same grids bit for bit)
INTEL_WG = (16, 8)
INTEL_VENDOR_ID = 0x8086


def _work_group_wanted(cl, dev, cstd):
    """(width, height) of the work-groups a 2-D dispatch gets, or None to let the driver pick.
    DAMSAFETY_MF_CL_WG=WxH (such as 32x4) sets it, 0 / off leaves it to the driver; by default an
    Intel GPU gets INTEL_WG and any other device the driver's choice. Only for an OpenCL C 2.0+
    build on a device with non-uniform work-groups: the grids' sizes are whatever the window is,
    and an OpenCL C 1.2 dispatch must be a whole number of work-groups."""
    v = os.environ.get("DAMSAFETY_MF_CL_WG", "auto").strip().lower()
    if v in ("0", "off", "none"):
        return None
    if v in ("", "auto"):
        vendor = _c.c_uint32.from_buffer_copy(
            _info(cl, cl.clGetDeviceInfo, dev, CL_DEVICE_VENDOR_ID).raw[:4]).value
        typ = _c.c_uint64.from_buffer_copy(
            _info(cl, cl.clGetDeviceInfo, dev, CL_DEVICE_TYPE).raw[:8]).value
        if vendor != INTEL_VENDOR_ID or not typ & CL_DEVICE_TYPE_GPU:
            return None
        w, h = INTEL_WG
    else:
        try:
            w, h = (int(x) for x in v.split("x"))
        except ValueError:
            w = h = 0
        if w < 1 or h < 1:
            raise be.BackendError("DAMSAFETY_MF_CL_WG must be WIDTHxHEIGHT, such as 32x4 (got "
                                  "{!r})".format(v))
    if not cstd:
        return None
    raw = _info(cl, cl.clGetDeviceInfo, dev, CL_DEVICE_NON_UNIFORM_WORK_GROUP_SUPPORT).raw
    if len(raw) < 4 or not _c.c_uint32.from_buffer_copy(raw[:4]).value:
        return None
    return w, h


def _fast_wanted():
    """True for the opt-in fast mode (DAMSAFETY_MF_CL_FAST=1): the driver's own divide and square
    root instead of the correctly rounded ones. Results move by round-off; off by default."""
    return os.environ.get("DAMSAFETY_MF_CL_FAST", "").strip().lower() in ("1", "yes", "on", "true")


def _zero_copy_wanted(cl, dev):
    """True when the grids should be zero-copy buffers over host memory: the device shares the
    host's memory (CL_DEVICE_HOST_UNIFIED_MEMORY: integrated graphics, a CPU OpenCL), or
    DAMSAFETY_MF_CL_ZEROCOPY=1. DAMSAFETY_MF_CL_ZEROCOPY=0 turns it off."""
    want = os.environ.get("DAMSAFETY_MF_CL_ZEROCOPY", "auto").strip().lower()
    if want in ("0", "no", "off", "false"):
        return False
    if want in ("1", "yes", "on", "true"):
        return True
    raw = _info(cl, cl.clGetDeviceInfo, dev, CL_DEVICE_HOST_UNIFIED_MEMORY).raw
    return len(raw) >= 4 and _c.c_uint32.from_buffer_copy(raw[:4]).value != 0


def _sync_full():
    return os.environ.get("DAMSAFETY_MF_CL_SYNC", "").strip().lower() == "full"


class HostArrays(dict):
    """The grids by name, as the engine sees them (OpenCLBackend.arrays). With copies on demand,
    looking a grid up (a[name], a.get(name)) first reads it back from the GPU when the GPU has
    written it since, and marks it to be written to the GPU before the next batch."""

    def __init__(self, backend, arrays):
        super().__init__(arrays)
        self._bk = backend

    def __getitem__(self, name):
        self._bk._host_wants(name)
        return dict.__getitem__(self, name)

    def get(self, name, default=None):
        if name not in self:
            return default
        return self[name]


# -- the backend ------------------------------------------------------------------------------

class OpenCLBackend:
    """The same interface as backends.CpuBackend / MetalBackend: allocate(layout) -> numpy arrays,
    run_batch(params, nsteps, chunk), profile(), close()."""
    kind = "opencl"
    auto = False                    # True: 'auto' picked this device, nobody asked for it by name

    def __init__(self, spec=be.FV_SPEC, log=None):
        self.spec = spec
        cl = self.cl = _load()
        ds = devices(cl)
        if not ds:
            raise be.BackendError("the OpenCL runtime lists no device")
        pname, dev, name, ver, _gpu, mem, cu = _pick(ds)
        self.dev = _vp(dev)
        if spec.real == np.float64 and not has_double(cl, dev):
            raise be.BackendError("{} has no double precision (no cl_khr_fp64): use --backend cpu, or "
                                  "--precision single".format(name))
        self.device = "{} (OpenCL, {}, {} compute units, {:.1f} GB)".format(
            name, pname, cu, mem / 2.0 ** 30)
        err = _c.c_int(0)
        devs = (_vp * 1)(dev)
        self.ctx = cl.clCreateContext(None, 1, devs, None, None, _c.byref(err))
        _check(err.value, "clCreateContext")
        # the full profile reads each kernel's GPU time from profiling events
        self._timed = be.profile_wanted()
        self.queue = cl.clCreateCommandQueue(
            self.ctx, dev, CL_QUEUE_PROFILING_ENABLE if self._timed else 0, _c.byref(err))
        _check(err.value, "clCreateCommandQueue")
        metal = spec.text(spec.kernel_source)
        # the buffers no kernel writes (device const in the argument list): never read back
        self.read_only = {int(i) for i in
                          re.findall(r"device const \w+\* *\w+ B\((\d+)\)", metal)}
        src = translate(metal)
        if spec.real == np.float64:
            src = "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n" + spec.ocl_prelude + "\n" + src
        src = src.encode("utf-8")
        srcs = (_c.c_char_p * 1)(src)
        lens = (_sz * 1)(len(src))
        self.program = cl.clCreateProgramWithSource(self.ctx, 1, srcs, lens, _c.byref(err))
        _check(err.value, "clCreateProgramWithSource")
        # DAMSAFETY_MF_CL_OPTIONS adds build options (CI: -cl-opt-disable for PoCL, whose LLVM
        # aborts optimising the DG2 kernels; it changes no arithmetic: no fast-math either way)
        opts = BUILD_OPTIONS
        self.subgroups = _subgroups_wanted(cl, dev)
        if self.subgroups:
            opts = opts.replace(b"-cl-std=CL1.2", b"-cl-std=" + self.subgroups.encode()) \
                + b" -D MF_CL_SUBGROUPS=1"
        self.fast = _fast_wanted()
        if self.fast:
            opts = opts.replace(EXACT_DIVIDE_SQRT, b"")
        extra = os.environ.get("DAMSAFETY_MF_CL_OPTIONS", "").strip()
        if extra:
            opts = opts + b" " + extra.encode()
        code = cl.clBuildProgram(self.program, 1, devs, opts, None, None)
        if code != CL_SUCCESS:
            n = _sz(0)
            cl.clGetProgramBuildInfo(self.program, dev, CL_PROGRAM_BUILD_LOG, 0, None, _c.byref(n))
            buf = _c.create_string_buffer(max(n.value, 1))
            cl.clGetProgramBuildInfo(self.program, dev, CL_PROGRAM_BUILD_LOG, n.value, buf, None)
            raise be.BackendError("OpenCL did not compile the kernels (error {}):\n{}".format(
                code, buf.value.decode(errors="replace")[-4000:]))
        self.kernels = {}
        for k in spec.kernels:
            kh = cl.clCreateKernel(self.program, k.encode(), _c.byref(err))
            _check(err.value, "clCreateKernel " + k)
            self.kernels[k] = kh
        self.buffers = []
        self.arrays = {}
        self.cells_run = 0
        self.copied_bytes = 0
        self.threads = 1
        self.zero_copy = _zero_copy_wanted(cl, dev)
        self._zc_insist = os.environ.get("DAMSAFETY_MF_CL_ZEROCOPY", "").strip().lower() in (
            "1", "yes", "on", "true")
        self._host = {}             # name -> the numpy array (the backend's own view)
        self._blocks = []           # zero-copy: (host block, its address, its size) per grid
        self._log = log
        self._mapped = False        # zero-copy: the host holds the buffers (mapped)
        self._stale = set()         # copies: grids the GPU wrote that the host has not read back
        self._touched = set()       # copies: grids the host looked up since the last upload
        self.prof = be.Profile(self)
        if self.subgroups:
            self.device += ", subgroups"
        self.local = _work_group_wanted(cl, dev, self.subgroups)
        if self.local:
            self.device += ", work-groups {}x{}".format(*self.local)
        if self.fast:
            self.device += ", fast divide/sqrt"
        if spec.real == np.float64:
            self.device += ", double precision"
        if log:
            log("OpenCL GPU: {}".format(self.device))

    def profile(self):
        return self.prof.report()

    def _release_buffers(self):
        cl = self.cl
        if self._mapped:
            self._unmap_all()
            _check(cl.clFinish(self.queue), "clFinish")
        for b in self.buffers:
            cl.clReleaseMemObject(b)
        self.buffers = []
        self._blocks = []

    def allocate(self, layout):
        try:
            return self._allocate(layout)
        except be.BackendError as e:
            if self.auto:
                raise be.AutoGPUError(str(e))
            raise

    def _allocate(self, layout):
        layout = be.real_layout(self.spec, layout)
        self._release_buffers()
        self._names = [n for n, _d, _c2 in layout]
        self._layout = list(layout)
        if self.zero_copy:
            try:
                self._allocate_zero_copy(layout)
            except be.BackendError as e:
                if self._zc_insist:
                    raise
                self._release_buffers()
                self.zero_copy = False
                self._log_mode("zero-copy not used ({}); copies on demand instead".format(e))
                self._allocate_copies(layout)
        else:
            self._allocate_copies(layout)
        cl = self.cl
        for kh in self.kernels.values():
            for i, b in enumerate(self.buffers):
                _check(cl.clSetKernelArg(kh, i, _c.sizeof(_vp), _c.byref(b)), "clSetKernelArg")
        return self.arrays

    def _log_mode(self, msg):
        if self._log:
            self._log("OpenCL: " + msg)

    def _allocate_copies(self, layout):
        """A device buffer per grid and a host numpy array beside it (copies on demand)."""
        cl = self.cl
        err = _c.c_int(0)
        self._host = {}
        for name, dtype, count in layout:
            a = np.zeros(max(int(count), 1), dtype=dtype)
            buf = cl.clCreateBuffer(self.ctx, CL_MEM_READ_WRITE, a.nbytes, None, _c.byref(err))
            if err.value != CL_SUCCESS or not buf:
                raise be.BackendError("the GPU could not allocate {} ({:,} bytes, error {})".format(
                    name, a.nbytes, err.value))
            self.buffers.append(_vp(buf))
            self._host[name] = a
        idx = {n: k for k, n in enumerate(self._names)}
        self._writable = {n for n in self._names if idx[n] not in self.read_only}
        # read back after every batch: the state words the engine reads each batch and the tile
        # flags _cells_marked counts (both small)
        self._always = {n for n in ("st", "ton") if n in self._host}
        self._stale = set()
        self._touched = set(self._names)        # the first batch writes every grid
        self.arrays = HostArrays(self, self._host)

    def _allocate_zero_copy(self, layout):
        """Each grid one page-aligned host block, the buffer made over it (CL_MEM_USE_HOST_PTR);
        mapped now, so the host holds it until the first batch."""
        cl = self.cl
        err = _c.c_int(0)
        self._host = {}
        self._blocks = []
        for name, dtype, count in layout:
            n = max(int(count), 1)
            nbytes = n * np.dtype(dtype).itemsize
            size = -(-nbytes // ZC_SIZE_ALIGN) * ZC_SIZE_ALIGN
            raw = np.zeros(size + ZC_ALIGN, dtype=np.uint8)
            off = (-raw.ctypes.data) % ZC_ALIGN
            block = raw[off:off + size]
            ptr = block.ctypes.data
            buf = cl.clCreateBuffer(self.ctx, CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR, size,
                                    _vp(ptr), _c.byref(err))
            if err.value != CL_SUCCESS or not buf:
                raise be.BackendError("the GPU could not make {} over host memory ({:,} bytes, "
                                      "error {})".format(name, size, err.value))
            self.buffers.append(_vp(buf))
            self._blocks.append((raw, ptr, size))
            self._host[name] = block[:nbytes].view(dtype)
        self._map_all(check=True)
        self.arrays = self._host
        if ", zero-copy" not in self.device:
            self.device += ", zero-copy"

    def _map_all(self, check=False):
        cl = self.cl
        err = _c.c_int(0)
        last = len(self.buffers) - 1
        for k, (b, (_raw, ptr, size)) in enumerate(zip(self.buffers, self._blocks)):
            got = cl.clEnqueueMapBuffer(self.queue, b, CL_TRUE if k == last else CL_FALSE,
                                        CL_MAP_READ | CL_MAP_WRITE, 0, size, 0, None, None,
                                        _c.byref(err))
            _check(err.value, "map " + self._names[k])
            if (got or 0) != ptr:
                # a USE_HOST_PTR buffer maps at its host block (OpenCL 1.2, 5.4.2); a driver that
                # answers elsewhere is copying, and the engine's arrays would not be its data
                if check:
                    cl.clEnqueueUnmapMemObject(self.queue, b, _vp(got), 0, None, None)
                    cl.clFinish(self.queue)
                    raise be.BackendError("the driver mapped {} away from its host memory".format(
                        self._names[k]))
                raise be.BackendError("OpenCL map of {} moved (zero-copy broken)".format(
                    self._names[k]))
        self._mapped = True

    def _unmap_all(self):
        cl = self.cl
        for k, (b, (_raw, ptr, _size)) in enumerate(zip(self.buffers, self._blocks)):
            _check(cl.clEnqueueUnmapMemObject(self.queue, b, _vp(ptr), 0, None, None),
                   "unmap " + self._names[k])
        self._mapped = False

    def _host_wants(self, name):
        """Copies on demand: the engine looks grid `name` up. Read it back if the GPU wrote it
        since the host last held it; it goes to the GPU before the next batch."""
        if self.zero_copy:
            return
        if name in self._stale:
            k = self._names.index(name)
            a = self._host[name]
            _check(self.cl.clEnqueueReadBuffer(self.queue, self.buffers[k], CL_TRUE, 0, a.nbytes,
                                               a.ctypes.data, 0, None, None), "copy " + name)
            self.copied_bytes += a.nbytes
            self._stale.discard(name)
        self._touched.add(name)

    def _upload(self):
        """Copies: write the grids the host looked up since the last batch, and the state words."""
        cl = self.cl
        n = 0
        for k, name in enumerate(self._names):
            if name not in self._touched and name not in self._always:
                continue
            a = self._host[name]
            _check(cl.clEnqueueWriteBuffer(self.queue, self.buffers[k], CL_FALSE, 0, a.nbytes,
                                           a.ctypes.data, 0, None, None), "copy " + name)
            n += a.nbytes
        self._touched = set()
        self.copied_bytes += n

    def _download(self):
        """Copies: read back the state words and tile flags; every other grid a kernel writes is
        now newer on the GPU (read back when the engine looks it up). DAMSAFETY_MF_CL_SYNC=full
        reads them all back now."""
        cl = self.cl
        full = _sync_full()
        n = 0
        stale = set()
        for k, name in enumerate(self._names):
            if name not in self._writable:
                continue
            if name in self._always or full:
                a = self._host[name]
                _check(cl.clEnqueueReadBuffer(self.queue, self.buffers[k], CL_FALSE, 0, a.nbytes,
                                              a.ctypes.data, 0, None, None), "copy " + name)
                n += a.nbytes
            else:
                stale.add(name)
        self._stale = stale
        self.copied_bytes += n

    def run_batch(self, params, nsteps, chunk=0):
        cl = self.cl
        prof = self.prof
        nsteps = int(nsteps)
        tiles = be._tiles_on(self.spec, params, chunk)
        st = self._host.get("st")
        if st is not None and self.spec.tile_plan is not None:
            st[be.S_TILES] = 1 if tiles else 0
        t0 = time.perf_counter()
        if self.zero_copy:
            self._unmap_all()
        else:
            self._upload()
        nb = len(self.buffers)
        for kh in self.kernels.values():
            _check(cl.clSetKernelArg(kh, nb, _c.sizeof(params), _c.byref(params)),
                   "clSetKernelArg Params")
        plan = self.spec.plan(params)
        tplan = self.spec.tile_plan(params) if tiles else []
        gsz = (_sz * 2)()
        lsz = None
        if self.local:
            lsz = (_sz * 2)(*self.local)
        # full profile: an event on each kernel of the timed steps, and on the first and last
        # of the other kernels of the batch (one span); no event otherwise
        nsplit = min(nsteps, be.PROFILE_SPLIT_STEPS) if self._timed and prof.full else 0
        # the timed steps start at the batch's second tile redraw when the batch is long enough
        # (Boann 8.1.1): step 0 runs right after the grids are unmapped, so its kernels pay the
        # cache warm-up (an Arc: k_tseed 132 us a call there against 41 us over a whole run);
        # step `chunk` still holds a redraw, so every kernel is timed. The span then covers
        # the whole batch, the timed steps included.
        s0 = int(chunk) if nsplit and tiles and nsteps > int(chunk) + nsplit else (
            1 if nsplit and not tiles and nsteps > 1 + nsplit else 0)
        timed = []                  # (kernel name, event, threads) of the timed steps
        span = [None, None]         # events of the rest's first and last kernel
        for s in range(nsteps):
            steps = (tplan if tiles and s % int(chunk) == 0 else []) + plan
            for name, (w, h, _d) in steps:
                if int(w) <= 0 or int(h) <= 0:
                    continue
                gsz[0], gsz[1] = int(w), int(h)
                # a one-thread dispatch keeps no work-group size (it has one work-item)
                loc = lsz if lsz is not None and (gsz[0] > 1 or gsz[1] > 1) else None
                sampled = s0 <= s < s0 + nsplit
                ev = _vp() if nsplit and (sampled or span[0] is None
                                          or s == nsteps - 1) else None
                _check(cl.clEnqueueNDRangeKernel(self.queue, self.kernels[name], 2, None, gsz,
                                                 loc, 0, None,
                                                 _c.byref(ev) if ev is not None else None),
                       "run " + name)
                if ev is None:
                    continue
                if sampled:
                    timed.append((name, ev, gsz[0] * gsz[1]))
                elif span[0] is None:
                    span[0] = ev
                else:
                    if span[1] is not None:
                        cl.clReleaseEvent(span[1])
                    span[1] = ev
        t1 = time.perf_counter()
        if self.zero_copy:
            self._map_all()
        else:
            self._download()
        _check(cl.clFinish(self.queue), "clFinish")
        t2 = time.perf_counter()
        prof.encode_s += t1 - t0
        prof.encode_steps += nsteps
        prof.wait_s += t2 - t1
        if nsplit:
            prof.add_runs(be.plan_runs(plan, tplan, nsteps, chunk, tiles))
            for name, ev, threads in timed:
                prof.add_kernel(name, self._event_seconds(ev, ev), threads)
                cl.clReleaseEvent(ev)
            if span[0] is not None:
                prof.gpu_s += self._event_seconds(span[0], span[1] or span[0])
                prof.gpu_steps += nsteps if s0 else nsteps - nsplit
                for ev in span:
                    if ev is not None:
                        cl.clReleaseEvent(ev)
            prof.split_steps += nsplit
        self.cells_run += self._cells_marked(params, tiles) * nsteps
        prof.add_batch(params, nsteps)
        prof.look(params, nsteps)

    def _event_seconds(self, first, last):
        """GPU seconds from the start of one finished kernel's event to the end of another's."""
        t = _c.c_uint64(0)
        _check(self.cl.clGetEventProfilingInfo(first, CL_PROFILING_COMMAND_START, 8,
                                               _c.byref(t), None), "event start")
        a = t.value
        _check(self.cl.clGetEventProfilingInfo(last, CL_PROFILING_COMMAND_END, 8,
                                               _c.byref(t), None), "event end")
        return max(t.value - a, 0) * 1e-9

    def _cells_marked(self, params, tiles):
        wr, wc = int(getattr(params, "wr", 0)), int(getattr(params, "wc", 0))
        ton = self._host.get("ton")
        if not tiles or ton is None:
            return wr * wc
        ntx, nty = -(-wc // be.TILE), -(-wr // be.TILE)
        on = ton[:ntx * nty].reshape(nty, ntx) != 0
        w = np.minimum(be.TILE, wc - be.TILE * np.arange(ntx))
        h = np.minimum(be.TILE, wr - be.TILE * np.arange(nty))
        return int((on * np.outer(h, w)).sum())

    def close(self):
        cl = self.cl
        if self.queue:
            self._release_buffers()     # the host keeps its arrays (zero-copy: the host blocks)
        for kh in self.kernels.values():
            cl.clReleaseKernel(kh)
        self.kernels = {}
        for attr, fn in (("program", cl.clReleaseProgram), ("queue", cl.clReleaseCommandQueue),
                         ("ctx", cl.clReleaseContext)):
            h = getattr(self, attr, None)
            if h:
                fn(h)
            setattr(self, attr, None)
