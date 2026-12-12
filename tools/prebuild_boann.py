"""Build Boann's CPU kernels for this computer into vendor/boann's prebuilt/<platform>/ folder,
so an installed app runs on a computer with no C++ compiler (Boann looks there first).

    <python> tools/prebuild_boann.py

Each kernel set is built twice: with OpenMP (all cores) and without (the fallback Boann uses
when the OpenMP runtime is missing on the computer the app is installed on).
"""
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "vendor", "boann"))

from boann.hydro import backends as be  # noqa: E402
from boann.hydro import acc9_backend, nit_backend, nit_terrain, subfv_backend  # noqa: E402


def specs():
    out = [be.FV_SPEC, be.FV2_SPEC, be.DG2_SPEC, subfv_backend.SUBFV_SPEC, nit_backend.NIT_SPEC,
           nit_backend.NIT_SPEC_F32, acc9_backend.ACC9_SPEC, acc9_backend.ACC9_GPU_SPEC,
           nit_terrain.flow_spec()]
    # Up to Boann 11 the DG2 solver used a reconstruction that had to be rewritten clean-room;
    # Boann 12.0.0 did that rewrite. A public build still leaves DG2 out until that is signed
    # off (tools/strip_dg2.py): skip what is not there
    return [s for s in out if _sources_present(s)]


def _sources_present(spec):
    src = getattr(spec, "cpu_source", None)
    if src and not os.path.isfile(src):
        print("{:8s} skipped ({} is not in this build)".format(spec.name, os.path.basename(src)))
        return False
    return True


def main():
    cxx = be.find_compiler()
    if not cxx:
        print("no C++ compiler found")
        return 1
    tag = be.platform_tag()
    ext = be.library_ext()
    out_dir = os.path.join(be.PREBUILT_DIR, tag)
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir)
    link = ("-static",) if os.name == "nt" else ()
    for spec in specs():
        for omp in (True, False):
            name = be.cpu_library_name(spec, ext, omp)
            dest = os.path.join(out_dir, name)
            flag_sets = be.openmp_flag_sets() if omp else [None]
            ok = False
            for flags in flag_sets:
                cmd = be.cpu_build_command(spec, cxx, dest, openmp=omp, omp_flags=flags,
                                           extra=link)
                r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   universal_newlines=True)
                if r.returncode == 0:
                    ok = True
                    break
            print("{:8s} {:6s} {}".format(spec.name, "omp" if omp else "1-core",
                                          name if ok else "FAILED\n" + r.stdout[-1500:]))
            if not ok and not omp:
                return 1
    print("prebuilt kernels in", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
