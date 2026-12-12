"""Build the QGIS plugin zip (Plugins > Manage and Install Plugins > Install from ZIP):

    python tools/build_qgis_plugin.py [--out dist] [--prebuilt DIR ...]

The zip holds qgis_plugin/boann_qgis/ with lib/ = a copy of the app (boann_app/), the Boann it
ships (vendor/boann/) and BOANN.lock. --prebuilt adds folders of prebuilt CPU kernels (each a
prebuilt/<platform>/ tree from tools/prebuild_boann.py, one per system, as the qgis-plugin
workflow collects them), so the plugin needs no compiler on any system.
"""
import argparse
import os
import shutil
import sys
import zipfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from boann_app.version import APP_VERSION  # noqa: E402

SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dist")
    ap.add_argument("--prebuilt", nargs="*", default=[],
                    help="folders each holding <platform>/ kernel folders to ship")
    ap.add_argument("--no-dg2", action="store_true",
                    help="leave the DG2 solver out until the Boann 12.0.0 clean-room rewrite is "
                         "signed off (public builds; see tools/strip_dg2.py)")
    a = ap.parse_args(argv)
    out = os.path.abspath(a.out)
    stage = os.path.join(out, "qgis-stage")
    if os.path.isdir(stage):
        shutil.rmtree(stage)
    plug = os.path.join(stage, "boann_qgis")
    shutil.copytree(os.path.join(HERE, "qgis_plugin", "boann_qgis"), plug, ignore=SKIP)
    lib = os.path.join(plug, "lib")
    os.makedirs(lib)
    shutil.copytree(os.path.join(HERE, "boann_app"), os.path.join(lib, "boann_app"), ignore=SKIP)
    shutil.copytree(os.path.join(HERE, "vendor"), os.path.join(lib, "vendor"), ignore=SKIP)
    shutil.copy2(os.path.join(HERE, "BOANN.lock"), lib)
    pre = os.path.join(lib, "vendor", "boann", "boann", "hydro", "prebuilt")
    for d in a.prebuilt:
        for tag in sorted(os.listdir(d)):
            src = os.path.join(d, tag)
            if os.path.isdir(src):
                dst = os.path.join(pre, tag)
                if os.path.isdir(dst):
                    shutil.rmtree(dst)
                shutil.copytree(src, dst)
                print("kernels for", tag)
    if a.no_dg2:
        sys.path.insert(0, os.path.join(HERE, "tools"))
        import strip_dg2
        strip_dg2.strip(os.path.join(lib, "vendor", "boann"))
        print("DG2 left out of this build")
    # the plugin's version follows the app's
    meta = os.path.join(plug, "metadata.txt")
    with open(meta, encoding="utf-8") as f:
        text = f.read()
    import re
    text = re.sub(r"(?m)^version=.*$", "version=" + APP_VERSION, text)
    with open(meta, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.makedirs(out, exist_ok=True)
    zpath = os.path.join(out, "boann_qgis-{}.zip".format(APP_VERSION))
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for d, _dirs, names in os.walk(plug):
            for n in sorted(names):
                p = os.path.join(d, n)
                z.write(p, os.path.relpath(p, stage))
    shutil.rmtree(stage)
    print("built " + zpath)
    return 0


if __name__ == "__main__":
    sys.exit(main())
