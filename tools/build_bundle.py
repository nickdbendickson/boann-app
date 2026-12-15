"""Build the double-click Boann app for this computer's system: a folder holding its own Python
(python-build-standalone), numpy, the app, Boann with its CPU kernels prebuilt, and a launcher,
packed as one zip (Windows, Mac) or tar.gz (Linux). Run it on each system (the bundle workflow
does, on GitHub's Windows, Mac and Linux machines):

    python tools/build_bundle.py [--out dist]

Windows: unzip, double-click "Boann.bat". Mac: unzip, double-click "Boann.app" (the first time:
right-click > Open, since the app is not signed). Linux: ./boann.sh.
"""
import argparse
import hashlib
import os
import platform
import shutil
import stat
import subprocess
import sys
import tarfile
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from boann_app.version import APP_VERSION  # noqa: E402

PBS_RELEASE = "20241016"
PBS_PYTHON = "3.12.7"
NUMPY = "numpy==2.1.2"
TRIPLES = {"linux-x64": "x86_64-unknown-linux-gnu", "windows-x64": "x86_64-pc-windows-msvc",
           "macos-arm64": "aarch64-apple-darwin", "macos-x64": "x86_64-apple-darwin"}
# SHA-256 of each python-build-standalone install_only archive (PBS_RELEASE / PBS_PYTHON above),
# from the .sha256 files the release publishes. The downloaded (or --python-archive) interpreter
# is checked against these before it is unpacked, so a tampered or corrupted archive is refused.
# Update these together with PBS_RELEASE / PBS_PYTHON.
PBS_SHA256 = {
    "linux-x64": "43576f7db1033dd57b900307f09c2e86f371152ac8a2607133afa51cbfc36064",
    "windows-x64": "f05531bff16fa77b53be0776587b97b466070e768e6d5920894de988bdcd547a",
    "macos-arm64": "4c18852bf9c1a11b56f21bcf0df1946f7e98ee43e9e4c0c5374b2b3765cf9508",
    "macos-x64": "60c5271e7edc3c2ab47440b7abf4ed50fbc693880b474f74f05768f5b657045a",
}


def platform_tag():
    m = platform.machine().lower()
    arch = "arm64" if m in ("arm64", "aarch64") else "x64"
    osname = "macos" if sys.platform == "darwin" else ("windows" if os.name == "nt" else "linux")
    return "{}-{}".format(osname, arch)


def python_url(tag):
    return ("https://github.com/astral-sh/python-build-standalone/releases/download/{r}/"
            "cpython-{v}%2B{r}-{t}-install_only.tar.gz".format(r=PBS_RELEASE, v=PBS_PYTHON,
                                                                 t=TRIPLES[tag]))


def run(cmd, **kw):
    print("+ " + " ".join(cmd), flush=True)
    subprocess.check_call(cmd, **kw)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_extract(tar, dest):
    """Unpack `tar` into `dest` with the stdlib 'data' filter, which blocks absolute paths, '..'
    traversal, device files and symlinks that escape the tree (CVE-2007-4559), while still
    allowing the in-tree symlinks a python-build-standalone archive relies on. The filter
    argument needs Python 3.12+ (or a 3.8.17+/3.9.17+/3.10.12+/3.11.4+ backport); the bundle is
    built on 3.12, so refuse to unpack unsafely on anything older rather than fall back."""
    try:
        tar.extractall(dest, filter="data")
    except TypeError:
        raise SystemExit("building the bundle needs Python 3.12+ (for safe tar extraction)")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "dist"))
    ap.add_argument("--python-archive", help="a python-build-standalone install_only tar.gz "
                    "already downloaded (default: download it)")
    ap.add_argument("--no-dg2", action="store_true",
                    help="leave the DG2 solver out until the Boann 12.0.0 clean-room rewrite is "
                         "signed off (public builds; see tools/strip_dg2.py)")
    a = ap.parse_args(argv)
    tag = platform_tag()
    if tag not in TRIPLES:
        print("no Python build for " + tag)
        return 1
    name = "Boann-{}-{}".format(APP_VERSION, tag)
    root = os.path.join(os.path.abspath(a.out), name)
    if os.path.isdir(root):
        shutil.rmtree(root)
    os.makedirs(root)
    # on a Mac everything goes inside Boann.app, so Gatekeeper's app translocation (an
    # unsigned app downloaded from the internet runs from a copy elsewhere) takes it all along
    mac = tag.startswith("macos")
    base = os.path.join(root, "Boann.app", "Contents", "Resources") if mac else root
    os.makedirs(base, exist_ok=True)
    # 1. Python
    archive = a.python_archive
    if not archive:
        archive = os.path.join(os.path.abspath(a.out), "python-{}.tar.gz".format(tag))
        if not os.path.isfile(archive):
            print("downloading " + python_url(tag), flush=True)
            urllib.request.urlretrieve(python_url(tag), archive + ".part")
            os.replace(archive + ".part", archive)
    want = PBS_SHA256.get(tag)
    if not want:
        raise SystemExit("no pinned SHA-256 for {}; add it to PBS_SHA256".format(tag))
    got = _sha256(archive)
    if got != want:
        raise SystemExit("the Python archive for {} does not match its pinned SHA-256:\n"
                         "  expected {}\n       got {}\nDelete {} and retry; if you changed "
                         "PBS_RELEASE/PBS_PYTHON, update PBS_SHA256.".format(
                             tag, want, got, archive))
    with tarfile.open(archive) as t:
        _safe_extract(t, base)                 # a single python/ folder
    py = os.path.join(base, "python", "python.exe" if os.name == "nt" else "bin/python3")
    # 2. numpy
    run([py, "-m", "pip", "install", "--no-warn-script-location", "--disable-pip-version-check",
         NUMPY])
    # 3. the app and Boann
    app = os.path.join(base, "app")
    os.makedirs(app)
    for item in ("boann_app", "vendor", "tools", "BOANN.lock", "README.md", "CHANGELOG.md"):
        src = os.path.join(HERE, item)
        if os.path.isdir(src):
            shutil.copytree(src, os.path.join(app, item),
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "prebuilt"))
        elif os.path.isfile(src):
            shutil.copy2(src, app)
    if a.no_dg2:
        sys.path.insert(0, os.path.join(HERE, "tools"))
        import strip_dg2
        strip_dg2.strip(os.path.join(app, "vendor", "boann"))
        print("DG2 left out of this build")
    # 4. Boann's CPU kernels, built here so the installed app needs no compiler
    run([py, os.path.join(app, "tools", "prebuild_boann.py")])
    # 5. the launcher
    if tag.startswith("windows"):
        with open(os.path.join(root, "Boann.bat"), "w", newline="\r\n") as f:
            # newline="\r\n" turns each \n into the CRLF cmd.exe wants
            f.write("@echo off\ntitle Boann\ncd /d \"%~dp0app\"\n"
                    "\"%~dp0python\\python.exe\" -m boann_app %*\n"
                    "if errorlevel 1 pause\n")
    elif mac:
        contents = os.path.join(root, "Boann.app", "Contents")
        os.makedirs(os.path.join(contents, "MacOS"))
        with open(os.path.join(contents, "Info.plist"), "w") as f:
            f.write(INFO_PLIST.format(version=APP_VERSION))
        launcher = os.path.join(contents, "MacOS", "Boann")
        with open(launcher, "w") as f:
            f.write(MAC_LAUNCHER)
        os.chmod(launcher, 0o755)
    else:
        launcher = os.path.join(root, "boann.sh")
        with open(launcher, "w") as f:
            f.write('#!/bin/sh\nHERE="$(cd "$(dirname "$0")" && pwd)"\ncd "$HERE/app" && '
                    'exec "$HERE/python/bin/python3" -m boann_app "$@"\n')
        os.chmod(launcher, 0o755)
    with open(os.path.join(root, "READ ME FIRST.txt"), "w", newline="\r\n"
              if os.name == "nt" else "\n") as f:
        f.write(README_FIRST.format(version=APP_VERSION))
    # 6. a quick check that the bundle starts and finds Boann
    run([py, "-c", "import sys; sys.path.insert(0, 'app'); from boann_app import engine; "
         "i = engine.info(); print(i.get('boann'), i.get('device'), i.get('solvers')); "
         "sys.exit(0 if i.get('boann') else 1)"], cwd=base)
    # 7. on a Mac with a Developer ID: sign everything, then (with an API key) notarize
    signed = mac and bool(os.environ.get("BOANN_SIGN_ID"))
    if signed:
        sign_mac(os.path.join(root, "Boann.app"), os.environ["BOANN_SIGN_ID"])
        if os.environ.get("BOANN_NOTARY_KEY"):
            notarize_mac(root, os.path.join(root, "Boann.app"))
    # 8. pack
    if signed:
        out = root + ".zip"                    # ditto keeps the signature's extended attributes
        run(["ditto", "-c", "-k", "--keepParent", root, out])
    elif tag.startswith("linux"):
        out = root + ".tar.gz"
        with tarfile.open(out, "w:gz") as t:
            t.add(root, arcname=name)
    else:
        out = root + ".zip"
        _zip(root, out, name)
    print("built " + out)
    return 0


ENTITLEMENTS = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>com.apple.security.cs.disable-library-validation</key><true/>
<key>com.apple.security.cs.allow-unsigned-executable-memory</key><true/>
</dict></plist>
"""


def _is_macho(path):
    try:
        with open(path, "rb") as f:
            head = f.read(4)
    except OSError:
        return False
    return head in (b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xca\xfe\xba\xbe",
                    b"\xfe\xed\xfa\xcf", b"\xbe\xba\xfe\xca")


def sign_mac(app, identity):
    """Sign every Mach-O file inside the app (inside out), then the app, with the hardened
    runtime and a secure timestamp, as notarization needs. Python loads Boann's kernels (and any
    kernels Boann builds later on the person's Mac) with ctypes, so library validation is off."""
    ent = os.path.join(os.path.dirname(app), "entitlements.plist")
    with open(ent, "w") as f:
        f.write(ENTITLEMENTS)
    files = []
    for d, _dirs, names in os.walk(app):
        for n in names:
            p = os.path.join(d, n)
            if not os.path.islink(p) and _is_macho(p):
                files.append(p)
    files.sort(key=lambda p: -p.count(os.sep))
    base = ["codesign", "--force", "--timestamp", "--options", "runtime", "--entitlements", ent,
            "--sign", identity]
    for k in range(0, len(files), 50):
        run(base + files[k:k + 50])
    run(base + [app])
    run(["codesign", "--verify", "--deep", "--strict", "--verbose=2", app])
    os.remove(ent)


def notarize_mac(root, app):
    """Send the signed app to Apple's notary service (App Store Connect API key in
    BOANN_NOTARY_KEY = path of the .p8, BOANN_NOTARY_KEY_ID, BOANN_NOTARY_ISSUER), wait, and
    staple the ticket so the app opens offline too."""
    z = root + "-notarize.zip"
    run(["ditto", "-c", "-k", "--keepParent", app, z])
    run(["xcrun", "notarytool", "submit", z, "--key", os.environ["BOANN_NOTARY_KEY"],
         "--key-id", os.environ["BOANN_NOTARY_KEY_ID"], "--issuer",
         os.environ["BOANN_NOTARY_ISSUER"], "--wait", "--timeout", "45m"])
    run(["xcrun", "stapler", "staple", app])
    os.remove(z)


def _zip(root, out, name):
    """A zip that keeps the Mac launcher's execute bit and the Python's symlinks."""
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for d, dirs, files in os.walk(root):
            for n in sorted(dirs + files):
                p = os.path.join(d, n)
                arc = os.path.join(name, os.path.relpath(p, root))
                if os.path.islink(p):
                    zi = zipfile.ZipInfo(arc)
                    zi.create_system = 3
                    zi.external_attr = (stat.S_IFLNK | 0o755) << 16
                    z.writestr(zi, os.readlink(p))
                elif os.path.isfile(p):
                    zi = zipfile.ZipInfo.from_file(p, arc)
                    zi.compress_type = zipfile.ZIP_DEFLATED
                    with open(p, "rb") as f:
                        z.writestr(zi, f.read())
            dirs[:] = [x for x in dirs if not os.path.islink(os.path.join(d, x))]


INFO_PLIST = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleName</key><string>Boann</string>
<key>CFBundleDisplayName</key><string>Boann</string>
<key>CFBundleIdentifier</key><string>app.boann.desktop</string>
<key>CFBundleVersion</key><string>{version}</string>
<key>CFBundleShortVersionString</key><string>{version}</string>
<key>CFBundleExecutable</key><string>Boann</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>LSMinimumSystemVersion</key><string>11.0</string>
</dict></plist>
"""

# The app's server runs while Boann.app is open: Quit (Dock) stops it and any run.
MAC_LAUNCHER = """#!/bin/sh
HERE="$(cd "$(dirname "$0")/../Resources" && pwd)"
LOG="$HOME/Library/Logs/Boann-app.log"
cd "$HERE/app" || exit 1
"$HERE/python/bin/python3" -m boann_app >"$LOG" 2>&1 &
PID=$!
trap 'kill $PID 2>/dev/null; exit 0' TERM INT HUP
wait $PID
"""

README_FIRST = """Boann {version}

Windows: double-click Boann.bat. A black window opens with the app's address and your web browser
opens the app. Keep the window open while you work; close it to stop the app.

Mac: double-click Boann.app. The first time, macOS says it cannot check the developer: right-click
Boann.app > Open > Open (the app is not signed yet). Your browser opens the app; quit Boann from
the Dock to stop it. The log is in ~/Library/Logs/Boann-app.log. If macOS still refuses it, run
this once in Terminal from the folder holding Boann.app:  xattr -dr com.apple.quarantine Boann.app

Linux: run ./boann.sh in a terminal.

Studies are kept in the "Boann Studies" folder in your home folder.

Nothing is sent anywhere except basemap tiles, which come from USGS The National Map (choose "No
basemap" on the map to turn that off). Results are for planning and screening; they are not an
official hazard classification.
"""

if __name__ == "__main__":
    sys.exit(main())
