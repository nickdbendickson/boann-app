"""Copy Boann into vendor/boann from a clone of the boann repo, and pin it in BOANN.lock.

    python tools/vendor_boann.py PATH/TO/boann-clone

Only the files boann/FILES.json lists are copied, each checked against its sha256 there, so a
stray build or cache file in the clone never ships. The clone's commit goes in BOANN.lock.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(argv):
    if len(argv) != 1:
        print(__doc__)
        return 2
    src = os.path.abspath(argv[0])
    manifest = os.path.join(src, "boann", "FILES.json")
    with open(manifest, encoding="utf-8") as f:
        files = json.load(f)
    version = files["boann_version"]
    out = os.path.join(HERE, "vendor", "boann")
    if os.path.isdir(out):
        shutil.rmtree(out)
    for rel, sha in sorted(files["files"].items()):
        a = os.path.join(src, "boann", rel)
        with open(a, "rb") as f:
            data = f.read()
        if hashlib.sha256(data).hexdigest() != sha:
            print("{} does not match FILES.json; is the clone edited?".format(rel))
            return 1
        b = os.path.join(out, "boann", rel)
        os.makedirs(os.path.dirname(b), exist_ok=True)
        with open(b, "wb") as f:
            f.write(data)
    shutil.copy2(manifest, os.path.join(out, "boann", "FILES.json"))
    try:
        commit = subprocess.check_output(["git", "-C", src, "rev-parse", "--short", "HEAD"],
                                         text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    with open(os.path.join(HERE, "BOANN.lock"), "w", encoding="utf-8") as f:
        f.write("boann {} {}\n".format(version, commit))
    print("vendored Boann {} ({}), {} files".format(version, commit, len(files["files"])))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
