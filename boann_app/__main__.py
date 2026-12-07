"""boann-app [--workspace DIR] [--port N] [--no-browser]"""
import argparse
import os
import sys

from .version import APP_VERSION


def main(argv=None):
    p = argparse.ArgumentParser(prog="boann-app", description="Boann app {}: set up, run and "
                                "look at Boann flood studies in the web browser.".format(APP_VERSION))
    p.add_argument("--workspace", default=os.path.join(os.path.expanduser("~"), "Boann Studies"),
                   help="the folder that holds the studies (default: ~/Boann Studies)")
    p.add_argument("--port", type=int, default=0, help="the local port (default: any free one)")
    p.add_argument("--no-browser", action="store_true", help="do not open the browser")
    p.add_argument("--version", action="version", version="boann-app " + APP_VERSION)
    a = p.parse_args(argv)
    from .server import serve
    return serve(a.workspace, a.port, not a.no_browser)


if __name__ == "__main__":
    sys.exit(main())
