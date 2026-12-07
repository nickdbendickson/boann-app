"""Decks for the culvert and bridge tests of the Boann culvert build-and-test plan (2026-12-05).

  g1_channel  Fernandez-Pato et al. (2020) Test 1/2 rebuilt from the paper's text: a 65 x 10 m flat
              channel, Manning n 0.008, a fill across it with one rectangular culvert (3.5 x 1 m
              by default, barrel n 0.012, both inverts 0.5 m), 3 m3/s in at the west end, the
              east end held at 1.9 m, 0.4 m of water at the start. The paper does not give the fill
              or the barrel length: here the fill is 5 m high and 10 m long (x 27.5 to 37.5 m) and
              ke = 0.5. Cell size sets d = culvert width / cell size.
  u2_box      a closed flat box split by a high wall with one culvert: water starts on one side,
              the culvert must level the two sides with no loss and then stay still.
  x1_valley   a sloping valley with a road fill across it and one or two box culverts under it, a
              rising and falling inflow hydrograph large enough to top the fill.
  b1_channel  a 200 x 20 m flat rectangular channel with a bridge across it at x = 100 m (3 piers
              1 m wide, low chord 3 m, deck top 4 m by default), a steady inflow at the west end and
              the east end held at a tailwater level: low flow, pressure flow or deck overtopping
              by the choice of inflow and tailwater.

Each returns the .par path; extra .par lines (culvert_coupling, culvert_relax, ...) go in
`extra`. Units: metres, seconds."""
import os

import numpy as np


def _asc(path, a, dx, xll=0.0, yll=0.0, fmt="%.6f"):
    ny, nx = a.shape
    with open(path, "w", encoding="utf-8") as f:
        f.write("ncols {}\nnrows {}\nxllcorner {}\nyllcorner {}\ncellsize {:.17g}\n"
                "NODATA_value -9999\n".format(nx, ny, xll, yll, dx))
        np.savetxt(f, a, fmt=fmt)


def _write(folder, name, text):
    with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
        f.write(text)


def _par(folder, lines, extra):
    path = os.path.join(folder, "run.par")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines + list(extra)) + "\n")
    return path


def g1_channel(folder, dx, span=3.5, rise=1.0, q=3.0, tail=1.9, sim=1800.0, culvert=True,
               extra=(), massint=30.0, ke=0.5):
    os.makedirs(folder, exist_ok=True)
    W, L = 10.0, 65.0
    nx = int(round(L / dx))
    ny = int(round(W / dx))
    xc = (np.arange(nx) + 0.5) * dx
    z = np.zeros((ny, nx))
    fill = (xc >= 27.5) & (xc <= 37.5)
    z[:, fill] = 5.0
    _asc(os.path.join(folder, "dem.asc"), z, dx)
    h0 = np.where(z > 0.0, 0.0, 0.4)
    _asc(os.path.join(folder, "start.asc"), h0, dx)
    ytop = ny * dx
    # inflow: a P line in every west-column cell, unit discharge so the total is q
    bci = []
    for j in range(ny):
        bci.append("P {:.17g} {:.17g} QVAR inflow".format(0.5 * dx, ytop - (j + 0.5) * dx))
    bci.append("E 0 {:.17g} HFIX {:.17g}".format(ytop, tail))
    _write(folder, "run.bci", "\n".join(bci) + "\n")
    _write(folder, "run.bdy", "culvert test\ninflow\n2 seconds\n{0:.17g} 0\n{0:.17g} {1:.17g}\n".format(
        q / (dx * ny), sim + 100.0))
    xf0 = xc[fill].min() - 0.5 * dx
    xf1 = xc[fill].max() + 0.5 * dx
    yc = 0.5 * ytop
    lines = ["DEMfile dem.asc", "startfile start.asc", "bcifile run.bci", "bdyfile run.bdy",
             "resroot run", "dirroot res", "sim_time {:g}".format(sim), "initial_tstep 1",
             "massint {:g}".format(massint), "saveint {:g}".format(sim), "fpfric 0.008"]
    if culvert:
        _write(folder, "run.culvert",
               "# Fernandez-Pato et al. 2020 test culvert\n"
               "c1 {:.17g} {:.17g} {:.17g} {:.17g} shape=box span={:.17g} rise={:.17g} inv_up=0.5 inv_dn=0.5 "
               "length={:.17g} n=0.012 ke={:.17g}\n".format(xf0 - 0.5 * dx, yc, xf1 + 0.5 * dx, yc,
                                                    span, rise, xf1 - xf0, ke))
        lines.append("culvertfile run.culvert")
    return _par(folder, lines, extra)


def u2_box(folder, dx=1.0, sim=3600.0, extra=(), level=2.0, span=1.2, rise=1.2, east=0.0):
    """A 40 x 12 m closed box, bed 0, a 6 m high wall at x 19-21 m; water `level` deep west of
    it, `east` deep east of it (dry by default); one culvert under the wall, inverts 0.2 m."""
    os.makedirs(folder, exist_ok=True)
    nx, ny = int(round(40.0 / dx)), int(round(12.0 / dx))
    xc = (np.arange(nx) + 0.5) * dx
    z = np.zeros((ny, nx))
    wall = (xc >= 19.0) & (xc <= 21.0)
    z[:, wall] = 6.0
    h0 = np.zeros((ny, nx))
    h0[:, xc < 19.0] = level
    h0[:, xc > 21.0] = east
    _asc(os.path.join(folder, "dem.asc"), z, dx)
    _asc(os.path.join(folder, "start.asc"), h0, dx)
    yc = 0.5 * ny * dx
    x0 = xc[wall].min() - 0.5 * dx
    x1 = xc[wall].max() + 0.5 * dx
    _write(folder, "run.culvert",
           "u2 {:.17g} {:.17g} {:.17g} {:.17g} shape=box span={:.17g} rise={:.17g} inv_up=0.2 inv_dn=0.2 "
           "length={:.17g}\n".format(x0 - 0.5 * dx, yc, x1 + 0.5 * dx, yc, span, rise, x1 - x0))
    lines = ["DEMfile dem.asc", "startfile start.asc", "culvertfile run.culvert",
             "resroot run", "dirroot res", "sim_time {:g}".format(sim), "initial_tstep 1",
             "massint 60", "saveint {:g}".format(sim), "fpfric 0.03"]
    return _par(folder, lines, extra)


def x1_valley(folder, dx=2.0, sim=4 * 3600.0, peak=25.0, culverts=(("x1a", 2.4, 1.8, 1),),
              fill_h=3.0, extra=()):
    """A 600 x 200 m valley falling 0.4 % to the east, a V cross-section 1 m deep at the edges
    over 100 m, a road fill fill_h high and 12 m wide at its crest across it at x = 300 m (2:1
    side slopes), and box culverts under the fill at the thalweg (name, span, rise, barrels).
    Inflow at the west end: a triangle to `peak` m3/s at 1 h, back to 0 at 3 h. East edge FREE."""
    os.makedirs(folder, exist_ok=True)
    Lx, Ly = 600.0, 200.0
    nx, ny = int(round(Lx / dx)), int(round(Ly / dx))
    xc = (np.arange(nx) + 0.5) * dx
    yc = Ly - (np.arange(ny) + 0.5) * dx
    X, Y = np.meshgrid(xc, yc)
    z = 10.0 - 0.004 * X + 1.0 * np.minimum(np.abs(Y - 100.0) / 100.0, 1.0)
    thalweg = 10.0 - 0.004 * 300.0
    top = thalweg + fill_h
    dist = np.abs(X - 300.0)
    fill = np.clip(top - np.maximum(dist - 6.0, 0.0) * 0.5, None, top)
    z = np.maximum(z, np.where(dist <= 6.0 + 2.0 * fill_h + 2.0, fill, -np.inf))
    _asc(os.path.join(folder, "dem.asc"), z, dx)
    bci = []
    for j in range(ny):
        if abs(yc[j] - 100.0) <= 20.0:
            bci.append("P {:.17g} {:.17g} QVAR inflow".format(0.5 * dx, yc[j]))
    nin = len(bci)
    bci.append("E 0 {:.17g} FREE".format(Ly))
    _write(folder, "run.bci", "\n".join(bci) + "\n")
    u = peak / (dx * nin)
    _write(folder, "run.bdy", "x1 inflow\ninflow\n4 seconds\n0 0\n{0:.17g} 3600\n0 10800\n0 {1:.17g}\n"
           .format(u, sim + 100.0))
    half = 6.0 + 2.0 * fill_h + 1.0
    lines = []
    y = 100.0
    for name, span, rise, barrels in culverts:
        inv_up = thalweg + 0.004 * half
        inv_dn = thalweg - 0.004 * half
        lines.append("{} {:.17g} {:.17g} {:.17g} {:.17g} shape=box span={:.17g} rise={:.17g} barrels={} "
                     "inv_up={:.17g} inv_dn={:.17g} n=0.013".format(
                         name, 300.0 - half - dx, y, 300.0 + half + dx, y, span, rise, barrels,
                         inv_up, inv_dn))
        y += 10.0
    _write(folder, "run.culvert", "\n".join(lines) + "\n")
    lines = ["DEMfile dem.asc", "bcifile run.bci", "bdyfile run.bdy", "culvertfile run.culvert",
             "resroot run", "dirroot res", "sim_time {:g}".format(sim), "initial_tstep 2",
             "massint 120", "saveint {:g}".format(sim), "fpfric 0.04"]
    return _par(folder, lines, extra)


def b1_channel(folder, dx=2.0, q=80.0, tail=2.0, sim=3600.0, bridge=True, piers=3,
               pier_width=1.0, low_chord=3.0, deck_top=4.0, n=0.02, extra=(), massint=10.0,
               keys=""):
    """A 200 x 20 m flat channel (bed 0, Manning n, closed sides), `q` m3/s in at the west end,
    the east end held at `tail` m, water `tail` deep at the start; the bridge's deck line runs
    across the channel at x = 100 m. low_chord None leaves it to the deck depth default; keys:
    more bridge file key=value words."""
    os.makedirs(folder, exist_ok=True)
    W, L = 20.0, 200.0
    nx, ny = int(round(L / dx)), int(round(W / dx))
    z = np.zeros((ny, nx))
    _asc(os.path.join(folder, "dem.asc"), z, dx)
    _asc(os.path.join(folder, "start.asc"), np.full((ny, nx), float(tail)), dx)
    bci = ["P {:.17g} {:.17g} QVAR inflow".format(0.5 * dx, W - (j + 0.5) * dx) for j in range(ny)]
    bci.append("E 0 {:.17g} HFIX {:.17g}".format(W, tail))
    _write(folder, "run.bci", "\n".join(bci) + "\n")
    _write(folder, "run.bdy", "bridge test\ninflow\n2 seconds\n{0:.17g} 0\n{0:.17g} {1:.17g}\n"
           .format(q / (dx * ny), sim + 100.0))
    lines = ["DEMfile dem.asc", "startfile start.asc", "bcifile run.bci", "bdyfile run.bdy",
             "resroot run", "dirroot res", "sim_time {:g}".format(sim), "initial_tstep 1",
             "massint {:g}".format(massint), "saveint {:g}".format(sim),
             "fpfric {:g}".format(n)]
    if bridge:
        words = ["deck_top={:.17g}".format(deck_top), "piers={}".format(piers),
                 "pier_width={:.17g}".format(pier_width)]
        if low_chord is not None:
            words.append("low_chord={:.17g}".format(low_chord))
        _write(folder, "run.bridge", "b1 100 -2 100 {:.17g} {} {}\n".format(W + 2.0, " ".join(words),
                                                                          keys))
        lines.append("bridgefile run.bridge")
    return _par(folder, lines, extra)
