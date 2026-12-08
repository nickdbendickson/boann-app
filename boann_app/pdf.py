"""A small PDF writer for the run report: pages of text (the standard Helvetica fonts, so nothing
is embedded), lines, rectangles and RGB pictures. Standard library and numpy only.

Coordinates are PDF points from the page's lower-left corner (Letter: 612 x 792)."""
import zlib

import numpy as np

LETTER = (612.0, 792.0)


def _esc(s):
    s = str(s).replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    return s.encode("cp1252", "replace")


# Helvetica advance widths (per 1000 em) for the printable ASCII range, for wrapping text
_HELV = [278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278, 556,
         556, 556, 556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556, 1015, 667,
         667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778, 667, 778, 722,
         667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556, 333, 556, 556, 500,
         556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556, 556, 556, 333, 500, 278,
         556, 500, 722, 500, 500, 500, 334, 260, 334, 584]


def text_width(s, size, bold=False):
    w = 0
    for ch in str(s):
        o = ord(ch)
        w += _HELV[o - 32] if 32 <= o < 127 else 556
    return w * size / 1000.0 * (1.05 if bold else 1.0)


def wrap(s, size, width, bold=False):
    out, line = [], ""
    for word in str(s).split():
        t = (line + " " + word).strip()
        if text_width(t, size, bold) <= width or not line:
            line = t
        else:
            out.append(line)
            line = word
    if line:
        out.append(line)
    return out or [""]


class Page(object):
    def __init__(self, doc):
        self.doc = doc
        self.ops = []
        self.images = []

    def text(self, x, y, s, size=10, bold=False, color=(0, 0, 0), align="left"):
        if align == "right":
            x -= text_width(s, size, bold)
        elif align == "center":
            x -= text_width(s, size, bold) / 2.0
        self.ops.append(b"BT /%s %.2f Tf %.3f %.3f %.3f rg %.2f %.2f Td (" % (
            b"F2" if bold else b"F1", size, color[0], color[1], color[2], x, y)
            + _esc(s) + b") Tj ET")

    def para(self, x, y, s, width, size=10, bold=False, color=(0, 0, 0), leading=1.3):
        """Wrapped text from (x, y) down; returns the y under it."""
        for line in wrap(s, size, width, bold):
            self.text(x, y, line, size, bold, color)
            y -= size * leading
        return y

    def rect(self, x, y, w, h, fill=None, stroke=None, width=0.6):
        ops = []
        if fill is not None:
            ops.append(b"%.3f %.3f %.3f rg" % tuple(fill))
        if stroke is not None:
            ops.append(b"%.3f %.3f %.3f RG %.2f w" % (tuple(stroke) + (width,)))
        op = b"B" if fill is not None and stroke is not None else (b"f" if fill is not None else b"S")
        ops.append(b"%.2f %.2f %.2f %.2f re %s" % (x, y, w, h, op))
        self.ops.append(b"q " + b" ".join(ops) + b" Q")

    def line(self, pts, color=(0, 0, 0), width=0.8):
        if len(pts) < 2:
            return
        path = b" ".join((b"%.2f %.2f m" if i == 0 else b"%.2f %.2f l") % p
                         for i, p in enumerate(pts))
        self.ops.append(b"q %.3f %.3f %.3f RG %.2f w 1 J 1 j %s S Q" % (
            color[0], color[1], color[2], width, path))

    def image(self, rgb, x, y, w, h):
        """An (rows, cols, 3) uint8 picture drawn in the box (x, y, w, h); (rows, cols, 4) draws
        with its alpha; PNG bytes (8-bit RGB) are embedded as they are."""
        name = self.doc.add_image(rgb)
        self.images.append(name)
        self.ops.append(b"q %.2f 0 0 %.2f %.2f %.2f cm /%s Do Q" % (w, h, x, y, name.encode()))


class Document(object):
    def __init__(self, size=LETTER, title="Report"):
        self.size = size
        self.title = title
        self.pages = []
        self._images = []

    def page(self):
        p = Page(self)
        self.pages.append(p)
        return p

    def add_image(self, rgb):
        if isinstance(rgb, (bytes, bytearray)):
            self._images.append(bytes(rgb))
        else:
            self._images.append(np.ascontiguousarray(rgb, dtype=np.uint8))
        return "Im{}".format(len(self._images))

    def bytes(self):
        objs = []

        def add(b):
            objs.append(b)
            return len(objs)

        catalog = add(None)
        pages = add(None)
        f1 = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
        f2 = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold "
                 b"/Encoding /WinAnsiEncoding >>")
        img_ids = []
        for a in self._images:
            if isinstance(a, bytes):             # PNG (8-bit RGB): its zlib rows go in as is
                from .basemap import png_idat, png_info
                w, h = png_info(a)[:2]
                data = png_idat(a)
                img_ids.append(add(b"<< /Type /XObject /Subtype /Image /Width %d /Height %d "
                                   b"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode "
                                   b"/DecodeParms << /Predictor 15 /Colors 3 /BitsPerComponent 8 "
                                   b"/Columns %d >> /Length %d >>\nstream\n" % (w, h, w, len(data))
                                   + data + b"\nendstream"))
                continue
            h, w = a.shape[:2]
            smask = b""
            if a.ndim == 3 and a.shape[2] == 4:
                alpha = zlib.compress(np.ascontiguousarray(a[..., 3]).tobytes(), 6)
                sid = add(b"<< /Type /XObject /Subtype /Image /Width %d /Height %d "
                          b"/ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode "
                          b"/Length %d >>\nstream\n" % (w, h, len(alpha)) + alpha
                          + b"\nendstream")
                smask = b"/SMask %d 0 R " % sid
                a = np.ascontiguousarray(a[..., :3])
            data = zlib.compress(a.tobytes(), 6)
            img_ids.append(add(b"<< /Type /XObject /Subtype /Image /Width %d /Height %d "
                               b"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode "
                               % (w, h) + smask + b"/Length %d >>\nstream\n" % len(data) + data
                               + b"\nendstream"))
        xobj = b" ".join(b"/Im%d %d 0 R" % (i + 1, oid) for i, oid in enumerate(img_ids))
        kids = []
        for p in self.pages:
            content = zlib.compress(b"\n".join(p.ops), 6)
            cid = add(b"<< /Length %d /Filter /FlateDecode >>\nstream\n" % len(content) + content
                      + b"\nendstream")
            kids.append(add(b"<< /Type /Page /Parent %d 0 R /MediaBox [0 0 %.0f %.0f] "
                            b"/Resources << /Font << /F1 %d 0 R /F2 %d 0 R >> /XObject << %s >> >> "
                            b"/Contents %d 0 R >>" % (pages, self.size[0], self.size[1], f1, f2,
                                                      xobj, cid)))
        objs[catalog - 1] = b"<< /Type /Catalog /Pages %d 0 R >>" % pages
        objs[pages - 1] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (
            b" ".join(b"%d 0 R" % k for k in kids), len(kids))
        info = add(b"<< /Title (" + _esc(self.title) + b") /Producer (Boann app) >>")
        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offs = []
        for i, o in enumerate(objs):
            offs.append(len(out))
            out += b"%d 0 obj\n" % (i + 1) + o + b"\nendobj\n"
        xref = len(out)
        out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
        for o in offs:
            out += b"%010d 00000 n \n" % o
        out += b"trailer\n<< /Size %d /Root %d 0 R /Info %d 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
            len(objs) + 1, catalog, info, xref)
        return bytes(out)
