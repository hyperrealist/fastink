"""Geometry: turn mapping primitives into closed outlines and SVG path data (smooth cubic Beziers).

Pure functions of their input; all arithmetic is + - * / and dmath, so the output bits are the same everywhere.
"""
from . import dmath as M


def _polar(r, deg):
    a = M.radians(deg)
    return (r * M.sin(a), -r * M.cos(a))


def band_outline(band):
    """Ring outline: outer edge clockwise, a round cap at the end, inner edge back, a small cap at the start."""
    outer = [_polar(rc + ho, deg) for deg, rc, ho, hi in band]
    inner = [_polar(rc - hi, deg) for deg, rc, ho, hi in band]
    pts = list(outer)
    pts += _cap(band[-1], +1)
    pts += inner[::-1]
    pts += _cap(band[0], -1)
    return pts


def _cap(sample, direction, n=7):
    """Half-disc cap joining the outer and inner edge at one end (direction +1: end, -1: start)."""
    deg, rc, ho, hi = sample
    mid = rc + (ho - hi) / 2
    rad = (ho + hi) / 2
    c = _polar(mid, deg)
    a = M.radians(deg)
    nrm = (M.sin(a), -M.cos(a))            # outward
    tan = (M.cos(a), M.sin(a))             # clockwise
    out = []
    for i in range(1, n):
        phi = M.PI * i / n
        # from the outer edge (direction +1) or the inner edge (-1) round the end to the other edge
        cn, sn = M.cos(phi), M.sin(phi)
        if direction > 0:
            v = (nrm[0] * cn + tan[0] * sn, nrm[1] * cn + tan[1] * sn)
        else:
            v = (-nrm[0] * cn - tan[0] * sn, -nrm[1] * cn - tan[1] * sn)
        out.append((c[0] + rad * v[0], c[1] + rad * v[1]))
    return out


def stroke_outline(pts, hw):
    """Variable-width stroke around a centre line: left side out, right side back. Zero width gives a point."""
    n = len(pts)
    left, right = [], []
    for i in range(n):
        a = pts[max(i - 1, 0)]
        b = pts[min(i + 1, n - 1)]
        dx, dy = b[0] - a[0], b[1] - a[1]
        ln = M.hypot(dx, dy) or 1.0
        nx, ny = -dy / ln, dx / ln
        w = hw[i]
        left.append((pts[i][0] + nx * w, pts[i][1] + ny * w))
        right.append((pts[i][0] - nx * w, pts[i][1] - ny * w))
    if hw[-1] > 0:      # round the tip
        tip = pts[-1]
        dx, dy = pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1]
        ln = M.hypot(dx, dy) or 1.0
        ux, uy = dx / ln, dy / ln
        nx, ny = -uy, ux
        cap = []
        for i in range(1, 6):
            phi = M.PI * i / 6
            c, s = M.cos(phi), M.sin(phi)
            cap.append((tip[0] + hw[-1] * (nx * c + ux * s), tip[1] + hw[-1] * (ny * c + uy * s)))
        return left + cap + right[::-1]
    return left[:-1] + [pts[-1]] + right[::-1][1:]


def blob_outline(c, r, radii, direction, stretch):
    """Irregular rounded blob, stretched along direction."""
    k = len(radii)
    ux, uy = direction
    vx, vy = -uy, ux
    out = []
    for i in range(k):
        a = M.TAU * i / k
        rr = r * (radii[i - 1] * 0.25 + radii[i] * 0.5 + radii[(i + 1) % k] * 0.25)
        ca, sa = M.cos(a) * stretch, M.sin(a)
        out.append((c[0] + rr * (ca * ux + sa * vx), c[1] + rr * (ca * uy + sa * vy)))
    return out


def fmt(v, nd=2):
    s = f"{v:.{nd}f}"
    if s.startswith("-") and s.strip("-0.") == "":
        s = s[1:]
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def path_closed(pts, scale, nd=2):
    """Closed Catmull-Rom spline through pts, as SVG path data (one M, cubic C segments, Z)."""
    n = len(pts)
    P = [(x * scale, y * scale) for x, y in pts]
    f = lambda v: fmt(v, nd)  # noqa: E731
    out = [f"M{f(P[0][0])} {f(P[0][1])}"]
    for i in range(n):
        p0, p1, p2, p3 = P[i - 1], P[i], P[(i + 1) % n], P[(i + 2) % n]
        c1 = (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6)
        c2 = (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
        out.append(f"C{f(c1[0])} {f(c1[1])} {f(c2[0])} {f(c2[1])} {f(p2[0])} {f(p2[1])}")
    out.append("Z")
    return "".join(out)


def circle(c, r, scale, nd=2):
    return f'<circle cx="{fmt(c[0] * scale, nd)}" cy="{fmt(c[1] * scale, nd)}" r="{fmt(r * scale, nd)}"/>'
