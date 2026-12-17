"""Spec -> SVG text. Transparent background; light and dark themes differ only in ink colour.

The document holds no prompt, token text, token ids, model or machine details. Unless bare=True, one comment names
the renderer version and the glyph input's sha256 (a digest of that token's routing, entropies and norms), so the
drawing can be checked against its fingerprint.
"""
from . import ink

THEMES = {
    "light": {"ink": "#141414"},     # dark ink, for light backgrounds
    "dark": {"ink": "#F2EEE6"},      # light ink, for dark backgrounds
}
SCALE = 100.0          # ring radius in SVG units


def extent(spec):
    m = 0.0
    for deg, rc, ho, hi in spec["band"]:
        m = max(m, rc + ho)
    for s in spec["strokes"] + spec["wisps"]:
        for (x, y), w in zip(s["pts"], s["hw"]):
            m = max(m, abs(x) + w, abs(y) + w)
    for b in spec["blobs"]:
        rr = b["r"] * b["stretch"] * max(b["radii"])
        m = max(m, abs(b["c"][0]) + rr, abs(b["c"][1]) + rr)
    for d in spec["dots"] + spec.get("clouds", []):
        m = max(m, abs(d["c"][0]) + d["r"], abs(d["c"][1]) + d["r"])
    return m


def to_svg(spec, theme="light", size=1024, bare=False, filters=True):
    if theme not in THEMES:
        raise ValueError(f"theme must be one of {sorted(THEMES)}")
    colour = THEMES[theme]["ink"]
    half = ink.fmt(round(extent(spec) * 1.08 * SCALE + 0.5))
    vb = f"-{half} -{half} {2 * float(half):g} {2 * float(half):g}"

    outlines = [ink.band_outline(spec["band"])]
    outlines += [ink.stroke_outline(s["pts"], s["hw"]) for s in spec["strokes"]]
    outlines += [ink.blob_outline(b["c"], b["r"], b["radii"], b["dir"], b["stretch"]) for b in spec["blobs"]]
    wisps = [ink.stroke_outline(w["pts"], w["hw"]) for w in spec["wisps"]]

    def group(nd):
        return ("".join(f'<path d="{ink.path_closed(o, SCALE, nd)}"/>' for o in outlines) +
                "".join(ink.circle(d["c"], d["r"], SCALE, nd) for d in spec["dots"]))

    def wisp_group(nd):
        return "".join(f'<path d="{ink.path_closed(o, SCALE, nd)}"/>' for o in wisps)

    out = ['<svg xmlns="http://www.w3.org/2000/svg" '
           f'width="{size}" height="{size}" viewBox="{vb}" role="img" aria-label="fastink logogram">']
    if not bare:
        out.append(f"<!-- fastink logogram, renderer {spec['renderer_version']}, token {spec['token_index']}, "
                   f"glyph input sha256 {spec['digest']} -->")
    out.append("<defs>")
    out.append(f'<radialGradient id="cloud"><stop offset="0" stop-color="{colour}" stop-opacity="0.9"/>'
               f'<stop offset="0.45" stop-color="{colour}" stop-opacity="0.35"/>'
               f'<stop offset="1" stop-color="{colour}" stop-opacity="0"/></radialGradient>')
    if filters:
        out.append('<filter id="halo" x="-30%" y="-30%" width="160%" height="160%" color-interpolation-filters="sRGB">'
                   '<feGaussianBlur stdDeviation="3.5"/></filter>')
    out.append("</defs>")
    out.append("<g>" + "".join(
        f'<circle cx="{ink.fmt(c["c"][0] * SCALE)}" cy="{ink.fmt(c["c"][1] * SCALE)}" r="{ink.fmt(c["r"] * SCALE)}" '
        f'fill="url(#cloud)" opacity="{ink.fmt(c["a"], 3)}"/>' for c in spec.get("clouds", [])) + "</g>")
    out.append(f'<g fill="{colour}">')
    if filters:
        # the halo: a blurred copy of the ink, filtered element by element (macOS CoreSVG ignores filters on groups
        # and on <use>); coarser coordinates, since it is blurred anyway
        out.append('<g opacity="0.22">' + "".join(
            f'<path filter="url(#halo)" d="{ink.path_closed(o, SCALE, 1)}"/>' for o in outlines + wisps) + "</g>")
    out.append(f'<g opacity="0.55">{wisp_group(2)}</g>')
    out.append(f"<g>{group(2)}</g>")
    out.append("</g></svg>")
    return "\n".join(out) + "\n"
