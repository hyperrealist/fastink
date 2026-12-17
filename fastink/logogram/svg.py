"""Spec -> SVG text: black ink dispersing like smoke in water, on white (or pale ink on black).

Two layers. The smoke: the body and its billows, blurred a little and then carried along three curl-noise velocity
fields (divergence-free, so the ink swirls without thinning out), each applied as repeated small displacements
(backward advection along the field lines) with a slight blur every few passes (diffusion); two transfer tables turn the result into a dark core and a grey
translucent veil with curly edges. The ink: the crisp thread, brush tips and hooks, edges roughened. The noise is the
medium: its seeds come from the routing seed, but it carries no data. Light and dark themes differ only in colours.
backdrop=False leaves the background transparent; filters=False draws flat shapes with no smoke.

The look needs an SVG renderer with full filter support (browsers; it was tuned in Firefox).

The document holds no prompt, token text, token ids, model or machine details. Unless bare=True, one comment names
the renderer version and the token's routing seed (sha256 of its experts and weights, fingerprint.glyph_input), so
the drawing can be matched to its fingerprint.
"""
from . import ink

THEMES = {
    "light": {"ink": "#0A0A0A", "paper": "#FFFFFF"},     # black ink on white
    "dark": {"ink": "#F2F0EA", "paper": "#0B0B0B"},      # pale ink on black
}
SCALE = 100.0          # ring radius in SVG units
MIN_HALF = 1.30        # the frame reaches at least this many ring radii from the centre

# Smoke, in SVG units (ring radius 100): source blur; then per velocity field (frequency, octaves, step, passes)
SMOKE_BLUR = "2"
FIELDS = (("0.025", 2, "2", 4),        # lobes: the mass bends and bulges
          ("0.1", 2, "1.5", 14),       # curls at the edges
          ("0.2", 1, "0.9", 6))        # fine filaments
GRAD = ("1.5", "6")                    # finite-difference offset and gain of the curl
CORE_AFTER = 3                         # the core is read after this many passes of the second field
DIFFUSE = (3, "0.4")                   # a slight blur after every 3 passes: the ink diffuses, and renders at small
                                       # sizes (where one pass moves less than a pixel) match large ones
VEIL = "0 0.16 0.3 0.42 0.52 0.62 0.72 0.82 0.9 0.95 1"
CORE = "0 0 0 0 0.05 0.3 0.7 0.92 1 1 1"
BILLOW_OPACITY = "0.3"


def extent(spec):
    m = 0.0
    for deg, rc, ho, hi in spec["band"]:
        m = max(m, rc + ho)
    for s in spec["strokes"]:
        for (x, y), w in zip(s["pts"], s["hw"]):
            m = max(m, abs(x) + w, abs(y) + w)
    for d in spec["billows"]:
        m = max(m, abs(d["c"][0]) + d["r"], abs(d["c"][1]) + d["r"])
    return m


def _seed(spec, k):
    """feTurbulence seed number k, from the routing seed (small integers; never 1000)."""
    return str(1 + (int(spec["seed"][4 * k:4 * k + 4], 16) % 991))


def _curl(tag, freq, octaves, seed):
    """Velocity field v = (dn/dy, -dn/dx) of a noise n, as R and G around 0.5 (feDisplacementMap's zero)."""
    d, gain = GRAD
    return (f'<feTurbulence type="fractalNoise" baseFrequency="{freq}" numOctaves="{octaves}" seed="{seed}" '
            f'result="{tag}t"/>'
            f'<feColorMatrix in="{tag}t" type="matrix" values="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 0 0 0 0 1" '
            f'result="{tag}n"/>'
            f'<feOffset in="{tag}n" dx="-{d}" result="{tag}a"/><feOffset in="{tag}n" dx="{d}" result="{tag}b"/>'
            f'<feComposite in="{tag}a" in2="{tag}b" operator="arithmetic" k2="{gain}" k3="-{gain}" k4="0.5" '
            f'result="{tag}x"/>'
            f'<feOffset in="{tag}n" dy="-{d}" result="{tag}c"/><feOffset in="{tag}n" dy="{d}" result="{tag}d"/>'
            f'<feComposite in="{tag}c" in2="{tag}d" operator="arithmetic" k2="{gain}" k3="-{gain}" k4="0.5" '
            f'result="{tag}y"/>'
            f'<feColorMatrix in="{tag}y" type="matrix" values="1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1" '
            f'result="{tag}u"/>'
            f'<feColorMatrix in="{tag}x" type="matrix" values="0 0 0 0 0 -1 0 0 0 1 0 0 0 0 0 0 0 0 0 1" '
            f'result="{tag}w"/>'
            f'<feComposite in="{tag}u" in2="{tag}w" operator="arithmetic" k2="1" k3="1" result="{tag}v"/>')


def _advect(src, field, step, passes, tag):
    """passes displacements of src along field; returns the primitives and the result name after each pass."""
    every, sd = DIFFUSE
    out, names, cur = [], [], src
    for i in range(passes):
        nxt = f"{tag}{i}"
        out.append(f'<feDisplacementMap in="{cur}" in2="{field}" scale="{step}" xChannelSelector="R" '
                   f'yChannelSelector="G" result="{nxt}"/>')
        if (i + 1) % every == 0 and i + 1 < passes:
            out.append(f'<feGaussianBlur in="{nxt}" stdDeviation="{sd}" result="{nxt}d"/>')
            nxt += "d"
        names.append(nxt)
        cur = nxt
    return "".join(out), names


def _smoke_filter(spec, region):
    parts = [f'<filter id="smoke" {region}>',
             f'<feGaussianBlur in="SourceGraphic" stdDeviation="{SMOKE_BLUR}" result="s"/>']
    for k, (freq, octaves, _step, _passes) in enumerate(FIELDS):
        parts.append(_curl(f"f{k}", freq, octaves, _seed(spec, k)))
    cur, after = "s", []
    for k, (_freq, _octaves, step, passes) in enumerate(FIELDS):
        chain, names = _advect(cur, f"f{k}v", step, passes, f"a{k}_")
        parts.append(chain)
        after.append(names)
        cur = names[-1]
    parts.append(f'<feGaussianBlur in="{cur}" stdDeviation="0.35" result="vb"/>'
                 f'<feGaussianBlur in="{after[1][CORE_AFTER - 1]}" stdDeviation="1" result="cb"/>'
                 f'<feComponentTransfer in="vb" result="veil"><feFuncA type="table" tableValues="{VEIL}"/>'
                 '</feComponentTransfer>'
                 f'<feComponentTransfer in="cb" result="core"><feFuncA type="table" tableValues="{CORE}"/>'
                 '</feComponentTransfer>'
                 '<feMerge><feMergeNode in="veil"/><feMergeNode in="core"/></feMerge></filter>')
    return "".join(parts)


def _ink_filter(spec, region):
    return (f'<filter id="ink" {region}><feTurbulence type="fractalNoise" baseFrequency="0.09" numOctaves="3" '
            f'seed="{_seed(spec, 3)}" result="t"/>'
            '<feDisplacementMap in="SourceGraphic" in2="t" scale="3" xChannelSelector="R" yChannelSelector="G"/>'
            '<feGaussianBlur stdDeviation="0.25"/></filter>')


def to_svg(spec, theme="light", size=1024, bare=False, filters=True, backdrop=True):
    if theme not in THEMES:
        raise ValueError(f"theme must be one of {sorted(THEMES)}")
    C = THEMES[theme]
    hv = int(max(MIN_HALF, extent(spec) + 0.05) * SCALE + 0.5)
    half, full = str(hv), str(2 * hv)
    frame = f'x="-{half}" y="-{half}" width="{full}" height="{full}"'
    region = f'filterUnits="userSpaceOnUse" {frame} color-interpolation-filters="sRGB"'

    strokes = "".join(ink.path_closed(ink.stroke_outline(s["pts"], s["hw"]), SCALE, 2) for s in spec["strokes"])
    body = f'<path d="{ink.path_closed(ink.band_outline(spec["band"]), SCALE, 2)}"/><path d="{strokes}"/>'
    thread = f'<path d="{ink.path_closed(ink.band_outline(spec["thread"]), SCALE, 2)}"/><path d="{strokes}"/>'
    billows = "".join(ink.circle(b["c"], b["r"], SCALE, 1) for b in spec["billows"])

    out = ['<svg xmlns="http://www.w3.org/2000/svg" '
           f'width="{size}" height="{size}" viewBox="-{half} -{half} {full} {full}" role="img" '
           'aria-label="fastink logogram">']
    if not bare:
        out.append(f"<!-- fastink logogram, renderer {spec['renderer_version']}, token {spec['token_index']}, "
                   f"routing seed {spec['seed']} -->")
    out.append("<defs>")
    out.append(f'<g id="body">{body}</g>')
    out.append(f'<g id="thread">{thread}</g>')
    out.append(f'<g id="mass"><use href="#body"/><g opacity="{BILLOW_OPACITY}">{billows}</g></g>')
    if filters:
        out.append(_smoke_filter(spec, region))
        out.append(_ink_filter(spec, region))
    out.append("</defs>")

    if backdrop:
        out.append(f'<rect {frame} fill="{C["paper"]}"/>')
    if filters:
        out.append(f'<use href="#mass" fill="{C["ink"]}" filter="url(#smoke)"/>')
        out.append(f'<use href="#thread" fill="{C["ink"]}" filter="url(#ink)"/>')
    else:
        out.append(f'<g fill="{C["ink"]}" opacity="0.15">{billows}</g>')
        out.append(f'<use href="#body" fill="{C["ink"]}"/>')
    out.append("</svg>")
    return "\n".join(out) + "\n"
