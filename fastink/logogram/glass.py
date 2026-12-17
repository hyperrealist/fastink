"""Glass: the routing of one token drawn as ink on backlit glass (raster, PNG). The default look.

Ported from the FastInk Glass prototype (glass.py) with its arithmetic unchanged: for a Qwen4-shaped fingerprint
(40 layers, top-8 of 256 experts) it gives the prototype's pixels. Other shapes are spread over the same ring.

Needs numpy, scipy and Pillow, imported only when a drawing is made, so capture, the format and the SVG renderer
work without them.

How the data enters (docs/logogram.md has the reading guide):
  ring position   layer i owns the arc [i, i+1) / L, counterclockwise from noon; expert e sits at (e + 0.5) / E of
                  its layer's arc.
  stroke          radius and width follow two smoothed profiles of the routing weights along the ring: 'load'
                  (sum of squared weights: how concentrated each layer's choice is) and 'fine' (sum of weights),
                  multiplied into a fixed hand-drawn width envelope.
  eddies          every selected expert rolls the ink up into a vortex at its angle, outside the stroke for odd
                  ids and inside for even ones, sized by its weight.
  grain           every random choice (turbulence, eddy offsets and spins) comes from a generator seeded with the
                  sha256 of all expert ids and weights (and the variant number).
Artistic and fixed: the width envelope, the six large swirls, the forked nib at the start, the seam at noon.

The PNG holds pixels and, unless bare=True, one text comment: renderer version, token index and routing seed
(fingerprint.glyph_input). No prompt, token text, token ids, model or machine details.
"""
import hashlib
import io
import struct
from cmath import rect
from math import pi, tau

from . import GLASS_VERSION, fingerprint

THEMES = ("light", "dark")
SIZE_RANGE = (64, 4096)


class GlassError(RuntimeError):
    pass


def _libs():
    try:
        import numpy as np
        from PIL import Image
        from scipy.ndimage import gaussian_filter, zoom
    except ImportError as e:
        raise GlassError(f"the glass look needs numpy, scipy and Pillow ({e.name} is missing): "
                         "pip install numpy scipy pillow (or use --style smoke, which needs no packages)") from e
    return np, Image, gaussian_filter, zoom


def layers(doc, token_index=0):
    """[(expert, weight), ...] per layer for one token, and the number of experts per layer."""
    g = fingerprint.glyph_input(doc, token_index)
    return [list(zip(L["experts"], L["weights"])) for L in g["layers"]], g["num_experts"]


def profile(data, num_experts=256):
    """Ring radius and stroke width at 8192 points around the ring, and one current (t, weight, expert) per
    selected expert."""
    np = _libs()[0]
    nl = len(data)
    s = np.arange(8192) / 8192
    a = tau * s
    load = np.zeros_like(s)
    fine = load.copy()
    currents = []
    for i, layer in enumerate(data):
        for e, w in layer:
            t = (i + (e + .5) / num_experts) / nl
            d = (s - t + .5) % 1 - .5
            load += w * w * np.exp(-.5 * (d / .017) ** 2)
            fine += w * np.exp(-.5 * (d / .0035) ** 2)
            currents.append((t, w, e))
    if nl != 40:            # the prototype's scale: 40 layers of weights summing to 1 around the ring
        fine *= 40 / nl
    load /= load.mean()
    r = 413 + 9 * np.cos(3 * a + .45) + 6 * np.sin(5 * a) + 4 * np.sin(8 * a + .2) + 9 * (load - 1) + 4 * (fine - .4)
    width = (5 + 15 * np.sin(pi * s) ** 2 + 18 * np.exp(-((s - .225) / .085) ** 2)
             + 7 * np.exp(-((s - .65) / .054) ** 2)) * load ** 1.45 * (.87 + .33 * fine)
    width *= 1 + .30 * np.exp(-((s - .24) / .09) ** 2) + .18 * np.exp(-((s - .48) / .18) ** 2)
    width *= 1 - .55 * np.exp(-((s - .849) / .102) ** 4)
    return r, np.clip(width, 2.5, 54), currents


def envelope(n=8192):
    """The fixed, hand-drawn part of profile's width (no load or fine factor): for measuring how much of the width
    comes from the routing."""
    np = _libs()[0]
    s = np.arange(n) / n
    width = (5 + 15 * np.sin(pi * s) ** 2 + 18 * np.exp(-((s - .225) / .085) ** 2)
             + 7 * np.exp(-((s - .65) / .054) ** 2))
    width *= 1 + .30 * np.exp(-((s - .24) / .09) ** 2) + .18 * np.exp(-((s - .48) / .18) ** 2)
    width *= 1 - .55 * np.exp(-((s - .849) / .102) ** 4)
    return width


def _bend(np, x, y, cx, cy, r, angle, scale):
    """Rotate the sampling coordinates around (cx, cy) by angle, falling off as a Gaussian of radius r: a vortex."""
    u, v = (cx + 600) * scale, (cy + 600) * scale
    pad = (3 * r + 38) * scale
    box = np.s_[max(0, int(v - pad)):int(v + pad + 1), max(0, int(u - pad)):int(u + pad + 1)]
    dx, dy = x[box] - cx, y[box] - cy
    theta = angle * np.exp(-(dx * dx + dy * dy) / (r * r))
    c, b = np.cos(theta), np.sin(theta)
    x[box] = cx + c * dx - b * dy
    y[box] = cy + c * dy + b * dx


def alpha(data, size=1200, variant=0, num_experts=256):
    """Ink density, 0-255, as a size x size uint8 array (the drawing is made at max(960, size) and resampled)."""
    np, Image, gaussian_filter, zoom = _libs()
    if not SIZE_RANGE[0] <= size <= SIZE_RANGE[1]:
        raise GlassError(f"choose a size between {SIZE_RANGE[0]} and {SIZE_RANGE[1]}")
    if any(not 0 <= e < 65536 for layer in data for e, _w in layer):
        raise GlassError("expert ids must be below 65536")
    r, w, flows = profile(data, num_experts)
    key = hashlib.sha256(struct.pack('>I', variant) + b''.join(struct.pack('>Hd', e, v)
                                                               for layer in data for e, v in layer)).digest()
    rng = np.random.default_rng(int.from_bytes(key[:8], 'big'))
    n = max(960, size)
    scale = n / 1200
    y, x = np.indices((n, n), dtype='f')
    x = (x + .5) / scale - 600
    y = (y + .5) / scale - 600

    def noise(k):
        grid = rng.normal(size=(k, k)).astype('f')
        return zoom(grid, n / k, order=3, mode='reflect')

    def lookup(arr, t):
        return np.interp(t * len(arr), np.arange(len(arr) + 1), np.r_[arr, arr[0]]).astype('f')

    def polar(x, y):
        t = (np.arctan2(-x, -y) / tau) % 1
        return t, np.hypot(x, y) - lookup(r, t), lookup(w, t)

    def taper(t):
        return np.clip(np.minimum(t - .013, .987 - t) * 25, 0, 1) ** .82

    def deposit(x, y):
        t, d, h = polar(x, y)
        tip = taper(t)
        h = h * tip + .025
        m = d / h
        core = 3.4 * np.exp(-2.8 * m * m)
        f = np.clip(1 - t * 11, 0, 1)
        for j in [-1, 1]:                                   # the forked nib at the start
            delta = d - j * (1 + 13 * f + 3 * np.sin(t * 46 + j)) * np.clip(1 - t * 6, 0, 1)
            core += 2.6 * np.clip(1 - t * 6, 0, 1) * np.exp(-(delta / (h * .30 + .05)) ** 2)
        striations = (.5 + .5 * np.sin(13 * m + 5 * np.cos(t * 74) + 1.4 * np.cos(4 * m + t * 167))) ** 5
        core *= .72 + .72 * striations
        return core * (tip > 0), m, t, tip

    t0, d0, w0 = polar(x, y)
    wet = taper(t0)
    x += 1.05 * noise(51) + .31 * noise(210)
    y += 1.05 * noise(51) + .31 * noise(210)
    base, _, _, _ = deposit(x, y)
    env = (.01 + .99 * wet) * np.clip(w0 / 15, .36, 1)
    for k, amp in [(410, .43), (185, .94), (85, 2.3), (39, 5.1)]:
        x += amp * noise(k) * env
        y += amp * noise(k) * env
    mid = deposit(x, y)[0]
    for t, v, e in sorted(flows, key=lambda a: a[1]):     # one eddy per selected expert, strongest last
        i = int(t * len(r))
        if t < .035 or t > .967:
            continue
        side = 1 if e % 2 else -1
        radius = min(48, (3 + 93 * v) * (w[i] / 20) ** .67)
        off = side * (w[i] * .82 + radius * rng.uniform(.28, 1.52))
        z = rect(r[i] + off, -pi / 2 - tau * t)
        _bend(np, x, y, z.real, z.imag, radius, rng.choice([-1, 1]) * rng.uniform(1.5, 4.5), scale)
    drift = deposit(x, y)[0]
    for t, side, rad, spin in [(.182, 1, 35, 5.7), (.268, 1, 24, -3.8), (.35, 1, 24, 4.2),
                               (.486, -1, 28, -5.5), (.59, 1, 20, 4.4), (.702, -1, 27, 4.6)]:   # six fixed swirls
        i = int(t * len(r))
        z = rect(r[i] + side * (w[i] * .54 + rad * .64), -pi / 2 - tau * t)
        _bend(np, x, y, z.real, z.imag, rad, spin, scale)
    near = deposit(x, y)[0]
    for k, amp in [(17, 11), (35, 6)]:
        x += amp * noise(k) * env
        y += amp * noise(k) * env
    plume, m, t, tip = deposit(x, y)
    veil = np.exp(-.24 * m * m) * tip * (.12 + .88 * np.sin(m * 7 + t * 190) ** 4)
    dist = gaussian_filter(plume * .067 + veil * .10 + near * .042, 1.8 * scale)
    fog = gaussian_filter(plume * .07 + veil * .19, 7 * scale)
    a = 1 - np.exp(-base * .85 - mid * .48 - drift * .16 - near * .24 - plume * .076 - veil * .084
                   - dist * .94 - fog * .93)
    edge = np.minimum(np.arange(n), np.arange(n)[::-1]) / scale
    f = np.clip((edge - 20) / 55, 0, 1).astype("f")
    f = f * f * (3 - 2 * f)
    a *= f[:, None] * f[None, :]
    img = Image.fromarray(np.rint(255 * a).astype("uint8")).resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(img)


def image(a, theme="light", transparent=False):
    """Density -> Pillow image. light: black ink on white; dark: white ink on black; transparent: ink colour with
    the density as alpha."""
    np, Image = _libs()[:2]
    if theme not in THEMES:
        raise ValueError(f"theme must be one of {THEMES}")
    if transparent:
        ink = np.full_like(a, 0 if theme == "light" else 255)
        return Image.fromarray(np.dstack([ink, a]), "LA")
    return Image.fromarray(255 - a if theme == "light" else a, "L")


def comment(doc, token_index=0):
    g = fingerprint.glyph_input(doc, token_index)
    return f"fastink logogram, glass {GLASS_VERSION}, token {token_index}, routing seed {g['seed']}"


def png(img, text=None):
    """Pillow image -> PNG bytes, with at most one tEXt comment."""
    from PIL.PngImagePlugin import PngInfo
    info = PngInfo()
    if text is not None:
        info.add_text("Comment", text)
    buf = io.BytesIO()
    img.save(buf, format="PNG", pnginfo=info)
    return buf.getvalue()


def render(doc, token_index=0, theme="light", size=1200, transparent=False, bare=False, variant=0, check=True):
    """fingerprint document -> PNG bytes."""
    if check:
        fingerprint.validate(doc, deep=False)
    data, ne = layers(doc, token_index)
    a = alpha(data, size=size, variant=variant, num_experts=ne)
    return png(image(a, theme, transparent), None if bare else comment(doc, token_index))
