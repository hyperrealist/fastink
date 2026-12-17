"""Data -> glyph: the artistic interpretation. Change this file to change how a fingerprint looks.

Input: fingerprint.glyph_input() (one token's routing, entropies and norms). Output: a 'spec' of plain primitives in
units of the ring radius (1.0), centred on the origin, y down, angles clockwise from the top:

  band      the ring: sampled centre radius and the outer and inner half-thicknesses along the stroke
  strokes   tapered ink tendrils and their branches: a centre line and a half-width at each point
  blobs     ink blooms: centre, radius, irregular outline
  dots      droplets
  wisps     hairline strokes drawn lighter (dispersion)
  clouds    soft radial puffs of diluted ink (dispersion)

The mapping (version 0.1):

  layers    angular sectors, clockwise from the top; the ring begins after a small gap at the top (layer 0) and
            ends at the gap's other side (the last layer)
  experts   the angle inside the layer's sector: expert e of E sits at (e + 0.5) / E of the sector
  weight    excess over uniform, s = (w * k - 1) / (k - 1); relative to the token's largest, it sets whether an
            expert grows a tendril, the tendril's length and thickness, a bloom at its tip, and the swelling of
            the ring at its foot
  top-k     evenness of the k weights (entropy / ln k): more even routing -> more branches
  entropy   router entropy over all E experts (entropy / ln E): higher -> more droplets and wisps (dispersion)
  norms     ring thickness: outer edge from log moe_out_l2 (what each block adds to the residual stream), inner
            edge from log moe_in_l2 (the size of what it reads); uniform ring when absent
  curl      direction of curl from the expert id's parity; amounts from the seeded generator

Every random choice comes from rng.Rng seeded with the token's routing seed (dimensions, experts, weights) and the
renderer version.
"""
from . import RENDERER_VERSION
from . import dmath as M
from .rng import Rng

P = {
    "gap_deg": 8.0,            # opening at the top: where the stroke starts (layer 0) and ends (last layer)
    "ring_step_deg": 0.6,      # sampling of the ring
    "wobble": 0.024,           # low-frequency waviness of the ring's centre line
    "outer_min": 0.020, "outer_max": 0.105,
    "inner_min": 0.012, "inner_max": 0.040,
    "outer_plain": 0.045, "inner_plain": 0.022,   # no norms in the fingerprint
    "start_taper_deg": 18.0,
    "swell": 0.075, "swell_sigma_deg": 1.5,
    "tendril_rel": 0.55,       # relative strength below which an expert only swells the ring
    "len_min": 0.07, "len_max": 0.82,
    "width_min": 0.010, "width_max": 0.034,
    "bloom_rel": 0.80,
    "steps": 22,
}


def _gauss_smooth(centres, values, sigma, x):
    num = den = 0.0
    for c, v in zip(centres, values):
        d = (x - c) / sigma
        if -4.0 < d < 4.0:
            k = M.exp(-0.5 * d * d)
            num += k * v
            den += k
    if den == 0.0:
        return values[0] if x < centres[0] else values[-1]
    return num / den


class _Noise:
    """1-D value noise on [0, 1] with n knots, values in [-1, 1], smoothstep between knots."""

    def __init__(self, rng, n):
        self.v = [rng.uniform(-1.0, 1.0) for _ in range(n + 1)]
        self.n = n

    def __call__(self, t):
        x = M.clamp(t) * self.n
        i = int(x)
        if i >= self.n:
            return self.v[self.n]
        f = x - i
        f = f * f * (3 - 2 * f)
        return self.v[i] + (self.v[i + 1] - self.v[i]) * f


def _polar(r, deg):
    a = M.radians(deg)
    return (r * M.sin(a), -r * M.cos(a))


def _rot(v, rad):
    c, s = M.cos(rad), M.sin(rad)
    return (v[0] * c - v[1] * s, v[0] * s + v[1] * c)


def build(g):
    NL, NE, K = g["num_layers"], g["num_experts"], g["top_k"]
    root = Rng(b"fastink-logogram/" + RENDERER_VERSION.encode() + b"/" + g["seed"].encode())
    gap = P["gap_deg"]
    th0, th1 = gap / 2, 360.0 - gap / 2
    sec = (th1 - th0) / NL
    lnK, lnE = M.log(K), M.log(NE)

    by_layer = {L["layer"]: L for L in g["layers"]}
    centres = [th0 + (L["layer"] + 0.5) * sec for L in g["layers"]]

    # -------- strength of every selected expert: excess over uniform, relative to the token's largest
    items = []
    for L in g["layers"]:
        for rank, (e, w) in enumerate(zip(L["experts"], L["weights"])):
            s = max(0.0, (w * K - 1.0) / (K - 1.0))
            items.append({"layer": L["layer"], "expert": e, "rank": rank, "w": w, "s": s,
                          "deg": th0 + (L["layer"] + (e + 0.5) / NE) * sec})
    smax = max(it["s"] for it in items) or 1.0
    for it in items:
        it["rel"] = it["s"] / smax

    # -------- ring thickness profiles
    def lognorm(key):
        vals = [by_layer[L["layer"]].get(key) for L in g["layers"]]
        if any(v is None or v <= 0 for v in vals):
            return None
        lv = [M.log(v) for v in vals]
        lo, hi = min(lv), max(lv)
        return [0.5 if hi == lo else (x - lo) / (hi - lo) for x in lv]

    u_out, u_in = lognorm("moe_out_l2"), lognorm("moe_in_l2")
    out_vals = ([P["outer_min"] + (P["outer_max"] - P["outer_min"]) * M.pow_(u, 1.15) if u > 0 else P["outer_min"]
                 for u in u_out] if u_out else None)
    in_vals = ([P["inner_min"] + (P["inner_max"] - P["inner_min"]) * u for u in u_in] if u_in else None)

    rr = root.sub("ring")
    ph = [rr.uniform(0, M.TAU) for _ in range(3)]
    n_out, n_in = _Noise(rr.sub("outer"), 28), _Noise(rr.sub("inner"), 22)
    swells = [(it["deg"], P["swell"] * M.pow_(it["rel"], 1.6)) for it in items if it["rel"] > 0.02]

    def rc_at(deg):
        a = M.radians(deg)
        return 1.0 + P["wobble"] * (0.6 * M.sin(2 * a + ph[0]) + 0.3 * M.sin(3 * a + ph[1]) +
                                    0.1 * M.sin(5 * a + ph[2]))

    def taper(deg):
        return 0.05 + 0.95 * M.smoothstep(th0, th0 + P["start_taper_deg"], deg)

    def ho_at(deg):
        base = _gauss_smooth(centres, out_vals, 0.8 * sec, deg) if out_vals else P["outer_plain"]
        sw = 0.0
        for c, a in swells:
            d = (deg - c) / P["swell_sigma_deg"]
            if -4.0 < d < 4.0:
                sw += a * M.exp(-0.5 * d * d)
        t = (deg - th0) / (th1 - th0)
        return (base + sw) * taper(deg) * (1.0 + 0.10 * n_out(t))

    def hi_at(deg):
        base = _gauss_smooth(centres, in_vals, 1.2 * sec, deg) if in_vals else P["inner_plain"]
        t = (deg - th0) / (th1 - th0)
        return base * taper(deg) * (1.0 + 0.22 * n_in(t))

    n = int((th1 - th0) / P["ring_step_deg"])
    band = []
    for i in range(n + 1):
        deg = th0 + (th1 - th0) * i / n
        band.append((deg, rc_at(deg), ho_at(deg), hi_at(deg)))

    # -------- tendrils
    strokes, blobs, dots, wisps, clouds = [], [], [], [], []
    hm = {}
    for L in g["layers"]:
        ev = L["topk_entropy_nats"] / lnK
        hr = L["router_entropy_nats"]
        hm[L["layer"]] = (M.smoothstep(0.86, 1.0, ev),
                          0.5 if hr is None else M.smoothstep(0.90, 0.99, hr / lnE))
    T = P["tendril_rel"]
    for it in sorted(items, key=lambda x: (x["layer"], x["rank"])):
        if it["rel"] < T:
            continue
        r = root.sub("tendril", it["layer"], it["expert"])
        q = (it["rel"] - T) / (1.0 - T)
        branchy, disperse = hm[it["layer"]]
        deg = it["deg"]
        length = P["len_min"] + (P["len_max"] - P["len_min"]) * M.pow_(q, 1.3)
        hw = P["width_min"] + (P["width_max"] - P["width_min"]) * M.sqrt(q)
        sgn = 1.0 if it["expert"] % 2 == 0 else -1.0
        tilt = sgn * M.radians(r.uniform(12, 34))
        A = r.uniform(8, 30)
        B = r.uniform(25, 80) * (0.4 + q)
        C = r.uniform(-22, 22)
        bloom = it["rel"] >= P["bloom_rel"]
        base_r = rc_at(deg) + 0.35 * ho_at(deg)
        p0 = _polar(base_r, deg)
        nrm = _polar(1.0, deg)
        d0 = _rot(nrm, tilt)
        pts, dirs = _walk(p0, d0, length, P["steps"],
                          lambda t: sgn * M.radians(A * t + B * t * t) + M.radians(C * M.sin(M.PI * t)))
        wn = _Noise(r.sub("w"), 5)
        # short tendrils end round, like a drip; long ones taper to a fine point (or into a bloom)
        tip_w = 0.30 if bloom else 0.16 + 0.50 * (1.0 - M.smoothstep(0.0, 0.40, q))
        widths = []
        for i in range(len(pts)):
            t = i / (len(pts) - 1)
            prof = M.pow_(1.0 - t, 0.8) * (1.0 - tip_w) + tip_w if t < 1.0 else tip_w
            flare = 1.0 + 0.7 * M.exp(-t / 0.10)
            widths.append(hw * prof * flare * (1.0 + 0.12 * wn(t)))
        strokes.append({"pts": pts, "hw": widths, "rel": it["rel"]})

        # branches: more when the layer's top-k weights are even. They peel off at a shallow angle and keep curling
        # the same way as the parent, so they read as ink parting, not as thorns.
        nb = int(branchy * (0.3 + 2.2 * q) + r.random())
        side = r.sign()
        for b in range(nb):
            tb = r.uniform(0.30, 0.68)
            ib = int(tb * (len(pts) - 1))
            bd = _rot(dirs[ib], side * M.radians(r.uniform(18, 34)))
            bl = length * (1.0 - tb) * r.uniform(0.45, 0.80)
            bc = side * r.uniform(30, 90)
            bpts, _ = _walk(pts[ib], bd, bl, 14, lambda t, bc=bc: M.radians(bc * t * t))
            bw = widths[ib] * 0.50
            strokes.append({"pts": bpts,
                            "hw": [bw * (0.22 + 0.78 * M.pow_(1.0 - j / (len(bpts) - 1), 1.1))
                                   for j in range(len(bpts))],
                            "rel": it["rel"] * 0.5})
            side = -side

        tip, tdir = pts[-1], dirs[-1]
        if bloom:
            rb = 0.022 + 0.030 * q
            rk = r.sub("bloom")
            k = 15
            radii = [1.0 + 0.24 * (rk.random() - 0.5) for _ in range(k)]
            c = (tip[0] + tdir[0] * rb * 0.60, tip[1] + tdir[1] * rb * 0.60)
            blobs.append({"c": c, "r": rb, "radii": radii, "dir": tdir, "stretch": 1.45})
        # dispersion: droplets beyond the tip and hairline wisps
        nd = int(disperse * (0.6 + 3.5 * q) + r.random())
        rd = r.sub("drops")
        for j in range(nd):
            dist = length * rd.uniform(0.06, 0.22) * (1.0 + 0.7 * j)
            dd = _rot(tdir, M.radians(rd.uniform(-35, 35)))
            rad = hw * rd.uniform(0.18, 0.45) / (1.0 + 0.5 * j)
            dots.append({"c": (tip[0] + dd[0] * dist, tip[1] + dd[1] * dist), "r": rad})
        # clouds: soft ink diffusing into the liquid around the stronger tendrils
        rc_ = r.sub("clouds")
        nc = int((0.5 + disperse) * (1.0 + 3.0 * q) + rc_.random())
        for j in range(nc):
            f = rc_.uniform(0.55, 1.15)
            base = pts[min(len(pts) - 1, int(f * (len(pts) - 1)))]
            off = _rot(tdir, M.radians(rc_.uniform(-180, 180)))
            dist = length * rc_.uniform(0.0, 0.22)
            clouds.append({"c": (base[0] + off[0] * dist, base[1] + off[1] * dist),
                           "r": (0.06 + 0.14 * q) * rc_.uniform(0.6, 1.3),
                           "a": (0.16 + 0.20 * disperse) * rc_.uniform(0.6, 1.0)})
        nw = int(disperse * (0.3 + 1.6 * q) + r.random() * 0.7)
        rw = r.sub("wisps")
        for j in range(nw):
            wl = length * rw.uniform(0.25, 0.55)
            wc = sgn * rw.uniform(60, 160) * (1 if j % 2 == 0 else -0.6)
            wd = _rot(tdir, M.radians(rw.uniform(-20, 20)))
            wpts, _ = _walk(tip, wd, wl, 14, lambda t, wc=wc: M.radians(wc * t * t))
            w0 = hw * 0.16
            wisps.append({"pts": wpts, "hw": [w0 * (1.0 - j2 / (len(wpts) - 1)) for j2 in range(len(wpts))]})

    return {"renderer_version": RENDERER_VERSION, "seed": g["seed"], "token_index": g["token_index"],
            "band": band, "strokes": strokes, "blobs": blobs, "dots": dots, "wisps": wisps, "clouds": clouds}


def _walk(p0, d0, length, steps, turn):
    """Centre line from p0 along d0, turning by turn(t) radians (t in [0, 1]) relative to d0."""
    pts, dirs = [p0], [d0]
    x, y = p0
    ds = length / steps
    for i in range(1, steps + 1):
        t = (i - 0.5) / steps
        d = _rot(d0, turn(t))
        x += d[0] * ds
        y += d[1] * ds
        pts.append((x, y))
        dirs.append(d)
    return pts, dirs
