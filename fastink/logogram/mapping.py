"""Data -> glyph: the artistic interpretation. Change this file to change how a fingerprint looks.

Input: fingerprint.glyph_input() (one token's routing, entropies and norms). Output: a 'spec' of plain primitives in
units of the ring radius (1.0), centred on the origin, y down, angles clockwise from the top:

  band      the ring's body: sampled centre radius and the outer and inner half-thicknesses along the stroke
  thread    the same centre line with both half-thicknesses capped at a hairline: the crisp ink that stays visible
            where the body dissolves into smoke
  strokes   tapered ink: the split brush tips at both ends of the stroke and the curling hooks
  billows   round masses that only feed the smoke around the ink (svg.py diffuses them; they are never drawn solid)

The mapping (version 0.2):

  layers    angular sectors, clockwise from the top; the stroke begins after an opening at the top (layer 0) and
            ends at its other side (the last layer)
  experts   the angle inside the layer's sector: expert e of E sits at (e + 0.5) / E of the sector
  norms     ring thickness, from a hairline to a heavy mass: outer edge from log moe_out_l2 (what each block adds to
            the residual stream), inner edge from log moe_in_l2 (the size of what it reads), both scaled to the
            token's own range; uniform ring when absent
  weight    excess over uniform, s = (w * k - 1) / (k - 1), relative to the token's largest: every selected expert
            beads the ring at its angle (visible where the ring is thin); the strongest grow hooks that curl outward,
            longer, thicker and tighter with more weight
  ends      the stroke splits into brush tips at both ends: one tip per expert above uniform weight (w > 1 / k) in
            the first layer (start, 1 to 4 tips) and in the last layer (end, 2 to 5 tips)
  entropy   router entropy over all E experts, scaled to the token's own range of layers: how much smoke billows
            around the ink at that layer; the evenness of the top-k weights (entropy / ln k) carries it farther
            out from the ring
  curl      direction of curl from the expert id's parity; amounts from the seeded generator

Every random choice comes from rng.Rng seeded with the token's routing seed (dimensions, experts, weights) and the
renderer version. The turbulence that svg.py applies to the ink and smoke is the medium: seeded by the routing seed,
but it carries no data.
"""
from . import RENDERER_VERSION
from . import dmath as M
from .rng import Rng

P = {
    "gap_deg": 16.0,           # opening at the top: where the stroke starts (layer 0) and ends (last layer)
    "ring_step_deg": 0.5,      # sampling of the ring
    "wobble": 0.016,           # low-frequency waviness of the ring's centre line
    "outer_min": 0.004, "outer_max": 0.115,
    "inner_min": 0.003, "inner_max": 0.060,
    "outer_plain": 0.035, "inner_plain": 0.018,   # no norms in the fingerprint
    "norm_gamma": 1.5,         # > 1 keeps the thin parts thin and the heavy parts heavy
    "start_taper_deg": 26.0, "end_taper_deg": 20.0,
    "bead": 0.020, "bead_sigma_deg": 0.9,
    "tip_reach_deg": (4.0, 11.0),
    "curl_rel": 0.55,          # relative strength from which an expert grows a hook
    "curl_len": (0.09, 0.24), "curl_w": (0.0022, 0.0055), "curl_turns": (1.0, 1.6),
    "thread": 0.006,           # half-thickness cap of the crisp thread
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


def build(g):
    NL, NE, K = g["num_layers"], g["num_experts"], g["top_k"]
    root = Rng(b"fastink-logogram/" + RENDERER_VERSION.encode() + b"/" + g["seed"].encode())
    th0, th1 = P["gap_deg"] / 2, 360.0 - P["gap_deg"] / 2
    sec = (th1 - th0) / NL
    lnK = M.log(K)
    layers = g["layers"]
    centres = [th0 + (L["layer"] + 0.5) * sec for L in layers]

    # -------- strength of every selected expert: excess over uniform, relative to the token's largest
    items = []
    for L in layers:
        for rank, (e, w) in enumerate(zip(L["experts"], L["weights"])):
            s = max(0.0, (w * K - 1.0) / (K - 1.0))
            items.append({"layer": L["layer"], "expert": e, "rank": rank, "w": w, "s": s,
                          "deg": th0 + (L["layer"] + (e + 0.5) / NE) * sec})
    smax = max(it["s"] for it in items) or 1.0
    for it in items:
        it["rel"] = it["s"] / smax
    items.sort(key=lambda x: (x["layer"], x["rank"]))

    # -------- per layer: evenness of the top-k split, and router uncertainty relative to the token's own range
    even = {L["layer"]: M.smoothstep(0.85, 1.0, L["topk_entropy_nats"] / lnK) for L in layers}
    hrs = [L["router_entropy_nats"] for L in layers]
    if any(h is None for h in hrs):
        smoke = {L["layer"]: 0.5 for L in layers}
    else:
        lo, hi = min(hrs), max(hrs)
        smoke = {L["layer"]: 0.5 if hi == lo else (L["router_entropy_nats"] - lo) / (hi - lo) for L in layers}

    # -------- ring thickness
    def lognorm(key):
        vals = [L.get(key) for L in layers]
        if any(v is None or v <= 0 for v in vals):
            return None
        lv = [M.log(v) for v in vals]
        lo, hi = min(lv), max(lv)
        return [0.5 if hi == lo else (x - lo) / (hi - lo) for x in lv]

    G = P["norm_gamma"]
    u_out, u_in = lognorm("moe_out_l2"), lognorm("moe_in_l2")
    out_vals = ([P["outer_min"] + (P["outer_max"] - P["outer_min"]) * (M.pow_(u, G) if u > 0 else 0.0)
                 for u in u_out] if u_out else None)
    in_vals = ([P["inner_min"] + (P["inner_max"] - P["inner_min"]) * (M.pow_(u, G) if u > 0 else 0.0)
                for u in u_in] if u_in else None)

    rr = root.sub("ring")
    ph = [rr.uniform(0, M.TAU) for _ in range(3)]
    n_out, n_in = _Noise(rr.sub("outer"), 36), _Noise(rr.sub("inner"), 28)
    beads = [(it["deg"], P["bead"] * M.pow_(it["rel"], 1.5)) for it in items if it["rel"] > 0.02]

    def rc_at(deg):
        a = M.radians(deg)
        return 1.0 + P["wobble"] * (0.6 * M.sin(2 * a + ph[0]) + 0.3 * M.sin(3 * a + ph[1]) +
                                    0.1 * M.sin(5 * a + ph[2]))

    def base_out(deg):
        return _gauss_smooth(centres, out_vals, 1.0 * sec, deg) if out_vals else P["outer_plain"]

    def base_in(deg):
        return _gauss_smooth(centres, in_vals, 1.2 * sec, deg) if in_vals else P["inner_plain"]

    def taper(deg):
        return ((0.03 + 0.97 * M.smoothstep(th0, th0 + P["start_taper_deg"], deg)) *
                (0.04 + 0.96 * M.smoothstep(th1, th1 - P["end_taper_deg"], deg)))

    def bead_at(deg):
        b = 0.0
        for c, a in beads:
            d = (deg - c) / P["bead_sigma_deg"]
            if -4.0 < d < 4.0:
                b += a * M.exp(-0.5 * d * d)
        return b

    def ho_at(deg):
        t = (deg - th0) / (th1 - th0)
        return (base_out(deg) * (1.0 + 0.2 * n_out(t)) + bead_at(deg)) * taper(deg)

    def hi_at(deg):
        t = (deg - th0) / (th1 - th0)
        return (base_in(deg) * (1.0 + 0.28 * n_in(t)) + 0.6 * bead_at(deg)) * taper(deg)

    n = int((th1 - th0) / P["ring_step_deg"])
    band = []
    for i in range(n + 1):
        deg = th0 + (th1 - th0) * i / n
        band.append((deg, rc_at(deg), ho_at(deg), hi_at(deg)))

    cap = P["thread"]
    thread = [(deg, rc, min(ho, cap), min(hi, cap)) for deg, rc, ho, hi in band]
    strokes, billows = [], []

    # -------- split brush tips: one per expert above uniform weight in the first and the last layer
    for end in (False, True):
        L = layers[-1] if end else layers[0]
        above = len([w for w in L["weights"] if w * K > 1.0])
        nt = max(2, min(5, above)) if end else max(1, min(4, above))
        r = root.sub("tips", "end" if end else "start")
        a_in = th1 - 1.3 * P["end_taper_deg"] if end else th0 + 1.1 * P["start_taper_deg"]
        T0 = base_out(a_in) + base_in(a_in)
        c0 = (base_out(a_in) - base_in(a_in)) / 2
        for k in range(nt):
            v = (-1.0 + 2.0 * (k + 0.5) / nt) * 0.7 + r.uniform(-0.12, 0.12)
            reach = r.uniform(*P["tip_reach_deg"]) * (1.0 - 0.4 * abs(v))
            a_out = th1 + reach if end else th0 - reach
            lift = r.uniform(-0.5, 1.0) * 0.5 * T0
            w0 = T0 / nt * r.uniform(0.45, 0.75)
            m = 30
            pts, hw = [], []
            for i in range(m + 1):
                t = i / m
                deg = a_in + (a_out - a_in) * t
                pts.append(_polar(rc_at(deg) + c0 + v * T0 * 0.5 * (1.0 + 0.7 * t) + lift * t * t, deg))
                hw.append(w0 * M.pow_(1.0 - t, 0.8) if i < m else 0.0)
            strokes.append({"pts": pts, "hw": hw})

    # -------- hooks: the strongest experts curl outward from the ring
    T = P["curl_rel"]
    for it in items:
        if it["rel"] < T:
            continue
        r = root.sub("curl", it["layer"], it["expert"])
        q = (it["rel"] - T) / (1.0 - T)
        deg = it["deg"]
        sgn = 1.0 if it["expert"] % 2 == 0 else -1.0
        p0 = _polar(rc_at(deg) + 0.5 * ho_at(deg), deg)
        d0 = _rot(_polar(1.0, deg), sgn * M.radians(r.uniform(20.0, 55.0)))
        length = (P["curl_len"][0] + (P["curl_len"][1] - P["curl_len"][0]) * M.pow_(q, 0.9)) * r.uniform(0.85, 1.15)
        total = sgn * M.TAU * r.uniform(*P["curl_turns"]) * (0.8 + 0.4 * q)
        pts, _ = _walk(p0, d0, length, 60, lambda t, total=total: total * M.pow_(t, 3.2))
        w0 = P["curl_w"][0] + (P["curl_w"][1] - P["curl_w"][0]) * M.sqrt(q)
        hw = []
        for i in range(len(pts)):
            t = i / (len(pts) - 1)
            hw.append(w0 * (0.30 + 0.70 * M.pow_(1.0 - t, 0.8)) * (1.0 + 0.6 * M.exp(-t / 0.05)))
        strokes.append({"pts": pts, "hw": hw})

    # -------- smoke: billows where the router was least sure (within this token), farther out where it was even
    for L in layers:
        lay = L["layer"]
        m, e = smoke[lay], even[lay]
        c = th0 + (lay + 0.5) * sec
        thick = ho_at(c) + hi_at(c)
        rb = root.sub("billow", lay)
        nb = 1 + int(4.0 * m + rb.random())
        for _b in range(nb):
            deg = th0 + (lay + rb.random()) * sec
            v = rb.uniform(-1.0, 1.4 + 0.8 * e)
            off = v * (ho_at(deg) if v > 0 else hi_at(deg))
            billows.append({"c": _polar(rc_at(deg) + off, deg),
                            "r": (0.35 + 0.9 * m) * (0.45 * thick + 0.010) * rb.uniform(0.6, 1.4)})

    return {"renderer_version": RENDERER_VERSION, "seed": g["seed"], "token_index": g["token_index"],
            "band": band, "thread": thread, "strokes": strokes, "billows": billows}
