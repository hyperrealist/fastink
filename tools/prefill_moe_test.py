"""fastink/prefill_moe (grouped NVFP4 / MXFP8 expert GEMMs) vs stock SparseMoE, random weights at the model's shapes.

Checks: output within fp16-rounding error of stock (stock rounds each projection to fp16 with a
different k order), balanced / skewed / sparse routing (empty experts, one expert with every route,
partial tiles); the small-chunk tile config bit-identical to the default one; NVFP4 with both global-scale conventions and a scalar global scale, and MXFP8; each
output row independent of the other rows (bit for bit, which the prefix cache relies on); fallbacks
to stock for short inputs, other expert formats (MXFP4) and MXFP8 scales too far apart for the
kernel's half dequant. Exit status 1 on failure.
usage: PYTHONPATH=. python tools/prefill_moe_test.py [bench]   (bench: per-call times at 1024 tokens)
"""
import sys
import time
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn

from fastink import prefill_moe as PM
from mlx_vlm.models.inkling2 import language as L2
from mlx_vlm.quantization.nvfp4 import ScaledQuantizedSwitchLinear

BENCH = "bench" in sys.argv[1:]
H, I, E, TOPK = 2304, 1152, 128, 8
cfg = SimpleNamespace(num_experts_per_tok=TOPK, route_scale=2.5, n_routed_experts=E, hidden_size=H,
                      intermediate_size=I, mlp_gate_softcap=4.0, mlp_up_softcap=25.0)
mx.random.seed(0)
PM.install()
PM.uninstall()  # keeps the stock call in PM._orig
STOCK = PM._orig["moe"]
fails = []


def rel(a, b):
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    return (mx.abs(a - b).max() / (mx.abs(b).max() + 1e-9)).item()


def ms(f, n=20):
    for _ in range(3):
        mx.eval(f())
    t = time.perf_counter()
    for _ in range(n):
        mx.eval(f())
    return (time.perf_counter() - t) / n * 1e3


def check(name, ok, detail):
    if not ok:
        fails.append(name)
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {detail}")


def make_moe(scale_name="weight_scale_2", scalar=False, mode="nvfp4"):
    m = L2.SparseMoE(cfg)
    m.eval()
    m.gate_weight = (mx.random.normal((E, H)) * 0.03).astype(mx.float16)
    m.e_score_correction_bias = mx.random.normal((E,)) * 0.01
    sw = m.switch_mlp
    for name, (n, k) in (("gate_proj", (I, H)), ("up_proj", (I, H)), ("down_proj", (H, I))):
        lin = getattr(sw, name)
        lin.weight = mx.random.normal((E, n, k)) * k ** -0.5 * 2
        q = lin.to_quantized(group_size=16 if mode == "nvfp4" else 32, bits=8 if mode == "mxfp8" else 4, mode=mode)
        if mode == "nvfp4":
            g = mx.random.uniform(0.5, 2.0, (1,) if scalar else (E,))
            q = ScaledQuantizedSwitchLinear(q, g, scale_name)
        setattr(sw, name, q)
    return m


def routes(L, kind):
    """indices [1, L, TOPK] (distinct experts per token) and weights f32."""
    if kind == "balanced":
        idx = mx.argsort(mx.random.uniform(shape=(1, L, E)), axis=-1)[..., :TOPK]
    elif kind == "skewed":  # 16 experts take every route; expert 0 is in every token
        idx = mx.concatenate([mx.zeros((1, L, 1), mx.int32),
                              1 + mx.argsort(mx.random.uniform(shape=(1, L, 15)), axis=-1)[..., :TOPK - 1]], -1)
    else:  # "single": every token routes to experts 120..127
        idx = mx.broadcast_to(mx.arange(120, 128, dtype=mx.int32), (1, L, TOPK))
    w = mx.random.uniform(0.05, 1.0, (1, L, TOPK))
    return idx.astype(mx.uint32), w / w.sum(-1, keepdims=True) * cfg.route_scale


def stock_switch(m, x, idx, w):
    return L2._combine_routes(m.switch_mlp(x, idx), w)


CASES = (("weight_scale_2", False, "nvfp4"), ("weight_global_scale", False, "nvfp4"), ("weight_scale_2", True, "nvfp4"),
         ("", False, "mxfp8"))
for sn, scalar, mode in CASES:
    m = make_moe(sn, scalar, mode)
    assert PM.expert_format(m.switch_mlp) == mode
    sn = sn or mode
    for L in (1024, 300, 37, 9):
        x = (mx.random.normal((1, L, H)) * 0.7).astype(mx.float16)
        for kind in ("balanced", "skewed", "single") if L in (1024, 37) else ("balanced",):
            idx, w = routes(L, kind)
            ref, new = stock_switch(m, x, idx, w), PM.moe(m.switch_mlp, x, idx, w)
            e = rel(new, ref)
            check(f"{sn}{' scalar' if scalar else ''} L {L} {kind}", new.dtype == mx.float16 and e < 4e-3,
                  f"rel err {e:.1e}")
        # rows independent of the rest of the batch: a prefix computes bit-identical rows
        idx, w = routes(L, "balanced")
        full = PM.moe(m.switch_mlp, x, idx, w)
        p = L // 3 + 1
        part = PM.moe(m.switch_mlp, x[:, :p], idx[:, :p], w[:, :p])
        check(f"{sn}{' scalar' if scalar else ''} L {L} prefix {p} rows bit-identical",
              mx.array_equal(part, full[:, :p]).item(), f"max diff {rel(part, full[:, :p]):.1e}")
        # small-chunk tiles (SMALL_CFG) and the default tiles give the same bits
        t0, outs = PM.SMALL_T, []
        for PM.SMALL_T in (0, 1 << 30):
            outs.append(PM.moe(m.switch_mlp, x, idx, w))
        PM.SMALL_T = t0
        check(f"{sn}{' scalar' if scalar else ''} L {L} small-chunk tiles bit-identical",
              mx.array_equal(outs[0], outs[1]).item(), f"max diff {rel(outs[1], outs[0]):.1e}")
    if sn in ("weight_scale_2", "mxfp8") and not scalar:
        # the patched SparseMoE call: same router, our experts; stock below MIN_L tokens
        PM.install()
        for L in (1024, 9, 8, 1):
            x = (mx.random.normal((1, L, H)) * 0.7).astype(mx.float16)
            ref, new = STOCK(m, x), m(x)
            e = rel(new, ref)
            exact = mx.array_equal(new, ref).item()
            ok = exact if L < PM.MIN_L else e < 4e-3
            check(f"{sn} SparseMoE call L {L}", ok, "stock path, bit-identical" if exact else f"rel err {e:.1e}")
        PM.uninstall()
        if BENCH:
            x = (mx.random.normal((1, 1024, H)) * 0.7).astype(mx.float16)
            idx, w = routes(1024, "balanced")
            print(f"     {sn} 1024 tokens, balanced routes: stock switch+combine {ms(lambda: stock_switch(m, x, idx, w)):.2f} ms"
                  f" -> {ms(lambda: PM.moe(m.switch_mlp, x, idx, w)):.2f} ms")

check("MXFP4 experts not supported (stock path)", not PM.supported(make_moe(mode="mxfp4").switch_mlp), "")
m8 = make_moe(mode="mxfp8")
d = m8.switch_mlp.down_proj
d.scales = mx.concatenate([d.scales[:1] * 0 + 60, d.scales[1:]])  # 2^-67 next to ~2^-12: no half dequant
check("MXFP8 scales 28+ apart not supported (stock path)", not PM.supported(m8.switch_mlp), "")
print("FAILED: " + ", ".join(fails) if fails else "all passed")
sys.exit(1 if fails else 0)
