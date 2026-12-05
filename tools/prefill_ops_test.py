"""fastink/prefill_ops kernels vs stock mlx-vlm ops, random weights at the model's shapes (no model).

ShortConvolution must match bit for bit (output and next conv state); AttentionResidual and
MessageController within f32 summation-order error. Exit status 1 on failure.
usage: PYTHONPATH=. python tools/prefill_ops_test.py [bench]   (bench: per-call times, synced)
"""
import sys
import time
from types import SimpleNamespace

import mlx.core as mx

from fastink import prefill_ops as PO
from mlx_vlm.models.inkling2 import language as L2

BENCH = "bench" in sys.argv[1:]
H = 2304
cfg = SimpleNamespace(hidden_size=H, attn_res_normalize_values=True, rms_norm_eps=1e-6,
                      loop_config=SimpleNamespace(gate_rank=64))
mx.random.seed(0)
PO.install()
PO.uninstall()  # keeps the stock calls in PO._orig
STOCK = PO._orig
fails = []


def rel(a, b):
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    return (mx.abs(a - b).max() / (mx.abs(b).max() + 1e-9)).item()


def ms(f, n=30):
    for _ in range(3):
        mx.eval(f())
    t = time.perf_counter()
    for _ in range(n):
        mx.eval(f())
    return (time.perf_counter() - t) / n * 1e3


def check(name, ok, detail, f_ref=None, f_new=None):
    if not ok:
        fails.append(name)
    t = f" | {ms(f_ref):.3f} -> {ms(f_new):.3f} ms" if BENCH and f_ref else ""
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {detail}{t}")


for L in (1024, 37, 2, 1):
    for norm in (True, False):
        for nb, nq, pdt in ((0, 1, mx.float16), (1, 1, mx.float32), (4, 3, mx.float16), (9, 1, mx.float32)):
            m = L2.AttentionResidual(cfg, nq)
            m.normalize_values = norm
            m.query = (mx.random.normal(m.query.shape) * 0.5).astype(mx.float16)
            blocks = [(mx.random.normal((1, L, H)) * (i + 1)).astype(mx.float16) for i in range(nb)]
            partial = (mx.random.normal((1, L, H)) * 3).astype(pdt)
            ref = STOCK["attres"](m, blocks, partial)
            new = PO._attres_call(m, blocks, partial)
            e = rel(new, ref)
            check(f"attres L {L} blocks {nb} queries {nq} partial {pdt} normalize {norm}",
                  new.shape == ref.shape and e < 1e-5, f"rel err {e:.1e}",
                  lambda: STOCK["attres"](m, blocks, partial), lambda: PO._attres_call(m, blocks, partial))
    c = L2.MessageController(cfg)
    c.down_weight = (mx.random.normal(c.down_weight.shape) * 0.02).astype(mx.float16)
    c.forget_weight = (mx.random.normal(c.forget_weight.shape) * 0.1).astype(mx.float16)
    c.gain_weight = (mx.random.normal(c.gain_weight.shape) * 0.1).astype(mx.float16)
    mixed, msgs = mx.random.normal((1, L, 3, H)) * 4, mx.random.normal((1, L, 4, H)) * 2
    for xi, mi in ((1, 2), (0, 3)):  # strided views, as DecoderLayer passes them
        x, msg = mixed[..., xi, :], msgs[..., mi, :]
        ref, new = STOCK["ctl"](c, x, msg), PO._ctl_call(c, x, msg)
        e = rel(new, ref)  # pair is rounded to fp16 before the rank-64 matmul: ~1e-4 from rounding flips
        check(f"controller L {L} views {xi},{mi}", e < 1e-3, f"rel err {e:.1e}",
              lambda: STOCK["ctl"](c, x, msg), lambda: PO._ctl_call(c, x, msg))
    for C, res_dt, out_dt, st in ((H, None, mx.float16, True), (H, mx.float16, mx.float32, True),
                                  (H, mx.float32, mx.float16, False), (1024, None, mx.float16, True)):
        sc = L2.ShortConvolution(C, 4, 0)
        sc.eval()
        sc.conv.weight = (mx.random.normal(sc.conv.weight.shape) * 0.3).astype(mx.float16)
        xx = mx.random.normal((1, L, C)).astype(mx.float16)
        res = None if res_dt is None else (mx.random.normal((1, L, C)) * 5).astype(res_dt)
        s0 = mx.random.normal((1, 3, C)) if st else None
        c1, c2 = [s0] * 4, [s0] * 4
        ref = STOCK["sconv"](sc, xx, c1, None, res, out_dt)
        new = PO._sconv_call(sc, xx, c2, None, res, out_dt)
        ok = (new.dtype == ref.dtype and mx.array_equal(new, ref).item()
              and c2[0].dtype == c1[0].dtype and mx.array_equal(c2[0], c1[0]).item())
        check(f"sconv L {L} C {C} residual {res_dt} out {out_dt} state {st}", ok, "bit-identical" if ok else
              f"rel err {rel(new, ref):.1e}, state {rel(c2[0], c1[0]):.1e}",
              lambda: STOCK["sconv"](sc, xx, [s0] * 4, None, res, out_dt),
              lambda: PO._sconv_call(sc, xx, [s0] * 4, None, res, out_dt))
print("FAILED: " + ", ".join(fails) if fails else "all passed")
sys.exit(1 if fails else 0)
