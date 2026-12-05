"""No-model checks for the global KV buffers' sizing and growth.

  * kv_cap: power-of-two buckets up to 16k, then 16k steps.
  * QSinkCache.reserve is atomic: when the allocation fails (a GPU out-of-memory error, simulated
    here), the old buffers and their rows are left as they were.
  * Engine.grow (decode running past the room reserved for the reply) keeps rows [0, pos) of
    every global visit bit for bit, leaves sliding visits alone, points an adopted prefill cache
    at the new buffers and updates the engine's smallest global capacity.
Engine.step's call into grow needs the real weights: run the server with INK_DECODE_ROOM=64
and a long reply for that.

usage: PYTHONPATH=. python tools/kv_grow_test.py      (~1 s; exit status 1 on failure)"""
import sys
import types

import mlx.core as mx

from fastink.engine import Engine
from fastink.prefill_attn import QSinkCache, kv_cap

failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + ("" if ok else f"  <- {detail}"), flush=True)


def rand(shape, dtype):
    if dtype == mx.uint8:
        return mx.random.randint(0, 256, shape).astype(mx.uint8)
    return mx.random.normal(shape).astype(dtype)


# kv_cap
want = {1: 4096, 4096: 4096, 4097: 8192, 16384: 16384, 16385: 32768, 71743 + 4098: 81920, 200000: 212992}
got = {n: kv_cap(n) for n in want}
check("kv_cap buckets", got == want, f"{got}")


# QSinkCache.reserve: atomic on failure
c = QSinkCache(8)
c.reserve(3000)
c.offset = 3000
c.kq[:, :3000] = rand((8, 3000, 128), mx.uint8)
mx.eval(c.kq)
old, kq0 = c.kq, mx.array(c.kq)
real_eval = mx.eval


def oom(*a, **k):
    raise RuntimeError("[METAL] Command buffer execution failed: Insufficient Memory (simulated)")


mx.eval = oom
try:
    c.reserve(20000)
    raised = False
except RuntimeError:
    raised = True
finally:
    mx.eval = real_eval
check("reserve: failure leaves the old buffers", raised and c.kq is old and c.cap == 4096
      and mx.array_equal(c.kq, kq0).item(), f"raised={raised} cap={c.cap}")
c.reserve(20000)
check("reserve: growth keeps rows", c.cap == 32768 and mx.array_equal(c.kq[:, :3000], kq0[:, :3000]).item(),
      f"cap={c.cap}")


# Engine.grow on fake visits: two quantized global (one adopted from a prefill cache), one bf16
# global, one sliding
def visit(glob, q, cap):
    V = {"cap": cap, "q": q}
    if q:
        V.update(kc=rand((8, cap, 128), mx.uint8), vc=rand((8, cap, 128), mx.uint8),
                 ks=rand((8, cap), mx.float32), vs=rand((8, cap, 4), mx.float32))
    else:
        V.update(kc=rand((8, cap, 128), mx.bfloat16), vc=rand((8, cap, 128), mx.bfloat16))
    return V, {"glob": glob}


pos = 8192
vis = [visit(True, True, 8192), visit(False, False, 1024), visit(True, True, 8192), visit(True, False, 8192)]
src = QSinkCache(8)
src.offset, src.cap = 6000, 8192
V2 = vis[2][0]
src.kq, src.vq, src.ks, src.vs = V2["kc"], V2["vc"], V2["ks"], V2["vs"]
V2["src"] = src
before = [{k: mx.array(v) for k, v in V.items() if isinstance(v, mx.array)} for V, _ in vis]
sliding_kc = vis[1][0]["kc"]
mx.eval(before)

eng = types.SimpleNamespace(vis=[V for V, _ in vis], layers=[P for _, P in vis], indices=list(range(len(vis))),
                            pos=pos, max_ctx=204800)
eng._visits = lambda: Engine._visits(eng)
eng._set_gcap = lambda: Engine._set_gcap(eng)
eng._set_gcap()
check("gcap is the smallest global capacity", eng.gcap == 8192, f"gcap={eng.gcap}")

Engine.grow(eng, pos + 1)
caps = [V["cap"] for V in eng.vis]
check("grow: global visits to the next bucket, sliding unchanged", caps == [16384, 1024, 16384, 16384], f"{caps}")
check("grow: gcap updated", eng.gcap == 16384, f"gcap={eng.gcap}")
kept = all(mx.array_equal(V[k][:, :pos], b[k][:, :pos]).item() and V[k].shape[1] == V["cap"]
           for (V, P), b in zip(vis, before) if P["glob"] for k in b)
check("grow: rows [0, pos) kept bit for bit", kept)
check("grow: sliding visit untouched", vis[1][0]["kc"] is sliding_kc)
check("grow: adopted prefill cache follows", src.kq is V2["kc"] and src.vs is V2["vs"] and src.cap == 16384
      and src.offset == 6000, f"cap={src.cap}")

eng.max_ctx = 10000
eng.pos = 16384
Engine.grow(eng, 16385)
check("grow: capped at max_ctx unless need is larger", eng.gcap == 16385, f"gcap={eng.gcap}")

print("PASS" if not failures else f"FAIL: {failures} check(s)")
sys.exit(bool(failures))
