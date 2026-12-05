"""attention_tq (T-query MMA attention over the k8v8 global cache, called as the engine calls it) vs
attention_t (the rowified decode kernel): values and GPU ms over the global visits of a real verify
pass at the prompt's end and at deeper positions. kps 0 = tq_splits; other values force keys per split.
usage: PYTHONPATH=. python tools/tq_attn_test.py [Ts=2,3,4,5,8] [positions=16384,65536] [kps=0,128,256]"""
import os, sys
os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "100000")
os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "100000")
import mlx.core as mx
from fastink import kern_t as KT
from tools.profile_decode import gpu_ms
from tools.cc_prompts import prefilled_engine

TS = [int(t) for t in (sys.argv[1] if len(sys.argv) > 1 else "2,3,4,5,8").split(",")]
extra = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 and sys.argv[2] else []
KPS = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0").split(",")]   # 0: tq_splits
lm, tok, eng, ids = prefilled_engine("edit_tool", max_ctx=max([8192] + [p + 64 for p in extra]))
feed = [ids[-1]]
for i in range(8):
    feed.append(int(mx.argmax(eng.step(mx.array([feed[-1]], mx.int32))).item()))

orig_tq = KT.attention_tq
CAP = []


def rec(*a, **kw):
    CAP.append(a)
    return orig_tq(*a, **kw)


KT.attention_tq = rec
orig_t = KT.attention_t


def rec_t(q, r, proj, rel_proj, kc, vc, ks, vs, ctl, glob, cap, n, vb, tt, **kw):
    # global k8v8 visits the engine leaves on the decode kernel (small T / short context)
    if ks is not None:
        CAP.append((q, r, proj, rel_proj, kc, vc, ks, vs, ctl, cap, n, tt))
    return orig_t(q, r, proj, rel_proj, kc, vc, ks, vs, ctl, glob, cap, n, vb, tt, **kw)


KT.attention_t = rec_t


def old(a):
    q, r, proj, rel_proj, kc, vc, ks, vs, ctl, cap, n, tt = a
    kps, nsg = (256, 4) if n <= 12288 else (max(128, -(-n // 128)), 2)
    return orig_t(q, r, proj, rel_proj, kc, vc, ks, vs, ctl, 1, cap, n, 8, tt, nsg=nsg, keys_per_split=kps,
                          max_splits=128)


def new(a, kps):
    n, tt = a[10], a[11]
    ns = None if kps == 0 else max(1, min(int(os.environ.get("TQ_MAXNS", "128")), -(-n // kps)))
    return orig_tq(*a, ns=ns)


def chain(calls, f):
    def build(dep):
        for a in calls:
            a = (a[0] + dep * 0,) + a[1:]
            dep = f(a)[0, :1]
        return dep
    return build


def measure(pos):
    print(f"\n=== pos {pos}", flush=True)
    for T in TS:
        CAP.clear()
        eng.pos, eng.nb = pos, 0
        mx.eval(eng.verify(mx.array(feed[:T], mx.int32)))
        calls = list(CAP)
        mx.eval([c[0] for c in calls])
        ref = [old(a) for a in calls]
        mx.eval(ref)
        line = f"  T={T}: old {gpu_ms(chain(calls, old)):6.2f} ms"
        for kps in KPS:
            out = [new(a, kps) for a in calls]
            mx.eval(out)
            d = max(mx.abs(o - r_).max().item() for o, r_ in zip(out, ref))
            mag = max(mx.abs(r_).max().item() for r_ in ref)
            line += f" | kps {kps}: {gpu_ms(chain(calls, lambda a: new(a, kps))):6.2f} ms, max|d| {d:.2e} (of {mag:.2f})"
        print(line + f"   ({len(calls)} visits)", flush=True)
    eng.pos = pos


measure(eng.pos)
for p in extra:
    eng.grow(p + 16)
    measure(p)
