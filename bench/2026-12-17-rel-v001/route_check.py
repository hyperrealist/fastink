"""Amendment 2, check U: fastink.server_q4's slot routing (Worker._route) on stub slots, old rule against new.

No model is loaded. The stubs carry what _route reads (cache, fed, the snapshot positions) and use the real
fastq4.session.Session.plan. The old rule is the same function with slot_tail all None (the new condition never
fires), which is the a14b7b7 behaviour. Run from the repository root:

    .venv-qwen4/bin/python bench/2026-12-17-rel-v001/route_check.py
"""
import json
import sys
import zlib

sys.path.insert(0, ".")
from fastq4 import session  # noqa: E402
from fastink import server_q4  # noqa: E402


class Slot:
    def __init__(self, fed=None, snaps=()):
        self.cache = None if fed is None else object()
        self.fed = list(fed or [])
        self.snaps = [(p, None) for p in snaps]

    plan = session.Session.plan


class W:
    _route = server_q4.Worker._route

    def __init__(self, slots, tails, used):
        self.slots, self.slot_tail, self.slot_used = slots, tails, used


def seq(tag, n):
    return [zlib.crc32(f"{tag}:{k}".encode()) % 200000 for k in range(n)]


SYS = seq("sys", 13)
P = SYS + seq("q1", 32) + seq("gen", 5)            # s3's Q1: 50 tokens, system/env pin 13, generation mark 45
R = seq("reply", 108)
AG = SYS + seq("agent", 2482) + seq("gen", 5)       # an agent turn: 2,500 tokens, generation mark 2,495
AR = seq("areply", 300)
SIDE = SYS + seq("side", 22) + seq("gen", 5)        # a side request: system prefix only, 40 tokens

cases = [
    # name, slots, tails (new rule), request, expected old, expected new, expected start
    ("A repeat after reply > prompt (s3)", [Slot(P + R, (13, 45, 50)), Slot()], [45, None], P, 1, 0, 45),
    ("B next turn after reply > prompt", [Slot(P + R, (13, 45, 50)), Slot()], [45, None],
     P + seq("hist", 60) + seq("u2", 15) + seq("gen", 5), 1, 0, 50),
    ("C side request, system prefix only", [Slot(P + R, (13, 45, 50)), Slot()], [45, None], SIDE, 1, 1, 0),
    ("D agent next turn (prompt >> reply)", [Slot(AG + AR, (13, 2495, 2500)), Slot()], [2495, None],
     AG + seq("ahist", 250) + seq("tool", 400) + seq("gen", 5), 0, 0, 2500),
    ("E side request, other slot holds a side", [Slot(AG + AR, (13, 2495, 2500)), Slot(SIDE + seq("t", 8), (13, 35, 40))],
     [2495, 35], SYS + seq("side2", 30) + seq("gen", 5), 1, 1, 13),
    ("F repeat of the side request", [Slot(AG + AR, (13, 2495, 2500)), Slot(SIDE + seq("t", 8), (13, 35, 40))],
     [2495, 35], SIDE, 1, 1, 35),
    ("G last user message edited (reply > prompt)", [Slot(P + R, (13, 45, 50)), Slot()], [45, None],
     SYS + seq("q1", 20) + seq("edit", 12) + seq("gen", 5), 1, 1, 0),
    ("H agent retry", [Slot(AG + AR, (13, 2495, 2500)), Slot(SIDE + seq("t", 8), (13, 35, 40))], [2495, 35],
     AG, 0, 0, 2495),
]
ok = True
for name, slots, tails, ids, e_old, e_new, e_start in cases:
    old = W(slots, [None] * len(slots), [1.0, 2.0])._route(ids)
    new = W(slots, tails, [1.0, 2.0])._route(ids)
    start = slots[new].plan(ids)[1] if slots[new].cache is not None else 0
    good = (old, new, start) == (e_old, e_new, e_start)
    ok &= good
    print(json.dumps({"case": name, "old": old, "new": new, "start_new": start,
                      "expected": [e_old, e_new, e_start], "pass": good}))
print("ALL PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
