"""Pick the DSpark block size for the main runs from the tuning stage (README: block 4 only if > 5% faster).

usage: python3 -I pick_block.py cmp_tune_b8.jsonl cmp_tune_b4.jsonl   -> prints 8 or 4; the reasons go to stderr
"""
import json
import sys


def tps(path):
    try:
        rows = [json.loads(l) for l in open(path)]
    except OSError:
        return None
    ok = [r for r in rows if r.get("test", "").startswith("long") and not r.get("err")]
    if not ok:
        return None
    return sum(r["completion_tokens"] - 1 for r in ok) / sum(r["decode_s"] for r in ok)


b8, b4 = tps(sys.argv[1]), tps(sys.argv[2])
print(f"tuning: block 8 {b8}, block 4 {b4} tok/s", file=sys.stderr)
print(4 if (b8 is not None and b4 is not None and b4 > 1.05 * b8) or (b8 is None and b4 is not None) else 8)
