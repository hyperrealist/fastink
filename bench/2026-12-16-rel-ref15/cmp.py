"""rel-ref15 comparison: one reference run (L_D.jsonl, ref_driver.py) against one run that generated the tokens it
teacher-forced (stock_gen.py's S_D.jsonl, or an engine run with the same step rows: p, h16, tok, top_ids, top_lp).

usage: .venv-qwen4/bin/python -I cmp.py REF.jsonl OTHER.jsonl [NAME]
Prints and writes (next to REF) NAME_cmp.json:
- steps compared; logprob hashes equal (h16 of the bf16 logprob vector at each generated position);
- tokens: the reference's argmax equal to the other run's token at every position (token equality);
- the first differing position, with both top-5 lists and the reference's top-2 margin there;
- the smallest top-2 margin of the reference over all positions (how near a tie the run came).
"""
import json
import os
import sys


def rows(p):
    return [json.loads(x) for x in open(p) if x.strip()]


ref, oth = rows(sys.argv[1]), rows(sys.argv[2])
name = sys.argv[3] if len(sys.argv) > 3 else os.path.basename(sys.argv[1]).rsplit(".", 1)[0]
L = {r["p"]: r for r in ref if r["kind"] == "step"}
S = {r["p"]: r for r in oth if r["kind"] == "step"}
done_l = next((r for r in ref if r["kind"] == "done"), None)
ps = sorted(set(L) & set(S))
eq_h = sum(L[p]["h16"] == S[p]["h16"] for p in ps)
eq_t = sum(L[p]["argmax"] == S[p].get("tok", S[p].get("argmax")) for p in ps)
first = next((p for p in ps if L[p]["h16"] != S[p]["h16"]), None)
first_t = next((p for p in ps if L[p]["argmax"] != S[p].get("tok", S[p].get("argmax"))), None)
mm = min(ps, key=lambda p: L[p]["margin"]) if ps else None
res = {
    "ref": sys.argv[1], "other": sys.argv[2], "steps_ref": len(L), "steps_other": len(S), "compared": len(ps),
    "h16_equal": eq_h, "tokens_equal": eq_t, "teacher_equal_ref": sum(r["equal"] for r in L.values()),
    "first_h16_diff": None if first is None else {"p": first, "ref": {k: L[first][k] for k in ("h16", "top_ids", "top_lp", "margin")},
                                                  "other": {k: S[first].get(k) for k in ("h16", "top_ids", "top_lp", "margin")}},
    "first_token_diff": first_t,
    "min_margin_ref": None if mm is None else {"p": mm, "margin": L[mm]["margin"], "top_ids": L[mm]["top_ids"][:2]},
    "ref_done": done_l,
}
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), f"{name}_cmp.json"), "w"), indent=1)
print(f"{name}: compared {len(ps)} of {len(L)} / {len(S)} steps; logprob hashes equal {eq_h}/{len(ps)}; "
      f"tokens equal {eq_t}/{len(ps)}; first hash difference {first}; first token difference {first_t}; "
      f"smallest reference margin {res['min_margin_ref']}")
