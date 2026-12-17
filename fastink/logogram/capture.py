"""Capture: run the released engine on one prompt and record the expert routing of every generated token.

Needs the Qwen4 environment (.venv-qwen4: mlx, mlx-vlm, fastq4) and the prepared model, and the fixes in
scripts/q4_run.py (bin/fastink applies them). Nothing here is imported by the renderer or by the server: importing
this module loads nothing heavy, and the engine runs exactly as released unless capture() is called.

Instrumentation: RoutingHooks wraps four callables (the MoE block's __call__, fastq4.moe.route_finish, the router
Linear's __call__ and the expert dispatch's __call__) for the duration of a `with` block and puts the originals
back when it ends. When no capture runs, no wrapper exists: zero overhead.

Runs, one process, each in a fresh session on the same loaded model:
  A  greedy with the MTP head (the server's path for a fresh temperature-0 request), no hooks
  B  plain greedy (head off), no hooks
  C  plain greedy, log-probability hook only (session.lp_hook: a hash of every log-probability vector)
  D  plain greedy, log-probability hook + routing hooks: the capture
  E  plain greedy, no hooks, after the hooks were removed
The document records whether every run produced the same tokens as D and whether C's and D's log-probability
hashes agree, i.e. whether the instrumentation changed the computation.
"""
import datetime
import gc
import hashlib
import json
import math
import os
import platform
import subprocess
import time
from collections import Counter

from . import fingerprint

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_MODEL = os.path.join(REPO, "models", "qwen4-ext-il")
# fastink/server_q4.py's defaults (set there before any fastq4 import); a capture must run the server's settings
ENGINE_ENV = (("MLX_MAX_OPS_PER_BUFFER", "100000"), ("MLX_MAX_MB_PER_BUFFER", "100000"), ("Q4_QSALEN_BRANCH", "0"),
              ("Q4_QSALEN_TPL", "2048"), ("Q4_IDXTAIL", "1"), ("Q4_IDXDROP", "1"), ("HF_HUB_OFFLINE", "1"))


class CaptureError(RuntimeError):
    pass


# ------------------------------------------------------------------ instrumentation

class RoutingHooks:
    """Record what every MoE block call routed, for the duration of a `with` block only.

    Each call appends {layer, T (rows), x (block input), out (block output)} plus, for the engine's single-row path,
    lg / inds / scores from fastq4.moe.route_finish, and for the stock multi-row path, lg_pf (router Linear output)
    and inds_pf (the expert ids handed to the expert dispatch). Arrays are kept as the engine made them (lazy mlx
    arrays): nothing is evaluated or copied while the request runs.
    """

    def __init__(self, model):
        from fastq4 import moe
        from mlx_vlm.models.qwen4_exp.language import Qwen4ExpSparseMoeBlock
        self.moe, self.Block = moe, Qwen4ExpSparseMoeBlock
        self.layer_of = {}
        blocks = []
        for name, m in model.language_model.named_modules():
            if isinstance(m, Qwen4ExpSparseMoeBlock):
                parts = name.split(".")
                self.layer_of[id(m)] = int(parts[parts.index("layers") + 1])
                blocks.append(m)
        if not blocks:
            raise CaptureError("no Qwen4 MoE blocks in this model")
        self.gate_ids = {id(b.gate) for b in blocks}
        self.Gate, self.Switch = type(blocks[0].gate), type(blocks[0].switch_mlp)
        self.calls, self._cur, self._saved = [], [None], None

    def __enter__(self):
        S = self._saved = {"blk": self.Block.__call__, "rf": self.moe.route_finish,
                           "gate": self.Gate.__call__, "sw": self.Switch.__call__}
        hooks, cur = self, self._cur

        def blk_call(blk, x):
            d = {"layer": hooks.layer_of.get(id(blk)), "T": int(x.shape[1]), "x": x}
            prev, cur[0] = cur[0], d
            try:
                out = S["blk"](blk, x)
            finally:
                cur[0] = prev
            d["out"] = out
            hooks.calls.append(d)
            return out

        def rf_call(lg):
            inds, scores = S["rf"](lg)
            if cur[0] is not None:
                cur[0].update(lg=lg, inds=inds, scores=scores)
            return inds, scores

        def gate_call(gate, x):
            y = S["gate"](gate, x)
            if id(gate) in hooks.gate_ids and cur[0] is not None:
                cur[0]["lg_pf"] = y
            return y

        def sw_call(sw, x, indices, *a, **kw):
            if cur[0] is not None:
                cur[0]["inds_pf"] = indices
            return S["sw"](sw, x, indices, *a, **kw)

        self.Block.__call__, self.moe.route_finish = blk_call, rf_call
        self.Gate.__call__, self.Switch.__call__ = gate_call, sw_call
        return self

    def __exit__(self, *exc):
        S = self._saved
        self.Block.__call__, self.moe.route_finish = S["blk"], S["rf"]
        self.Gate.__call__, self.Switch.__call__ = S["gate"], S["sw"]
        return False

    def removed(self):
        S = self._saved
        return (self.Block.__call__ is S["blk"] and self.moe.route_finish is S["rf"] and
                self.Gate.__call__ is S["gate"] and self.Switch.__call__ is S["sw"])


# ------------------------------------------------------------------ engine

def _check_launcher():
    import transformers.dynamic_module_utils as dmu
    code = getattr(dmu.get_imports, "__code__", None)
    if code is None or not code.co_filename.endswith("q4_run.py"):
        raise CaptureError("run the capture through bin/fastink (or scripts/q4_run.py), which applies the "
                           "tokenizer and MTP fixes this checkpoint needs")


def _git(*args):
    try:
        return subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def _sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def _swapouts():
    out = _sh(["vm_stat"]) or ""
    for ln in out.splitlines():
        if "Swapouts" in ln:
            return int(ln.split()[-1].rstrip("."))
    return None


def capture(prompt, model_dir=DEFAULT_MODEL, max_tokens=32, logits="first", log=print):
    """Run the prompt and return a sealed fastink-fingerprint version 1 document (see fingerprint.py, SCHEMA_V1).

    logits: which tokens keep all num_experts router logits ("first", "all" or "none"); entropies are kept for all.
    Runs from the repository root, as the server does; the working directory is restored afterwards.
    """
    if logits not in ("first", "all", "none"):
        raise ValueError("logits must be 'first', 'all' or 'none'")
    if not isinstance(max_tokens, int) or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")
    for k, v in ENGINE_ENV:
        os.environ.setdefault(k, v)
    _check_launcher()
    model_dir = os.path.abspath(model_dir)
    if not os.path.exists(os.path.join(model_dir, "config.json")):
        raise CaptureError(f"no prepared model at {model_dir} (scripts/prepare_qwen4.py all)")
    if not os.path.exists(os.path.join(REPO, "models", "qwen4-mtp", "config.json")):
        raise CaptureError("the engine loads the MTP head from models/qwen4-mtp in the repository, which is missing "
                           "(scripts/prepare_qwen4.py all)")
    cwd = os.getcwd()
    os.chdir(REPO)
    try:
        return _capture(prompt, model_dir, max_tokens, logits, log)
    finally:
        os.chdir(cwd)


def _capture(prompt, model_dir, max_tokens, logits, log):
    t_start = time.time()

    import mlx.core as mx
    import numpy as np
    from fastink import server_q4
    from fastq4 import chat, elastic, memstat, moe, poolload, session, stack
    from fastq4 import sample as samplemod

    # ---- load: fastink.server_q4 Worker._load under serve_q4.sh (--elastic, no --share), all-resident gear only
    mx.set_wired_limit(int(mx.device_info()["max_recommended_working_set_size"]))
    linfo = {}
    model, proc = poolload.load(model_dir, info=linfo, tick=True)
    gc.collect()
    mx.clear_cache()
    avail0 = memstat.system()["available"]
    gear, _k, start_detail = elastic.start_gear(avail0)
    if gear != "R":
        raise CaptureError(f"not enough free memory for the all-resident gear (gear {gear}, "
                           f"{avail0 / 2**30:.1f} GiB available after the first load stage); stop the server and "
                           "other large processes and try again")
    poolload.materialize(model, model_dir, info=linfo, tick=True)
    S = stack.install(model, proc, model_dir, head=True)
    mx.set_wired_limit(int(mx.device_info()["max_recommended_working_set_size"]))
    mx.set_cache_limit(512 * 2**20)
    tok, em = chat.load_tokenizer(model_dir, getattr(proc, "tokenizer", None))
    ch = chat.Chat(tok, em)
    t_loaded = time.time()
    log(f"loaded in {t_loaded - t_start:.1f} s")

    # ---- request: an OpenAI chat request, reasoning_effort "none", temperature 0
    msgs = [{"role": "user", "content": prompt}]
    eff = "none"
    ids, marks, starts_in = ch.render(msgs, None, eff)
    mark = [marks["gen"]] if "gen" in marks else None
    pins = sorted({marks[k] for k in ("system", "env") if k in marks})
    sample, seed = samplemod.make_sample(0.0, 0.95, 20, None)
    if sample is not None:
        raise CaptureError("temperature 0 should be greedy")
    N = len(ids)

    def h16(a):
        return hashlib.sha256(np.array(a.astype(mx.float32)).tobytes()).hexdigest()[:16]

    hooks = RoutingHooks(model)

    def run(name, head, lp=False, routing=False):
        gc.collect()
        mx.clear_cache()
        s = session.Session(model, proc, g=S.g)
        lps = []
        if lp:
            s.lp_hook = lambda v, off: lps.append((v, off))
        c0 = dict(moe._state)
        mx.reset_peak_memory()
        if routing:
            with hooks:
                r = s.generate(ids, max_tokens, mark=mark, pin=pins, head=head, sample=sample,
                               room=server_q4.DECODE_ROOM)
        else:
            r = s.generate(ids, max_tokens, mark=mark, pin=pins, head=head, sample=sample, room=server_q4.DECODE_ROOM)
        mx.synchronize()
        out = {"name": name, "head": head, "lp_hook": lp, "routing_hooks": routing, "tokens": list(r["tokens"]),
               "finish": r["finish"], "path": r["path"], "ttft_s": r["ttft_s"], "decode_tps": r["decode_tps"],
               "mtp": r["mtp"], "peak_gb": round(mx.get_peak_memory() / 1e9, 3),
               "lp_h16": [[h16(v), None if off is None else int(off)] for v, off in lps],
               "moe_counters_delta": {k: moe._state[k] - c0[k] for k in ("calls", "fallbacks", "router_calls",
                                                                         "router_fallbacks") if k in c0}}
        s.reset()
        del s, lps
        log(f"run {name}: {len(out['tokens'])} tokens, {out['path']}")
        return out

    swap0 = _swapouts()
    runs = [run("A_server_default_mtp", True), run("B_plain", False), run("C_plain_lp", False, lp=True),
            run("D_plain_lp_routing", False, lp=True, routing=True)]
    calls = list(hooks.calls)
    runs.append(run("E_plain_after", False))
    if not hooks.removed():
        raise CaptureError("routing hooks were not removed")
    D = runs[3]
    toks = D["tokens"]
    if not toks:
        raise CaptureError("the model generated no tokens")

    # ---- forward passes of run D: every pass calls the MoE layers in order
    layers = sorted(set(hooks.layer_of.values()))
    passes, cur = [], []
    for d in calls:
        cur.append(d)
        if d["layer"] == layers[-1]:
            passes.append(cur)
            cur = []
    if cur or not all([d["layer"] for d in p] == layers for p in passes):
        raise CaptureError("MoE calls do not form whole forward passes")
    pos = 0
    for p in passes:
        T = p[0]["T"]
        if any(d["T"] != T for d in p):
            raise CaptureError("rows differ between layers of one pass")
        for d in p:
            d["pos0"] = pos
        pos += T
    cover = {}
    for pi, p in enumerate(passes):
        for q in range(p[0]["pos0"], p[0]["pos0"] + p[0]["T"]):
            cover[q] = (pi, q - p[0]["pos0"])

    NE = int(_num_experts_of(calls))
    K = int(_topk_of(calls))

    def f32(a):
        return np.array(a.astype(mx.float32)).astype(np.float32)

    def bits(v):
        u = np.asarray(v, np.float32).view(np.uint32)
        if np.any(u & 0xFFFF):
            raise CaptureError("a routing weight is not a bfloat16 value")
        return (u >> 16).astype(np.uint16)

    def stock_route(lg_rows):
        """mlx-vlm's stock routing ops on given logits: engine-independent reference."""
        gates = mx.softmax(lg_rows, axis=-1, precise=True)
        inds = mx.argpartition(gates, kth=-K, axis=-1)[..., -K:]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        return inds, scores / scores.sum(axis=-1, keepdims=True)

    checks = {"decode_engine_vs_stock_ops_equal": 0, "decode_engine_vs_stock_ops_total": 0,
              "prefill_captured_inds_vs_recomputed_equal": 0, "prefill_total": 0}

    def layer_record(d, row):
        x, o = f32(d["x"][0, row]), f32(d["out"][0, row])
        if "lg" in d:   # single-row pass: the engine's router (fastq4.router gemv) + fastq4.moe.route_finish
            lg = d["lg"].reshape(-1, NE)[row]
            inds = np.array(d["inds"].reshape(-1, K)[row]).astype(np.int64)
            sc = f32(d["scores"].reshape(-1, K)[row])
            if "_sr" not in d:
                d["_sr"] = stock_route(d["lg"].reshape(-1, NE))
            si, ss = d["_sr"]
            checks["decode_engine_vs_stock_ops_equal"] += bool(
                np.array_equal(np.array(si[row]).astype(np.int64), inds) and np.array_equal(f32(ss[row]), sc))
            checks["decode_engine_vs_stock_ops_total"] += 1
            src = "engine"
        else:           # multi-row pass: the stock block; ids captured at the expert dispatch
            lgall = d["lg_pf"].reshape(-1, NE)
            lg = lgall[row]
            inds = np.array(d["inds_pf"].reshape(-1, K)[row]).astype(np.int64)
            if "_sr" not in d:
                d["_sr"] = stock_route(lgall)
            si, ss = d["_sr"]
            checks["prefill_captured_inds_vs_recomputed_equal"] += bool(
                np.array_equal(np.array(si[row]).astype(np.int64), inds))
            checks["prefill_total"] += 1
            sc = f32(ss[row])
            src = "stock_block"
        lgv = f32(lg).astype(np.float64)
        p = np.exp(lgv - lgv.max())
        p /= p.sum()
        rec = {"layer": d["layer"], "experts": [int(e) for e in inds], "weights": [float(w) for w in sc],
               "selected_logits": [float(lgv[e]) for e in inds], "selected_softmax_f64": [float(p[e]) for e in inds],
               "router_logits": [float(v) for v in lgv],
               "moe_in_l2": float(np.linalg.norm(x.astype(np.float64))),
               "moe_out_l2": float(np.linalg.norm(o.astype(np.float64))), "source": src}
        rec = ranked(rec)
        rec["weights_bf16_bits"] = [int(b) for b in bits(np.array(rec["weights"], np.float32))]
        rec["router_entropy_nats"] = float(-sum(x * math.log(x) for x in p if x > 0))
        sw = sum(rec["weights"])
        rec["topk_entropy_nats"] = -sum((w / sw) * math.log(w / sw) for w in rec["weights"])
        return rec

    def piece(t):
        f = getattr(tok, "convert_ids_to_tokens", None)
        return f(t) if f else None

    tokens = []
    for i, t in enumerate(toks):
        pi, row = cover[N - 1 + i]
        Ls = [layer_record(d, row) for d in passes[pi]]
        if logits == "none" or (logits == "first" and i > 0):
            for L in Ls:
                del L["router_logits"]
        tokens.append({"index": i, "token_id": int(t), "piece": piece(int(t)), "text": tok.decode([int(t)]),
                       "produced_by_pass": pi, "input_position": N - 1 + i,
                       "input_token_id": int(ids[N - 1] if i == 0 else toks[i - 1]),
                       "layers": [_order_layer(L) for L in Ls]})
    prompt_routing = []
    for q in range(N - 1):
        pi, row = cover[q]
        prompt_routing.append({"position": q, "token_id": int(ids[q]), "piece": piece(int(ids[q])),
                               "layers": [{k: L[k] for k in ("layer", "experts", "weights", "weights_bf16_bits")}
                                          for L in (layer_record(d, row) for d in passes[pi])]})

    fpasses = []
    for pi, p in enumerate(passes):
        a, T = p[0]["pos0"], p[0]["T"]
        prod = [i for i in range(len(toks)) if cover[N - 1 + i][0] == pi]
        kind = ("prefill_chunk" if a + T - 1 < N - 1 else "prompt_final_step" if a <= N - 1 else "decode_step")
        e = {"pass": pi, "kind": kind, "positions": [a, a + T - 1], "rows": T,
             "produces_token": prod[0] if len(prod) == 1 else (prod or None),
             "moe_path": ("engine kernels (fastq4.router gemv + fastq4.moe.route_finish + fused experts)"
                          if "lg" in p[0] else "stock mlx-vlm MoE block (multi-row pass)")}
        if not prod and a > N - 1:
            e["note"] = ("pipelined: run after the last requested token was chosen; its output is discarded and its "
                         "routing is not part of tokens[]")
        fpasses.append(e)

    ver = {"tokens_equal": {r["name"]: r["tokens"] == toks for r in runs},
           "lp_h16_C_equals_D": runs[2]["lp_h16"] == D["lp_h16"], "lp_positions": len(D["lp_h16"]),
           "hooks_removed": True, "checks": checks, "moe_counters_delta_D": D["moe_counters_delta"],
           "passes_recorded": len(passes)}
    ver["instrumentation_changed_output"] = not (all(ver["tokens_equal"].values()) and ver["lp_h16_C_equals_D"])

    # ---- the document
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    tc = cfg.get("text_config", cfg)
    man_path = os.path.join(REPO, "scripts", "qwen4_manifest.json")
    man = json.load(open(man_path)) if os.path.exists(man_path) else {}
    qz = cfg.get("quantization") or {}
    import mlx_vlm
    NL = int(tc["num_hidden_layers"])
    doc = {
        "format": fingerprint.FORMAT, "format_version": fingerprint.FORMAT_VERSION,
        "schema": fingerprint.SCHEMA_V1,
        "model": {
            "id": "Qwen/Qwen4-35B-A3B",
            "weights": f"{man.get('repo_id')}@{man.get('revision')}" if man else None,
            "local_conversion": "models/qwen4-ext-il (scripts/prepare_qwen4.py; every file verified against "
                                "scripts/qwen4_manifest.json)",
            "manifest_sha256": hashlib.sha256(open(man_path, "rb").read()).hexdigest() if man else None,
            "architecture": {"config_model_type": cfg.get("model_type"), "text_model_type": tc.get("model_type"),
                             "hidden_size": tc.get("hidden_size"),
                             "moe_intermediate_size": tc.get("moe_intermediate_size"),
                             "vocab_size": tc.get("vocab_size")},
            "num_layers": NL, "moe_layers": layers, "num_experts": NE, "top_k": K, "shared_expert": True,
            "norm_topk_prob": tc.get("norm_topk_prob"),
            "routing_rule": "softmax over all num_experts router logits (precise: float32 accumulation, bfloat16 "
                            "output); the top_k experts by probability; their probabilities renormalised to sum to 1 "
                            "(bfloat16). The MoE output is sum_k weight_k * expert_k(x) + sigmoid(shared_gate(x)) * "
                            "shared_expert(x).",
            "quantization": {
                "default": {k: qz[k] for k in ("bits", "group_size", "mode") if k in qz},
                "overrides": [{"bits": b, "group_size": gs, "mode": md, "modules": n}
                              for (b, gs, md), n in sorted(Counter((x.get("bits"), x.get("group_size"), x.get("mode"))
                                                                   for x in qz.values()
                                                                   if isinstance(x, dict)).items(), key=str)],
                "router": "bfloat16 Linear (num_experts x hidden_size), not quantized"},
        },
        "engine": {"name": "fastink", "release": _git("describe", "--tags", "--abbrev=0"),
                   "commit": _git("rev-parse", "HEAD"), "describe": _git("describe", "--tags", "--always", "--dirty"),
                   "repository": "https://github.com/hyperrealist/fastink",
                   "entry": "fastink.logogram.capture: fastink.server_q4 Worker._load's elastic all-resident path and "
                            "fastq4.session.Session.generate, in-process"},
        "capture": {
            "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d"),
            "hardware": {"machine": _sh(["sysctl", "-n", "hw.model"]),
                         "chip": _sh(["sysctl", "-n", "machdep.cpu.brand_string"]),
                         "memory_gib": int(_sh(["sysctl", "-n", "hw.memsize"]) or 0) / 2**30},
            "software": {"python": platform.python_version(), "mlx": mx.__version__,
                         "mlx_vlm": getattr(mlx_vlm, "__version__", None), "numpy": np.__version__,
                         "macos": platform.mac_ver()[0]},
            "runtime": {"start_gear": gear, "env": {k: v for k, v in os.environ.items() if k.startswith(("Q4_", "MLX_"))},
                        "decode_room": server_q4.DECODE_ROOM, "load_s": round(t_loaded - t_start, 2)},
            "instrumentation": "fastink.logogram.capture.RoutingHooks: wrappers around the MoE block call, the engine's "
                               "route_finish, the router Linear and the expert dispatch, installed for run D only and "
                               "removed after it; the engine's files are unchanged",
            "swapouts_before_runs": swap0, "swapouts_after_runs": _swapouts(),
            "process_elapsed_s": round(time.time() - t_start, 1),
        },
        "request": {"messages": msgs, "reasoning_effort": eff, "thinking": "off",
                    "renderer": "fastq4.chat.Chat.render (the server's)", "prompt_text": tok.decode(ids),
                    "prompt_token_ids": [int(x) for x in ids], "prompt_pieces": piece([int(x) for x in ids]),
                    "prompt_tokens": N, "marks": marks, "snapshot_mark": mark, "pins": pins, "starts_in": starts_in,
                    "generation": {"decoding": "greedy (argmax over the full vocabulary), temperature 0",
                                   "max_tokens": max_tokens, "captured_run": "D: plain greedy (MTP head off)",
                                   "server_default_for_this_request": "A: greedy with the MTP head"}},
        "generated": {"count": len(toks), "token_ids": [int(t) for t in toks],
                      "pieces": [t["piece"] for t in tokens], "text": tok.decode(toks)},
        "forward_passes": fpasses,
        "expert_cache": {"mode": "all_resident", "hits": len(toks) * len(layers) * K, "misses": 0,
                         "note": "all routed experts were in memory (start gear R): every selection was a hit"},
        "verification": ver,
        "runs": runs,
        "tokens": tokens,
        "prompt_routing": prompt_routing,
    }
    home = os.path.expanduser("~")
    txt = json.dumps(doc)
    if home and len(home) > 1 and home in txt:
        raise CaptureError("the document would contain the home directory path")
    doc = fingerprint.seal(doc)
    fingerprint.validate(doc, deep=True)
    return doc


def _num_experts_of(calls):
    for d in calls:
        a = d.get("lg") if "lg" in d else d.get("lg_pf")
        if a is not None:
            return a.shape[-1]
    raise CaptureError("no router logits captured")


def _topk_of(calls):
    for d in calls:
        a = d.get("inds") if "inds" in d else d.get("inds_pf")
        if a is not None:
            return a.shape[-1]
    raise CaptureError("no expert ids captured")


def ranked(L):
    """Rank order: weight descending, ties by larger router logit, then smaller expert id."""
    n = len(L["experts"])
    lg = L.get("selected_logits") or [0.0] * n
    order = sorted(range(n), key=lambda j: (-L["weights"][j], -lg[j], L["experts"][j]))
    out = dict(L)
    for k in ("experts", "weights", "selected_logits", "selected_softmax_f64"):
        if k in L:
            out[k] = [L[k][j] for j in order]
    return out


_LAYER_KEYS = ("layer", "experts", "weights", "weights_bf16_bits", "selected_logits", "selected_softmax_f64",
               "router_logits", "router_entropy_nats", "topk_entropy_nats", "moe_in_l2", "moe_out_l2", "source")


def _order_layer(L):
    return {k: L[k] for k in _LAYER_KEYS if k in L}
