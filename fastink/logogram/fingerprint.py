"""The 'fastink-fingerprint' format, version 1: routing of real forward passes as plain JSON.

Model-independent: any mixture-of-experts transformer fits (num_layers, num_experts, top_k), and nothing here knows
about rendering. Standard library only.

Required (what the renderer reads):

    format          "fastink-fingerprint"
    format_version  1
    model           {num_layers, num_experts, top_k, ...}
    tokens[i]       {index, layers: [{layer, experts, weights, ...}, ...], ...}
      experts       top_k expert ids, rank order (rank 1 = largest weight)
      weights       routing weights in the same order (after top-k renormalisation)

Optional per layer: weights_bf16_bits, selected_logits, router_logits (all num_experts), router_entropy_nats,
topk_entropy_nats, moe_in_l2, moe_out_l2, selected_softmax_f64, source. Optional per token: token_id, piece, text,
produced_by_pass, input_position, input_token_id. Everything else in the file (engine, capture, request, generated,
forward_passes, verification, runs, prompt_routing, schema) is documentation and is never read by the renderer.

integrity (written by seal()):
    routing_sha256    over the routing only: model dims and every token's (index, layer, experts, weights). Unchanged
                      by redaction, so a redacted file still proves which computation it came from.
    document_sha256   over the whole document except 'integrity' (canonical JSON). Any edit changes it.
"""
import copy
import hashlib
import json
import math

from . import dmath

FORMAT = "fastink-fingerprint"
FORMAT_VERSION = 1

# Fields that carry what was typed or generated: removed by redact().
TEXT_FIELDS_DOC = ("request", "generated", "prompt_routing")
TEXT_FIELDS_TOKEN = ("token_id", "piece", "text", "input_token_id")
RUN_TEXT_FIELDS = ("tokens",)


# Field descriptions, written into captured documents as 'schema'. Documentation only; never read by the renderer.
SCHEMA_V1 = {
    "format": "always 'fastink-fingerprint'",
    "format_version": "1 (this description)",
    "model": "model identity and routing rule; generic fields: num_layers, moe_layers, num_experts, top_k",
    "engine": "engine name, release, commit, and how the request was run",
    "capture": "date, hardware, software, runtime settings, instrumentation, swap",
    "request": "prompt text, rendered prompt token ids and pieces, chat-template marks, generation settings",
    "generated": "the generated tokens (ids, pieces, text)",
    "forward_passes": "every forward pass of the captured run: positions, rows, which token it produced",
    "tokens": "one entry per generated token, with the routing of every MoE layer in the pass that produced it",
    "prompt_routing": "expert ids and weights at prompt positions 0..N-2 (the prefill); optional context",
    "expert_cache": "where the routed experts lived during the run",
    "verification": "checks that the instrumentation did not change the output, and consistency checks",
    "runs": "every run in the capture process, including the uninstrumented ones",
    "integrity": "sha256 digests of the routing and of the whole document (see fingerprint.seal)",
    "tokens[i]": {
        "index": "0-based index of the generated token",
        "token_id": "the generated token id",
        "piece": "its vocabulary entry (byte-level BPE; 'Ġ' is a leading space, 'Ċ' a newline)",
        "text": "decode([token_id]); a lone piece can be part of a multi-byte character",
        "produced_by_pass": "index into forward_passes: the pass whose output logits chose this token",
        "input_position": "sequence position of the row whose output logits chose this token",
        "input_token_id": "the token at that position (the last prompt token for index 0, else the previous token)",
        "layers": "one entry per MoE layer, model order (input to output)",
    },
    "tokens[i].layers[l]": {
        "layer": "decoder layer index",
        "experts": "the top_k selected expert ids in rank order (rank 1 = largest routing weight; exact ties broken "
                   "by larger router logit, then smaller expert id)",
        "weights": "routing weights in the same order: the engine's bfloat16 values after top-k renormalisation, as "
                   "exact decimals; their sum is close to, not exactly, 1",
        "weights_bf16_bits": "the same weights as raw bfloat16 bit patterns (uint16)",
        "selected_logits": "router logits of the selected experts (bfloat16, before softmax), same order",
        "selected_softmax_f64": "DERIVED: softmax over all num_experts logits in float64, at the selected experts",
        "router_logits": "all num_experts router logits, indexed by expert id (optional; a capture may keep them for "
                         "the first token only)",
        "router_entropy_nats": "DERIVED: Shannon entropy of the float64 softmax over all num_experts logits",
        "topk_entropy_nats": "DERIVED: Shannon entropy of the top_k weights renormalised in float64",
        "moe_in_l2": "L2 norm of the MoE block's input row (the normalised hidden state), float64",
        "moe_out_l2": "L2 norm of the MoE block's output row (routed experts + gated shared expert): what the block "
                      "adds to the residual stream, float64",
        "source": "'engine': read from the engine's own router (single-row passes); 'stock_block': ids read at the "
                  "stock MoE block's expert dispatch, weights recomputed with its ops from the captured logits",
    },
    "prompt_routing[j].layers[l]": "experts, weights and weights_bf16_bits as above, from the prefill passes",
}


# Stored weights vs the float64 renormalised softmax of the stored logits. A bfloat16 engine rounds the softmax output,
# each partial sum of the top-k values (up to k - 1 = 7 roundings) and the division: at most about 9 units of 2^-8
# (relative). Measured on the example capture: at most 3.5 units over 10,240 weights. A different rule (unnormalised
# weights, other logits) is off by 10 % or more.
WEIGHT_REL_TOL = 10 * 2 ** -8


class FingerprintError(ValueError):
    pass


def canonical(obj) -> bytes:
    """Canonical JSON: sorted keys, no whitespace, floats as Python's shortest round-trip repr."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()


def sha256(obj) -> str:
    return hashlib.sha256(canonical(obj)).hexdigest()


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def dump(doc, path):
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------ digests

def routing_core(doc):
    m = doc["model"]
    return {"num_layers": m["num_layers"], "num_experts": m["num_experts"], "top_k": m["top_k"],
            "tokens": [{"index": t["index"],
                        "layers": [[L["layer"], list(L["experts"]), [float(w) for w in L["weights"]]]
                                   for L in t["layers"]]} for t in doc["tokens"]]}


def routing_sha256(doc) -> str:
    return sha256(routing_core(doc))


def document_sha256(doc) -> str:
    return sha256({k: v for k, v in doc.items() if k != "integrity"})


def seal(doc):
    """Return a copy with integrity digests (re)computed."""
    out = {k: v for k, v in doc.items() if k != "integrity"}
    out["integrity"] = {
        "algorithm": "sha256 of canonical JSON (sorted keys, no whitespace, floats as shortest round-trip decimal)",
        "routing_sha256": routing_sha256(out),
        "routing_covers": "model.num_layers, model.num_experts, model.top_k, and tokens[].index, "
                          "tokens[].layers[].layer, .experts, .weights",
        "document_sha256": document_sha256(out),
        "document_covers": "every field except 'integrity'",
    }
    return out


# ------------------------------------------------------------------ redaction

def redact(doc):
    """Copy without what was typed or generated: request, generated text, prompt routing, token ids and pieces, and
    run token lists. Routing, norms, entropies and the model/engine/capture description stay. Resealed."""
    out = copy.deepcopy({k: v for k, v in doc.items() if k not in TEXT_FIELDS_DOC and k != "integrity"})
    for t in out.get("tokens", []):
        for k in TEXT_FIELDS_TOKEN:
            t.pop(k, None)
    for r in out.get("runs", []) or []:
        for k in RUN_TEXT_FIELDS:
            if k in r:
                r[k] = "redacted"
    out["redacted"] = "request text, generated text, token ids and pieces, and prompt-position routing removed"
    return seal(out)


# ------------------------------------------------------------------ validation

def _bf16_to_float(bits):
    import struct
    return struct.unpack(">f", struct.pack(">I", (int(bits) & 0xFFFF) << 16))[0]


def _softmax(xs):
    m = max(xs)
    e = [math.exp(x - m) for x in xs]
    s = sum(e)
    return [x / s for x in e]


def validate(doc, deep=True):
    """Raise FingerprintError on the first problem. Returns a list of the checks that ran.

    Always: format and version, model dims, every token has one entry per layer with top_k distinct in-range experts,
    finite positive weights in non-increasing order summing to about 1, and the integrity digests if present.
    With deep=True, when the optional fields are present: weights equal their bfloat16 bits; experts are the top_k of
    router_logits; weights equal the renormalised softmax of router_logits within bfloat16 rounding (WEIGHT_REL_TOL); selected_logits
    equal router_logits at the selected experts; stored entropies equal the ones recomputed.
    """
    ran = []

    def need(cond, msg):
        if not cond:
            raise FingerprintError(msg)

    need(isinstance(doc, dict) and doc.get("format") == FORMAT, f"not a {FORMAT} document")
    need(doc.get("format_version") == FORMAT_VERSION,
         f"format_version {doc.get('format_version')!r}: this reader knows version {FORMAT_VERSION}")
    m = doc.get("model") or {}
    NL, NE, K = m.get("num_layers"), m.get("num_experts"), m.get("top_k")
    for name, v in (("num_layers", NL), ("num_experts", NE), ("top_k", K)):
        need(isinstance(v, int) and not isinstance(v, bool) and v > 0, f"model.{name} must be a positive integer")
    need(K <= NE, "model.top_k exceeds model.num_experts")
    moe_layers = m.get("moe_layers", list(range(NL)))
    need(all(isinstance(x, int) and 0 <= x < NL for x in moe_layers) and len(set(moe_layers)) == len(moe_layers),
         "model.moe_layers must be distinct layer indices")
    toks = doc.get("tokens")
    need(isinstance(toks, list) and toks, "tokens must be a non-empty list")
    ran.append("structure")
    for t in toks:
        need(isinstance(t.get("index"), int), "token without an integer index")
        Ls = t.get("layers")
        need(isinstance(Ls, list), f"token {t['index']}: layers must be a list")
        need([L.get("layer") for L in Ls] == list(moe_layers),
             f"token {t['index']}: layers must be model.moe_layers in order")
        for L in Ls:
            where = f"token {t['index']} layer {L['layer']}"
            ex, w = L.get("experts"), L.get("weights")
            need(isinstance(ex, list) and len(ex) == K, f"{where}: experts must have top_k entries")
            need(all(isinstance(e, int) and not isinstance(e, bool) and 0 <= e < NE for e in ex),
                 f"{where}: expert id out of range")
            need(len(set(ex)) == K, f"{where}: repeated expert id")
            need(isinstance(w, list) and len(w) == K, f"{where}: weights must have top_k entries")
            need(all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0
                     for x in w), f"{where}: weights must be finite and positive")
            need(all(w[j] >= w[j + 1] for j in range(K - 1)), f"{where}: weights not in rank order")
            need(abs(sum(w) - 1) < 0.02, f"{where}: weights sum to {sum(w):.4f}, not about 1")
            for k in ("router_entropy_nats", "topk_entropy_nats", "moe_in_l2", "moe_out_l2"):
                if k in L:
                    need(isinstance(L[k], (int, float)) and math.isfinite(L[k]) and L[k] >= 0, f"{where}: bad {k}")
            if not deep:
                continue
            if "weights_bf16_bits" in L:
                need([_bf16_to_float(b) for b in L["weights_bf16_bits"]] == [float(x) for x in w],
                     f"{where}: weights differ from weights_bf16_bits")
            lg = L.get("router_logits")
            if lg is not None:
                need(len(lg) == NE, f"{where}: router_logits must have num_experts entries")
                # top-k by probability; bf16 logits can tie at the k-th place, so compare against the threshold
                kth = sorted(lg, reverse=True)[K - 1]
                need(all(lg[e] >= kth for e in ex), f"{where}: an expert outside the top_k of router_logits")
                need(sum(1 for x in lg if x > kth) <= K, f"{where}: experts are not the top_k of router_logits")
                p = _softmax(lg)
                sel = [p[e] for e in ex]
                s = sum(sel)
                for e, x in zip(ex, w):
                    ref = p[e] / s
                    need(abs(x - ref) <= ref * WEIGHT_REL_TOL + 1e-6,
                         f"{where}: weight of expert {e} is {x}, softmax gives {ref:.6f}")
                if "selected_logits" in L:
                    need([float(lg[e]) for e in ex] == [float(x) for x in L["selected_logits"]],
                         f"{where}: selected_logits differ from router_logits")
                if "router_entropy_nats" in L:
                    h = -sum(x * math.log(x) for x in p if x > 0)
                    need(abs(h - L["router_entropy_nats"]) < 1e-9, f"{where}: router_entropy_nats differs")
            if "topk_entropy_nats" in L:
                sw = sum(w)
                h = -sum((x / sw) * math.log(x / sw) for x in w)
                need(abs(h - L["topk_entropy_nats"]) < 1e-9, f"{where}: topk_entropy_nats differs")
    ran.append("routing")
    if deep:
        ran.append("optional-field consistency")
    integ = doc.get("integrity")
    if integ is not None:
        need(integ.get("routing_sha256") == routing_sha256(doc), "integrity.routing_sha256 does not match the routing")
        need(integ.get("document_sha256") == document_sha256(doc), "integrity.document_sha256 does not match")
        ran.append("integrity")
    return ran


# ------------------------------------------------------------------ the renderer's input

def glyph_input(doc, token_index=0):
    """Everything the renderer may read for one token, and nothing else: model dims and that token's routing, entropies
    and norms. Missing optional values are None.

    'seed' is the sha256 of the dimensions and this token's layers, experts and weights only: it keys every random
    choice, so two captures of the same computation draw the same glyph even when a derived float (an entropy summed
    in another order) differs in its last bit. Entropies and norms only move continuous parameters. 'digest' is the
    sha256 of everything else in this dict, for checking a drawing's full input."""
    m = doc["model"]
    tok = next((t for t in doc["tokens"] if t["index"] == token_index), None)
    if tok is None:
        raise FingerprintError(f"no token with index {token_index}")
    NE, K = m["num_experts"], m["top_k"]
    layers = []
    for L in tok["layers"]:
        w = [float(x) for x in L["weights"]]
        # derived values use dmath so the digest (and the drawing) are the same bits on every platform
        hk = L.get("topk_entropy_nats")
        if hk is None:   # math.fsum is correctly rounded on every version; plain sum() changed in Python 3.12
            sw = math.fsum(w)
            hk = -math.fsum((x / sw) * dmath.log(x / sw) for x in w)
        hr = L.get("router_entropy_nats")
        if hr is None and L.get("router_logits") is not None:
            lg = [float(x) for x in L["router_logits"]]
            mx = max(lg)
            e = [dmath.exp(x - mx) for x in lg]
            s = math.fsum(e)
            hr = -math.fsum((x / s) * dmath.log(x / s) for x in e if x > 0)
        layers.append({"layer": L["layer"], "experts": list(L["experts"]), "weights": w,
                       "topk_entropy_nats": float(hk), "router_entropy_nats": None if hr is None else float(hr),
                       "moe_in_l2": L.get("moe_in_l2"), "moe_out_l2": L.get("moe_out_l2")})
    g = {"num_layers": m["num_layers"], "num_experts": NE, "top_k": K, "token_index": token_index, "layers": layers}
    g["digest"] = sha256(g)
    g["seed"] = sha256({"num_layers": m["num_layers"], "num_experts": NE, "top_k": K,
                        "layers": [[L["layer"], L["experts"], L["weights"]] for L in layers]})
    return g
