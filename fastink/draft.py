"""DFlash2 block drafter (incoai/Inkling-2-Mini-DFlash2, models/dflash2) for speculative decoding.

One pass drafts K tokens: the block [anchor, MASK x K] runs through 5 non-causal Qwen3-style layers
with two-tap grouped dynamic convolutions; each layer attends to the block plus a 2048-token window
of context K/V projected from target features (Engine.verify(..., taps=True)). The target's lm_head
gives each draft position's top 16 candidates, and a rank-256 selector walks one path through them.

Semantics follow Ember's CUDA drafter (the reference that reaches ~4.8 tokens per round on code):
block tokens embed with the target's embed_norm; logits are the target lm_head on the drafter's
normed hidden state, no softcap; the selector scores raw logit + edge (selector_softcap_mode
"after_correction" with the cap off). mlx-vlm 0.8.1 skips embed_norm, which drops acceptance to 0.

Projections are MLX quantized matmuls (bits: 8 = affine 8-bit weights, Ember uses Q8_0; 0 = the bf16
checkpoint); everything between them runs in this file's Metal kernels (conv, norms, attention, top-16
and the selector walk): with MLX ops the draft was ~350 small dispatches (HARDWARE.md, "The drafter").
forward_ref / select_ref keep the MLX-op versions as references.
"""
import os

import mlx.core as mx
import numpy as np

from .kern import D
from . import kern as K, kern_t as KT
from fastq4 import paths

WIN = 2048          # sliding window of every drafter layer (context positions before the anchor)
CAP = WIN + 32      # context ring rows
NL, H, KVH, HD = 5, 32, 8, 128
MASK = 200056
TOPK = 16
EPS = 1e-6
# The block's projections at <= 8 rows through q8_mm (below) rather than mx.quantized_matmul. 0 = MLX's.
Q8 = os.environ.get("INK_DRAFT_Q8", "1") != "0"
# q8_mm (nsg, RT, KS) per projection: sweep on the drafter's weights at 8 rows, M1 Max (HARDWARE.md, "Drafter").
Q8_CFG = {"akp": (8, 1, 8), "mkp": (8, 1, 8), "qkv": (4, 2, 2), "o": (8, 1, 8), "gu": (4, 2, 4), "down": (8, 2, 8)}


class _Lin:
    def __init__(self, W, bits, gs=64, cfg=None):
        """cfg: q8_mm's (nsg, RT, KS) for raw calls on <= 8 rows (8-bit, gs 64 only)."""
        assert cfg is None or (bits == 8 and gs == 64)
        self.bits, self.gs, self.cfg = bits, gs, (cfg if Q8 else None)
        if bits:
            self.q = mx.quantize(W, group_size=gs, bits=bits)
        else:
            self.w = W

    def __call__(self, x, raw=False):
        """bf16 product of bf16(x); raw: as bf16 (through q8_mm when cfg is set: forward()), else as f32
        through MLX (forward_ref(), the context rows)."""
        x = x.astype(mx.bfloat16)
        if raw and self.cfg and x.shape[0] <= 8:
            return q8_mm(x, *self.q, *self.cfg)
        if self.bits:
            y = mx.quantized_matmul(x, *self.q, transpose=True, group_size=self.gs, bits=self.bits)
        else:
            y = x @ self.w.T
        return y if raw else y.astype(mx.float32)


def _rms(x, w):
    return mx.fast.rms_norm(x, w, EPS)


def _conv(x, coef, base):
    """Two-tap causal grouped conv along the block: x [B, D], coef [B, 2, 144], base [2, D]."""
    c = mx.repeat(coef, D // 144, axis=-1)
    prev = mx.concatenate([mx.zeros((1, D), x.dtype), x[:-1]])
    return (base[0] + c[:, 0]) * x + (base[1] + c[:, 1]) * prev


# Draft vocabulary (FR-Spec style): the drafter's lm_head and top-16 cover only the SUB most frequent
# token ids of draft_vocab.npy (ids ranked by count over a local code + docs corpus, tools/draft_vocab.py)
# plus the special tokens; drafts never propose other ids. 0 = the whole vocab. HARDWARE.md, "Draft vocab".
SUB = int(os.environ.get("INK_DRAFT_VOCAB", "32768"))
RANK = os.path.join(os.path.dirname(__file__), "draft_vocab.npy")


class Drafter:
    def __init__(self, eng, path=None, bits=8, sub=None):
        path = path or paths.model("dflash2")
        self.eng = eng
        sub = SUB if sub is None else sub
        self.head, self.nv, self.ids = eng.head, eng.vocab, None
        if sub and sub < eng.vocab and os.path.exists(RANK):
            ids = np.unique(np.concatenate([np.load(RANK)[:sub], np.arange(200000, eng.vocab)]))
            ids = ids[ids < eng.vocab]
            self.ids = mx.array(ids.astype(np.int32))
            self.head = tuple(a[self.ids] for a in eng.head)
            self.nv = len(ids)
        w = mx.load(f"{path}/model.safetensors")
        f32 = lambda a: a.astype(mx.float32)
        self.fc = _Lin(w["fc.weight"], bits)
        self.hidden_norm = f32(w["hidden_norm.weight"])
        self.norm = f32(w["norm.weight"])
        self.hproj = _Lin(w["candidate_selector.hidden_projection.weight"], 0)
        self.pcb = w["candidate_selector.predecessor_codebook"]
        self.scb = w["candidate_selector.successor_codebook"]
        self.L = []
        ctx = []
        for i in range(NL):
            g = lambda n: w[f"layers.{i}.{n}"]
            a = "self_attn."
            ctx += [g(a + "k_proj.weight"), g(a + "v_proj.weight")]
            self.L.append({
                "in_ln": f32(g("input_layernorm.weight")), "post_ln": f32(g("post_attention_layernorm.weight")),
                "q_norm": f32(g(a + "q_norm.weight")), "k_norm": f32(g(a + "k_norm.weight")),
                "akp": _Lin(g("attention_conv.kernel_projection.weight"), bits, cfg=Q8_CFG["akp"]),
                "abase": f32(g("attention_conv.base_kernel")),
                "mkp": _Lin(g("mlp_conv.kernel_projection.weight"), bits, cfg=Q8_CFG["mkp"]),
                "mbase": f32(g("mlp_conv.base_kernel")),
                "qkv": _Lin(mx.concatenate([g(a + "q_proj.weight"), g(a + "k_proj.weight"),
                                            g(a + "v_proj.weight")]), bits, cfg=Q8_CFG["qkv"]),
                "o": _Lin(g(a + "o_proj.weight"), bits, cfg=Q8_CFG["o"]),
                "gu": _Lin(mx.concatenate([g("mlp.gate_proj.weight"), g("mlp.up_proj.weight")]), bits, cfg=Q8_CFG["gu"]),
                "down": _Lin(g("mlp.down_proj.weight"), bits, cfg=Q8_CFG["down"]),
            })
        self.ctxkv = _Lin(mx.concatenate(ctx), bits)   # every layer's k | v over the context rows
        self.knorm_all = mx.stack([L["k_norm"] for L in self.L])[:, None, None, :]   # [NL, 1, 1, HD]
        mx.eval(self.__dict__)
        self.reset()

    def reset(self):
        self.kr = [mx.zeros((CAP, KVH, HD), mx.float16) for _ in range(NL)]
        self.vr = [mx.zeros((CAP, KVH, HD), mx.float16) for _ in range(NL)]
        self.rpos = mx.full((CAP,), -1, mx.int32)

    def add_context(self, taps, start):
        """taps [rows, 4D]: target features of the tokens at positions start .. start + rows - 1
        (start: int or int32 device scalar). Rows past the accepted ones may be written too: their
        positions are >= the next anchor's, so draft() masks them until real rows overwrite them."""
        rows = taps.shape[0]
        if rows > WIN:
            taps, start, rows = taps[rows - WIN:], start + rows - WIN, WIN
        k, v = self._ctx_kv(taps, start)
        pos = start + mx.arange(rows, dtype=mx.int32)
        slots = pos % CAP
        for l in range(NL):
            self.kr[l][slots] = k[l]
            self.vr[l][slots] = v[l]
        self.rpos[slots] = pos

    def _ctx_kv(self, taps, start):
        rows = taps.shape[0]
        h = _rms(self.fc(taps), self.hidden_norm)
        kv = self.ctxkv(h).reshape(rows, NL, 2, KVH, HD)
        k = mx.fast.rms_norm(kv[:, :, 0], None, EPS) * self.knorm_all.reshape(1, NL, 1, HD)
        k = mx.fast.rope(k.transpose(1, 2, 0, 3), HD, traditional=False, base=10000.0, scale=1.0, offset=start)
        k = k.transpose(0, 2, 1, 3).astype(mx.float16)          # [NL, rows, KVH, HD]
        v = kv[:, :, 1].transpose(1, 0, 2, 3).astype(mx.float16)
        return k, v

    def draft(self, anchor, P, K_, conf=False):
        """anchor: int32 (1,) token at position P (int or int32 device scalar; its features are not in
        the context yet). Returns int32 (K_,) draft tokens for positions P + 1 .. P + K_ (conf: and
        f32 (K_,) confidences, see top16_walk)."""
        anchor = anchor.astype(mx.int32)
        h = self.forward(anchor, P, K_)
        logits = KT.qmv_mma2(h, *self.head, K_, epi=0, **KT.HEAD_CFG)
        return self.select(h, logits, anchor, conf)

    def forward(self, anchor, P, K_):
        """The block's final normed hidden states at the K_ draft positions, [K_, D] (bf16 values)."""
        toks = mx.concatenate([anchor.astype(mx.int32), mx.full((K_,), MASK, mx.int32)])
        x = KT.embed_t(toks, *self.eng.emb)                      # embed_norm(embed_tokens)
        Pa = (P if isinstance(P, mx.array) else mx.array(P)).astype(mx.int32).reshape(1)
        nf, nb = rms_rows(x, self.L[0]["in_ln"])
        for l, L in enumerate(self.L):
            coef = L["akp"](nb, raw=True)
            qkv = L["qkv"](conv_rows(nf, coef, L["abase"]), raw=True)
            o = attend(qkv, L["q_norm"], L["k_norm"], self.kr[l], self.vr[l], self.rpos, Pa)
            x, nf, nb = conv_res_rms(x, L["o"](o, raw=True), coef, L["abase"], L["post_ln"])
            coef = L["mkp"](nb, raw=True)
            gu = L["gu"](conv_rows(nf, coef, L["mbase"]), raw=True)
            wn = self.L[l + 1]["in_ln"] if l + 1 < NL else self.norm
            x, nf, nb = conv_res_rms(x, L["down"](silu_mul(gu), raw=True), coef, L["mbase"], wn)
        return nb[1:].astype(mx.float32)

    def forward_ref(self, anchor, P, K_):
        """forward() in MLX ops."""
        eng, kr, vr, rpos = self.eng, self.kr, self.vr, self.rpos
        B = K_ + 1
        toks = mx.concatenate([anchor.astype(mx.int32), mx.full((K_,), MASK, mx.int32)])
        x = KT.embed_t(toks, *eng.emb)
        valid = (rpos >= mx.maximum(P - WIN, 0)) & (rpos < P)
        mask = mx.concatenate([valid, mx.ones((B,), mx.bool_)])[None, None, None, :]
        for l, L in enumerate(self.L):
            n = _rms(x, L["in_ln"])
            coef = L["akp"](n).reshape(B, 2, 2, 144)
            c = _conv(n, coef[:, 0], L["abase"][0])
            qkv = L["qkv"](c)
            q = _rms(qkv[:, :H * HD].reshape(B, H, HD), L["q_norm"])
            k = _rms(qkv[:, H * HD:(H + KVH) * HD].reshape(B, KVH, HD), L["k_norm"])
            v = qkv[:, (H + KVH) * HD:].reshape(B, KVH, HD)
            q = mx.fast.rope(q.transpose(1, 0, 2)[None], HD, traditional=False, base=10000.0, scale=1.0, offset=P)
            k = mx.fast.rope(k.transpose(1, 0, 2)[None], HD, traditional=False, base=10000.0, scale=1.0, offset=P)
            keys = mx.concatenate([kr[l].transpose(1, 0, 2)[None], k.astype(mx.float16)], axis=2)
            vals = mx.concatenate([vr[l].transpose(1, 0, 2)[None],
                                   v.transpose(1, 0, 2)[None].astype(mx.float16)], axis=2)
            o = mx.fast.scaled_dot_product_attention(q.astype(mx.float16), keys, vals, scale=HD ** -0.5, mask=mask)
            o = o[0].transpose(1, 0, 2).reshape(B, H * HD).astype(mx.float32)
            x = x + _conv(L["o"](o), coef[:, 1], L["abase"][1])
            n = _rms(x, L["post_ln"])
            coef = L["mkp"](n).reshape(B, 2, 2, 144)
            c = _conv(n, coef[:, 0], L["mbase"][0])
            gu = L["gu"](c)
            g, u = gu[:, :gu.shape[1] // 2], gu[:, gu.shape[1] // 2:]
            x = x + _conv(L["down"](nn_silu(g) * u), coef[:, 1], L["mbase"][1])
        return _rms(x[1:], self.norm).astype(mx.bfloat16).astype(mx.float32)

    def select(self, h, logits, anchor, conf=False):
        """Greedy selector walk: at each position pick the candidate maximizing logit + edge(prev).
        logits [K, NH]: the head's output (self.head: columns = self.ids when set), columns past nv ignored."""
        d, c = top16_walk(logits, self.nv, self.hproj(h), self.pcb, self.scb, anchor, self.ids)
        return (d, c) if conf else d

    def select_ref(self, h, logits, anchor):
        """select() in MLX ops (logits [K, vocab])."""
        cand = mx.argpartition(-logits, TOPK - 1, axis=-1)[:, :TOPK]        # [K, 16]
        unary = mx.take_along_axis(logits, cand, axis=-1)
        hp = self.hproj(h)                                                  # [K, 256]
        succ = self.scb[cand].astype(mx.float32)                            # [K, 16, 256]
        prev = anchor.reshape(1).astype(mx.int32)
        out = []
        for s in range(h.shape[0]):
            e = (self.pcb[prev].astype(mx.float32) * hp[s]) @ succ[s].T     # [1, 16]
            j = mx.argmax(unary[s] + e[0])
            prev = cand[s][j].reshape(1)
            out.append(prev)
        return mx.concatenate(out)


def nn_silu(x):
    return x * mx.sigmoid(x)


# ---- top-16 + selector walk as two kernels (MLX argpartition over the 201k vocab: ~1.5-3 ms at 7 rows;
# the walk: ~35 small ops). Pass 1: one simdgroup per CH logits of a row keeps its top 16 (16 rounds of
# simd_max; the winning lane rescans its 64 values). Pass 2 (one threadgroup): row r's simdgroup merges the
# NC * 16 survivors the same way, then the walk scores each position's 16 candidates (one simdgroup per
# candidate: pcb[prev] . hp[s] . scb[cand]) and keeps the best.
CH = 2048
CH_SUB = 1024       # vocab subsets (<= 64k columns): more chunks, the walk's merge stays small (0.077 -> 0.052 ms)
TOP16_SRC = r"""
    constexpr int E = CH / 32, NC = (V + CH - 1) / CH;
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    int c = threadgroup_position_in_grid.x * 8 + sg, r = threadgroup_position_in_grid.y;
    if (c >= NC) return;
    const device float* src = lg + (size_t)r * NH + c * CH + lane;
    const int lim = V - c * CH;
    float v[E];
    #pragma unroll
    for (int i = 0; i < E; ++i) v[i] = (i * 32 + (int)lane < lim) ? src[i * 32] : -INFINITY;
    float best = -INFINITY; int bi = 0;
    #pragma unroll
    for (int i = 0; i < E; ++i) if (v[i] > best) { best = v[i]; bi = i; }
    const size_t o = ((size_t)r * NC + c) * 16;
    for (int k = 0; k < 16; ++k) {
        float m = simd_max(best);
        int mine = c * CH + bi * 32 + (int)lane;
        int idx = simd_min(best == m ? mine : INT_MAX);      // ties: the lowest token id
        if (lane == 0) { ov[o + k] = m; oi[o + k] = idx; }
        if (mine == idx) {
            best = -INFINITY;
            int nb = 0;
            #pragma unroll
            for (int i = 0; i < E; ++i) {
                if (i == bi) v[i] = -INFINITY;
                if (v[i] > best) { best = v[i]; nb = i; }
            }
            bi = nb;
        }
    }
"""
WALK_SRC = r"""
    constexpr int NC = (V + CH - 1) / CH, M = NC * 16, E = (M + 31) / 32;
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    threadgroup float tv[R][16];
    threadgroup int ti[R][16];
    threadgroup float sc[16];
    threadgroup int tprev;
    if ((int)sg < R) {
        const device float* sv = cv + (size_t)sg * M;
        const device int* si = ci + (size_t)sg * M;
        float v[E];
        #pragma unroll
        for (int i = 0; i < E; ++i) v[i] = (i * 32 + (int)lane < M) ? sv[i * 32 + lane] : -INFINITY;
        float best = -INFINITY; int bi = 0;
        #pragma unroll
        for (int i = 0; i < E; ++i) if (v[i] > best) { best = v[i]; bi = i; }
        for (int k = 0; k < 16; ++k) {
            float m = simd_max(best);
            int mine = si[min(bi * 32 + (int)lane, M - 1)];
            int idx = simd_min(best == m ? mine : INT_MAX);  // equal values sit in id order per lane
            if (lane == 0) { tv[sg][k] = m; ti[sg][k] = SUBV ? ids[clamp(idx, 0, V - 1)] : clamp(idx, 0, V - 1); }
            if (mine == idx && best == m) {
                best = -INFINITY;
                int nb = 0;
                #pragma unroll
                for (int i = 0; i < E; ++i) {
                    if (i == bi) v[i] = -INFINITY;
                    if (v[i] > best) { best = v[i]; nb = i; }
                }
                bi = nb;
            }
        }
    }
    if (thread_index_in_threadgroup == 0) tprev = anchor[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int s = 0; s < R; ++s) {
        const int prev = tprev;
        const int cj = ti[s][sg];
        const device bfloat16_t* pp = pcb + (size_t)prev * DS + lane * (DS / 32);
        const device bfloat16_t* qq = scb + (size_t)cj * DS + lane * (DS / 32);
        const device float* hh = hp + s * DS + lane * (DS / 32);
        float a = 0.f;
        #pragma unroll
        for (int i = 0; i < DS / 32; ++i) a += float(pp[i]) * hh[i] * float(qq[i]);
        a = simd_sum(a);
        if (lane == 0) sc[sg] = tv[s][sg] + a;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (thread_index_in_threadgroup == 0) {
            int bj = 0; float bv = sc[0];
            for (int j = 1; j < 16; ++j) if (sc[j] > bv) { bv = sc[j]; bj = j; }
            tprev = ti[s][bj];
            out[s] = ti[s][bj];
            // confidence: -ln(1 - q), q = the pick's softmax share of the 16 scores (spec.py dynamic K)
            float z = 0.f;
            for (int j = 0; j < 16; ++j) z += j == bj ? 0.f : metal::precise::exp(sc[j] - bv);
            conf[s] = z > 0.f ? metal::precise::log(1.f + z) - metal::precise::log(z) : INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""


def top16_walk(logits, vocab, hp, pcb, scb, anchor, ids=None):
    """logits [R, NH] f32 (columns >= vocab ignored), hp [R, 256] f32 -> int32 [R] (Drafter.select_ref),
    f32 [R] confidence of each pick: -ln(1 - q), q its softmax share of the 16 candidates' scores.
    ids: int32 [vocab], increasing: column j is token ids[j] (a draft vocab subset; ties still go to the
    lowest token id)."""
    R, NH = logits.shape
    ch = CH_SUB if vocab <= 65536 else CH
    nc = (vocab + ch - 1) // ch
    k1 = KT.tkernel("dr_top16", ["lg"], ["ov", "oi"], TOP16_SRC)
    ov, oi = k1(inputs=[logits], template=[("V", vocab), ("NH", NH), ("CH", ch)],
                grid=((nc + 7) // 8 * 256, R, 1), threadgroup=(256, 1, 1),
                output_shapes=[(R * nc * 16,), (R * nc * 16,)], output_dtypes=[mx.float32, mx.int32])
    k2 = KT.tkernel("dr_walk", ["cv", "ci", "hp", "pcb", "scb", "anchor", "ids"], ["out", "conf"], WALK_SRC)
    return k2(inputs=[ov, oi, hp, pcb, scb, anchor.reshape(1).astype(mx.int32),
                      ids if ids is not None else anchor.reshape(1).astype(mx.int32)],
              template=[("V", vocab), ("CH", ch), ("R", R), ("DS", hp.shape[1]), ("SUBV", ids is not None)],
              grid=(512, 1, 1), threadgroup=(512, 1, 1), output_shapes=[(R,), (R,)],
              output_dtypes=[mx.int32, mx.float32])


# ---- attention of the block's B rows (32 heads, GQA 4:1) over the context ring (slots whose position is in
# [P - WIN, P)) + the block itself, three kernels per layer (was ~15 MLX ops incl. two 4 MB ring copies):
# prep (q / k RMS norm + rope, below), the MMA pass over key splits, and a merge of the splits (ATT2_SRC).
# In ATT_PRE lane l holds dims 4l..4l+3 of a head (rope partner: lane l ^ 16).
ATT_PRE = r"""
    constexpr int W = (H + 2 * KVH) * HD;
    uint lane = thread_index_in_simdgroup;
    const int d0 = lane * 4;
    float4 fr;
    #pragma unroll
    for (int i = 0; i < 4; ++i) fr[i] = exp2(-(float)((d0 + i) % (HD / 2)) * (2.f / HD) * log2(10000.f));
    auto norm_rope = [&](float4 x, const device float* w, int p) {
        float ss = simd_sum(dot(x, x));
        x = x * metal::precise::rsqrt(ss / HD + 1e-6f) * float4(w[d0], w[d0 + 1], w[d0 + 2], w[d0 + 3]);
        float4 y = simd_shuffle_xor(x, 16);
        float4 out;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float a = (float)p * fr[i];
            float c = metal::precise::cos(a), s = metal::precise::sin(a);
            out[i] = (d0 < HD / 2) ? x[i] * c - y[i] * s : x[i] * c + y[i] * s;
        }
        return out;
    };
"""
ATT2_SRC = r"""
    uint lane = thread_index_in_simdgroup;
    const int r = thread_position_in_grid.x / 32;      // t * H + h
    if (r >= B * H) return;
    const int d0 = lane * 4;
    float M = -INFINITY;
    for (int s = 0; s < S; ++s) M = max(M, ml[(s * B * H + r) * 2]);
    float den = 0.f;
    float4 num = 0.f;
    for (int s = 0; s < S; ++s) {
        float e = exp(ml[(s * B * H + r) * 2] - M);
        den += e * ml[(s * B * H + r) * 2 + 1];
        num += e * *(const device float4*)(part + (size_t)(s * B * H + r) * HD + d0);
    }
    st4(o + (size_t)r * HD + d0, num / den);
"""
# ---- the layers' elementwise steps as one kernel each (were ~10 MLX ops per conv): the two-tap grouped
# conv (coef [B, 2 (attn | mlp-out), 2 taps, 144 groups of 16 channels]), conv + residual + the next RMS
# norm (f32 for the conv, bf16 for the linear), and silu(g) * u. Linears take and give bf16 (no casts).
DR_HDR = r"""
inline float4 ld4(const device float* p) { return *(const device float4*)p; }
inline float4 ld4(const device bfloat16_t* p) { return float4(*(const device vec<bfloat16_t, 4>*)p); }
inline void st4(device float* p, float4 v) { *(device float4*)p = v; }
inline void st4(device bfloat16_t* p, float4 v) { *(device vec<bfloat16_t, 4>*)p = vec<bfloat16_t, 4>(v); }
"""
_kcache = {}


def _kern(name, inputs, outputs, source):
    if name not in _kcache:
        _kcache[name] = mx.fast.metal_kernel(name=name, input_names=inputs, output_names=outputs,
                                             source=source, header=K.HEADER + KT.HDR_T + DR_HDR)
    return _kcache[name]


CONV_SRC = r"""
    const int d4 = thread_position_in_grid.x, b = thread_position_in_grid.y;
    if (d4 >= D / 4) return;
    const int d = d4 * 4, gi = b * 576 + d / 16;            // taps of the block's first conv: coef[b, 0, :]
    float4 w0 = ld4(base + d) + float(coef[gi]);
    float4 w1 = ld4(base + D + d) + float(coef[gi + 144]);
    float4 xp = b > 0 ? ld4(n + (b - 1) * D + d) : float4(0.f);
    st4(out + b * D + d, w0 * ld4(n + b * D + d) + w1 * xp);
"""

NORM_SRC = r"""
    constexpr int D4 = D / 4, PER = (D4 + TG - 1) / TG;
    const int b = threadgroup_position_in_grid.y;
    const int tid = thread_index_in_threadgroup;
    float4 xv[PER];
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int d = (tid + i * TG) * 4;
        float4 v = 0.f;
        if (d < D) {
            v = ld4(x + b * D + d);
            %s
        }
        xv[i] = v;
        ss += dot(v, v);
    }
    threadgroup float red[TG / 32];
    ss = simd_sum(ss);
    if (thread_index_in_simdgroup == 0) red[simdgroup_index_in_threadgroup] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.f;
    #pragma unroll
    for (int i = 0; i < TG / 32; ++i) tot += red[i];
    const float r = metal::precise::rsqrt(tot / D + 1e-6f);
    #pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int d = (tid + i * TG) * 4;
        if (d < D) {
            float4 nv = xv[i] * r * ld4(w + d);
            st4(nf + b * D + d, nv);
            st4(nb + b * D + d, nv);
        }
    }
"""
_CRES = r"""const int gi = b * 576 + 288 + d / 16;    // the block's second conv: coef[b, 1, :]
            float4 w0 = ld4(base + 2 * D + d) + float(coef[gi]);
            float4 w1 = ld4(base + 3 * D + d) + float(coef[gi + 144]);
            float4 yp = b > 0 ? ld4(y + (b - 1) * D + d) : float4(0.f);
            v += w0 * ld4(y + b * D + d) + w1 * yp;
            st4(xo + b * D + d, v);"""
RMS_SRC, CRES_SRC = NORM_SRC % "", NORM_SRC % _CRES

SILU_SRC = r"""
    const int i = thread_position_in_grid.x * 4, b = thread_position_in_grid.y;
    if (i >= I) return;
    float4 g = ld4(gu + b * 2 * I + i), u = ld4(gu + b * 2 * I + I + i);
    float4 y = 1.f / (1.f + exp(-abs(g)));                 // mx.sigmoid
    st4(out + b * I + i, g * select(y, 1.f - y, g < 0.f) * u);
"""
_NTG = 192


def conv_rows(n, coef, base):
    """The block's first conv: n [B, D] f32, coef [B, 576] bf16, base [2, 2, D] f32 -> bf16 [B, D]."""
    B, D_ = n.shape
    k = _kern("dr_conv", ["n", "coef", "base"], ["out"], CONV_SRC)
    return k(inputs=[n, coef, base], template=[("D", D_)], grid=(D_ // 4, B, 1), threadgroup=(D_ // 4, 1, 1),
             output_shapes=[(B, D_)], output_dtypes=[mx.bfloat16])[0]


def rms_rows(x, w):
    """RMS norm of x [B, D] -> (f32, bf16)."""
    B, D_ = x.shape
    k = _kern("dr_rms", ["x", "w"], ["nf", "nb"], RMS_SRC)
    return k(inputs=[x, w], template=[("D", D_), ("TG", _NTG)], grid=(_NTG, B, 1), threadgroup=(_NTG, 1, 1),
             output_shapes=[(B, D_), (B, D_)], output_dtypes=[mx.float32, mx.bfloat16])


def conv_res_rms(x, y, coef, base, w):
    """x + second conv of y (bf16 [B, D]), and its RMS norm with w -> (x f32, n f32, n bf16)."""
    B, D_ = x.shape
    k = _kern("dr_cres", ["x", "y", "coef", "base", "w"], ["xo", "nf", "nb"], CRES_SRC)
    return k(inputs=[x, y, coef, base, w], template=[("D", D_), ("TG", _NTG)], grid=(_NTG, B, 1),
             threadgroup=(_NTG, 1, 1), output_shapes=[(B, D_)] * 3,
             output_dtypes=[mx.float32, mx.float32, mx.bfloat16])


def silu_mul(gu):
    """gu bf16 [B, 2I] (gate | up) -> bf16 silu(gate) * up [B, I]."""
    B, I2 = gu.shape
    k = _kern("dr_silu", ["gu"], ["out"], SILU_SRC)
    return k(inputs=[gu], template=[("I", I2 // 2)], grid=(I2 // 8, B, 1), threadgroup=(min(256, I2 // 8), 1, 1),
             output_shapes=[(B, I2 // 2)], output_dtypes=[mx.bfloat16])[0]


# ---- 8-bit projections at <= 8 rows (the block's 30 per draft): one simdgroup MMA per 8 weight rows x 8
# tokens x 8 k, kern_t.QMV_MMA2's design with MLX's 8-bit affine layout (w uint32 [N, DIN / 4], bf16
# scales / biases per 64 k). Inside a 64-group the MMA's k order is permuted: step i, fragment column
# j = 2c + o <-> k = 16c + 4(i >> 1) + (i & 1) + 2o, so a lane's 16 bytes of a row hold all 8 steps and
# step i's two codes are bytes (i & 1) and (i & 1) + 2 of word i >> 1: one mask turns them into half2
# (1024 + q, exact), and the lane's x values are 4 bf16 pairs. Per group: acc += s * (q . x) + b * sum(x);
# KS simdgroups split the groups and reduce in threadgroup memory. M1 Max, 8 rows: 1.9 vs 2.24 ms for the
# 30 (HARDWARE.md, "Drafter"); matches mx.quantized_matmul up to f32 summation order.
Q8_SRC = r"""
    constexpr int NG = DIN / 64, NW = DIN / 4, NT = (N + 7) / 8;
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const short qid = lane / 4;
    const short fm = (qid & 4) + ((lane / 2) % 4);          // the lane's weight row in the tile (A's row)
    const short fn = (qid & 2) * 2 + (lane % 2) * 2;        // its two tokens fn, fn + 1 (B's columns)
    const int rg = sg / KS, ks = sg % KS;
    const int tile0 = (threadgroup_position_in_grid.x * (NSG / KS) + rg) * RT;
    const int ta = min((int)fn, TT - 1), tb = min((int)fn + 1, TT - 1);
    simdgroup_float8x8 acc[RT];
    const device uint4* wrow[RT];
    const device bfloat16_t* srow[RT];
    const device bfloat16_t* brow[RT];
    #pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
        acc[rt] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
        int row = min((tile0 + rt) * 8 + fm, N - 1);
        wrow[rt] = (const device uint4*)(w + (size_t)row * NW) + fn / 2;
        srow[rt] = scales + (size_t)row * NG;
        brow[rt] = biases + (size_t)row * NG;
    }
    const int xoff = 16 * (fm >> 1) + 2 * (fm & 1);         // the lane's k (B's rows): xoff + 4p + {0, 1}
    const device uint* xa_ = (const device uint*)(x + ta * DIN + xoff);
    const device uint* xb_ = (const device uint*)(x + tb * DIN + xoff);
    const half2 mg = half2(1024.h, 1024.h);
    if (tile0 < NT) {
        for (int g = ks; g < NG; g += KS) {
            uint4 wv[RT];
            float sc[RT], bi[RT];
            #pragma unroll
            for (int rt = 0; rt < RT; ++rt) {
                wv[rt] = wrow[rt][g * 4];
                sc[rt] = float(srow[rt][g]);
                bi[rt] = float(brow[rt][g]);
            }
            float xa[8], xb[8];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint ua = xa_[g * 32 + 2 * p], ub = xb_[g * 32 + 2 * p];
                xa[2 * p] = as_type<float>(ua << 16); xa[2 * p + 1] = as_type<float>(ua & 0xffff0000u);
                xb[2 * p] = as_type<float>(ub << 16); xb[2 * p + 1] = as_type<float>(ub & 0xffff0000u);
            }
            float sa = 0.f, sb = 0.f;                         // sum of x over the group, per token
            #pragma unroll
            for (int i = 0; i < 8; ++i) { sa += xa[i]; sb += xb[i]; }
            sa += simd_shuffle_xor(sa, 2); sb += simd_shuffle_xor(sb, 2);
            sa += simd_shuffle_xor(sa, 4); sb += simd_shuffle_xor(sb, 4);
            sa += simd_shuffle_xor(sa, 16); sb += simd_shuffle_xor(sb, 16);
            #pragma unroll
            for (int rt = 0; rt < RT; ++rt) {
                simdgroup_float8x8 cg = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    simdgroup_float8x8 B;
                    simdgroup_half8x8 A;
                    B.thread_elements()[0] = xa[i];
                    B.thread_elements()[1] = xb[i];
                    half2 q = as_type<half2>(((wv[rt][i >> 1] >> (8 * (i & 1))) & 0x00FF00FFu) | 0x64006400u) - mg;
                    A.thread_elements()[0] = q.x;
                    A.thread_elements()[1] = q.y;
                    simdgroup_multiply_accumulate(cg, A, B, cg);
                }
                acc[rt].thread_elements()[0] += sc[rt] * cg.thread_elements()[0] + bi[rt] * sa;
                acc[rt].thread_elements()[1] += sc[rt] * cg.thread_elements()[1] + bi[rt] * sb;
            }
        }
    }
    threadgroup float red[NSG][RT][64];
    #pragma unroll
    for (int rt = 0; rt < RT; ++rt) simdgroup_store(acc[rt], &red[sg][rt][0], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks != 0 || (int)lane >= 8 * RT) return;
    const int rt = lane / 8, ri = lane % 8, row = (tile0 + rt) * 8 + ri;
    if (tile0 + rt >= NT || row >= N) return;
    #pragma unroll
    for (int t = 0; t < TT; ++t) {
        float a = 0.f;
        for (int q = 0; q < KS; ++q) a += red[rg * KS + q][rt][ri * 8 + t];
        out[t * N + row] = bfloat16_t(a);
    }
"""


def q8_mm(x, w, scales, biases, nsg, RT, KS):
    """x bf16 [TT <= 8, DIN] times mx.quantize(W, 64, 8) of W [N, DIN], transposed -> bf16 [TT, N]."""
    tt, din = x.shape
    N = w.shape[0]
    k = KT.tkernel("dr_q8mm", ["x", "w", "scales", "biases"], ["out"], Q8_SRC)
    tgs = ((N + 7) // 8 + nsg // KS * RT - 1) // (nsg // KS * RT)
    return k(inputs=[x, w, scales, biases], template=[("DIN", din), ("N", N), ("NSG", nsg), ("RT", RT), ("KS", KS),
                                                      ("TT", tt)],
             grid=(tgs * nsg * 32, 1, 1), threadgroup=(nsg * 32, 1, 1),
             output_shapes=[(tt, N)], output_dtypes=[mx.bfloat16])[0]


# ---- the MMA pass (kern_t.ATTN_TQ_SRC's fragment layout, fp16 keys): the prep kernel norms and ropes q
# (pre-scaled, f16-rounded like the MLX path) and the block's own k / v; then one threadgroup per (key
# split, kv head) runs the kv head's G * B query rows (row q = t * G + i), 8 per simdgroup, against each
# 32-key tile of the ring, so a tile is read once per simdgroup rather than once per row (M1 Max, B = 8:
# 0.125 ms vs 0.23 for a lane-per-key kernel and 0.53 for MLX SDPA + ring concat). The last split also
# takes the B block keys (non-causal).
ATTP_SRC = ATT_PRE + r"""
    const int v = thread_position_in_grid.x / 32, t = thread_position_in_grid.y;   // vector: q heads, k heads
    if (v >= H + KVH) return;
    const int P = pctl[0];
    if (v < H) {
        float4 q = norm_rope(ld4(qkv + t * W + v * HD + d0), qn, P + t);
        *(device float4*)(qb + (t * H + v) * HD + d0) = float4(half4(q)) * (1.f / sqrt((float)HD));
    } else {
        const int g = v - H;
        float4 k = norm_rope(ld4(qkv + t * W + H * HD + g * HD + d0), kn, P + t);
        *(device half4*)(kvb + (t * KVH + g) * HD + d0) = half4(k);
        *(device half4*)(kvb + ((B + t) * KVH + g) * HD + d0) = half4(ld4(qkv + t * W + (H + KVH) * HD + g * HD + d0));
    }
"""
ATTQ_SRC = r"""
    constexpr int G = H / KVH, KS = KVH * HD;
    uint lane = thread_index_in_simdgroup;
    const int qt = simdgroup_index_in_threadgroup;
    const int s = threadgroup_position_in_grid.x, g = threadgroup_position_in_grid.y;
    const short qid = lane / 4;
    const short fm = (qid & 4) + ((lane / 2) % 4);
    const short fn = (qid & 2) * 2 + (lane % 2) * 2;
    const int P = pctl[0], lo = max(P - WIN, 0);
    const int qi = qt * 8 + fm;
    const bool qv = qi < G * B;
    const int t = qv ? qi / G : 0, hh = g * G + qi % G;
    const device float* qrow = qb + (t * H + hh) * HD;
    float2 qa[16];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) qa[dt] = qv ? float2(qrow[fn * 16 + dt], qrow[(fn + 1) * 16 + dt]) : float2(0.f);
    float m = -1e30f, l = 0.f;
    float2 O[16];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) O[dt] = 0.f;

// one tile of up to 32 keys: key j (B0 <= j < NK) at KB + j * KS; OK(kk): key B0 + kk is visible
#define ATT_TILE(KB, VB, B0, NK, OK)                                                                   \
    {                                                                                                  \
        simdgroup_float8x8 C[4];                                                                       \
        _Pragma("unroll") for (int kt = 0; kt < 4; ++kt) {                                             \
            C[kt] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);                                    \
            if ((B0) + 8 * kt >= (NK)) continue;                                                       \
            const device half4* k0 = (const device half4*)((KB) + (size_t)min((B0) + 8 * kt + fn, (NK) - 1) * KS + 16 * fm);     \
            const device half4* k1 = (const device half4*)((KB) + (size_t)min((B0) + 8 * kt + fn + 1, (NK) - 1) * KS + 16 * fm); \
            _Pragma("unroll") for (int d4 = 0; d4 < 4; ++d4) {                                         \
                const half4 a0 = k0[d4], a1 = k1[d4];                                                  \
                _Pragma("unroll") for (int i = 0; i < 4; ++i) {                                        \
                    simdgroup_float8x8 A;                                                              \
                    A.thread_elements()[0] = qa[4 * d4 + i].x;                                         \
                    A.thread_elements()[1] = qa[4 * d4 + i].y;                                         \
                    simdgroup_half8x8 Bm;                                                              \
                    Bm.thread_elements()[0] = a0[i];                                                   \
                    Bm.thread_elements()[1] = a1[i];                                                   \
                    simdgroup_multiply_accumulate(C[kt], A, Bm, C[kt]);                                \
                }                                                                                      \
            }                                                                                          \
        }                                                                                              \
        float2 Sc[4];                                                                                   \
        float bm = -1e30f;                                                                             \
        _Pragma("unroll") for (int kt = 0; kt < 4; ++kt)                                               \
            _Pragma("unroll") for (int e = 0; e < 2; ++e) {                                            \
                const int kk = 8 * kt + fn + e;                                                        \
                const bool ok = (B0) + kk < (NK) && (OK);                                              \
                Sc[kt][e] = ok ? C[kt].thread_elements()[e] : -1e30f;                                   \
                bm = max(bm, Sc[kt][e]);                                                                \
            }                                                                                          \
        bm = max(bm, simd_shuffle_xor(bm, (ushort)1));                                                 \
        bm = max(bm, simd_shuffle_xor(bm, (ushort)8));                                                 \
        const float mn = max(m, bm);                                                                   \
        const float f = exp(m - mn);                                                                   \
        float es = 0.f;                                                                                \
        _Pragma("unroll") for (int kt = 0; kt < 4; ++kt)                                               \
            _Pragma("unroll") for (int e = 0; e < 2; ++e) {                                            \
                const float pe = Sc[kt][e] > -1e29f ? exp(Sc[kt][e] - mn) : 0.f;                         \
                Sc[kt][e] = pe;                                                                         \
                es += pe;                                                                              \
            }                                                                                          \
        es += simd_shuffle_xor(es, (ushort)1);                                                         \
        es += simd_shuffle_xor(es, (ushort)8);                                                         \
        l = l * f + es;                                                                                \
        m = mn;                                                                                        \
        _Pragma("unroll") for (int dt = 0; dt < 16; ++dt) O[dt] *= f;                                  \
        _Pragma("unroll") for (int kt = 0; kt < 4; ++kt) {                                             \
            if ((B0) + 8 * kt >= (NK)) continue;                                                       \
            const device half4* vp = (const device half4*)((VB) + (size_t)min((B0) + 8 * kt + fm, (NK) - 1) * KS + 8 * (fn / 2)); \
            simdgroup_float8x8 A;                                                                      \
            A.thread_elements()[0] = Sc[kt].x;                                                          \
            A.thread_elements()[1] = Sc[kt].y;                                                          \
            _Pragma("unroll") for (int G4 = 0; G4 < 4; ++G4)                                           \
                _Pragma("unroll") for (int j = 0; j < 2; ++j) {                                        \
                    const half4 h = vp[8 * G4 + j];                                                    \
                    _Pragma("unroll") for (int i = 0; i < 2; ++i) {                                    \
                        const int dt = 4 * G4 + 2 * j + i;                                             \
                        simdgroup_half8x8 Bm;                                                          \
                        Bm.thread_elements()[0] = h[2 * i];                                            \
                        Bm.thread_elements()[1] = h[2 * i + 1];                                        \
                        simdgroup_float8x8 Cv;                                                         \
                        Cv.thread_elements()[0] = O[dt].x;                                             \
                        Cv.thread_elements()[1] = O[dt].y;                                             \
                        simdgroup_multiply_accumulate(Cv, A, Bm, Cv);                                  \
                        O[dt] = float2(Cv.thread_elements()[0], Cv.thread_elements()[1]);              \
                    }                                                                                  \
                }                                                                                      \
        }                                                                                              \
    }

    const int jb = s * SPL, je = min(jb + SPL, CAP);
    for (int b = jb; b < je; b += 32) {
        const int rp = b + (int)lane < je ? rpos[b + lane] : -1;
        if (!simd_any(rp >= lo && rp < P)) continue;
        ATT_TILE(kr + g * HD, vr + g * HD, b, je,
                 (simd_shuffle(rp, (ushort)kk) >= lo && simd_shuffle(rp, (ushort)kk) < P))
    }
    if (s == S - 1) ATT_TILE(kvb + g * HD, kvb + B * KS + g * HD, 0, B, true)
    if (qv) {
        const int pi = (s * B + t) * H + hh;
        device float* po = part + (size_t)pi * HD;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt)
            *((device float2*)(po + 32 * (dt / 4) + 8 * (fn / 2) + 2 * (dt % 4))) = O[dt];
        if (fn == 0) { ml[pi * 2] = m; ml[pi * 2 + 1] = l; }
    }
"""


def attend(qkv, qn, kn, kr, vr, rpos, P, S=None):
    """qkv [B, (H + 2 KVH) HD] bf16 or f32 (raw projection), P int32 (1,) -> o [B, H * HD] bf16."""
    B = qkv.shape[0]
    S = S or (22 if B <= 4 else 8)            # key splits (M1 Max: 0.08 ms at B=2, 0.125 ms at B=8 incl. prep/merge)
    spl = 32 * -(-(CAP // 32 + (CAP % 32 > 0)) // S)
    S = -(-CAP // spl)
    tmpl = [("B", B), ("H", H), ("KVH", KVH), ("HD", HD), ("CAP", CAP), ("WIN", WIN), ("S", S), ("SPL", spl)]
    kp = _kern("dr_attp", ["qkv", "qn", "kn", "pctl"], ["qb", "kvb"], ATTP_SRC)
    qb, kvb = kp(inputs=[qkv, qn, kn, P], template=tmpl, grid=(32 * (H + KVH), B, 1), threadgroup=(32 * 8, 1, 1),
                 output_shapes=[(B * H * HD,), (2 * B * KVH * HD,)], output_dtypes=[mx.float32, mx.float16])
    qt = -(-(H // KVH) * B // 8)
    k1 = _kern("dr_attq", ["qb", "kvb", "kr", "vr", "rpos", "pctl"], ["part", "ml"], ATTQ_SRC)
    part, ml = k1(inputs=[qb, kvb, kr, vr, rpos, P], template=tmpl, grid=(S * qt * 32, KVH, 1),
                  threadgroup=(qt * 32, 1, 1),
                  output_shapes=[(S * B * H * HD,), (S * B * H * 2,)], output_dtypes=[mx.float32, mx.float32])
    k2 = _kern("dr_att2", ["part", "ml"], ["o"], ATT2_SRC)
    return k2(inputs=[part, ml], template=tmpl, grid=(B * H * 32, 1, 1), threadgroup=(256, 1, 1),
              output_shapes=[(B, H * HD)], output_dtypes=[mx.bfloat16])[0]

