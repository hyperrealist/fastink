"""Custom fused single-token decode engine for Inkling 2 (inkling2_loop) on Apple GPUs.

Prefill is delegated to mlx-vlm; its caches are copied into engine-owned buffers and
every decode step then runs ~10 fused Metal kernels per layer visit.
"""
import os
import mlx.core as mx
from . import kern as K
from . import kern_t as KT

D = 2304
CORE0, CORE1 = 6, 18
TAP_VISITS = (5, 23, 41)  # DFlash2 drafter taps (with the final normed state, its tap 48)
# sliding-window ring buffer: the window (1024) plus room for a verify pass's TMAX - 1 newer rows,
# which must not overwrite keys the pass's earlier rows still see
SCAP = 1024 + 16
assert SCAP >= 1024 + KT.TMAX - 1


def _ring_rows(n_tok, n):
    """Gather indices [8, SCAP] into a sliding cache's state flattened to [8 * n, 128] (its n
    newest positions, n <= 1024): for head h and ring slot s, the row whose position % SCAP is s.
    Slots no row maps to hold positions older than the window, or not reached yet; decode and
    verify never read them before writing, so they get row 0."""
    assert n <= SCAP, n
    r = (mx.arange(SCAP) - (n_tok - n)) % SCAP
    return mx.arange(8)[:, None] * n + mx.where(r < n, r, 0)[None]


def _cat(*a):
    return mx.contiguous(mx.concatenate(a, axis=0))


def _check_model(lm):
    """The kernels hard-code Inkling 2 Mini's shapes (fastink/MODEL.md). Fail at load, not with
    wrong tokens, if the model differs."""
    c = lm.config
    loop = c.loop_config
    got = {"hidden_size": c.hidden_size, "loop core": loop and (loop.core_start, loop.core_end),
           "heads (q, kv, dim)": (c.num_attention_heads, c.num_key_value_heads, c.head_dim),
           "sliding heads (q, kv, dim)": (c.swa_num_attention_heads, c.swa_num_key_value_heads, c.swa_head_dim),
           "d_rel": c.d_rel, "rel_extent": c.rel_extent, "sliding window": c.sliding_window_size,
           "experts per token": c.num_experts_per_tok, "route_scale": c.route_scale}
    want = {"hidden_size": D, "loop core": (CORE0, CORE1), "heads (q, kv, dim)": (24, 8, 128),
            "sliding heads (q, kv, dim)": (24, 8, 128),
            "d_rel": 16, "rel_extent": 1024, "sliding window": 1024, "experts per token": 8,
            "route_scale": 8.0}
    bad = [f"{k}: model has {got[k]}, kernels assume {want[k]}" for k in want if got[k] != want[k]]
    if bad:
        raise ValueError("fastink's decode kernels don't support this model (see fastink/MODEL.md):\n  "
                         + "\n  ".join(bad))


class Engine:
    def __init__(self, lm, max_ctx=8192):
        self.lm = lm
        _check_model(lm)
        m = lm.model
        self.m = m
        self.indices = list(m.layer_indices)
        self.max_ctx = max_ctx
        self.layers = []
        for i, layer in enumerate(m.layers):
            a = layer.self_attn
            P = {"glob": not layer.is_sliding, "boundary": layer.is_block_boundary, "idx": i}
            q = [a.q_proj, a.r_proj, a.gate_proj, a.sink_proj]
            if layer.is_sliding:
                rows = q + [a.k_proj, a.v_proj]
                P["offs"] = {"k": 6552, "v": 7576}
                P["b1"], P["b2"] = 6552, 7576
                P["kcw"], P["vcw"] = a.k_sconv.conv.weight, a.v_sconv.conv.weight
                P["gam"] = [layer.input_layernorm.weight]
                P["gam3"] = [layer.input_layernorm.weight] * 3
            else:
                rows = q + [a.k_proj, a.k_sconv.weight_proj, a.v_proj, a.v_sconv.weight_proj]
                P["offs"] = {"k": 6552, "kw": 7576, "v": 7608, "vw": 8632}
                P["b1"], P["b2"] = 6552, 7608
                P["kcw"], P["vcw"] = a.k_sconv.static_weight, a.v_sconv.static_weight
                P["gam"] = [layer.q_input_layernorm.weight, layer.k_input_layernorm.weight,
                            layer.v_input_layernorm.weight]
                P["gam3"] = P["gam"]
            for r in rows:
                assert r.group_size == 64 and r.bits == 4 and getattr(r, "mode", "affine") == "affine"
            # fused projection rows: q | r | gate | sink | k [| k conv weights] | v [| v conv weights];
            # kern.py also hard-codes the gate (3456) and sink (6528) offsets
            ends = [sum(r.weight.shape[0] for r in rows[:j + 1]) for j in range(len(rows))]
            want = [3072, 3456, 6528] + list(P["offs"].values())
            if ends[:len(want)] != want:
                raise ValueError(f"layer {i}: fused projection row offsets {ends}, kernels assume {want} "
                                 "(see fastink/MODEL.md)")
            P["qkv"] = (_cat(*[r.weight for r in rows]), _cat(*[r.scales for r in rows]),
                        _cat(*[r.biases for r in rows]))
            P["o"] = (a.o_proj.weight, a.o_proj.scales, a.o_proj.biases)
            P["q_scale"], P["rel_scale"] = a.q_scale, a.rel_scale
            P["rel_proj"] = mx.contiguous(a.rel_proj.astype(mx.bfloat16))
            P["attn_q"] = None if layer.attention_input is None else layer.attention_input.query.astype(mx.float32)
            P["mlp_q"] = layer.mlp_input.query.astype(mx.float32)
            P["post"] = layer.post_attention_layernorm.weight
            P["acw"], P["mcw"] = layer.attn_sconv.conv.weight, layer.mlp_sconv.conv.weight
            P["gate_w"] = layer.mlp.gate_weight
            P["ebias"] = layer.mlp.e_score_correction_bias.astype(mx.float32)
            P["sw"] = layer.mlp.switch_mlp
            P["mode"] = layer.mlp.switch_mlp.gate_proj.mode
            assert P["mode"] in ("nvfp4", "mxfp8"), P["mode"]
            if hasattr(layer, "controllers"):
                c = layer.controllers
                P["c_dw"] = _cat(*[c[n].down_weight for n in ("attn", "k", "v")])
                P["c_fw"] = _cat(*[c[n].forget_weight for n in ("attn", "k", "v")])
                P["c_gw"] = _cat(*[c[n].gain_weight for n in ("attn", "k", "v")])
                P["m_dw"], P["m_fw"], P["m_gw"] = c["mlp"].down_weight, c["mlp"].forget_weight, c["mlp"].gain_weight
            self.layers.append(P)
        e = m.embed_tokens
        self.emb = (e.weight, e.scales, e.biases, m.embed_norm.weight)
        self.mq = m.message_queries.astype(mx.float32)
        self.final_q = m.final_input.query.astype(mx.float32)
        self.norm_w = m.norm.weight
        h = lm.lm_head
        self.head = (h.weight, h.scales, h.biases)
        self.vocab = lm.config.unpadded_vocab_size
        self.scratch = mx.zeros((160,), mx.int32)
        self.scratch_t = mx.zeros((KT.TMAX * 160,), mx.int32)
        self.fuse_qkv = bool(int(os.environ.get("INK_FUSE_QKV", "0")))
        self.mlx_qkv = False
        self.split_min = int(os.environ.get("INK_SPLIT_MIN", 512))  # longer contexts use split-K attention
        self.kps = int(os.environ.get("INK_KPS", 128))
        # global-layer KV cache format: bf16 | k8v8 | k8v4
        self.kv = os.environ.get("INK_KV", "k8v8")
        assert self.kv in ("bf16", "k8v8", "k8v4"), self.kv
        self.vb = {"bf16": 16, "k8v8": 8, "k8v4": 4}[self.kv]
        mx.eval([P["qkv"] for P in self.layers], [P["rel_proj"] for P in self.layers])
        # the verify expert kernels decode nvfp4 scales with one shift when no byte has its sign bit
        # set (true of this checkpoint: the quantizer stores |scale|)
        mxs = [mx.max(getattr(P["sw"], n).scales) for P in self.layers if P["mode"] == "nvfp4"
               for n in ("gate_proj", "up_proj", "down_proj")]
        self.pos_scales = not mxs or int(mx.max(mx.stack(mxs)).item()) < 128
        self.reset()

    # ----------------------------------------------------------------------------------
    def reset(self, need=4096, adopt=None, cache=None):
        """Fresh buffers for a context of up to `need` tokens. `adopt`: {visit: QSinkCache} whose
        quantized global K/V the engine shares. `cache` (load_cache): the mlx-vlm caches after a
        prefill, which the sliding K/V rings and conv states are built from directly (instead of
        zero-filling ~290 buffers and then copying into them: load_cache 59 -> 44 ms per turn in
        the server, 25 -> 15 ms in-process, M1 Max; HARDWARE.md "Building the decode state")."""
        # global-layer KV buffers are sized per request (prefill_attn.kv_cap: power-of-two
        # buckets up to 16k, then 16k steps); step() grows them when a reply runs past
        from .prefill_attn import kv_cap
        gcap = min(kv_cap(need), max(self.max_ctx, need))
        H = 3 + KT.TMAX
        tails, ring = {}, None
        self.vis = []
        for idx in self.indices:
            P = self.layers[idx]
            cap = gcap if P["glob"] else SCAP
            V = {"cap": cap, "glob": P["glob"], "q": P["glob"] and self.vb < 16}
            kv, conv = cache[len(self.vis)][:2] if cache is not None else (None, (None,) * 4)
            c = adopt.get(len(self.vis)) if adopt else None
            if not P["glob"] and kv is not None and kv.offset:
                keys, vals = kv.state
                if ring is None:
                    ring = _ring_rows(kv.offset, keys.shape[2])
                # explicit copies: the engine writes these in place, and the mlx-vlm cache must
                # stay intact for prefix reuse. bf16, whatever the prefill dtype. A gather along
                # axis 0 comes back row-contiguous; take(axis=1) doesn't, and metal_kernel then
                # hands the kernels a contiguous temporary, so their in-place K/V writes are lost.
                V["kc"], V["vc"] = (mx.take(x[0].reshape(-1, 128), ring, axis=0).astype(mx.bfloat16)
                                    for x in (keys, vals))
            elif V["q"] and c is not None:
                # share the prefill cache's quantized buffers (no copy)
                assert c.vb == self.vb
                c.reserve(need)
                V.update(cap=c.cap, kc=c.kq, vc=c.vq, ks=c.ks, vs=c.vs, src=c)
            elif V["q"]:
                V["kc"] = mx.zeros((8, cap, 128), mx.uint8)
                V["vc"] = mx.zeros((8, cap, 128 * self.vb // 8), mx.uint8)
                V["ks"], V["vs"] = mx.zeros((8, cap)), mx.zeros((8, cap, 4))
            else:
                V["kc"] = mx.zeros((8, cap, 128), mx.bfloat16)
                V["vc"] = mx.zeros((8, cap, 128), mx.bfloat16)
            # short-conv states: rows [0, 3) for decode, plus TMAX rows of verify history (kern_t.py)
            for name, j, w in (("kst", 0, 1024), ("vst", 1, 1024), ("ast", 2, D), ("mst", 3, D)):
                if conv[j] is None:
                    V[name] = mx.zeros((H, w))
                else:
                    if w not in tails:
                        tails[w] = mx.zeros((KT.TMAX, w))
                    V[name] = mx.concatenate([conv[j][0].astype(mx.float32), tails[w]])
            self.vis.append(V)
        mx.eval([[a for a in v.values() if isinstance(a, mx.array)] for v in self.vis])
        self._set_gcap()
        self.pos = 0
        self.nb = 0  # conv states sit at rows [nb, nb + 3) after a verify pass (see commit)

    def _set_gcap(self):
        self.gcap = min(V["cap"] for V, P in self._visits() if P["glob"])

    def _visits(self):
        return ((V, self.layers[idx]) for V, idx in zip(self.vis, self.indices))

    def grow(self, need):
        """Make room for `need` global-KV rows during decode: copy rows [0, pos) of each global
        visit into a larger buffer, one visit at a time (transient: one visit's old + new
        buffers). The caller must have evaluated every queued step first: the decode kernels
        write the current buffers in place, which MLX doesn't see as a dependency. An adopted
        prefill cache (QSinkCache) is pointed at the new buffers, so the conversation's
        prefix stays reusable and the old buffers are freed."""
        from .prefill_attn import kv_cap
        cap = min(kv_cap(need), max(self.max_ctx, need))
        for V, P in self._visits():
            if not P["glob"] or V["cap"] >= need:
                continue
            n = min(self.pos, V["cap"])  # (self.pos may be an upper bound: see verify)
            names = ("kc", "vc", "ks", "vs") if V["q"] else ("kc", "vc")
            new = {}
            for k in names:
                a = V[k]
                b = mx.zeros((a.shape[0], cap) + a.shape[2:], a.dtype)
                b[:, :n] = a[:, :n]
                new[k] = b
            mx.eval(list(new.values()))
            V.update(new, cap=cap)
            c = V.get("src")
            if c is not None:
                c.kq, c.vq, c.ks, c.vs, c.cap = new["kc"], new["vc"], new["ks"], new["vs"], cap
            del new, a, b
            mx.clear_cache()  # the old buffers: don't let the pool hold them while the next visit grows
        self._set_gcap()

    def load_cache(self, cache, reserve=4096):
        """Copy mlx-vlm caches (after prefill) into engine buffers; room for `reserve` more tokens."""
        self.vis = None
        mx.clear_cache()
        from .prefill_attn import QSinkCache
        adopt = {v: c[0] for v, c in enumerate(cache) if isinstance(c[0], QSinkCache)}
        self.reset(cache[0][0].offset + reserve, adopt, cache)
        new = []
        for v, c in enumerate(cache):
            kv, V = c[0], self.vis[v]
            self.pos = kv.offset
            if V["glob"] and v not in adopt:
                self._copy_kv(V, kv, kv.offset, reserve)
                new += [V["kc"], V["vc"]]
        mx.eval(new)

    def _copy_kv(self, V, kv, n_tok, reserve):
            """Global visits that don't share the prefill cache's buffers (bf16 K/V, or a
            prefill cache that isn't a QSinkCache)."""
            keys, vals = kv.state
            n = keys.shape[2]
            slots = mx.arange(n_tok - n, n_tok)
            assert n_tok + reserve <= V["cap"]
            if V["q"]:
                for a in range(0, n, 8192):  # chunked to bound the f32 temporaries
                    kq, ks, vq, vs = K.quantize_kv(keys[0, :, a:a + 8192], vals[0, :, a:a + 8192], self.vb)
                    sl = slots[a:a + 8192]
                    V["kc"][:, sl] = kq; V["ks"][:, sl] = ks
                    V["vc"][:, sl] = vq; V["vs"][:, sl] = vs
                    mx.eval(V["kc"], V["ks"], V["vc"], V["vs"])
            else:
                V["kc"][:, slots] = keys[0]
                V["vc"][:, slots] = vals[0]

    # ----------------------------------------------------------------------------------
    def _layer(self, P, V, x, blocks, posv, msg):
        glob = P["glob"]
        nq = 3 if glob else 1
        has_msg = msg is not None and "c_dw" in P
        nx = 3 if (glob or has_msg) else 1
        # ---- attention input + q/k/v/r/gate/sink projections
        if has_msg:
            moff = (P["idx"] - CORE0) * 4
            mixed, _, pn = K.mix(blocks + [x], P["attn_q"], P["gam"], nq=nq)
            parts = K.controllers(pn, mixed, msg[0], msg[1], moff, P["c_dw"], P["c_fw"], P["c_gw"],
                                  nc=3, nq=nq, mlp=False)
            if self.fuse_qkv:
                proj = K.qkvp([parts], parts, P["gam3"], *P["qkv"], mode=2, nx=3, b1=P["b1"], b2=P["b2"], nq=1)
            else:
                proj = K.qmv(K.norm(parts, P["gam3"]), *P["qkv"], nx=3, b1=P["b1"], b2=P["b2"])
        elif self.fuse_qkv:
            if P["attn_q"] is None:
                proj = K.qkvp([x], x, P["gam"], *P["qkv"], mode=2, nx=1, b1=P["b1"], b2=P["b2"], nq=1)
            else:
                proj = K.qkvp(blocks + [x], P["attn_q"], P["gam"], *P["qkv"], mode=1, nx=nx,
                              b1=P["b1"], b2=P["b2"], nq=nq)
        else:
            if P["attn_q"] is None:
                _, normed, _ = K.mix([x], x, [P["gam"][0]], nq=1, raw=True)
            else:
                _, normed, _ = K.mix(blocks + [x], P["attn_q"], P["gam"], nq=nq)
            if nx == 1 and self.mlx_qkv:
                w, sc, bi = P["qkv"]
                proj = mx.quantized_matmul(normed.reshape(1, D), w, sc, bi, transpose=True,
                                           group_size=64, bits=4).reshape(-1)
            else:
                proj = K.qmv(normed, *P["qkv"], nx=nx, b1=P["b1"], b2=P["b2"])
        n = self.pos + 1 if glob else min(self.pos + 1, 1024)
        if V["q"]:
            q, r = K.prep_q(proj, posv, P["q_scale"], P["rel_scale"], P["kcw"], P["vcw"], V["kst"], V["vst"],
                            V["kc"], V["vc"], V["ks"], V["vs"], V["cap"], P["offs"], self.vb)
            # split shape by context (tools/attn_ctx_sweep.py): short contexts want fewer, longer
            # splits; past ~12k, 128 splits of 2 simdgroups (-3% per visit at 64k-196k)
            # (re-checked for ink_attn_split_qg8: within 3% of the best shape, HARDWARE.md)
            kps, nsg = (256, 4) if n <= 12288 else (max(128, -(-n // 128)), 2)
            att = K.attention_split_qg(q, r, proj, P["rel_proj"], V["kc"], V["vc"], V["ks"], V["vs"], posv,
                                       V["cap"], n, self.vb, nsg=nsg, keys_per_split=kps)
        else:
            q, r = K.prep(proj, posv, P["q_scale"], P["rel_scale"], P["kcw"], P["vcw"], V["kst"], V["vst"],
                          V["kc"], V["vc"], glob, V["cap"], P["offs"])
        if V["q"]:
            pass
        elif n > self.split_min:
            att = K.attention_split_g(q, r, proj, P["rel_proj"], V["kc"], V["vc"], posv, glob, V["cap"], n,
                                      keys_per_split=self.kps)
        else:
            att = K.attention(q, r, proj, P["rel_proj"], V["kc"], V["vc"], posv, glob, V["cap"])
        resid = K.qmv(att, *P["o"], epi=1, cst=V["ast"], cw=P["acw"],
                      resid=None if P["boundary"] else x)
        if P["boundary"]:
            blocks = blocks + [x]
        # ---- MLP
        if has_msg:
            mixed, _, pn = K.mix(blocks + [resid], P["mlp_q"], [P["post"]], nq=1)
            hid = K.controllers(pn, mixed, msg[0], msg[1], moff, P["m_dw"], P["m_fw"], P["m_gw"],
                                nc=1, nq=1, mlp=True)
            sel, rw, xn = K.routerp([hid], hid, P["post"], P["gate_w"], P["ebias"], self.scratch, mode=2)
        else:
            sel, rw, xn = K.routerp(blocks + [resid], P["mlp_q"], P["post"], P["gate_w"], P["ebias"],
                                    self.scratch, mode=1)
        x = K.experts(xn, sel, rw, P["sw"], V["mst"], P["mcw"], resid, P["mode"])
        return x, blocks

    def step(self, tok, taps=False):
        """tok: int32 array of shape (1,). Returns logits (vocab,) float32; with taps, also the
        DFlash2 drafter's target features (1, 4 * D) (see verify)."""
        if self.nb:
            self._compact()
        if self.pos >= self.gcap:  # this step's K/V row doesn't fit: grow the global buffers
            mx.eval(tok)  # tok depends on every earlier step, so their in-place writes are done
            self.grow(self.pos + 1)
        posv = mx.array([self.pos], mx.int32)
        x = K.embed(tok, *self.emb)
        blocks = []
        msg = None
        prelude = None
        cap = []
        for v, idx in enumerate(self.indices):
            if idx == CORE0:
                if prelude is None:
                    prelude = (x, list(blocks))
                else:
                    msg = K.messages(blocks[len(prelude[1]) + 1], x, self.mq)
                    x, blocks = prelude[0], list(prelude[1])
            if taps and v in TAP_VISITS:
                cap.append(x.reshape(1, D))
            x, blocks = self._layer(self.layers[idx], self.vis[v], x, blocks, posv,
                                    msg if idx < CORE1 else None)
        _, normed, _ = K.mix(blocks + [x], self.final_q, [self.norm_w], nq=1)
        logits = K.qmv(normed, *self.head, epi=2)
        self.pos += 1
        if taps:
            return logits[: self.vocab], mx.concatenate(cap + [normed.reshape(1, D)], axis=1)
        return logits[: self.vocab]

    def next_token(self, tok):
        return mx.argmax(self.step(tok)).astype(mx.int32).reshape(1)

    # ----------------------------------------------------------------------------------
    # Verify pass (speculative decoding): T tokens at positions pos .. pos + T - 1 in one pass,
    # each weight read once for all rows (kern_t.py). verify() leaves pos unchanged and writes K/V
    # and conv history for all T rows; commit(n) then keeps the first n (1 <= n <= T): rows past
    # them are overwritten by later passes, and the conv states move to rows [n, n + 3), which the
    # next verify reads in place (step() first moves them back to rows [0, 3)).
    def verify(self, toks, taps=False, ctl=None):
        """toks: int32 array (T,), T <= TMAX. Returns logits (T, vocab) float32: row t predicts the
        token after toks[t]. With taps, also the DFlash2 drafter's target features (T, 4 * D): the
        partial block entering visits TAP_VISITS and the final normed state (mlx-vlm's
        capture_layer_ids [5, 23, 41, 48]).
        ctl: int32 device [pos, nb] for a device-resident speculative loop (the kernels read the
        position from it); self.pos is then only an upper bound on pos, for the attention split
        geometry and buffer growth."""
        T = toks.shape[0]
        assert 1 <= T <= KT.TMAX, T
        if self.pos + T > self.gcap:
            mx.eval(toks, ctl if ctl is not None else toks)
            self.grow(self.pos + T)
        if ctl is None:
            ctl = mx.array([self.pos, self.nb, T], mx.int32)
        elif ctl.shape[0] == 2:
            ctl = mx.concatenate([ctl, mx.array([T], mx.int32)])
        x = KT.embed_t(toks, *self.emb)
        blocks = []
        msg = None
        prelude = None
        cap = []
        for v, idx in enumerate(self.indices):
            if idx == CORE0:
                if prelude is None:
                    prelude = (x, list(blocks))
                else:
                    msg = KT.messages_t(blocks[len(prelude[1]) + 1], x, self.mq, T)
                    x, blocks = prelude[0], list(prelude[1])
            if taps and v in TAP_VISITS:
                cap.append(x.reshape(T, D))
            x, blocks = self._layer_t(self.layers[idx], self.vis[v], x, blocks, ctl,
                                      msg if idx < CORE1 else None, T)
        _, normed, _ = KT.mix_t(blocks + [x], self.final_q, [self.norm_w], T, nq=1, ctl=ctl, zero=("normed",))
        logits = KT.qmv_mma2(normed, *self.head, T, epi=2, ctl=ctl, **KT.HEAD_CFG)
        if taps:
            return logits[:, : self.vocab], mx.concatenate(cap + [normed.reshape(T, D)], axis=1)
        return logits[:, : self.vocab]

    def commit(self, n):
        """Keep the first n rows of the last verify pass."""
        self.pos += n
        self.nb = n

    def _compact(self):
        """Move the conv states from rows [nb, nb + 3) back to [0, 3) (for step())."""
        nb = self.nb
        for V in self.vis:
            for k in ("kst", "vst", "ast", "mst"):
                V[k] = mx.concatenate([V[k][nb:nb + 3], V[k][3:]])
        self.nb = 0

    def _layer_t(self, P, V, x, blocks, ctl, msg, T):
        glob = P["glob"]
        nq = 3 if glob else 1
        has_msg = msg is not None and "c_dw" in P
        nx = 3 if (glob or has_msg) else 1
        if has_msg:
            moff = (P["idx"] - CORE0) * 4
            mixed, _, pn = KT.mix_t(blocks + [x], P["attn_q"], P["gam"], T, nq=nq, ctl=ctl, zero=("mixed_out", "pn"))
            parts = KT.controllers_t(pn, mixed, msg[0], msg[1], moff, P["c_dw"], P["c_fw"], P["c_gw"],
                                     nc=3, nq=nq, mlp=False, tt=T, ctl=ctl)
            xin = KT.norm_t(parts, P["gam3"], T)
        elif P["attn_q"] is None:
            _, xin, _ = KT.mix_t([x], x, [P["gam"][0]], T, nq=1, raw=True, q_rows=True, ctl=ctl, zero=("normed",))
        else:
            _, xin, _ = KT.mix_t(blocks + [x], P["attn_q"], P["gam"], T, nq=nq, ctl=ctl, zero=("normed",))
        proj = KT.qmv_mma2(xin, *P["qkv"], T, nx=nx, b1=P["b1"], b2=P["b2"], ctl=ctl, **KT.QKV_CFG)
        n = self.pos + T if glob else min(self.pos + T, 1024)
        ks, vs = (V["ks"], V["vs"]) if V["q"] else (None, None)
        q, r = KT.prep_t(proj, ctl, P["q_scale"], P["rel_scale"], P["kcw"], P["vcw"], V["kst"], V["vst"],
                         V["kc"], V["vc"], ks, vs, glob, V["cap"], P["offs"], self.vb, T)
        if V["q"] and self.vb == 8 and (T >= 4 or (T >= 2 and n > 8192)):   # K/V read once for all rows
            # (below: the rowified decode kernel ties or wins, HARDWARE.md "T-query attention")
            att = KT.attention_tq(q, r, proj, P["rel_proj"], V["kc"], V["vc"], ks, vs, ctl, V["cap"], n, T)
        elif V["q"]:
            kps, nsg = (256, 4) if n <= 12288 else (max(128, -(-n // 128)), 2)
            att = KT.attention_t(q, r, proj, P["rel_proj"], V["kc"], V["vc"], ks, vs, ctl, glob, V["cap"], n,
                                 self.vb, T, nsg=nsg, keys_per_split=kps, max_splits=128)
        else:
            att = KT.attention_t(q, r, proj, P["rel_proj"], V["kc"], V["vc"], None, None, ctl, glob, V["cap"], n,
                                 self.vb, T, keys_per_split=self.kps)
        resid = KT.qmv_mma2(att, *P["o"], T, epi=1, cst=V["ast"], cw=P["acw"],
                            resid=None if P["boundary"] else x, ctl=ctl, **KT.O_CFG)
        if P["boundary"]:
            blocks = blocks + [x]
        if has_msg:
            mixed, _, pn = KT.mix_t(blocks + [resid], P["mlp_q"], [P["post"]], T, nq=1, ctl=ctl, zero=("mixed_out", "pn"))
            hid = KT.controllers_t(pn, mixed, msg[0], msg[1], moff, P["m_dw"], P["m_fw"], P["m_gw"],
                                   nc=1, nq=1, mlp=True, tt=T, ctl=ctl)
            sel, rw, xn = KT.routerp_t([hid.reshape(T, D)], hid.reshape(T, D), P["post"], P["gate_w"], P["ebias"],
                                       self.scratch_t, 2, T, ctl)
        else:
            sel, rw, xn = KT.routerp_t(blocks + [resid], P["mlp_q"], P["post"], P["gate_w"], P["ebias"],
                                       self.scratch_t, 1, T, ctl)
        x = KT.experts_p(xn, sel, KT.expert_slots(sel, ctl, T), rw, P["sw"], V["mst"], P["mcw"], resid, ctl, P["mode"], T,
                         ps=self.pos_scales)
        return x, blocks
