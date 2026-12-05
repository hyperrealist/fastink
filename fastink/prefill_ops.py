"""Fused Metal kernels for the small per-layer ops of mlx-vlm's Inkling 2 forward (prefill).

Stock mlx-vlm builds these from many MLX ops, each a separate pass over [L, 2304] fp32 rows. At 1k-token
chunks they cost ~0.3 s of a ~2.6 s chunk. Replaced here:

  * AttentionResidual (96 calls per forward): stacks every block plus the partial into one
    [L, n, 2304] fp32 copy, then rms-norms, scores, softmaxes and mixes. The kernel reads each state
    in place: one threadgroup per row, two passes (norms + query dots, then the weighted sum).
  * MessageController (96 calls; passes 2-3 of the loop core): rms-norms and the forget/gain gating as
    two kernels around the stock rank-64 matmuls (forget and gain share one).
  * ShortConvolution without a padding mask (176 calls): one elementwise kernel, bit-identical to stock,
    and the next conv state taken from the last rows instead of a concatenated copy.

AttentionResidual and MessageController differ from stock by f32 summation order only (~1e-6 and
~1e-4 relative). Their effect on the logits is below the model's own noise floor: prefilling the same
3k tokens in 1000- instead of 1024-token chunks (same math) gives KL 7e-3 on the next 40 tokens,
these ops 9e-3. Server-like 1k chunk at 5-15k depth: ~120 ms faster (~4.5%).
Patched calls fall back to stock with a padding mask, speculative conv caches or training mode.
"""
import math

import mlx.core as mx

from mlx_vlm.models.inkling2 import language as L2

TG = 256  # threads per row (threadgroup) for the row kernels
_K = {}


def _kern(name, inputs, outputs, source, contig=True):
    if name not in _K:
        _K[name] = mx.fast.metal_kernel(name=name, input_names=inputs, output_names=outputs,
                                        source=source, ensure_row_contiguous=contig)
    return _K[name]


def _f(v):
    """A float as a Metal literal (metal_kernel templates take ints, bools and dtypes only)."""
    return f"{float(v)!r}f"


# ---------------------------------------------------------------- AttentionResidual
def _attres_src(n, nq, normalize, H):
    loads = "\n".join(f"        v[{i}] = float(s{i}[base + c]);" for i in range(n))
    return f"""
    constexpr int N = {n}, NQ = {nq}, NV = N * (NQ + 1), NSG = TGS / 32;
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    size_t base = size_t(row) * H;
    float acc[NV];                        // [0, N): sum of squares; then dots, [s * NQ + q]
    for (int i = 0; i < NV; ++i) acc[i] = 0.0f;
    float v[N];
    for (uint c = tid; c < H; c += TGS) {{
{loads}
        float qv[NQ];
        for (int q = 0; q < NQ; ++q) qv[q] = float(query[q * H + c]);
        for (int s = 0; s < N; ++s) {{
            acc[s] += v[s] * v[s];
            for (int q = 0; q < NQ; ++q) acc[N + s * NQ + q] += v[s] * qv[q];
        }}
    }}
    threadgroup float red[NV * NSG];
    for (int i = 0; i < NV; ++i) {{
        float t = simd_sum(acc[i]);
        if (lane == 0) red[i * NSG + sg] = t;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < NV; ++i) {{
        float t = 0.0f;
        for (int j = 0; j < NSG; ++j) t += red[i * NSG + j];
        acc[i] = t;
    }}
    float inv[N], w[N * NQ];
    for (int s = 0; s < N; ++s) inv[s] = metal::precise::rsqrt(acc[s] / float(H) + 1e-6f);
    for (int q = 0; q < NQ; ++q) {{
        float m = -INFINITY;
        for (int s = 0; s < N; ++s) {{
            float sc = acc[N + s * NQ + q] * inv[s] * {_f(H ** -0.5)};
            w[s * NQ + q] = sc;
            m = max(m, sc);
        }}
        float sum = 0.0f;
        for (int s = 0; s < N; ++s) {{
            float e = metal::precise::exp(w[s * NQ + q] - m);
            w[s * NQ + q] = e;
            sum += e;
        }}
        for (int s = 0; s < N; ++s) w[s * NQ + q] = w[s * NQ + q] / sum{" * inv[s]" if normalize else ""};
    }}
    for (uint c = tid; c < H; c += TGS) {{
{loads}
        for (int q = 0; q < NQ; ++q) {{
            float o = 0.0f;
            for (int s = 0; s < N; ++s) o += w[s * NQ + q] * v[s];
            out[(size_t(row) * NQ + q) * H + c] = o;
        }}
    }}
"""


def attention_residual(blocks, partial, query, normalize):
    """_attention_residual(stack([*blocks, partial], -2), query, normalize) -> [..., nq, H] fp32."""
    states = [*blocks, partial]
    n, H = len(states), partial.shape[-1]
    nq = 1 if query.ndim == 1 else query.shape[0]
    k = _kern(f"pf_attres_{n}_{nq}_{int(normalize)}_{H}", [f"s{i}" for i in range(n)] + ["query"], ["out"],
              _attres_src(n, nq, normalize, H))
    return k(inputs=states + [query], template=[("H", H), ("TGS", TG)],
             grid=(partial.size // H * TG, 1, 1), threadgroup=(TG, 1, 1),
             output_shapes=[(*partial.shape[:-1], nq, H)], output_dtypes=[mx.float32])[0]


def _attres_call(self, blocks, partial):
    return attention_residual(blocks, partial, self.query, self.normalize_values)


# ---------------------------------------------------------------- MessageController
# x and m are [B, L, H] views with a contiguous last axis (slices of the mixed / messages tensors).
# Shapes that vary per chunk come from x_shape, not template arguments: every new template value is a
# new Metal compile (~40-130 ms), and the last chunk of nearly every request has a new length.
_ROW = """
    uint L = x_shape[1];
    size_t xb = size_t(row / L) * x_strides[0] + size_t(row % L) * x_strides[1];
    size_t mb = size_t(row / L) * m_strides[0] + size_t(row % L) * m_strides[1];
"""
_CTL_NORM = """
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
""" + _ROW + """
    float a = 0.0f, b = 0.0f;
    for (uint c = tid; c < H; c += TGS) {
        float xv = float(x[xb + c]), mv = float(m[mb + c]);
        a += xv * xv; b += mv * mv;
    }
    threadgroup float red[2 * (TGS / 32)];
    a = simd_sum(a); b = simd_sum(b);
    if (lane == 0) { red[sg] = a; red[TGS / 32 + sg] = b; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    a = 0.0f; b = 0.0f;
    for (int j = 0; j < TGS / 32; ++j) { a += red[j]; b += red[TGS / 32 + j]; }
    float ia = metal::precise::rsqrt(a / float(H) + EPS), ib = metal::precise::rsqrt(b / float(H) + EPS);
    for (uint c = tid; c < H; c += TGS) {
        pair[size_t(row) * 2 * H + c] = OT(float(x[xb + c]) * ia);
        pair[size_t(row) * 2 * H + H + c] = OT(float(m[mb + c]) * ib);
    }
"""
_CTL_OUT = """
    uint i = thread_position_in_grid.x;
    if (i >= x_shape[0] * x_shape[1] * H) return;
    uint row = i / H, c = i % H;
""" + _ROW + """
    float f = metal::precise::tanh(fg[size_t(row) * 2 * H + c]);
    float g = metal::precise::tanh(fg[size_t(row) * 2 * H + H + c]);
    out[i] = (1.0f - f) * float(x[xb + c]) + g * float(m[mb + c]);
"""
# id(controller) -> (forget, gain, [forget; gain] fp32). Not a module attribute (that would make it a
# parameter). The entry holds the weight arrays, so a new module reusing a freed one's id can't match.
_FG = {}


def _ctl_call(self, x, message):
    """MessageController: (1 - tanh(h Wf)) x + tanh(h Wg) m, h = [rms(x), rms(m)] Wd (rank 64)."""
    if x.ndim != 3 or message.shape != x.shape:
        return _orig["ctl"](self, x, message)
    B, L, H = x.shape
    rows, dt = B * L, self.down_weight.dtype
    k1 = _kern("pf_ctl_norm_" + str(abs(hash(self.eps))), ["x", "m"], ["pair"],
               _CTL_NORM.replace("EPS", _f(self.eps)), contig=False)
    pair = k1(inputs=[x, message], template=[("H", H), ("TGS", TG), ("OT", dt)],
              grid=(rows * TG, 1, 1), threadgroup=(TG, 1, 1),
              output_shapes=[(rows, 2 * H)], output_dtypes=[dt])[0]
    hidden = (pair @ self.down_weight.T).astype(mx.float32)
    e = _FG.get(id(self))
    if e is None or e[0] is not self.forget_weight or e[1] is not self.gain_weight:
        e = _FG[id(self)] = (self.forget_weight, self.gain_weight,
                             mx.concatenate([self.forget_weight, self.gain_weight]).astype(mx.float32))
    fg = hidden @ e[2].T
    k2 = _kern("pf_ctl_out", ["fg", "x", "m"], ["out"], _CTL_OUT, contig=False)
    return k2(inputs=[fg, x, message], template=[("H", H)],
              grid=(rows * H, 1, 1), threadgroup=(256, 1, 1),
              output_shapes=[x.shape], output_dtypes=[mx.float32])[0]


# ---------------------------------------------------------------- ShortConvolution
_SCONV = """
    int B = x_shape[0], L = x_shape[1], C = x_shape[2];  // not templates: see _ROW
    uint i = thread_position_in_grid.x;
    if (i >= uint(B * L * C)) return;
    int c = i % C, t = (i / C) % L, b = i / (C * L);
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        int j = t + k - (K - 1);
        float v = j < 0 ? float(state[(b * (K - 1) + (K - 1 + j)) * C + c]) : float(x[(b * L + j) * C + c]);
        acc += v * float(w[c * K + k]);
    }
    XT o = XT((acc + float(x[i])) / DIV);
    out[i] = HAS_RES ? OUT(float(o) + float(res[i])) : OUT(o);
"""


def _sconv_call(self, x, cache=None, mask=None, residual=None, output_dtype=None):
    if mask is not None or self.training or getattr(cache, "is_speculating", False):
        return _orig["sconv"](self, x, cache, mask, residual, output_dtype)
    output_dtype = x.dtype if output_dtype is None else output_dtype
    K = self.kernel_size
    B, L, C = x.shape
    state = cache[self.conv_idx] if cache is not None else None
    if state is None:
        state = mx.zeros((B, K - 1, C), mx.float32)
    k = _kern(f"pf_sconv_{K}", ["x", "state", "w", "res"], ["out"], _SCONV.replace("DIV", _f(math.sqrt(K + 1))))
    out = k(inputs=[x, state, self.conv.weight, x if residual is None else residual],
            template=[("K", K), ("XT", x.dtype), ("OUT", output_dtype),
                      ("HAS_RES", residual is not None)],
            grid=(B * L * C, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[x.shape], output_dtypes=[output_dtype])[0]
    if cache is not None:  # the last K - 1 inputs, fp32 (stock: concatenate([state, x])[:, -(K - 1):])
        capture(cache, self.conv_idx, state, x)
        cache[self.conv_idx] = (x[:, L - (K - 1):].astype(mx.float32) if L >= K - 1
                                else mx.concatenate([state, x.astype(mx.float32)], axis=1)[:, -(K - 1):])
    return out


# ---------------------------------------------------------------- in-chunk conv windows
# The prefix cache snapshots every visit's conv windows at message boundaries. To take a snapshot
# inside a chunk instead of ending the chunk there (a short extra chunk costs a whole pass over the
# weights), the server sets `split` (the boundary's row in the chunk) on each visit's conv cache;
# every short convolution of that chunk then also records its window as of that row.
CAPTURED = []  # recorded windows not yet evaluated: the server evaluates them with their layer


def capture(cache, idx, state, x):
    """Record into cache.split_states[idx] the last K - 1 conv inputs before row cache.split of x
    (the window the stock code would hold had the chunk ended there)."""
    r = getattr(cache, "split", None)
    if r is None:
        return
    w = state.shape[1]
    rows = x[:, max(0, r - w):r].astype(mx.float32)
    if r < w:
        rows = mx.concatenate([state[:, r:].astype(mx.float32), rows], axis=1)
    rows = rows + 0.0  # its own buffer, not a view that keeps the chunk's activations alive
    cache.split_states[idx] = rows
    CAPTURED.append(rows)


def _update_conv_cache(cache, index, state, inputs, mask):
    """Stock _update_conv_cache (stock short convolutions and every DynamicShortConvolution)
    plus capture()."""
    if cache is not None and mask is None and not getattr(cache, "is_speculating", False):
        capture(cache, index, state, inputs)
    return _orig_ucc(cache, index, state, inputs, mask)


_orig_ucc = L2._update_conv_cache


def install_capture():
    L2._update_conv_cache = _update_conv_cache


# ---------------------------------------------------------------- install
_orig = {}


def install():
    if not _orig:
        _orig.update(sconv=L2.ShortConvolution.__call__, attres=L2.AttentionResidual.__call__,
                     ctl=L2.MessageController.__call__)
    L2.ShortConvolution.__call__ = _sconv_call
    L2.AttentionResidual.__call__ = _attres_call
    L2.MessageController.__call__ = _ctl_call


def uninstall():
    L2._update_conv_cache = _orig_ucc
    if _orig:
        L2.ShortConvolution.__call__ = _orig["sconv"]
        L2.AttentionResidual.__call__ = _orig["attres"]
        L2.MessageController.__call__ = _orig["ctl"]
