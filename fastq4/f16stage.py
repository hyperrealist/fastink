"""f16k Stage 1b attempt S (bench/2026-12-15-q4-f16k/README.md, Amendment 4): the f16 finish with its small tables
staged in threadgroup memory.

The source is offload2._F16_SRC with asserted single-occurrence replacements; _F16_SRC itself is not edited. At kernel
start all 256 threads copy mu, sd, W1, E1's row T - 1, b1, w2, b2 and prior's row T into threadgroup arrays; right
after the history update's last device barrier thread j copies expert j's three history words and lgap at expert j's
gap (the frozen integer expression). The features and the MLP then read those arrays. Every arithmetic expression, its
operands' values and its order are the frozen ones; fastq4/check_f16s.py checks every output bit against the frozen
kernel.
"""
import mlx.core as mx

from fastq4 import offload2 as O

_DECL_AT = "    const float THR = as_type<float>((uint)THRB);\n"
_STAGE_TABLES = """    threadgroup float tmu[19];
    threadgroup float tsd[19];
    threadgroup float tW1[19 * 32];
    threadgroup float tE1[32];
    threadgroup float tb1[32];
    threadgroup float tw2[32];
    threadgroup float tb2[1];
    threadgroup float tpri[256];
    threadgroup uint tlst[256];
    threadgroup uint tn16[256];
    threadgroup uint tn64[256];
    threadgroup float tlg[256];
    if (j < 19u) { tmu[j] = mu[j]; tsd[j] = sd[j]; }
    tW1[j] = W1[j];
    tW1[j + 256u] = W1[j + 256u];
    if (j < 96u) { tW1[j + 512u] = W1[j + 512u]; }
    if (j < 32u) { tE1[j] = E1[(uint)(T - 1) * 32u + j]; tb1[j] = b1[j]; tw2[j] = w2[j]; }
    if (j == 0u) { tb2[0] = b2[0]; }
    tpri[j] = prior[T * 256u + j];
"""
_HIST_END = "    if (j == 0u) { hs[0] = p; hs[1] = 0u; }\n"
_STAGE_HIST = """    {
        uint lj = hs[2u + j];
        tlst[j] = lj;
        tn16[j] = hs[770u + j];
        tn64[j] = hs[1026u + j];
        uint gj = 4096u;
        if (lj != 0u) { uint gg = p - (lj - 1u); gj = (gg < 4096u) ? gg : 4096u; }
        tlg[j] = lgap[gj];
    }
"""
REPL = [
    (_DECL_AT, _DECL_AT + _STAGE_TABLES),
    (_HIST_END, _HIST_END + _STAGE_HIST),
    ("        uint lst = hs[2u + e];\n        uint n16 = hs[770u + e];\n        uint n64 = hs[1026u + e];\n",
     "        uint lst = tlst[e];\n        uint n16 = tn16[e];\n        uint n64 = tn64[e];\n"),
    ("        X[16] = lgap[g];\n", "        X[16] = tlg[e];\n"),
    ("        X[17] = prior[T * 256u + e];\n", "        X[17] = tpri[e];\n"),
    ("            float zi = X[i] - mu[i];\n            zi = zi / sd[i];\n",
     "            float zi = X[i] - tmu[i];\n            zi = zi / tsd[i];\n"),
    ("h += Zt[c * 19u + i] * W1[i * 32u + k];", "h += Zt[c * 19u + i] * tW1[i * 32u + k];"),
    ("            h = h + E1[(uint)(T - 1) * 32u + k];\n            h = h + b1[k];\n",
     "            h = h + tE1[k];\n            h = h + tb1[k];\n"),
    ("z += At[j * 32u + k] * w2[k];", "z += At[j * 32u + k] * tw2[k];"),
    ("        z = z + b2[0];\n", "        z = z + tb2[0];\n"),
]


def staged_src():
    """_F16_SRC with the staging replacements (each asserted to occur exactly once)."""
    src = O._F16_SRC
    for a, b in REPL:
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    return src


def f16s_kernel(tap=False):
    """The staged f16 finish; same inputs, outputs and launch arguments (offload2.f16_kw) as offload2.f16_kernel."""
    src = staged_src().replace("LOGEPS", f"0x{O.F16_LOGEPS:08x}u")
    for k, v in O._F16_TAP.items():
        src = src.replace(k, v if tap else "")
    outs = ["done"] + ([n for n, _, _ in O._F16_TAP_OUT] if tap else [])
    return mx.fast.metal_kernel(
        name="fq4_f16stage" + ("tap" if tap else ""),
        input_names=["part", "lmy", "cv", "lg3", "hist", "prev", "mu", "sd", "W1", "E1", "b1", "w2", "b2", "prior",
                     "lgap", "fbuf", "pring"],
        output_names=outs, source=src, header=O.HEADER, atomic_outputs=False)
