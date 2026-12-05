"""GPU facts the prefill GEMM kernels were tuned around (HARDWARE.md, "Prefill MoE kernel"): re-run on a new Mac.

1. Peak simdgroup MMA rate, half x half with float vs half accumulators (16 independent 8x8
   accumulators per simdgroup, no memory traffic).
2. Whether integer ALU work overlaps with MMAs: the same MMA loop with a chain of dequant-like integer
   ops feeding each B fragment, vs MMAs alone and the ALU chain alone. On the M1 Max the times add
   up (overlap ~0.2): every op on a kernel's dequant path costs MMA time, which is why the NVFP4
   kernel dequantizes in registers with as few ops as possible.
3. MMA rate by operand type and by number of independent accumulator chains (float x float vs
   half x half, float accumulators). On the M1 Max both run at the same rate (wall-timed here: 1 chain
   ~6 TFLOP/s, 4 chains ~8.5, 8 chains ~8.9; GPU-timed ~10% higher), so half Q/P fragments in
   attention_tq would buy registers only. If half is clearly faster on a new GPU, retry them
   (HARDWARE.md, "T-query global attention").
usage: PYTHONPATH=. python tools/mma_bench.py     (~15 s, GPU-heavy; don't run alongside other work)
"""
import time

import mlx.core as mx

N_TG, TG = 2048, 128  # threadgroups x threads: enough to fill any Apple GPU


def best_ms(f, n=5):
    mx.eval(f())
    t = 1e9
    for _ in range(n):
        t0 = time.perf_counter()
        mx.eval(f())
        t = min(t, time.perf_counter() - t0)
    return t * 1e3


# NI x NF accumulators; per k-step and B fragment, OPS rounds of a 7-op integer chain make the next B
# (MMA=0: chain only; OPS=0: MMAs only). The results feed the output, so nothing is dead code.
SRC = r"""
    simdgroup_matrix<half, 8, 8> A[NI], B[NF];
    simdgroup_matrix<ACC, 8, 8> C[NF][NI];
    const uint lane = thread_index_in_simdgroup;
    uint w[NF];
    _Pragma("clang loop unroll(full)")
    for (int f = 0; f < NF; ++f) {
        w[f] = lane * 2654435761u + f;
        B[f].thread_elements()[0] = half(0.25f);
        B[f].thread_elements()[1] = half(0.5f + f);
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < NI; ++i) C[f][i] = make_filled_simdgroup_matrix<ACC, 8, 8>(0);
    }
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < NI; ++i) {
        A[i].thread_elements()[0] = half(lane * 0.001f + i);
        A[i].thread_elements()[1] = half(0.5f);
    }
    for (int it = 0; it < ITERS; ++it) {
        _Pragma("clang loop unroll(full)")
        for (int f = 0; f < NF; ++f) {
            if (OPS > 0) {
                uint t = w[f] >> (it & 7);
                _Pragma("clang loop unroll(full)")
                for (int o = 0; o < OPS; ++o) t = ((t & 0x00070007u) << 9) | ((t & 0x00080008u) << 3) ^ (t >> 5);
                const half2 h = as_type<half2>(t);
                B[f].thread_elements()[0] = h.x;
                B[f].thread_elements()[1] = h.y;
                w[f] += t;
            }
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < NI; ++i)
                if (MMA) simdgroup_multiply_accumulate(C[f][i], A[i], B[f], C[f][i]);
        }
    }
    float s = 0;
    _Pragma("clang loop unroll(full)")
    for (int f = 0; f < NF; ++f) {
        s += float(w[f] & 1u);
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < NI; ++i) s += float(C[f][i].thread_elements()[0]);
    }
    out[thread_position_in_grid.x] = s;
"""
_K = {}


def run(ops, mma, acc="float", ni=4, nf=4, iters=512):
    key = (ops, mma, acc, ni, nf)
    if key not in _K:
        _K[key] = mx.fast.metal_kernel(name="mma_bench_" + "_".join(map(str, key)), input_names=["dummy"],
                                       output_names=["out"], source=SRC.replace("ACC", acc))
    k, d = _K[key], mx.zeros((1,))
    return best_ms(lambda: k(inputs=[d], template=[("NI", ni), ("NF", nf), ("OPS", ops), ("MMA", int(mma)),
                                                    ("ITERS", iters)],
                             grid=(N_TG * TG, 1, 1), threadgroup=(TG, 1, 1),
                             output_shapes=[(N_TG * TG,)], output_dtypes=[mx.float32])[0])


flops = N_TG * TG // 32 * 512 * 16 * 2 * 512  # simdgroups x iters x MMAs x 2 x 8^3
for acc in ("float", "half"):
    t = run(0, True, acc)
    print(f"MMA peak, {acc} accumulators: {t:.2f} ms = {flops / t / 1e9:.2f} TFLOP/s")

print("integer ALU chain feeding the MMAs (4 MMAs per B fragment):")
t_mma = run(0, True)
for ops in (1, 2, 4):
    both, alu = run(ops, True), run(ops, False)
    print(f"  {7 * ops / 4:4.1f} ALU ops per MMA: MMAs + ALU {both:6.2f} ms, MMAs alone {t_mma:6.2f}, ALU alone {alu:6.2f}"
          f"  -> overlap {1 - (both - t_mma) / alu:.2f} (1 = ALU hidden, 0 = times add up)")

# Operand types x accumulator chains: NC independent 8x8 accumulators, each step one MMA per chain.
SRC3 = r"""
    simdgroup_matrix<OPT, 8, 8> A[2], B[2];
    simdgroup_matrix<float, 8, 8> C[NC];
    const uint lane = thread_index_in_simdgroup;
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 2; ++i) {
        A[i].thread_elements()[0] = OPT(lane * 0.001f + i); A[i].thread_elements()[1] = OPT(0.5f);
        B[i].thread_elements()[0] = OPT(0.25f); B[i].thread_elements()[1] = OPT(0.5f - i);
    }
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < NC; ++i) C[i] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    for (int it = 0; it < ITERS; ++it) {
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < NC; ++i) simdgroup_multiply_accumulate(C[i], A[i & 1], B[(i >> 1) & 1], C[i]);
    }
    float s = 0;
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < NC; ++i) s += C[i].thread_elements()[0] + C[i].thread_elements()[1];
    out[thread_position_in_grid.x] = s;
"""
print("MMA rate by operand type and independent accumulator chains (float accumulators):")
for op in ("float", "half"):
    for nc in (1, 4, 8):
        k = mx.fast.metal_kernel(name=f"mma_bench3_{op}_{nc}", input_names=["dummy"], output_names=["out"],
                                 source=SRC3.replace("OPT", op))
        its = 4096 // nc
        t = best_ms(lambda: k(inputs=[mx.zeros((1,))], template=[("NC", nc), ("ITERS", its)],
                              grid=(N_TG * TG, 1, 1), threadgroup=(TG, 1, 1),
                              output_shapes=[(N_TG * TG,)], output_dtypes=[mx.float32])[0])
        f3 = N_TG * TG // 32 * its * nc * 2 * 512
        print(f"  {op:5s} x {op:5s}, {nc} chain{'s' if nc > 1 else ' '}: {t:6.2f} ms = {f3 / t / 1e9:5.2f} TFLOP/s")
