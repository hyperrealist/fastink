"""The QSA indexer's block scores in decode, bit-exact with stock, reading the bf16 block keys (no f32 mirror).

Stock (mlx-vlm 0.8.3, and fastq4/qsaidx.py until now): scores = q32 @ block_keys.astype(float32)^T, with q32
(1, NH, 1, 128) float32 and the block keys (1, 1, N, 128). MLX 0.32.5 (mlx/backend/metal/matmul.cpp) folds the 4 heads
into M = 4 (the keys are broadcast over heads), has no gemv for M = 4 (gemv_wide needs architecture gen >= 15 and
half types; M1 is gen 13), no split-K (K = 128 < N), and runs the regular steel GEMM: on this M1 Max ('s', "medium
device") steel_gemm_fused_nt_float32_float32_bm64_bn64_bk16_wm2_wn2. A 64-row tile for 4 rows: 15/16 of its MMA work
and its A loads are padding, and it reads the keys as float32 (twice the bytes).

The GEMM's arithmetic per output element (steel/gemm/mma.h, BlockMMA::mma and tile_matmad): an 8x8 float accumulator
fragment, zero at the start (MMATile's val_frags), then for k = 0, 8, ..., 120 in order one
simdgroup_multiply_accumulate(C, A, B, C) with A the 8x8 fragment of q32 rows (row i = head i, rows past NH zero, as
load_safe fills them) at columns k..k+7 and B the 8x8 fragment of keys^T at rows k..k+7, columns = 8 consecutive
blocks. The element's place in its fragment is (head, block % 8) there and here. This kernel issues the same 16
simdgroup_multiply_accumulate calls on the same fragment values (bf16 to float is exact), in the same order, so each
score has the same bits. Checked against stock in fastq4/check_qsascore.py.

Layout: each simdgroup owns FR fragments of 8 consecutive blocks (a threadgroup holds SG simdgroups). Per fragment it
copies the 8 bf16 rows into its own 2 KB of threadgroup memory (16-byte loads, rows past N zero; simdgroup barriers
only), then runs the 16 MMAs with the q32 fragments held in registers. Rows of q32 past NH and the scores of blocks
past N are not written. Dev timing (2026-12-10, exploratory, scratchpad qsascore_v2.py; 10 buffers rotated, 40 calls
per eval, best of 5): this layout 35.5 us at 32,768 blocks, stock 91.7; a threadgroup-wide staging with a threadgroup
barrier 136 (slower than stock), direct 2-byte device loads 38.5, simdgroup_load of bf16 then convert 47-56. All of them
bit-equal to stock. About 11-14 us of each number is the per-call cost of that harness (2,048 blocks: 14.7).

usage: qsascore.scores(q32, block_keys)   q32 (1, NH, 1, 128) float32, block_keys (1, 1, N, 128) bfloat16 (a leading
       slice of a bigger buffer is fine: it is row-contiguous) -> (1, NH, 1, N) float32
"""
import mlx.core as mx

HD = 128
SG = 4                 # simdgroups per threadgroup
FR = 2                 # 8-block fragments per simdgroup (4x2 and 4x4 tied in the dev timing)
_K = {}

_SRC = """
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int N = bk_shape[2];

    // MLX's 8x8 fragment layout (steel/gemm/mma.h BaseMMAFrag<T, 8, 8>::get_coord): this lane holds the elements
    // (fm, fn) and (fm, fn + 1)
    const short qid = short(lane) / 4;
    const short fm = (qid & 4) + ((short(lane) / 2) % 4);
    const short fn = (qid & 2) * 2 + (short(lane) % 2) * 2;

    // A: q32 rows (heads) at columns kb * 8 + fn, + 1; rows past NH zero
    simdgroup_matrix<float, 8, 8> Am[16];
    #pragma clang loop unroll(full)
    for (short kb = 0; kb < 16; ++kb) {
        float a0 = 0.0f, a1 = 0.0f;
        if (fm < NH) {
            a0 = q[fm * 128 + kb * 8 + fn];
            a1 = q[fm * 128 + kb * 8 + fn + 1];
        }
        Am[kb].thread_elements()[0] = a0;
        Am[kb].thread_elements()[1] = a1;
    }

    constexpr int LD = 128 + 8;                       // bf16 row stride in threadgroup memory (16-byte aligned)
    threadgroup bfloat16_t sb[SG * 8 * LD];
    threadgroup bfloat16_t* my = sb + sg * 8 * LD;    // this simdgroup's 8 rows
    const int base = (int(threadgroup_position_in_grid.x) * SG + int(sg)) * FR * 8;
    for (short f = 0; f < FR; ++f) {
        const int nb = base + f * 8;                  // first block of this fragment
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {               // 8 rows x 256 bytes = 128 16-byte loads, 4 per lane
            const int v = int(lane) + 32 * j;
            const int r = v >> 4, c = (v & 15) * 8;
            uint4 x = uint4(0u);
            if (nb + r < N) {
                x = *((const device uint4*)(bk + size_t(nb + r) * 128u + uint(c)));
            }
            *((threadgroup uint4*)(my + r * LD + c)) = x;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_matrix<float, 8, 8> C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma clang loop unroll(full)
        for (short kb = 0; kb < 16; ++kb) {
            // B = keys^T: element (k, n) = key[block nb + n][kb * 8 + k]; this lane: k = fm, n = fn and fn + 1
            simdgroup_matrix<float, 8, 8> Bm;
            Bm.thread_elements()[0] = static_cast<float>(my[fn * LD + kb * 8 + fm]);
            Bm.thread_elements()[1] = static_cast<float>(my[(fn + 1) * LD + kb * 8 + fm]);
            simdgroup_multiply_accumulate(C, Am[kb], Bm, C);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);  // the reads are done before the next fragment's copy
        if (fm < NH) {
            const int n = nb + fn;
            if (n < N) {
                out[size_t(fm) * size_t(N) + size_t(n)] = C.thread_elements()[0];
            }
            if (n + 1 < N) {
                out[size_t(fm) * size_t(N) + size_t(n + 1)] = C.thread_elements()[1];
            }
        }
    }
"""


def _kernel():
    if "k" not in _K:
        _K["k"] = mx.fast.metal_kernel(name="fastq4_qsascore", input_names=["q", "bk"], output_names=["out"],
                                       source=_SRC, ensure_row_contiguous=True)
    return _K["k"]


def scores(q32, block_keys, sg=None, fr=None):
    """q32 (1, NH, 1, 128) float32 (2 <= NH <= 8), block_keys (1, 1, N, 128) bfloat16 (N > 128) -> (1, NH, 1, N)
    float32, the same bits as q32 @ block_keys.astype(float32).transpose(0, 1, 3, 2). Outside those bounds MLX picks
    other kernels (NH = 1: gemv; N <= 128: split-K), with other arithmetic."""
    _, nh, one, hd = q32.shape
    n = block_keys.shape[2]
    assert q32.dtype == mx.float32 and one == 1 and hd == HD and 2 <= nh <= 8
    assert block_keys.dtype == mx.bfloat16 and block_keys.shape[:2] == (1, 1) and block_keys.shape[3] == HD and n > HD
    sg, fr = sg or SG, fr or FR
    blk = sg * fr * 8
    g = -(-n // blk)
    return _kernel()(inputs=[q32, block_keys], template=[("NH", nh), ("SG", sg), ("FR", fr)],
                     grid=(g * sg * 32, 1, 1), threadgroup=(sg * 32, 1, 1),
                     output_shapes=[(1, nh, 1, n)], output_dtypes=[mx.float32])[0]
