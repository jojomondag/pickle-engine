// GDN prefill recurrence: a chunked (WY) form over the leading T - T%CK tokens and the per-token
// recurrent kernel for the tail. Two scans, selected by PICKLE_GDN_SCAN (default: tensor cores):
//
//   tc   (default) Basalt's gdn_prompt design: chunks of CK=16 tokens. gdn_prepare builds, per
//        (chunk, value head), the L2-normalized BF16 q/k packet, the (I + L)^-1 diag(beta) WY solve
//        and the decayed q.k products on the tensor cores (m16n8k16 BF16, m16n8k8 TF32); gdn_chunk
//        carries the FP32 [key][value] state stripe in registers across all chunks (2-deep cp.async
//        pipeline), one CTA per (value head, 64-column stripe). Adapted from Basalt
//        src/kernels/cuda/gdn_prompt.cu: qh = h/2 (qwengine grouping), the global state stays
//        [head][v][k] (transposed into the register stripe on load/store), conv_out is BF16, and the
//        output is written BF16 to core (rounded before the out-norm, as the FP32 path does).
//
//   fp32 the original FP32-accurate chunked (WY) form (chunk 64, SIMT FMA throughout), kept for A/B.
//        Stage structure follows cinference's chunked Gated DeltaNet (prepare WY -> state passing ->
//        output, cinference:src/ops/linear_attention/gated_delta_net/chunked @ 383e5db, see NOTICE)
//        and the math of HF torch_chunk_gated_delta_rule. Unlike cinference (BF16 intermediates +
//        TF32 MMA) every intermediate and every multiply-add here is FP32 (SIMT FMA), so the chunked
//        path matches the FP64 recurrence to FP32 accuracy.
//
// Per chunk of CK tokens and value head h (Q/K head h/2), with G_t = sum_{s<=t} g_s:
//   L[i][j]   = beta_i e^{G_i-G_j} (k_i . k_j)          (i > j)
//   Aqk[i][j] = e^{G_i-G_j} (q_i . k_j)                 (i >= j)
//   (I + L) [U | W] = [beta v | beta e^{G} k]           (forward substitution)
//   v_new     = U - W S^T
//   o_t       = scale * ((q_t e^{G_t}) S^T + sum_{s<=t} Aqk[t][s] v_new_s)
//   S         = S e^{G_last} + sum_t v_new_t (k_t e^{G_last-G_t})^T
// with S stored [v][k] (qwengine/cinference layout) and q, k L2-normalized in FP32.

#include "kernels/fast_prefill.h"
#include "kernels/gdn/gdn.h"
#include "kernels/gdn/layout.h"
#include "kernels/gdn/recurrent.cuh"

#include "core/device.h"
#include "kernels/common/mma.cuh"

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace qwengine::kernels {
namespace gdn {

// ---------------------------------------------------------------------------------------------
// Direct per-token form for the prefill tail and short prefills (any width, eager). q/k are the
// raw BF16 columns of the conv output and are L2-normalized in-kernel.

struct DirectParams {
    const __nv_bfloat16* q;
    const __nv_bfloat16* k;
    std::int64_t qk_ld;
    const __nv_bfloat16* v;
    std::int64_t v_ld;
    const float* g;
    const float* beta;
    const float* state_read;
    float* state_write;
    __nv_bfloat16* out;
    std::int32_t width;
};

__device__ __forceinline__ void load_normalized_lane(float (&key)[kQkPerLane],
                                                     const __nv_bfloat16* base,
                                                     std::uint32_t dqk_base, int lane) {
    const RawQkLane raw = load_raw_qk_lane(base, dqk_base);
    const float scale   = head_l2_scale(lane_sumsq(raw.value), lane);
#pragma unroll
    for (int c = 0; c < kQkPerLane; ++c) { key[c] = raw.value[c] * scale; }
}

__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    gdn_direct_kernel(const __grid_constant__ DirectParams p) {
    const int lane                 = static_cast<int>(threadIdx.x);
    const int warp                 = static_cast<int>(threadIdx.y);
    const std::uint32_t value_head = blockIdx.x;
    const std::uint32_t qk_head    = value_head / kGroup;
    const std::uint32_t dv_base =
        static_cast<std::uint32_t>(blockIdx.z * kBlockDv + warp * kDvPerWarp);
    const std::uint32_t dqk_base = static_cast<std::uint32_t>(lane * kQkPerLane);
    const std::int64_t head_offset = static_cast<std::int64_t>(value_head) * kStateDim * kStateDim;
    const int owned_row            = (lane >> 3) & (kDvPerWarp - 1);

    __align__(16) float state[kDvPerWarp][kQkPerLane];
    load_state_tile(state, p.state_read + head_offset, dv_base, dqk_base);

    for (std::int32_t token = 0; token < p.width; ++token) {
        float key[kQkPerLane];
        load_normalized_lane(key, p.k + token * p.qk_ld + qk_head * kStateDim, dqk_base, lane);
        const std::int64_t gate = static_cast<std::int64_t>(token) * kValueHeadCount + value_head;
        const float alpha       = expf(p.g[gate]);
        const float beta        = p.beta[gate];
        const float v_r = __bfloat162float(p.v[token * p.v_ld + value_head * kStateDim + dv_base +
                                               owned_row]);

        float partial[kDvPerWarp];
        row_partials(state, key, partial);
        const float owned_delta = gdn_delta(beta, v_r, alpha, gdn_row_sums(partial, lane));
#pragma unroll
        for (int r = 0; r < kDvPerWarp; ++r) {
            const float delta = __shfl_sync(kFullWarpMask, owned_delta, r * 8);
#pragma unroll
            for (int c = 0; c < kQkPerLane; ++c) {
                state[r][c] = gdn_update(alpha, state[r][c], delta, key[c]);
            }
        }

        float query[kQkPerLane];
        load_normalized_lane(query, p.q + token * p.qk_ld + qk_head * kStateDim, dqk_base, lane);
        row_partials(state, query, partial);
        const float attn_val = gdn_row_sums(partial, lane);
        if ((lane & 7) == 0) {
            p.out[static_cast<std::int64_t>(token) * gdn_dims::kValueDim +
                  static_cast<std::int64_t>(value_head) * kStateDim + dv_base + owned_row] =
                __float2bfloat16(attn_val * kOutputScale);
        }
    }
    store_state_tile(state, p.state_write + head_offset, dv_base, dqk_base);
}

} // namespace gdn

namespace {

using namespace gdn_dims;

constexpr int kBT      = 64;        // chunk tokens
constexpr int kD       = 128;       // head dim
constexpr int kPad     = kD + 4;    // padded FP32 row stride of [64][128] smem tiles
constexpr int kApad    = kBT + 4;   // padded row stride of [64][64] smem tiles
constexpr int kThreads = 256;
constexpr int kVTile   = 16;        // value rows per scan CTA
constexpr std::size_t kAlign = 256;

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("gdn_prefill: ") + message); }
}

bool aligned(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

struct ChunkBuffers {
    float* qn;     // [Tf][16][128] L2-normalized q
    float* kn;     // [Tf][16][128] L2-normalized k
    float* U;      // [Tf][48][128]
    float* W;      // [Tf][48][128]
    float* aqk;    // [C][48][64][64]
    float* eg;     // [Tf][48]  e^{G_t}
    float* ekd;    // [Tf][48]  e^{G_63 - G_t}
    float* dlast;  // [C][48]   e^{G_63}
};

struct PrefillLayout {
    gdn::LayoutRegion qn, kn, U, W, aqk, eg, ekd, dlast;
    std::size_t total = 0;
};

PrefillLayout plan_prefill(std::int32_t tokens) {
    PrefillLayout layout{};
    const std::size_t full = static_cast<std::size_t>(tokens / kChunk * kChunk);
    if (full == 0) { return layout; }
    const std::size_t chunks = full / kChunk;
    gdn::LayoutBuilder b;
    layout.qn    = b.add(full * kKeyDim * sizeof(float), kAlign, "GDN normalized q");
    layout.kn    = b.add(full * kKeyDim * sizeof(float), kAlign, "GDN normalized k");
    layout.U     = b.add(full * kValueDim * sizeof(float), kAlign, "GDN U");
    layout.W     = b.add(full * kValueDim * sizeof(float), kAlign, "GDN W");
    layout.aqk   = b.add(chunks * kValueHeads * kBT * kBT * sizeof(float), kAlign, "GDN Aqk");
    layout.eg    = b.add(full * kValueHeads * sizeof(float), kAlign, "GDN e^G");
    layout.ekd   = b.add(full * kValueHeads * sizeof(float), kAlign, "GDN key decay");
    layout.dlast = b.add(chunks * kValueHeads * sizeof(float), kAlign, "GDN chunk decay");
    layout.total = b.finish(kAlign, "GDN prefill workspace");
    return layout;
}

__device__ __forceinline__ float4 ld4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ void st4(float* p, float4 v) { *reinterpret_cast<float4*>(p) = v; }
__device__ __forceinline__ float4 scale4(float4 v, float s) {
    return make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
}
// acc + a . b over 4 lanes, in order.
__device__ __forceinline__ float dot4(float4 a, float4 b, float acc) {
    acc = fmaf(a.x, b.x, acc);
    acc = fmaf(a.y, b.y, acc);
    acc = fmaf(a.z, b.z, acc);
    return fmaf(a.w, b.w, acc);
}

// One warp per 128-wide head row; rows [0, Tf*16) are q heads, [Tf*16, 2*Tf*16) are k heads.
// The scale is formed as in the recurrent kernels; the normalized values stay FP32.
__global__ void __launch_bounds__(256)
    l2norm_qk_kernel(const __nv_bfloat16* __restrict__ conv_out, float* __restrict__ qn,
                     float* __restrict__ kn, std::int64_t head_rows) {
    const int lane         = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x) * 8 + threadIdx.x / kWarpSize;
    if (row >= 2 * head_rows) { return; }
    const bool is_key     = row >= head_rows;
    const std::int64_t r  = is_key ? row - head_rows : row;
    const std::int64_t t  = r / kQkHeads;
    const std::int64_t h  = r - t * kQkHeads;
    const std::uint32_t d = static_cast<std::uint32_t>(lane * 4);
    const gdn::RawQkLane raw = gdn::load_raw_qk_lane(
        conv_out + t * kConvChannels + (is_key ? kKeyDim : 0) + h * kHeadDim, d);
    const float scale = gdn::head_l2_scale(gdn::lane_sumsq(raw.value), lane);
    st4((is_key ? kn : qn) + r * kHeadDim + d,
        make_float4(raw.value[0] * scale, raw.value[1] * scale, raw.value[2] * scale,
                    raw.value[3] * scale));
}

// Stage 1, one CTA per (chunk, value head): decays, L, Aqk and the WY solve for U and W.
constexpr int kPrepareSmemFloats = 2 * kBT * kPad + kBT * kBT + 3 * kBT;

__global__ void __launch_bounds__(kThreads)
    chunk_prepare_kernel(const __nv_bfloat16* __restrict__ v, const float* __restrict__ g,
                         const float* __restrict__ beta, ChunkBuffers ws) {
    extern __shared__ float4 smem4[];
    float* const Ks   = reinterpret_cast<float*>(smem4);  // [64][kPad]
    float* const Qs   = Ks + kBT * kPad;                    // [64][kPad]
    float* const L    = Qs + kBT * kPad;                    // [64][64]
    float* const G    = L + kBT * kBT;                      // [64]
    float* const Bt   = G + kBT;                            // [64] beta
    float* const BtEg = Bt + kBT;                           // [64] beta e^{G}

    const int tid          = static_cast<int>(threadIdx.x);
    const int chunk        = static_cast<int>(blockIdx.x);
    const int h            = static_cast<int>(blockIdx.y);
    const int qh           = h / (kValueHeads / kQkHeads);
    const std::int64_t t0  = static_cast<std::int64_t>(chunk) * kBT;

    for (int i = tid; i < kBT * (kD / 4); i += kThreads) {
        const int r  = i / (kD / 4);
        const int c4 = (i % (kD / 4)) * 4;
        const std::int64_t src = ((t0 + r) * kQkHeads + qh) * kD + c4;
        st4(Ks + r * kPad + c4, ld4(ws.kn + src));
        st4(Qs + r * kPad + c4, ld4(ws.qn + src));
    }
    if (tid < kBT) {
        Bt[tid] = beta[(t0 + tid) * kValueHeads + h];
        G[tid]  = g[(t0 + tid) * kValueHeads + h];
    }
    __syncthreads();
    if (tid == 0) {
        float running = 0.0f;
        for (int t = 0; t < kBT; ++t) {
            running += G[t];
            G[t] = running;
        }
    }
    __syncthreads();
    if (tid < kBT) {
        const float eg = expf(G[tid]);
        BtEg[tid]      = Bt[tid] * eg;
        ws.eg[(t0 + tid) * kValueHeads + h]  = eg;
        ws.ekd[(t0 + tid) * kValueHeads + h] = expf(G[kBT - 1] - G[tid]);
        if (tid == 0) { ws.dlast[chunk * kValueHeads + h] = expf(G[kBT - 1]); }
    }

    // K K^T and Q K^T: thread (ti, tj) owns rows ti + 16a and columns tj + 16b.
    {
        const int ti = tid / 16;
        const int tj = tid % 16;
        float kk[4][4] = {};
        float qk[4][4] = {};
        for (int c = 0; c < kD; c += 4) {
            float4 ki[4], qi[4], kj[4];
#pragma unroll
            for (int a = 0; a < 4; ++a) {
                ki[a] = ld4(Ks + (ti + 16 * a) * kPad + c);
                qi[a] = ld4(Qs + (ti + 16 * a) * kPad + c);
                kj[a] = ld4(Ks + (tj + 16 * a) * kPad + c);
            }
#pragma unroll
            for (int a = 0; a < 4; ++a) {
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    kk[a][b] = dot4(ki[a], kj[b], kk[a][b]);
                    qk[a][b] = dot4(qi[a], kj[b], qk[a][b]);
                }
            }
        }
        float* const aqk = ws.aqk + (static_cast<std::int64_t>(chunk) * kValueHeads + h) * kBT * kBT;
#pragma unroll
        for (int a = 0; a < 4; ++a) {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int i       = ti + 16 * a;
                const int j       = tj + 16 * b;
                // Select rather than multiply: e^{G_i - G_j} may overflow above the diagonal.
                const float decay = i >= j ? expf(G[i] - G[j]) : 0.0f;
                L[i * kBT + j]    = i > j ? Bt[i] * kk[a][b] * decay : 0.0f;
                aqk[i * kBT + j]  = i >= j ? qk[a][b] * decay : 0.0f;
            }
        }
    }
    __syncthreads();

    // Forward substitution, one column per thread: columns 0..127 solve U, 128..255 solve W.
    const bool is_u = tid < kD;
    const int col   = tid & (kD - 1);
    const __nv_bfloat16* vcol = v + t0 * kConvChannels + static_cast<std::int64_t>(h) * kD + col;
    float x[kBT];
#pragma unroll
    for (int i = 0; i < kBT; ++i) {
        float rhs = is_u ? Bt[i] * __bfloat162float(vcol[static_cast<std::int64_t>(i) * kConvChannels])
                         : BtEg[i] * Ks[i * kPad + col];
#pragma unroll
        for (int j = 0; j < i; ++j) { rhs = fmaf(-L[i * kBT + j], x[j], rhs); }
        x[i] = rhs;
    }
    float* const dst = (is_u ? ws.U : ws.W) + (t0 * kValueHeads + h) * kD + col;
#pragma unroll
    for (int i = 0; i < kBT; ++i) { dst[static_cast<std::int64_t>(i) * kValueDim] = x[i]; }
}

// Stage 2, one CTA per (value head, 16-row value tile), sequential over chunks: v_new, outputs and
// the state update. The state tile stays in shared memory for the whole sequence.
constexpr int kScanSmemFloats = kVTile * kPad + kBT * kPad + kBT * kApad + kBT * kVTile + 2 * kBT;

__global__ void __launch_bounds__(kThreads)
    chunk_scan_kernel(const float* state_in, float* state_out, __nv_bfloat16* __restrict__ out,
                      ChunkBuffers ws, int chunks) {
    extern __shared__ float4 smem4[];
    float* const S   = reinterpret_cast<float*>(smem4);  // [16][kPad] state rows v0..v0+15
    float* const buf = S + kVTile * kPad;                  // [64][kPad] W, then Q e^G, then K decay
    float* const A   = buf + kBT * kPad;                   // [64][kApad]
    float* const Vn  = A + kBT * kApad;                    // [64][16]
    float* const eg  = Vn + kBT * kVTile;                  // [64]
    float* const ekd = eg + kBT;                           // [64]

    const int tid  = static_cast<int>(threadIdx.x);
    const int h    = static_cast<int>(blockIdx.x);
    const int qh   = h / (kValueHeads / kQkHeads);
    const int v0   = static_cast<int>(blockIdx.y) * kVTile;
    const std::int64_t state_base = (static_cast<std::int64_t>(h) * kD + v0) * kD;

    for (int i = tid; i < kVTile * (kD / 4); i += kThreads) {
        const int r  = i / (kD / 4);
        const int c4 = (i % (kD / 4)) * 4;
        st4(S + r * kPad + c4, ld4(state_in + state_base + r * kD + c4));
    }

    // Phases a/b: thread (t, vg) owns token t and value rows vg + 4r (phase c has its own tiling).
    const int t  = tid / 4;
    const int vg = tid % 4;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const std::int64_t t0 = static_cast<std::int64_t>(chunk) * kBT;
        for (int i = tid; i < kBT * (kD / 4); i += kThreads) {
            const int r  = i / (kD / 4);
            const int c4 = (i % (kD / 4)) * 4;
            st4(buf + r * kPad + c4, ld4(ws.W + ((t0 + r) * kValueHeads + h) * kD + c4));
        }
        if (tid < kBT) {
            eg[tid]  = ws.eg[(t0 + tid) * kValueHeads + h];
            ekd[tid] = ws.ekd[(t0 + tid) * kValueHeads + h];
        }
        float acc[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            acc[r] = ws.U[((t0 + t) * kValueHeads + h) * kD + v0 + vg + 4 * r];
        }
        __syncthreads();

        // (a) v_new = U - W S^T.
        for (int c = 0; c < kD; c += 4) {
            const float4 w = ld4(buf + t * kPad + c);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float4 s = ld4(S + (vg + 4 * r) * kPad + c);
                acc[r] = fmaf(-w.x, s.x, acc[r]);
                acc[r] = fmaf(-w.y, s.y, acc[r]);
                acc[r] = fmaf(-w.z, s.z, acc[r]);
                acc[r] = fmaf(-w.w, s.w, acc[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) { Vn[t * kVTile + vg + 4 * r] = acc[r]; }
        __syncthreads();

        // (b) outputs from the pre-chunk state and the intra-chunk term.
        for (int i = tid; i < kBT * (kD / 4); i += kThreads) {
            const int r  = i / (kD / 4);
            const int c4 = (i % (kD / 4)) * 4;
            st4(buf + r * kPad + c4,
                scale4(ld4(ws.qn + ((t0 + r) * kQkHeads + qh) * kD + c4), eg[r]));
        }
        const float* const aqk = ws.aqk + (static_cast<std::int64_t>(chunk) * kValueHeads + h) * kBT * kBT;
        for (int i = tid; i < kBT * (kBT / 4); i += kThreads) {
            const int r  = i / (kBT / 4);
            const int c4 = (i % (kBT / 4)) * 4;
            st4(A + r * kApad + c4, ld4(aqk + r * kBT + c4));
        }
        __syncthreads();
        float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int c = 0; c < kD; c += 4) {
            const float4 q = ld4(buf + t * kPad + c);
#pragma unroll
            for (int r = 0; r < 4; ++r) { o[r] = dot4(q, ld4(S + (vg + 4 * r) * kPad + c), o[r]); }
        }
        for (int s = 0; s <= t; s += 4) {
            const float4 a = ld4(A + t * kApad + s);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int vr = vg + 4 * r;
                o[r] = fmaf(a.x, Vn[(s + 0) * kVTile + vr], o[r]);
                o[r] = fmaf(a.y, Vn[(s + 1) * kVTile + vr], o[r]);
                o[r] = fmaf(a.z, Vn[(s + 2) * kVTile + vr], o[r]);
                o[r] = fmaf(a.w, Vn[(s + 3) * kVTile + vr], o[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            out[(t0 + t) * kValueDim + static_cast<std::int64_t>(h) * kD + v0 + vg + 4 * r] =
                __float2bfloat16_rn(o[r] * gdn::kOutputScale);
        }
        __syncthreads();

        // (c) S = S e^{G_63} + sum_t v_new_t (k_t e^{G_63 - G_t})^T.
        for (int i = tid; i < kBT * (kD / 4); i += kThreads) {
            const int r  = i / (kD / 4);
            const int c4 = (i % (kD / 4)) * 4;
            st4(buf + r * kPad + c4,
                scale4(ld4(ws.kn + ((t0 + r) * kQkHeads + qh) * kD + c4), ekd[r]));
        }
        const float dl = ws.dlast[chunk * kValueHeads + h];
        __syncthreads();
        {
            // Thread (vq, kq, half): state rows 4vq..4vq+3, key columns 4kq..4kq+3, tokens
            // [32 half, 32 half + 32). The upper half's partial sums go through A (free after
            // phase b) and the lower half adds them after its own tokens.
            const int vq   = tid / 64;
            const int kq   = (tid / 2) % 32;
            const int half = tid % 2;
            float4 st[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                st[r] = half == 0 ? scale4(ld4(S + (4 * vq + r) * kPad + 4 * kq), dl)
                                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
#pragma unroll 4
            for (int i = 0; i < kBT / 2; ++i) {
                const int tt    = half * (kBT / 2) + i;
                const float4 kd = ld4(buf + tt * kPad + 4 * kq);
                const float4 vn = ld4(Vn + tt * kVTile + 4 * vq);
                const float vr[4] = {vn.x, vn.y, vn.z, vn.w};
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    st[r].x = fmaf(kd.x, vr[r], st[r].x);
                    st[r].y = fmaf(kd.y, vr[r], st[r].y);
                    st[r].z = fmaf(kd.z, vr[r], st[r].z);
                    st[r].w = fmaf(kd.w, vr[r], st[r].w);
                }
            }
            float* const partial = A;  // [16][128]
            if (half == 1) {
#pragma unroll
                for (int r = 0; r < 4; ++r) { st4(partial + (4 * vq + r) * kD + 4 * kq, st[r]); }
            }
            __syncthreads();
            if (half == 0) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float4 p = ld4(partial + (4 * vq + r) * kD + 4 * kq);
                    st4(S + (4 * vq + r) * kPad + 4 * kq,
                        make_float4(st[r].x + p.x, st[r].y + p.y, st[r].z + p.z, st[r].w + p.w));
                }
            }
        }
        __syncthreads();
    }

    for (int i = tid; i < kVTile * (kD / 4); i += kThreads) {
        const int r  = i / (kD / 4);
        const int c4 = (i % (kD / 4)) * 4;
        st4(state_out + state_base + r * kD + c4, ld4(S + r * kPad + c4));
    }
}

// ---------------------------------------------------------------------------------------------
// Tensor-core scan (Basalt's gdn_prompt design), chunks of kCK tokens. q/k are L2-normalized in
// FP32 and rounded to BF16 once; the state stays FP32 in registers ([key][value] order); the
// prediction K S, the solve and the q.k products run on TF32 MMA, Q S and the state update on BF16
// MMA. The global state is [head][v][k]; the register stripe is [key][value], transposed on the
// one-time load/store.

constexpr int kCK     = 16;   // tokens per chunk
constexpr int kDV     = 64;   // value columns per recurrence CTA
constexpr int kMT     = kD / 16;  // key tiles of the register state stripe
constexpr int kNTH    = 256;      // threads of both TC kernels
constexpr float kLog2E = 1.4426950408889634f;

// q/k of one key head and chunk; shared by the key head's value heads (qh = h/2 -> two per key head).
// FP32 (no BF16 rounding): 8 key blocks of [16 token][16 key], each square_index swizzled so the
// recurrence kernel reads a [16][8] f32 A-tile with one ldmatrix.x4 (one float per register, as
// Basalt's matrix_delta does for the solve/mqk). kt is the same k stored transposed ([16 key][16
// token] per key tile) so the K^T Delta state update also reads a non-transposed A-tile.
struct alignas(256) QkChunk {
    float q[8 * kCK * kCK];
    float k[8 * kCK * kCK];
    float kt[8 * kCK * kCK];
};
// With G_i = sum_{t<=i} g_t and L_ij = beta_i exp(G_i - G_j) k_i.k_j (j < i):
// solve = (I + L)^-1 diag(beta), mqk_ij = exp(G_i - G_j) q_i.k_j (j <= i).
struct alignas(256) Control {
    float solve[kCK * kCK];
    float mqk[kCK * kCK];
    float prefix[kCK];  // exp(G_i)
    float suffix[kCK];  // exp(G_last - G_i)
    std::uint32_t pad[32];
};
static_assert(sizeof(QkChunk) == 24576 && sizeof(Control) == 2304, "TC packet sizes");

__host__ __device__ constexpr int vector_index(int row, int col) {
    return row * kD + (col ^ (row * 8));
}
__host__ __device__ constexpr int square_index(int row, int col) {
    return row * kCK + (col ^ (((row >> 1) & 3) * 4));
}
__device__ __forceinline__ int value_index(int row, int col) {
    return row * kDV + (col ^ ((row & 3) * 8));
}

__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ void ldsm_x2(unsigned& r0, unsigned& r1, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                        unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}
__device__ __forceinline__ void ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                          unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], unsigned a0, unsigned a1, unsigned a2,
                                         unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_tf32(float (&c)[4], unsigned a0, unsigned a1, unsigned a2,
                                         unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp16(void* dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr(dst)), "l"(src),
                 "r"(bytes));
}
__device__ __forceinline__ void cp8(void* dst, const void* src, int bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(smem_addr(dst)), "l"(src),
                 "r"(bytes));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N> __device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ float sum16(float v) {
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, 16);
    return v;
}
__device__ __forceinline__ float4 ld4_bf16(const __nv_bfloat16* p) {
    const std::uint32_t u = *reinterpret_cast<const std::uint32_t*>(p);
    const std::uint32_t v = *reinterpret_cast<const std::uint32_t*>(p + 2);
    const float2 a        = bf16x2_bits_to_float2(u);
    const float2 b        = bf16x2_bits_to_float2(v);
    return make_float4(a.x, a.y, b.x, b.y);
}

struct TcLayout {
    gdn::LayoutRegion qk, ctl;
    std::size_t total = 0;
};

TcLayout plan_prefill_tc(std::int32_t tokens) {
    TcLayout layout{};
    const std::size_t chunks = static_cast<std::size_t>(tokens) / kCK;
    if (chunks == 0) { return layout; }
    gdn::LayoutBuilder b;
    layout.qk  = b.add(chunks * kQkHeads * sizeof(QkChunk), kAlign, "GDN TC qk packet");
    layout.ctl = b.add(chunks * kValueHeads * sizeof(Control), kAlign, "GDN TC control");
    layout.total = b.finish(kAlign, "GDN TC prefill workspace");
    return layout;
}

// Stage 1 (TC), one CTA per (chunk, value head): the BF16 q/k packet, the decays, L, mqk and the
// WY solve. Block (chunk, head): row = token in the chunk, 16 threads per row with 8 coordinates.
struct PrepareShared {
    QkChunk qk;
    Control control;
    float prefix[kCK];
    float beta[kCK];
    float lower[kCK * kCK];
};

__global__ void __launch_bounds__(kNTH, 2)
    gdn_prepare_tc_kernel(const __nv_bfloat16* __restrict__ h, const float* __restrict__ gate,
                          const float* __restrict__ beta, float eps, std::int32_t T,
                          QkChunk* __restrict__ qk_out, Control* __restrict__ ctl_out) {
    __shared__ PrepareShared sm;
    const int tid   = static_cast<int>(threadIdx.x);
    const int lane  = tid & 31;
    const int chunk = static_cast<int>(blockIdx.x);
    const int head  = static_cast<int>(blockIdx.y);
    const int qh    = head / (kValueHeads / kQkHeads);
    const int start = chunk * kCK;
    const int length = min(kCK, T - start);
    const int row    = tid / 16;
    const int col    = (tid & 15) * 8;

    float q[8] = {}, k[8] = {};
    if (row < length) {
        const __nv_bfloat16* hq =
            h + static_cast<std::int64_t>(start + row) * kConvChannels + qh * kD + col;
        const float4 q0 = ld4_bf16(hq), q1 = ld4_bf16(hq + 4);
        const float4 k0 = ld4_bf16(hq + kKeyDim), k1 = ld4_bf16(hq + kKeyDim + 4);
        q[0] = q0.x; q[1] = q0.y; q[2] = q0.z; q[3] = q0.w;
        q[4] = q1.x; q[5] = q1.y; q[6] = q1.z; q[7] = q1.w;
        k[0] = k0.x; k[1] = k0.y; k[2] = k0.z; k[3] = k0.w;
        k[4] = k1.x; k[5] = k1.y; k[6] = k1.z; k[7] = k1.w;
    }
    float qs = 0.0f, ks = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { qs = fmaf(q[i], q[i], qs); ks = fmaf(k[i], k[i], ks); }
    const float qi = rsqrtf(sum16(qs) + eps), ki = rsqrtf(sum16(ks) + eps);
    // FP32 q/k into the square-block layout (block = col/16, key-within-block = col%16 + i); kt is
    // the same k transposed ([16 key][16 token] per key tile).
    const int block = col / 16;
    const int kb    = col % 16;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        sm.qk.q[block * 256 + square_index(row, kb + i)] = q[i] * qi;
        sm.qk.k[block * 256 + square_index(row, kb + i)] = k[i] * ki;
        sm.qk.kt[block * 256 + square_index(kb + i, row)] = k[i] * ki;
    }
    if (chunk == 0 && head == 0 && tid == 0)
        for (int i = 0; i < 4; ++i)
            std::printf("  prep qk.k[%d]=%f q[%d]=%f kt[%d]=%f\n", i, sm.qk.k[i], i, sm.qk.q[i], i,
                        sm.qk.kt[i]);
    if (tid < 32) sm.control.pad[tid] = 0;
    if (tid < kCK) {
        const std::int64_t off = static_cast<std::int64_t>(start + tid) * kValueHeads + head;
        float g = tid < length ? gate[off] : 0.0f;
        sm.beta[tid] = tid < length ? beta[off] : 0.0f;
#pragma unroll
        for (int o = 1; o < kCK; o <<= 1) {
            const float prev = __shfl_up_sync(0xffffu, g, o, kCK);
            if (tid >= o) g += prev;
        }
        sm.prefix[tid]            = g;
        sm.control.prefix[tid]    = ex2(g * kLog2E);
        const float last          = __shfl_sync(0xffffu, g, kCK - 1, kCK);
        sm.control.suffix[tid]    = ex2((last - g) * kLog2E);
    }
    __syncthreads();
    // K K^T (warp 0) and Q K^T (warp 1) from the FP32 q/k, TF32 MMA (m16n8k8): the A operand is a
    // [16 token][8 key] f32 tile (ldmatrix.x4, one float per register), the B operand reads X[token][key]
    // as scalars (B[key][token] = X[token][key]).
    if (tid < 64) {
        const float* a = tid < 32 ? sm.qk.k : sm.qk.q;
        float acc[2][4]        = {};
#pragma unroll
        for (int kb = 0; kb < kD; kb += 8) {
            const int block = kb / 16;
            const int kw    = kb % 16;
            unsigned af[4];
            ldsm_x4(af[0], af[1], af[2], af[3],
                    smem_addr(a + block * 256 + square_index((lane & 7) + ((lane >> 3) & 1) * 8,
                                                             kw + (lane >> 4) * 4)));
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int g = lane / 4, t = lane & 3;
                const unsigned b0 = __float_as_uint(
                    a[block * 256 + square_index(n * 8 + g, kw + 2 * t)]);
                const unsigned b1 = __float_as_uint(
                    a[block * 256 + square_index(n * 8 + g, kw + 2 * t + 1)]);
                mma_tf32(acc[n], af[0], af[1], af[2], af[3], b0, b1);
            }
        }
#pragma unroll
        for (int n = 0; n < 2; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = lane / 4 + (i / 2) * 8, c = n * 8 + (lane & 3) * 2 + (i & 1);
                // no exponential above the diagonal: the gate sums can be large negatives
                const float v = r >= c ? acc[n][i] * ex2((sm.prefix[r] - sm.prefix[c]) * kLog2E) : 0.0f;
                if (tid < 32) sm.lower[r * kCK + c] = r > c ? sm.beta[r] * v : 0.0f;
                else sm.control.mqk[square_index(r, c)] = v;
            }
    }
    __syncthreads();
    // Forward substitution for (I + L)^-1, one column per lane.
    if (tid < 32) {
        const int c = lane & 15;
#pragma unroll
        for (int r = 0; r < kCK; ++r) {
            float v = r == c ? 1.0f : 0.0f;
#pragma unroll
            for (int j = 0; j < r; ++j)
                v = fmaf(-sm.lower[r * kCK + j], sm.control.solve[square_index(j, c)], v);
            if (lane < 16) sm.control.solve[square_index(r, c)] = v;
            __syncwarp();
        }
    }
    __syncthreads();
    sm.control.solve[square_index(row, tid & 15)] *= sm.beta[tid & 15];
    __syncthreads();
    if (chunk == 0 && head == 0 && tid == 0)
        std::printf("  prep solve[0][0..3]=%f %f %f %f  mqk[0][0..3]=%f %f %f %f\n",
                    sm.control.solve[0], sm.control.solve[1], sm.control.solve[2],
                    sm.control.solve[3], sm.control.mqk[0], sm.control.mqk[1], sm.control.mqk[2],
                    sm.control.mqk[3]);
    const int chunks = (T + kCK - 1) / kCK;
    uint4* dst = reinterpret_cast<uint4*>(ctl_out +
                                          static_cast<std::int64_t>(head) * chunks + chunk);
    const uint4* src = reinterpret_cast<const uint4*>(&sm.control);
    if (tid < static_cast<int>(sizeof(Control) / 16)) dst[tid] = src[tid];
    // The key head's first value head publishes q/k; the recurrence kernel launches after this one.
    if ((head & 1) == 0) {
        uint4* qd = reinterpret_cast<uint4*>(
            qk_out + static_cast<std::int64_t>(qh) * chunks + chunk);
        const uint4* qs4 = reinterpret_cast<const uint4*>(&sm.qk);
#pragma unroll
        for (int i = tid; i < static_cast<int>(sizeof(QkChunk) / 16); i += kNTH) qd[i] = qs4[i];
    }
}

// Stage 2 (TC), one CTA per (value head, kDV-column stripe); walks all chunks serially and keeps the
// whole [kD][kDV] state stripe in registers. Warp w owns value columns 8w..8w+7 of the stripe.
struct alignas(256) Stage {
    QkChunk qk;
    Control control;
    __nv_bfloat16 value[kCK * kDV];
};
struct alignas(256) ChunkShared {
    Stage stage[2];
    float snapshot[kD * kDV];  // the state at the chunk's start, [key][value]
    float delta[kCK * kDV];
};
static_assert(sizeof(ChunkShared) == 94720, "TC chunk shared size");

__device__ __forceinline__ void load_stage(Stage& st, const __nv_bfloat16* __restrict__ h,
                                           const QkChunk* __restrict__ qk,
                                           const Control* __restrict__ ctl, int head, int vstart,
                                           int chunk, int chunks, std::int32_t T, int tid) {
    const int qh = head / (kValueHeads / kQkHeads);
    const uint4* qs = reinterpret_cast<const uint4*>(
        qk + static_cast<std::int64_t>(qh) * chunks + chunk);
    uint4* qd = reinterpret_cast<uint4*>(&st.qk);
#pragma unroll
    for (int i = tid; i < static_cast<int>(sizeof(QkChunk) / 16); i += kNTH) cp16(qd + i, qs + i, 16);
    const uint4* cs = reinterpret_cast<const uint4*>(
        ctl + static_cast<std::int64_t>(head) * chunks + chunk);
    uint4* cd = reinterpret_cast<uint4*>(&st.control);
    for (int i = tid; i < static_cast<int>(sizeof(Control) / 16); i += kNTH) cp16(cd + i, cs + i, 16);
    // kCK x kDV values, four per thread (BF16: 8 bytes).
    const int row = tid / (kDV / 4), col = (tid % (kDV / 4)) * 4;
    const int t   = chunk * kCK + row;
    cp8(st.value + row * kDV + col,
        h + (t < T ? t : 0) * kConvChannels + 2 * kKeyDim + head * kD + vstart + col,
        t < T ? 8 : 0);
    cp_commit();
}

// A operand of the TF32 MMA from the BF16 rows (exact widening: BF16 fits in TF32).
__device__ __forceinline__ void load_tf32_a(const __nv_bfloat16* p, int k, int lane,
                                            unsigned (&a)[4]) {
    unsigned lo, hi;
    ldsm_x2(lo, hi, smem_addr(p + vector_index((lane & 7) + ((lane >> 3) & 1) * 8, k)));
    a[0] = lo << 16;      a[2] = lo & 0xffff0000u;
    a[1] = hi << 16;      a[3] = hi & 0xffff0000u;
}
// A operand of the TF32 MMA from the FP32 square blocks: a [16 token][8 key] f32 tile, one float per
// register (ldmatrix.x4). k is the key (0..127): block = k/16, the 8 keys are k%16..k%16+7. Also used
// for the transposed kt copy (then k is the token and the rows are the keys).
__device__ __forceinline__ void load_fp32_a(const float* p, int k, int lane, unsigned (&a)[4]) {
    const int block = k / 16;
    const int kw    = k % 16;
    ldsm_x4(a[0], a[1], a[2], a[3],
            smem_addr(p + block * 256 + square_index((lane & 7) + ((lane >> 3) & 1) * 8,
                                                     kw + (lane >> 4) * 4)));
}
__device__ __forceinline__ void load_bf16_a(const __nv_bfloat16* p, int k, int lane,
                                            unsigned (&a)[4]) {
    ldsm_x4(a[0], a[1], a[2], a[3],
            smem_addr(p + vector_index((lane & 7) + ((lane >> 3) & 1) * 8, k + (lane >> 4) * 8)));
}
__device__ __forceinline__ void load_bf16_at(const __nv_bfloat16* p, int key, int lane,
                                             unsigned (&a)[4]) {
    ldsm_x4_t(a[0], a[1], a[2], a[3],
              smem_addr(p + vector_index((lane & 7) + (lane >> 4) * 8, key + ((lane >> 3) & 1) * 8)));
}
// acc += M[16 x 16] (square layout) x delta[16 x 8 columns of tile n].
__device__ __forceinline__ void matrix_delta(float (&acc)[4], const float* m, const float* delta,
                                             int n, int lane) {
    const int g = lane / 4, t = lane & 3;
#pragma unroll
    for (int k = 0; k < kCK; k += 8) {
        unsigned af[4];
        ldsm_x4(af[0], af[1], af[2], af[3],
                smem_addr(m + square_index((lane & 7) + ((lane >> 3) & 1) * 8,
                                           k + (lane >> 4) * 4)));
        mma_tf32(acc, af[0], af[1], af[2], af[3], __float_as_uint(delta[value_index(k + t, n * 8 + g)]),
                 __float_as_uint(delta[value_index(k + t + 4, n * 8 + g)]));
    }
}

// Load the CTA's [kDV value][kD key] state stripe from the global [head][v][k] layout into the
// register MMA accumulators st[m][0..3] = S[key][value] (key-major), transposing on the way. Each
// warp-load touches four 32-byte sectors (four value rows x eight consecutive keys), fully used.
__device__ __forceinline__ void load_state_tc(float (&st)[kMT][4], const float* state, int head,
                                              int vstart, int warp, int lane) {
    const int g    = lane / 4, t = lane & 3;
    const float* base = state + static_cast<std::int64_t>(head) * kD * kD;
#pragma unroll
    for (int m = 0; m < kMT; ++m) {
        const int key = m * 16 + g;
        const int v0  = vstart + warp * 8 + 2 * t;
        const int v1  = v0 + 1;
        st[m][0] = base[v0 * kD + key];
        st[m][1] = base[v1 * kD + key];
        st[m][2] = base[v0 * kD + key + 8];
        st[m][3] = base[v1 * kD + key + 8];
    }
}
__device__ __forceinline__ void store_state_tc(float (&st)[kMT][4], float* state, int head,
                                               int vstart, int warp, int lane) {
    const int g    = lane / 4, t = lane & 3;
    float* base = state + static_cast<std::int64_t>(head) * kD * kD;
#pragma unroll
    for (int m = 0; m < kMT; ++m) {
        const int key = m * 16 + g;
        const int v0  = vstart + warp * 8 + 2 * t;
        const int v1  = v0 + 1;
        base[v0 * kD + key]     = st[m][0];
        base[v1 * kD + key]     = st[m][1];
        base[v0 * kD + key + 8] = st[m][2];
        base[v1 * kD + key + 8] = st[m][3];
    }
}

__global__ void __launch_bounds__(kNTH, 2)
    gdn_chunk_tc_kernel(const float* __restrict__ state_in, float* __restrict__ state_out,
                        const __nv_bfloat16* __restrict__ h, const QkChunk* __restrict__ qk,
                        const Control* __restrict__ ctl, __nv_bfloat16* __restrict__ out,
                        std::int32_t T) {
    extern __shared__ __align__(256) unsigned char backing[];
    ChunkShared& sm = *reinterpret_cast<ChunkShared*>(backing);
    constexpr int MT = kMT;
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31, warp = tid / 32;
    const int g    = lane / 4, t = lane & 3;
    const int head   = static_cast<int>(blockIdx.x);
    const int vstart = static_cast<int>(blockIdx.y) * kDV;
    const int chunks = (T + kCK - 1) / kCK;
    const float scale = rsqrtf(static_cast<float>(kD));

    float st[MT][4];
    load_state_tc(st, state_in, head, vstart, warp, lane);
    load_stage(sm.stage[0], h, qk, ctl, head, vstart, 0, chunks, T, tid);
    if (chunks > 1) load_stage(sm.stage[1], h, qk, ctl, head, vstart, 1, chunks, T, tid);

    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks) cp_wait<1>();
        else cp_wait<0>();
        const int col = warp * 8 + t * 2;
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int key = m * 16 + g;
            *reinterpret_cast<float2*>(sm.snapshot + value_index(key, col)) =
                make_float2(st[m][0], st[m][1]);
            *reinterpret_cast<float2*>(sm.snapshot + value_index(key + 8, col)) =
                make_float2(st[m][2], st[m][3]);
        }
        __syncthreads();
        const Stage& sg = sm.stage[chunk & 1];
        const Control& p = sg.control;
        if (chunk == 0 && head == 0 && blockIdx.y == 0 && tid == 0)
            for (int i = 0; i < 4; ++i)
                std::printf("  chunk qk.k[%d]=%f q[%d]=%f kt[%d]=%f\n", i, sg.qk.k[i], i, sg.qk.q[i],
                            i, sg.qk.kt[i]);
        float hist[4] = {}, pred[4] = {};
        // pred = K S and hist = Q S, both TF32 from the FP32 q/k packet (no BF16 rounding).
#pragma unroll
        for (int k = 0; k < kD; k += 16) {
            unsigned ka0[4], ka1[4], qa0[4], qa1[4];
            load_fp32_a(sg.qk.k, k, lane, ka0);
            load_fp32_a(sg.qk.k, k + 8, lane, ka1);
            load_fp32_a(sg.qk.q, k, lane, qa0);
            load_fp32_a(sg.qk.q, k + 8, lane, qa1);
            const int n = warp;
            const float b0 = sm.snapshot[value_index(k + 2 * t, n * 8 + g)];
            const float b1 = sm.snapshot[value_index(k + 2 * t + 1, n * 8 + g)];
            const float b2 = sm.snapshot[value_index(k + 2 * t + 8, n * 8 + g)];
            const float b3 = sm.snapshot[value_index(k + 2 * t + 9, n * 8 + g)];
            mma_tf32(pred, ka0[0], ka0[1], ka0[2], ka0[3], __float_as_uint(b0), __float_as_uint(b1));
            mma_tf32(pred, ka1[0], ka1[1], ka1[2], ka1[3], __float_as_uint(b2), __float_as_uint(b3));
            mma_tf32(hist, qa0[0], qa0[1], qa0[2], qa0[3], __float_as_uint(b0), __float_as_uint(b1));
            mma_tf32(hist, qa1[0], qa1[1], qa1[2], qa1[3], __float_as_uint(b2), __float_as_uint(b3));
        }
        if (chunk == 0 && head == 0 && blockIdx.y == 0 && warp == 0 && lane == 0)
            std::printf("  hist(QS)[0][0]=%f pred(ks)[0][0]=%f\n", hist[0], pred[0]);
        {   // residual R = V - diag(prefix) K S
            const int r = lane / 4, c = warp * 8 + (lane & 3) * 2;
            const float2 v0 = bf16x2_bits_to_float2(
                *reinterpret_cast<const std::uint32_t*>(sg.value + r * kDV + c));
            const float2 v1 = bf16x2_bits_to_float2(
                *reinterpret_cast<const std::uint32_t*>(sg.value + (r + 8) * kDV + c));
            *reinterpret_cast<float2*>(sm.delta + value_index(r, c)) =
                make_float2(v0.x - p.prefix[r] * pred[0], v0.y - p.prefix[r] * pred[1]);
            *reinterpret_cast<float2*>(sm.delta + value_index(r + 8, c)) =
                make_float2(v1.x - p.prefix[r + 8] * pred[2], v1.y - p.prefix[r + 8] * pred[3]);
        }
        __syncthreads();
        {   // Delta = solve R, in place (each warp reads only its own columns).
            float d[4] = {};
            matrix_delta(d, p.solve, sm.delta, warp, lane);
            __syncwarp();
            *reinterpret_cast<float2*>(sm.delta + value_index(g, col)) = make_float2(d[0], d[1]);
            *reinterpret_cast<float2*>(sm.delta + value_index(g + 8, col)) = make_float2(d[2], d[3]);
        }
        __syncthreads();
        {   // out = diag(prefix) Q S + mqk Delta, BF16 to core (rounded before the out-norm).
            hist[0] *= p.prefix[g];      hist[1] *= p.prefix[g];
            hist[2] *= p.prefix[g + 8];  hist[3] *= p.prefix[g + 8];
            matrix_delta(hist, p.mqk, sm.delta, warp, lane);
            const int t0 = chunk * kCK + g;
            __nv_bfloat16* o = out + (static_cast<std::int64_t>(t0) * kValueDim +
                                      static_cast<std::int64_t>(head) * kD + vstart + col);
            if (t0 < T) *reinterpret_cast<__nv_bfloat162*>(o) =
                __floats2bfloat162_rn(hist[0] * scale, hist[1] * scale);
            if (t0 + 8 < T) *reinterpret_cast<__nv_bfloat162*>(o + 8 * kValueDim) =
                __floats2bfloat162_rn(hist[2] * scale, hist[3] * scale);
        }
        // S = decay S + K^T diag(suffix) Delta; FP32 k^T (the transposed kt copy) and TF32 Delta.
        const int c = warp * 8 + g;
        const unsigned b0 = __float_as_uint(p.suffix[2 * t] * sm.delta[value_index(2 * t, c)]);
        const unsigned b1 =
            __float_as_uint(p.suffix[2 * t + 1] * sm.delta[value_index(2 * t + 1, c)]);
        const unsigned b2 =
            __float_as_uint(p.suffix[2 * t + 8] * sm.delta[value_index(2 * t + 8, c)]);
        const unsigned b3 =
            __float_as_uint(p.suffix[2 * t + 9] * sm.delta[value_index(2 * t + 9, c)]);
        const float decay = p.prefix[kCK - 1];
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            st[m][0] *= decay; st[m][1] *= decay; st[m][2] *= decay; st[m][3] *= decay;
            unsigned af0[4], af1[4];
            load_fp32_a(sg.qk.kt + m * 256, 0, lane, af0);  // k^T[16 key][8 token], tokens 0..7
            load_fp32_a(sg.qk.kt + m * 256, 8, lane, af1);  // tokens 8..15
            mma_tf32(st[m], af0[0], af0[1], af0[2], af0[3], b0, b1);
            mma_tf32(st[m], af1[0], af1[1], af1[2], af1[3], b2, b3);
        }
        __syncthreads();
        if (chunk + 2 < chunks)
            load_stage(sm.stage[chunk & 1], h, qk, ctl, head, vstart, chunk + 2, chunks, T, tid);
    }
    store_state_tc(st, state_out, head, vstart, warp, lane);
}

bool gdn_scan_fp32() {
    static const bool fp32 = [] {
        const char* e = std::getenv("PICKLE_GDN_SCAN");
        return e != nullptr && std::string(e) == "fp32";
    }();
    return fp32;
}

} // namespace

std::size_t gdn_prefill_workspace_bytes(std::int32_t tokens) {
    require(tokens >= 1, "tokens must be positive");
    const std::size_t a = plan_prefill(tokens).total;
    const std::size_t b = plan_prefill_tc(tokens).total;
    return a > b ? a : b;
}

void gdn_prefill(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                 const float* state_in, float* state_out, __nv_bfloat16* core,
                 std::int32_t tokens, void* workspace, std::size_t workspace_bytes,
                 cudaStream_t stream) {
    gdn_prefill_ex(conv_out, g, beta, state_in, state_out, core, tokens, workspace, workspace_bytes,
                   stream, gdn_scan_fp32() || !fast_prefill(tokens));
}

void gdn_prefill_ex(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                    const float* state_in, float* state_out, __nv_bfloat16* core,
                    std::int32_t tokens, void* workspace, std::size_t workspace_bytes,
                    cudaStream_t stream, bool fp32_scan) {
    require(tokens >= 1, "tokens must be positive");
    require(aligned(conv_out, 16) && aligned(g, 4) && aligned(beta, 4) && aligned(state_in, 16) &&
                aligned(state_out, 16) && aligned(core, 16),
            "invalid tensor pointer");
    std::int32_t full = 0;
    std::int32_t tail = tokens;

    if (fp32_scan) {
        const PrefillLayout layout = plan_prefill(tokens);
        full                       = tokens / kChunk * kChunk;
        tail                       = tokens - full;
        if (full > 0) {
            require(workspace_bytes >= layout.total, "workspace too small");
            ChunkBuffers ws{};
            ws.qn    = static_cast<float*>(layout.qn.bind(workspace, workspace_bytes));
            ws.kn    = static_cast<float*>(layout.kn.bind(workspace, workspace_bytes));
            ws.U     = static_cast<float*>(layout.U.bind(workspace, workspace_bytes));
            ws.W     = static_cast<float*>(layout.W.bind(workspace, workspace_bytes));
            ws.aqk   = static_cast<float*>(layout.aqk.bind(workspace, workspace_bytes));
            ws.eg    = static_cast<float*>(layout.eg.bind(workspace, workspace_bytes));
            ws.ekd   = static_cast<float*>(layout.ekd.bind(workspace, workspace_bytes));
            ws.dlast = static_cast<float*>(layout.dlast.bind(workspace, workspace_bytes));
            const int chunks = full / kChunk;

            const std::int64_t head_rows = static_cast<std::int64_t>(full) * kQkHeads;
            l2norm_qk_kernel<<<static_cast<unsigned>((2 * head_rows + 7) / 8), 256, 0, stream>>>(
                conv_out, ws.qn, ws.kn, head_rows);
            CUDA_CHECK(cudaGetLastError());

            constexpr int prepare_smem = kPrepareSmemFloats * static_cast<int>(sizeof(float));
            CUDA_CHECK(cudaFuncSetAttribute(chunk_prepare_kernel,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize, prepare_smem));
            // Without a full carveout the driver may size the L1/shared split for one CTA per SM.
            CUDA_CHECK(cudaFuncSetAttribute(chunk_prepare_kernel,
                                            cudaFuncAttributePreferredSharedMemoryCarveout,
                                            cudaSharedmemCarveoutMaxShared));
            chunk_prepare_kernel<<<dim3(chunks, kValueHeads), kThreads, prepare_smem, stream>>>(
                conv_out + 2 * kKeyDim, g, beta, ws);
            CUDA_CHECK(cudaGetLastError());

            constexpr int scan_smem = kScanSmemFloats * static_cast<int>(sizeof(float));
            CUDA_CHECK(cudaFuncSetAttribute(chunk_scan_kernel,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize, scan_smem));
            CUDA_CHECK(cudaFuncSetAttribute(chunk_scan_kernel,
                                            cudaFuncAttributePreferredSharedMemoryCarveout,
                                            cudaSharedmemCarveoutMaxShared));
            chunk_scan_kernel<<<dim3(kValueHeads, kHeadDim / kVTile), kThreads, scan_smem, stream>>>(
                state_in, state_out, core, ws, chunks);
            CUDA_CHECK(cudaGetLastError());
        }
    } else {
        const TcLayout layout = plan_prefill_tc(tokens);
        full                  = tokens / kCK * kCK;
        tail                  = tokens - full;
        if (full > 0) {
            require(workspace_bytes >= layout.total, "workspace too small");
            QkChunk* qk  = static_cast<QkChunk*>(layout.qk.bind(workspace, workspace_bytes));
            Control* ctl = static_cast<Control*>(layout.ctl.bind(workspace, workspace_bytes));
            const int chunks = full / kCK;

            gdn_prepare_tc_kernel<<<dim3(chunks, kValueHeads), kNTH, 0, stream>>>(
                conv_out, g, beta, gdn::kQkL2NormEps, full, qk, ctl);
            CUDA_CHECK(cudaGetLastError());

            constexpr int chunk_smem = static_cast<int>(sizeof(ChunkShared));
            CUDA_CHECK(cudaFuncSetAttribute(gdn_chunk_tc_kernel,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize, chunk_smem));
            gdn_chunk_tc_kernel<<<dim3(kValueHeads, kHeadDim / kDV), kNTH, chunk_smem, stream>>>(
                state_in, state_out, conv_out, qk, ctl, core, full);
            CUDA_CHECK(cudaGetLastError());
        }
    }

    if (tail > 0) {
        gdn::DirectParams p{};
        const __nv_bfloat16* rows = conv_out + static_cast<std::int64_t>(full) * kConvChannels;
        p.q           = rows;
        p.k           = rows + kKeyDim;
        p.qk_ld       = kConvChannels;
        p.v           = rows + 2 * kKeyDim;
        p.v_ld        = kConvChannels;
        p.g           = g + static_cast<std::int64_t>(full) * kValueHeads;
        p.beta        = beta + static_cast<std::int64_t>(full) * kValueHeads;
        // After full chunks the running state lives in state_out.
        p.state_read  = full > 0 ? state_out : state_in;
        p.state_write = state_out;
        p.out         = core + static_cast<std::int64_t>(full) * kValueDim;
        p.width       = tail;
        gdn::gdn_direct_kernel<<<dim3(kValueHeads, 1, kHeadDim / gdn::kBlockDv),
                                 dim3(kWarpSize, gdn::kNumWarps), 0, stream>>>(p);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace qwengine::kernels
