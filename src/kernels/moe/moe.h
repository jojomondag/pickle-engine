#pragma once

// GPU-resident NVFP4 Mixture-of-Experts kernels for Qwen4-35B-A3B:
//   256 routed experts, top-8 softmax-renormalized routing, hidden=2048, inter=512.
//
// Model semantics (per token t, MoE input x = mix bf16 [T][2048]):
//   p_e  = softmax(router_logits[t][0..255])          (FP32, stride 257: col 256 is shared gate)
//   top-8 over router_logits[t][0..255]               (ties -> lower expert id)
//   w_k  = p_{e_k} / sum_{j=0..7} p_{e_j}             (norm_topk_prob = true, FP32)
//   y[t] = sum_k w_k * down_{e_k}(silu(gate_{e_k} x) * (up_{e_k} x)) + y_shared[t]
//   X[t][s] += inj[t][s] * y[t]                       (4-stream GR residual write)
//
// NVFP4 expert weight storage (per layer, 100% GPU-resident):
//   w13           u8   [256][1024][1024]  interleaved: row 2i = gate i, row 2i+1 = up i (E2M1x2)
//   w13_scale     u8   [256][1024][128]   E4M3 block scales per 16 elements
//   w13_gate_fac  f32  [256]              gate_proj.weight_scale_2 per expert
//   w13_up_fac    f32  [256]              up_proj.weight_scale_2 per expert
//   w2            u8   [256][2048][256]   down_proj packed E2M1x2
//   w2_scale      u8   [256][2048][32]    E4M3 block scales per 16 elements
//   w2_fac        f32  [256]              down_proj.weight_scale_2 per expert

#include "core/model_dims.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwengine::kernels {

struct Nvfp4Experts {
    const std::uint8_t* w13           = nullptr;  // [256][1024][1024]
    const std::uint8_t* w13_scale     = nullptr;  // [256][1024][128]
    const float* w13_gate_factor      = nullptr;  // [256]
    const float* w13_up_factor        = nullptr;  // [256]
    const std::uint8_t* w2            = nullptr;  // [256][2048][256]
    const std::uint8_t* w2_scale      = nullptr;  // [256][2048][32]
    const float* w2_factor            = nullptr;  // [256]
};

// ------------------------------------------------------------------------------------- decode
// Decode/verify (1 <= M <= 8, CUDA-graph capturable, deterministic, PDL-capable).

struct MoeDecodeWorkspace {
    std::int32_t* idx   = nullptr;  // [8][8]
    float* wts          = nullptr;  // [8][8]
    __nv_bfloat16* act  = nullptr;  // [8][8][512]
    // PICKLE_DOWN_SPLIT path only (harmless when off):
    float* ypart        = nullptr;  // [H/TILE][8][8][16] per-slot partials, fp32
    std::int32_t* done  = nullptr;  // [H/TILE] arrival counters (epoch, never reset)
    std::int32_t* fold_done = nullptr;  // [H/TILE] PICKLE_MOE_SHARED_FOLD arrival counters (2/call)
};

std::size_t moe_decode_workspace_bytes();
MoeDecodeWorkspace make_moe_decode_workspace(void* base);  // 256-byte aligned

// Softmax + top-8 + renormalize over router_logits [M][router_ld] (router_ld = 257).
void moe_route_decode(const float* router_logits, std::int32_t router_ld, std::int32_t M,
                      std::int32_t* idx, float* wts, cudaStream_t stream);

// PICKLE_MOE_SHARED_FOLD: the shared expert rides inside the two decode MoE launches as extra
// CTAs instead of two FP8 GEMVs on an aux stream with a fork/join. Its gate|up+SwiGLU runs as two
// extra blockIdx.y lanes of moe_up_decode (writing h), its down projection on 32 extra CTAs of
// moe_down_combine_decode (the SMs the 128 routed tile CTAs leave idle, writing y), and per tile
// the later of {routed CTA, shared CTA} adds the two and writes X. Each extra CTA runs whole
// virtual CTAs of the very same fp8_gemv/fp8_simt body and schedule the standalone launch uses
// (kernels/linear/fp8/shapes/shared_expert.cuh), so h, y and X stay bit-identical.
struct MoeSharedFold {
    const __nv_bfloat16* x          = nullptr;  // mix bf16 [M][2048]
    const std::uint8_t* up_codes    = nullptr;  // E4M3 [1024][2048] shared gate|up
    const __nv_bfloat16* up_scales  = nullptr;  // BF16 [1024]
    __nv_bfloat16* h                = nullptr;  // BF16 [M][512] (written by moe_up, read by down)
    const std::uint8_t* down_codes  = nullptr;  // E4M3 [2048][512] shared down
    const __nv_bfloat16* down_scales = nullptr; // BF16 [2048]
    float* y                        = nullptr;  // FP32 [M][2048] y_shared scratch
    const float* gate_logit         = nullptr;  // router column kExperts
    std::int32_t gate_stride        = 0;        // = kRouterRows
    std::int32_t* done              = nullptr;  // MoeDecodeWorkspace::fold_done
};

// True when the down launch runs its default variant (no PICKLE_DOWN_SPLIT / PAR=8 / PF2), the
// only one the fold supports.
bool moe_shared_fold_supported();

// Routed expert gate/up + SwiGLU: x bf16 [M][2048] -> act bf16 [M][8][512].
void moe_up_decode(const __nv_bfloat16* x, std::int32_t M, const std::int32_t* idx,
                   const Nvfp4Experts& experts, __nv_bfloat16* act, bool pdl, cudaStream_t stream,
                   const MoeSharedFold* fold = nullptr);

// Shared-expert down projection inputs for PICKLE_MOE_SHARED_FUSE (null codes = off): the FP8
// [2048,512] row-scaled SharedScale GEMV is folded into moe_down_combine_decode, each tile's CTA
// computing the 16 channels its epilogue needs, so the shared expert costs no extra launch, no
// aux-stream fork/join and no y_shared round trip through DRAM.
struct MoeSharedDown {
    const std::uint8_t* codes   = nullptr;  // E4M3 [kHidden][kSharedInter] (shared_expert.down_proj)
    const __nv_bfloat16* scales = nullptr;  // BF16 [kHidden] row multipliers
    const __nv_bfloat16* h      = nullptr;  // BF16 [M][kSharedInter] = silu(gate)*up of the shared expert
    const float* gate_logit     = nullptr;  // router column kExperts, scaled per token
    std::int32_t gate_stride    = 0;        // = kRouterRows
};

// Routed expert down + weighted sum + y_shared + 4-stream GR write into X FP32 [M][4][2048].
void moe_down_combine_decode(const __nv_bfloat16* act, std::int32_t M, const std::int32_t* idx,
                             const float* wts, const Nvfp4Experts& experts, const float* y_shared,
                             const float* inj, float* X, float* ypart, std::int32_t* done,
                             bool pdl, cudaStream_t stream, MoeSharedDown shared_down = {},
                             const MoeSharedFold* fold = nullptr);

// Same math, forced onto the 2-CTA-per-tile split path (bit-identical; used by PICKLE_DOWN_SPLIT
// and by the unit test's parity check).
void moe_down_combine_decode_split(const __nv_bfloat16* act, std::int32_t M, const std::int32_t* idx,
                                   const float* wts, const Nvfp4Experts& experts,
                                   const float* y_shared, const float* inj, float* X,
                                   float* ypart, std::int32_t* done, int g, bool pdl,
                                   cudaStream_t stream);

// ------------------------------------------------------------------------------------- prefill
// Prefill (eager, any T >= 1): expert-grouped tensor-core GEMMs, NVFP4 x NVFP4 by default, or
// BF16 over on-the-fly decoded NVFP4 when PICKLE_MOE_BF16=1 is set at workspace creation.

struct MoePrefillWorkspace {
    std::int32_t* idx        = nullptr;  // [T * 8]
    float* wts               = nullptr;  // [T * 8]
    std::int32_t* counts     = nullptr;  // [256]
    std::int32_t* tiles_n    = nullptr;  // [1]
    int4* tiles              = nullptr;  // [max_tiles]: {expert, pair_begin, count, 0}
    std::int32_t* pair_token = nullptr;  // [T * 8]
    std::int32_t* pair_dst   = nullptr;  // [T * 8]
    __nv_bfloat16* act       = nullptr;  // [T * 8][512]
    __nv_bfloat16* down      = nullptr;  // [T * 8][2048]
    // FP4 path: NVFP4 activation planes in expert-sorted pair order (see moe_prefill.cu).
    std::uint8_t* a4x_codes  = nullptr;  // [T * 8][terms * 1024] E2M1 codes of the gathered x rows
    std::uint8_t* a4x_scales = nullptr;  // [T * 8][terms * 128]  UE4M3, one per 16 values
    float* a4x_gs            = nullptr;  // [T * 8] FP32 row scale
    std::uint8_t* a4h_codes  = nullptr;  // [T * 8][terms * 256]  same for the SwiGLU output h
    std::uint8_t* a4h_scales = nullptr;  // [T * 8][terms * 32]
    float* a4h_gs            = nullptr;  // [T * 8]
    bool fp4                 = false;    // set by make_moe_prefill_workspace; PICKLE_MOE_BF16=1 clears it
};

std::size_t moe_prefill_workspace_bytes(std::int32_t max_tokens);
MoePrefillWorkspace make_moe_prefill_workspace(void* base, std::int32_t max_tokens);

void moe_prefill(const __nv_bfloat16* x, const float* router_logits, std::int32_t router_ld,
                 std::int32_t T, const Nvfp4Experts& experts, const float* y_shared,
                 const float* inj, float* X, const MoePrefillWorkspace& ws, cudaStream_t stream);

}  // namespace qwengine::kernels
