#pragma once

// PICKLE_LMHEAD_LORA=<dir>: a PEFT LoRA adapter whose only target module is lm_head, merged into
// the BF16 lm_head weights at load, before they are quantized to the engine's FP8 row format.
// Every table derived from the FP8 head afterwards (Q2 proxy, NVFP4 screen proxy, the DFlash/MTP
// draft-vocabulary head and its supplement) is built from the merged weights, so the full head, the
// screened head, prefill, T=1 decode and batched verify all see the same W' = W + (alpha/r)·B·A.
// Unset (default) = no file is read and the head is bit-identical to the engine without it.
//
// <dir> holds adapter_config.json + adapter_model.safetensors, directly or in a peft/ subfolder.

#include <cstdint>
#include <string>

namespace qwengine::model {

struct LmHeadLoraInfo {
    bool merged         = false;
    std::string path;      // adapter_model.safetensors that was merged
    int rank            = 0;
    float alpha         = 0.0f;
    float scale         = 0.0f;  // alpha / r
    std::int64_t rows_touched = 0;  // rows of B with a nonzero entry
    float max_abs_delta = 0.0f;     // max |scale·(B·A)| over all elements
    double seconds      = 0.0;
};

// Reads PICKLE_LMHEAD_LORA; when set, merges the adapter into `w` (BF16 bits, row-major
// [n][k], the lm_head as stored in the checkpoint) in place: each element becomes
// bf16_rn(float(w) + scale * sum_j B[row][j] * A[j][col]), the sum accumulated in FP32 with fmaf
// in j order. Throws on a malformed adapter or a shape mismatch. Returns what was done.
LmHeadLoraInfo merge_lmhead_lora_from_env(std::uint16_t* w, std::int32_t n, std::int32_t k);

}  // namespace qwengine::model
