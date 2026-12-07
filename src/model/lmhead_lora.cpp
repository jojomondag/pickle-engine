#include "model/lmhead_lora.h"

#include "core/safetensors.h"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace qwengine::model {
namespace {

float bf16_bits_to_f32(std::uint16_t b) {
    const std::uint32_t u = std::uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

std::uint16_t f32_to_bf16_rn(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0) return 0x7fc0;  // NaN
    u += 0x7fffu + ((u >> 16) & 1u);
    return std::uint16_t(u >> 16);
}

float f16_bits_to_f32(std::uint16_t h) {
    const std::uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    float v;
    if (e == 0) v = std::ldexp(float(m), -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = std::ldexp(float(m | 0x400u), int(e) - 25);
    return s ? -v : v;
}

std::vector<float> to_f32(const SafetensorsModel& st, const std::string& name) {
    const auto ref   = st.at(name);
    const auto bytes = st.read(name);
    const std::int64_t n = ref->numel();
    std::vector<float> out(static_cast<std::size_t>(n));
    if (ref->dtype == "BF16" || ref->dtype == "F16") {
        const bool bf = ref->dtype == "BF16";
        for (std::int64_t i = 0; i < n; ++i) {
            std::uint16_t b;
            std::memcpy(&b, bytes.data() + i * 2, 2);
            out[std::size_t(i)] = bf ? bf16_bits_to_f32(b) : f16_bits_to_f32(b);
        }
    } else if (ref->dtype == "F32") {
        std::memcpy(out.data(), bytes.data(), std::size_t(n) * sizeof(float));
    } else {
        throw std::runtime_error("lm_head LoRA: unsupported dtype " + ref->dtype + " for " + name);
    }
    return out;
}

std::filesystem::path find_file(const std::filesystem::path& dir, const char* name) {
    for (const auto& p : {dir / name, dir / "peft" / name}) {
        if (std::filesystem::is_regular_file(p)) return p;
    }
    throw std::runtime_error(std::string("lm_head LoRA: no ") + name + " in " + dir.string() +
                             " or its peft/ folder");
}

}  // namespace

LmHeadLoraInfo merge_lmhead_lora_from_env(std::uint16_t* w, std::int32_t n, std::int32_t k) {
    LmHeadLoraInfo info;
    const char* env = std::getenv("PICKLE_LMHEAD_LORA");
    if (env == nullptr || env[0] == '\0') return info;
    const auto t0 = std::chrono::steady_clock::now();

    const std::filesystem::path dir(env);
    const auto cfg_path = find_file(dir, "adapter_config.json");
    const auto st_path  = find_file(dir, "adapter_model.safetensors");

    nlohmann::json cfg;
    {
        std::ifstream in(cfg_path);
        cfg = nlohmann::json::parse(in);
    }
    if (cfg.value("peft_type", std::string("LORA")) != "LORA") {
        throw std::runtime_error("lm_head LoRA: peft_type is not LORA");
    }
    if (cfg.value("fan_in_fan_out", false)) {
        throw std::runtime_error("lm_head LoRA: fan_in_fan_out adapters are not supported");
    }
    if (cfg.contains("use_dora") && cfg["use_dora"].is_boolean() && cfg["use_dora"].get<bool>()) {
        throw std::runtime_error("lm_head LoRA: DoRA adapters are not supported");
    }
    bool targets_lm_head = false, other_targets = false;
    const auto& tm = cfg.at("target_modules");
    if (tm.is_string()) {
        targets_lm_head = tm.get<std::string>() == "lm_head";
        other_targets   = !targets_lm_head;
    } else {
        for (const auto& t : tm) {
            if (t.get<std::string>() == "lm_head") targets_lm_head = true;
            else other_targets = true;
        }
    }
    if (!targets_lm_head || other_targets) {
        throw std::runtime_error("lm_head LoRA: target_modules must be exactly [\"lm_head\"]");
    }
    const int r       = cfg.at("r").get<int>();
    const float alpha = cfg.at("lora_alpha").get<float>();
    const bool rslora = cfg.value("use_rslora", false);
    if (r <= 0 || r > 1024) throw std::runtime_error("lm_head LoRA: bad rank");
    const float scale = rslora ? alpha / std::sqrt(float(r)) : alpha / float(r);

    const SafetensorsModel st(st_path);
    std::string name_a, name_b;
    for (const auto& nm : st.names()) {
        if (nm.find("lm_head.lora_A") != std::string::npos) name_a = nm;
        else if (nm.find("lm_head.lora_B") != std::string::npos) name_b = nm;
        else if (nm.find("lora_") != std::string::npos) {
            throw std::runtime_error("lm_head LoRA: unexpected tensor " + nm);
        }
    }
    if (name_a.empty() || name_b.empty()) {
        throw std::runtime_error("lm_head LoRA: lm_head.lora_A / lora_B not found in " +
                                 st_path.string());
    }
    const auto sa = st.at(name_a)->shape, sb = st.at(name_b)->shape;
    if (sa.size() != 2 || sb.size() != 2 || sa[0] != r || sa[1] != k || sb[0] != n || sb[1] != r) {
        throw std::runtime_error("lm_head LoRA: shapes do not match (A must be [r, hidden], B [vocab, r])");
    }
    const std::vector<float> A = to_f32(st, name_a);  // [r][k]
    const std::vector<float> B = to_f32(st, name_b);  // [n][r]

    // A transposed to [k][r] so the inner loop over j is contiguous for both operands.
    std::vector<float> At(std::size_t(k) * std::size_t(r));
    for (int j = 0; j < r; ++j)
        for (int c = 0; c < k; ++c) At[std::size_t(c) * r + j] = A[std::size_t(j) * k + c];

    std::atomic<std::int64_t> touched{0};
    std::atomic<std::int32_t> next_row{0};
    const unsigned hw = std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
    std::vector<float> thread_max(hw, 0.0f);
    auto worker = [&](unsigned t) {
        float mx = 0.0f;
        std::int64_t local = 0;
        for (;;) {
            const std::int32_t r0 = next_row.fetch_add(256);
            if (r0 >= n) break;
            const std::int32_t r1 = std::min(n, r0 + 256);
            for (std::int32_t row = r0; row < r1; ++row) {
                const float* b = B.data() + std::size_t(row) * r;
                bool any = false;
                for (int j = 0; j < r; ++j) any |= (b[j] != 0.0f);
                if (!any) continue;
                ++local;
                std::uint16_t* wr = w + std::size_t(row) * k;
                for (int c = 0; c < k; ++c) {
                    const float* a = At.data() + std::size_t(c) * r;
                    float acc = 0.0f;
                    for (int j = 0; j < r; ++j) acc = std::fmaf(b[j], a[j], acc);
                    const float d = scale * acc;
                    mx = std::max(mx, std::fabs(d));
                    wr[c] = f32_to_bf16_rn(bf16_bits_to_f32(wr[c]) + d);
                }
            }
        }
        thread_max[t] = mx;
        touched += local;
    };
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < hw; ++t) pool.emplace_back(worker, t);
    for (auto& th : pool) th.join();

    info.merged        = true;
    info.path          = st_path.string();
    info.rank          = r;
    info.alpha         = alpha;
    info.scale         = scale;
    info.rows_touched  = touched.load();
    info.max_abs_delta = *std::max_element(thread_max.begin(), thread_max.end());
    info.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    spdlog::info("lm_head LoRA merged (PICKLE_LMHEAD_LORA): {} r={} alpha={} scale={} rows touched "
                 "{}/{} max|dW|={:.4g} in {:.2f}s",
                 info.path, r, alpha, scale, info.rows_touched, n, info.max_abs_delta, info.seconds);
    return info;
}

}  // namespace qwengine::model
