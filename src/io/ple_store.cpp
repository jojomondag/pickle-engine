#include "io/ple_store.h"

#include "core/host_memory.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include <sys/mman.h>
#include <unistd.h>

#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22  // Linux 5.14+
#endif

namespace qwengine::io {

NgramHistory NgramHistory::advanced(const std::int32_t* tokens, int n, std::int32_t eos) const {
    if (n <= 0) return *this;
    if (n == 1) return NgramHistory{tokens[0], prev1 == eos ? eos : prev1};
    const std::int32_t p1 = tokens[n - 1];
    const std::int32_t p2 = tokens[n - 2];
    return NgramHistory{p1, p2};
}

void ngram_row_ids(const PleParams& p, const std::int32_t* tokens, int T,
                   const NgramHistory& history, std::uint64_t* out) {
    std::int32_t prev1 = history.prev1;
    std::int32_t prev2 = history.prev2;
    const std::int64_t m0 = p.multipliers[0];
    const std::int64_t m1 = p.multipliers[1];
    const std::int64_t m2 = p.multipliers[2];
    for (int t = 0; t < T; ++t) {
        const std::int32_t x0 = tokens[t];
        const std::int32_t h1 = prev1;
        const std::int32_t h2 = (prev1 == p.eos) ? p.eos : prev2;
        const std::int64_t mixed2 = (static_cast<std::int64_t>(x0) * m0) ^
                                    (static_cast<std::int64_t>(h1) * m1);
        const std::int64_t mixed3 = mixed2 ^ (static_cast<std::int64_t>(h2) * m2);
        std::uint64_t* row = out + static_cast<std::size_t>(t) * kNgramHeads;
        for (int h = 0; h < kNgramHeadsPerOrder; ++h) {
            row[h] = static_cast<std::uint64_t>(mixed2 % p.head_sizes[h] + p.head_offsets[h]);
        }
        for (int h = kNgramHeadsPerOrder; h < kNgramHeads; ++h) {
            row[h] = static_cast<std::uint64_t>(mixed3 % p.head_sizes[h] + p.head_offsets[h]);
        }
        prev2 = prev1;
        prev1 = x0;
    }
}

PleStore::PleStore(const SafetensorsModel& model, std::int32_t eos) {
    constexpr const char* kPrefix = "model.language_model.layers.1.ple.ple_embedding.";
    params_.eos = eos;

    auto read_i64 = [&](const std::string& name, std::int64_t* dst, std::size_t count) {
        const auto ref = model.at(name);
        if (ref->dtype != "I64" || ref->bytes != count * sizeof(std::int64_t)) {
            throw std::runtime_error("PleStore: unexpected dtype/size for " + name);
        }
        ref.file->read(*ref.tensor, dst);
    };
    read_i64(std::string(kPrefix) + "layer_multipliers", params_.multipliers, 3);
    read_i64(std::string(kPrefix) + "ngram_heads_vocab_sizes", params_.head_sizes, kNgramHeads);
    read_i64(std::string(kPrefix) + "ngram_heads_offsets", params_.head_offsets, kNgramHeads);

    {
        const std::string ws_name = std::string(kPrefix) + "ngram_embedding.weight_scale";
        const auto ref = model.at(ws_name);
        if (ref->dtype == "F32" && ref->bytes == sizeof(float)) {
            ref.file->read(*ref.tensor, &params_.weight_scale);
        } else if (ref->dtype == "BF16" && ref->bytes == sizeof(std::uint16_t)) {
            std::uint16_t bits = 0;
            ref.file->read(*ref.tensor, &bits);
            const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
            std::memcpy(&params_.weight_scale, &u, sizeof(float));
        } else {
            throw std::runtime_error("PleStore: unexpected weight_scale dtype/size (" + ref->dtype +
                                     ")");
        }
    }

    // mmap every unique safetensors shard that holds ngram_embedding.shard_0..127.
    std::unordered_map<const SafetensorsFile*, std::size_t> file_map;  // -> index in mappings_
    shard_base_.resize(kNgramShards, nullptr);
    try {
        for (int s = 0; s < kNgramShards; ++s) {
            const std::string name = std::string(kPrefix) + "ngram_embedding.shard_" +
                                     std::to_string(s) + ".weight";
            const auto ref = model.at(name);
            if (ref->dtype != "F8_E4M3" || ref->shape.size() != 2 ||
                ref->shape[1] != kNgramRowBytes) {
                throw std::runtime_error("PleStore: unexpected shard tensor " + name);
            }
            const auto rows = static_cast<std::uint64_t>(ref->shape[0]);
            if (s == 0) {
                params_.shard_rows = rows;
            } else if (rows != params_.shard_rows) {
                throw std::runtime_error("PleStore: unequal shard row count in " + name);
            }
            auto it = file_map.find(ref.file);
            if (it == file_map.end()) {
                const std::size_t len = static_cast<std::size_t>(ref.file->file_size());
                void* addr = ::mmap(nullptr, len, PROT_READ, MAP_SHARED, ref.file->fd(), 0);
                if (addr == MAP_FAILED) {
                    throw std::runtime_error("PleStore: mmap failed for " +
                                             ref.file->path().string());
                }
                ::madvise(addr, len, MADV_RANDOM);
                mappings_.push_back(MappedFile{addr, len, len, 0});
                it = file_map.emplace(ref.file, mappings_.size() - 1).first;
            }
            MappedFile& mapping = mappings_[it->second];
            const auto begin    = static_cast<std::size_t>(ref->offset);
            const std::size_t end =
                begin + static_cast<std::size_t>(rows) * std::size_t(kNgramRowBytes);
            if (end > mapping.length) {
                throw std::runtime_error("PleStore: shard tensor exceeds its file: " + name);
            }
            mapping.rows_begin = std::min(mapping.rows_begin, begin);
            mapping.rows_end   = std::max(mapping.rows_end, end);
            shard_base_[std::size_t(s)] = static_cast<const std::uint8_t*>(mapping.addr) + begin;
        }
    } catch (...) {
        for (const auto& m : mappings_) {
            if (m.addr && m.addr != MAP_FAILED) ::munmap(m.addr, m.length);
        }
        mappings_.clear();
        throw;
    }

    params_.total_rows = params_.shard_rows * kNgramShards;
    for (int h = 0; h < kNgramHeads; ++h) {
        if (params_.head_sizes[h] <= 0 || params_.head_offsets[h] < 0 ||
            static_cast<std::uint64_t>(params_.head_offsets[h] + params_.head_sizes[h]) >
                params_.total_rows) {
            throw std::runtime_error("PleStore: head range exceeds total PLE rows");
        }
    }

    const char* off = std::getenv("PICKLE_PLE_PREFAULT");
    if (off == nullptr || off[0] != '0') {
        try {
            prefault_thread_ = std::thread([this] { prefault(); });
        } catch (const std::exception& error) {
            // Rows are then mapped on first use, as before.
            spdlog::warn("PLE table: no prefault thread ({})", error.what());
        }
    }
}

void PleStore::prefault() noexcept {
    constexpr std::size_t kStep       = std::size_t(64) << 20;
    constexpr std::uint64_t kMinAvail = std::uint64_t(4) << 30;
    const auto t0                     = std::chrono::steady_clock::now();
    const long page_size              = ::sysconf(_SC_PAGESIZE);
    const std::size_t page            = page_size > 0 ? std::size_t(page_size) : 4096;
    std::size_t mapped                = 0;
    bool populate                     = true;  // MADV_POPULATE_READ, else one read per page
    for (const MappedFile& m : mappings_) {
        if (m.rows_end <= m.rows_begin) continue;
        auto* base            = static_cast<unsigned char*>(m.addr);
        std::size_t at        = m.rows_begin / page * page;
        const std::size_t end = std::min(m.length, (m.rows_end + page - 1) / page * page);
        while (at < end) {
            if (prefault_stop_.load(std::memory_order_relaxed)) return;
            // What is not in the page cache is read from disk here; leave a machine that is
            // short of memory alone.
            const std::uint64_t avail = mem_available_bytes();
            if (avail != 0 && avail < kMinAvail) {
                spdlog::warn("PLE table: prefault stopped at {:.1f} GiB (little memory available)",
                             double(mapped) / double(1ull << 30));
                return;
            }
            const std::size_t n = std::min(kStep, end - at);
            ::madvise(base + at, n, MADV_WILLNEED);  // bulk read-ahead of what is not cached
            if (populate && ::madvise(base + at, n, MADV_POPULATE_READ) != 0) {
                if (errno != EINVAL) {
                    spdlog::warn("PLE table: prefault stopped at {:.1f} GiB ({})",
                                 double(mapped) / double(1ull << 30), std::strerror(errno));
                    return;
                }
                populate = false;  // older kernel
            }
            if (!populate) {
                volatile unsigned char sink = 0;
                for (std::size_t off = 0; off < n; off += page) sink = base[at + off];
                (void)sink;
            }
            at += n;
            mapped += n;
        }
    }
    spdlog::info("PLE table: {:.2f} GiB mapped in {:.1f} s (row reads no longer page-fault)",
                 double(mapped) / double(1ull << 30),
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

PleStore::~PleStore() {
    prefault_stop_.store(true);
    if (prefault_thread_.joinable()) prefault_thread_.join();
    for (const auto& m : mappings_) {
        if (m.addr && m.addr != MAP_FAILED) ::munmap(m.addr, m.length);
    }
}

void PleStore::gather_tokens(const std::int32_t* tokens, int T, const NgramHistory& history,
                             std::uint8_t* staging) {
    if (T <= 0) return;
    constexpr int kStackMaxT = 16;
    std::uint64_t stack_ids[kStackMaxT * kNgramHeads];
    const std::uint8_t* stack_ptrs[kStackMaxT * kNgramHeads];
    std::vector<std::uint64_t> heap_ids;
    std::uint64_t* ids = stack_ids;
    const std::size_t n = static_cast<std::size_t>(T) * kNgramHeads;
    if (T > kStackMaxT) {
        heap_ids.resize(n);
        ids = heap_ids.data();
    }
    ngram_row_ids(params_, tokens, T, history, ids);
    const std::uint64_t sr = params_.shard_rows;
    if (T <= kStackMaxT) {
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint64_t row = ids[i];
            const std::uint64_t shard = row / sr;
            const std::uint64_t local = row - shard * sr;
            const std::uint8_t* src =
                shard_base_[static_cast<std::size_t>(shard)] + local * kNgramRowBytes;
            stack_ptrs[i] = src;
            __builtin_prefetch(src, 0, 0);
            __builtin_prefetch(src + 64, 0, 0);
        }
        for (std::size_t i = 0; i < n; ++i) {
            std::memcpy(staging + i * kNgramRowBytes, stack_ptrs[i], kNgramRowBytes);
        }
    } else {
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint64_t row = ids[i];
            const std::uint64_t shard = row / sr;
            const std::uint64_t local = row - shard * sr;
            std::memcpy(staging + i * kNgramRowBytes,
                        shard_base_[static_cast<std::size_t>(shard)] + local * kNgramRowBytes,
                        kNgramRowBytes);
        }
    }
    lookups_ += n;
}

}  // namespace qwengine::io
