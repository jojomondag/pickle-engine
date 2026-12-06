#pragma once

// On-disk form of one conversation of the conversation cache (KV prefix + session snapshots +
// token ids), so a restarted server resumes it like a warm turn. Pure host logic (file format,
// identity check, checksum); ConversationCache::save_file/load_file move the bytes to and from
// the GPU with the same calls parking uses (kv_prefix_to_host / kv_prefix_from_host, snapshots).
//
// File: "PKLKVPS1", u32 format version, u64 header bytes, then the header (identity string,
// prompt_len, kv_tokens, kv_bytes, token ids, snapshot metadata), then the payload (the packed KV
// stream of kv_bytes, then every snapshot's bytes), then a u64 checksum of header and payload.
// Written to <path>.tmp and renamed over <path> (atomic replace). A file whose identity, sizes or
// checksum do not match is ignored (and removed by the loader).

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace qwengine::engine {

inline constexpr std::uint32_t kKvPersistFormat = 1;

struct PersistEntryMeta {
    std::int32_t position   = 0;
    std::int32_t rope_delta = 0;
    std::int32_t prev1      = 0;  // io::NgramHistory
    std::int32_t prev2      = 0;
    std::uint64_t bytes     = 0;
};

struct PersistMeta {
    std::string identity;
    std::vector<std::int32_t> seq;
    std::uint64_t prompt_len = 0;
    std::int32_t kv_tokens   = 0;
    std::uint64_t kv_bytes   = 0;
    std::vector<PersistEntryMeta> entries;
    std::uint64_t payload_offset = 0;  // filled by read_persist_header
};

// kv_chunks hold the kv_bytes stream in chunks of chunk_bytes; entry_data[i] holds entries[i].bytes.
bool write_persist_file(const std::filesystem::path& path, const PersistMeta& meta,
                        std::span<const void* const> kv_chunks, std::size_t chunk_bytes,
                        std::span<const void* const> entry_data, std::string* error);

// Header of `path` if its magic, format and identity match; otherwise nullopt and *why.
std::optional<PersistMeta> read_persist_header(const std::filesystem::path& path,
                                               std::string_view identity, std::string* why);

// Reads the payload into the buffers (same shapes as for writing) and checks the checksum.
bool read_persist_payload(const std::filesystem::path& path, const PersistMeta& meta,
                          std::span<void* const> kv_chunks, std::size_t chunk_bytes,
                          std::span<void* const> entry_data, std::string* why);

} // namespace qwengine::engine
