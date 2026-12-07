#pragma once

// On-disk form of one conversation of the conversation cache (KV prefix + session snapshots +
// token ids), so a restarted server resumes it like a warm turn. Pure host logic (file format,
// identity check, checksum); ConversationCache::save_file/load_file move the bytes to and from
// the GPU with the same calls parking uses (kv_prefix_to_host / kv_prefix_from_host, snapshots).
//
// File: "PKLKVPS1", u32 format version, u64 header bytes, then the header (identity string,
// prompt_len, kv_tokens, kv_bytes, token ids, snapshot metadata), then the payload (the packed KV
// stream of kv_bytes, then every snapshot's bytes), then a u64 checksum of header and payload.
// Written to a unique temp file (mkostemp, 0600) in the same directory, fsynced, renamed over
// <path>, directory fsynced. The file holds a private conversation: the directory must be owned
// by the user and not accessible to group/others (it is created 0700). A file whose identity,
// sizes or checksum do not match is rejected (the loader removes it). Reading validates and
// reads through one open descriptor.

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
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
};

// Creates `dir` 0700 if missing; true when it exists, is a directory (not a symlink), is owned by
// this user and grants nothing to group/others.
bool private_dir_ok(const std::filesystem::path& dir, std::string* why);

// Removes temp files a killed save left next to `path` (<name>.tmp.*). Returns how many.
int remove_stale_temp(const std::filesystem::path& path);

// kv_chunks hold the kv_bytes stream in chunks of chunk_bytes; entry_data[i] holds entries[i].bytes.
// Gives up (removing the temp file) once `deadline` has passed.
bool write_persist_file(const std::filesystem::path& path, const PersistMeta& meta,
                        std::span<const void* const> kv_chunks, std::size_t chunk_bytes,
                        std::span<const void* const> entry_data, std::string* error,
                        std::uint64_t* checksum = nullptr,
                        std::chrono::steady_clock::time_point deadline =
                            std::chrono::steady_clock::time_point::max());

// Buffers for the payload of a validated header: kv chunks (each chunk_bytes) and one buffer per
// snapshot. Return false to reject (the reason goes to *why).
struct PersistBuffers {
    std::vector<void*> kv_chunks;
    std::size_t chunk_bytes = 0;
    std::vector<void*> entry_data;
};
using PersistAllocator = std::function<bool(const PersistMeta&, PersistBuffers&, std::string* why)>;

// Opens `path` once, validates magic/format/identity/sizes against the file size, asks `alloc`
// for buffers, reads the payload and checks the checksum. nullopt (and *why) on any failure.
std::optional<PersistMeta> read_persist_file(const std::filesystem::path& path,
                                             std::string_view identity,
                                             const PersistAllocator& alloc, std::string* why,
                                             std::uint64_t* checksum = nullptr);

} // namespace qwengine::engine
