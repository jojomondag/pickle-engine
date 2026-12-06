#include "engine/kv_persist.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <system_error>

namespace qwengine::engine {
namespace {

constexpr char kMagic[8] = {'P', 'K', 'L', 'K', 'V', 'P', 'S', '1'};

struct Checksum {  // order-dependent 64-bit fold, ~memory speed
    std::uint64_t h = 0x9e3779b97f4a7c15ull;
    void add(const void* p, std::size_t n) {
        const auto* b = static_cast<const unsigned char*>(p);
        std::size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            std::uint64_t w;
            std::memcpy(&w, b + i, 8);
            h = (h ^ w) * 0x100000001b3ull + (h >> 29);
        }
        for (; i < n; ++i) h = (h ^ b[i]) * 0x100000001b3ull;
    }
};

struct File {
    std::FILE* f = nullptr;
    ~File() {
        if (f) std::fclose(f);
    }
};

void put(std::string& s, const void* p, std::size_t n) { s.append(static_cast<const char*>(p), n); }
template <class T> void put(std::string& s, T v) { put(s, &v, sizeof v); }

template <class T> bool get(const std::string& s, std::size_t& at, T& v) {
    if (at + sizeof v > s.size()) return false;
    std::memcpy(&v, s.data() + at, sizeof v);
    at += sizeof v;
    return true;
}

// Calls fn(pointer, n) over the kv stream split in chunks.
template <class P, class F>
void for_chunks(std::span<P const> chunks, std::size_t chunk_bytes, std::uint64_t total, F&& fn) {
    std::uint64_t at = 0;
    for (std::size_t c = 0; c < chunks.size() && at < total; ++c) {
        const std::size_t n = static_cast<std::size_t>(std::min<std::uint64_t>(chunk_bytes, total - at));
        if (!fn(chunks[c], n)) return;
        at += n;
    }
}

} // namespace

bool write_persist_file(const std::filesystem::path& path, const PersistMeta& meta,
                        std::span<const void* const> kv_chunks, std::size_t chunk_bytes,
                        std::span<const void* const> entry_data, std::string* error) {
    const auto fail = [&](const std::string& why) {
        if (error) *error = why;
        return false;
    };
    if (entry_data.size() != meta.entries.size()) return fail("entry count mismatch");
    if (kv_chunks.size() * chunk_bytes < meta.kv_bytes) return fail("kv chunks too small");
    std::string header;
    put(header, static_cast<std::uint64_t>(meta.identity.size()));
    put(header, meta.identity.data(), meta.identity.size());
    put(header, meta.prompt_len);
    put(header, meta.kv_tokens);
    put(header, meta.kv_bytes);
    put(header, static_cast<std::uint64_t>(meta.seq.size()));
    put(header, meta.seq.data(), meta.seq.size() * sizeof(std::int32_t));
    put(header, static_cast<std::uint64_t>(meta.entries.size()));
    for (const auto& e : meta.entries) {
        put(header, e.position);
        put(header, e.rope_delta);
        put(header, e.prev1);
        put(header, e.prev2);
        put(header, e.bytes);
    }
    std::error_code ec;
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path(), ec);
    const std::filesystem::path tmp = path.string() + ".tmp";
    File out;
    out.f = std::fopen(tmp.c_str(), "wb");
    if (!out.f) return fail("cannot open " + tmp.string());
    std::setvbuf(out.f, nullptr, _IOFBF, std::size_t(8) << 20);
    Checksum sum;
    bool ok             = true;
    const auto write    = [&](const void* p, std::size_t n, bool hashed) {
        if (!ok || n == 0) return ok;
        if (hashed) sum.add(p, n);
        ok = std::fwrite(p, 1, n, out.f) == n;
        return ok;
    };
    const std::uint32_t format = kKvPersistFormat;
    const std::uint64_t hbytes = header.size();
    write(kMagic, sizeof kMagic, false);
    write(&format, sizeof format, false);
    write(&hbytes, sizeof hbytes, false);
    write(header.data(), header.size(), true);
    for_chunks(kv_chunks, chunk_bytes, meta.kv_bytes,
               [&](const void* p, std::size_t n) { return write(p, n, true); });
    for (std::size_t i = 0; i < entry_data.size(); ++i) {
        write(entry_data[i], static_cast<std::size_t>(meta.entries[i].bytes), true);
    }
    write(&sum.h, sizeof sum.h, false);
    ok = ok && std::fflush(out.f) == 0;
    ok = (std::fclose(out.f) == 0) && ok;
    out.f = nullptr;
    if (!ok) {
        std::filesystem::remove(tmp, ec);
        return fail("write failed (disk full?)");
    }
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
        return fail("rename failed");
    }
    return true;
}

std::optional<PersistMeta> read_persist_header(const std::filesystem::path& path,
                                               std::string_view identity, std::string* why) {
    const auto fail = [&](const std::string& reason) -> std::optional<PersistMeta> {
        if (why) *why = reason;
        return std::nullopt;
    };
    File in;
    in.f = std::fopen(path.c_str(), "rb");
    if (!in.f) return fail("no file");
    char magic[8];
    std::uint32_t format = 0;
    std::uint64_t hbytes = 0;
    if (std::fread(magic, 1, 8, in.f) != 8 || std::memcmp(magic, kMagic, 8) != 0) return fail("bad magic");
    if (std::fread(&format, sizeof format, 1, in.f) != 1 || format != kKvPersistFormat) {
        return fail("format version differs");
    }
    if (std::fread(&hbytes, sizeof hbytes, 1, in.f) != 1 || hbytes > (std::uint64_t(64) << 20)) {
        return fail("bad header size");
    }
    std::string header(static_cast<std::size_t>(hbytes), '\0');
    if (std::fread(header.data(), 1, header.size(), in.f) != header.size()) return fail("truncated header");
    PersistMeta m;
    std::size_t at  = 0;
    std::uint64_t n = 0;
    if (!get(header, at, n) || at + n > header.size()) return fail("bad identity");
    m.identity.assign(header.data() + at, static_cast<std::size_t>(n));
    at += static_cast<std::size_t>(n);
    if (m.identity != identity) return fail("identity differs");
    if (!get(header, at, m.prompt_len) || !get(header, at, m.kv_tokens) || !get(header, at, m.kv_bytes) ||
        !get(header, at, n) || at + n * sizeof(std::int32_t) > header.size()) {
        return fail("bad header");
    }
    m.seq.resize(static_cast<std::size_t>(n));
    std::memcpy(m.seq.data(), header.data() + at, m.seq.size() * sizeof(std::int32_t));
    at += m.seq.size() * sizeof(std::int32_t);
    if (!get(header, at, n) || n > 1024) return fail("bad header");
    m.entries.resize(static_cast<std::size_t>(n));
    for (auto& e : m.entries) {
        if (!get(header, at, e.position) || !get(header, at, e.rope_delta) || !get(header, at, e.prev1) ||
            !get(header, at, e.prev2) || !get(header, at, e.bytes)) {
            return fail("bad header");
        }
    }
    if (at != header.size() || m.prompt_len > m.seq.size() || m.kv_tokens <= 0 ||
        static_cast<std::size_t>(m.kv_tokens) > m.seq.size()) {
        return fail("inconsistent header");
    }
    std::uint64_t payload = m.kv_bytes;
    for (const auto& e : m.entries) payload += e.bytes;
    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    m.payload_offset = 8 + sizeof format + sizeof hbytes + hbytes;
    if (ec || size != m.payload_offset + payload + sizeof(std::uint64_t)) return fail("file size differs");
    return m;
}

bool read_persist_payload(const std::filesystem::path& path, const PersistMeta& meta,
                          std::span<void* const> kv_chunks, std::size_t chunk_bytes,
                          std::span<void* const> entry_data, std::string* why) {
    const auto fail = [&](const std::string& reason) {
        if (why) *why = reason;
        return false;
    };
    if (entry_data.size() != meta.entries.size() || kv_chunks.size() * chunk_bytes < meta.kv_bytes) {
        return fail("buffer shape mismatch");
    }
    File in;
    in.f = std::fopen(path.c_str(), "rb");
    if (!in.f) return fail("no file");
    std::setvbuf(in.f, nullptr, _IOFBF, std::size_t(8) << 20);
    Checksum sum;
    // The header is hashed too: re-read it.
    const std::uint64_t hstart = 8 + sizeof(std::uint32_t) + sizeof(std::uint64_t);
    std::string header(static_cast<std::size_t>(meta.payload_offset - hstart), '\0');
    bool ok = std::fseek(in.f, static_cast<long>(hstart), SEEK_SET) == 0 &&
              std::fread(header.data(), 1, header.size(), in.f) == header.size();
    if (ok) sum.add(header.data(), header.size());
    const auto read = [&](void* p, std::size_t n) {
        if (!ok || n == 0) return ok;
        ok = std::fread(p, 1, n, in.f) == n;
        if (ok) sum.add(p, n);
        return ok;
    };
    for_chunks(kv_chunks, chunk_bytes, meta.kv_bytes, [&](void* p, std::size_t n) { return read(p, n); });
    for (std::size_t i = 0; i < entry_data.size(); ++i) read(entry_data[i], static_cast<std::size_t>(meta.entries[i].bytes));
    std::uint64_t stored = 0;
    ok = ok && std::fread(&stored, sizeof stored, 1, in.f) == 1;
    if (!ok) return fail("truncated payload");
    if (stored != sum.h) return fail("checksum differs");
    return true;
}

} // namespace qwengine::engine
