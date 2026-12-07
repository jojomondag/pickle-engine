#include "engine/kv_persist.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <system_error>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace qwengine::engine {
namespace {

constexpr char kMagic[8] = {'P', 'K', 'L', 'K', 'V', 'P', 'S', '1'};
constexpr std::uint64_t kMaxHeader = std::uint64_t(64) << 20;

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
    if (sizeof v > s.size() - at) return false;
    std::memcpy(&v, s.data() + at, sizeof v);
    at += sizeof v;
    return true;
}

bool add_checked(std::uint64_t& total, std::uint64_t v) {
    if (v > UINT64_MAX - total) return false;
    total += v;
    return true;
}

} // namespace

bool private_dir_ok(const std::filesystem::path& dir, std::string* why) {
    const auto fail = [&](const std::string& r) {
        if (why) *why = r;
        return false;
    };
    if (dir.empty()) return fail("no directory");
    struct stat st{};
    if (::lstat(dir.c_str(), &st) != 0) {
        std::error_code ec;
        if (dir.has_parent_path()) std::filesystem::create_directories(dir.parent_path(), ec);
        if (::mkdir(dir.c_str(), 0700) != 0 || ::lstat(dir.c_str(), &st) != 0) {
            return fail("cannot create " + dir.string());
        }
    }
    if (!S_ISDIR(st.st_mode)) return fail(dir.string() + " is not a directory");
    if (st.st_uid != ::getuid()) return fail(dir.string() + " is not owned by this user");
    if ((st.st_mode & 077) != 0) return fail(dir.string() + " is accessible to group/others");
    return true;
}

int remove_stale_temp(const std::filesystem::path& path) {
    int n = 0;
    std::error_code ec;
    const std::string prefix = path.filename().string() + ".tmp.";
    for (const auto& e : std::filesystem::directory_iterator(path.parent_path(), ec)) {
        if (e.path().filename().string().starts_with(prefix) && std::filesystem::remove(e.path(), ec)) ++n;
    }
    return n;
}

bool write_persist_file(const std::filesystem::path& path, const PersistMeta& meta,
                        std::span<const void* const> kv_chunks, std::size_t chunk_bytes,
                        std::span<const void* const> entry_data, std::string* error,
                        std::uint64_t* checksum, std::chrono::steady_clock::time_point deadline) {
    const auto fail = [&](const std::string& why) {
        if (error) *error = why;
        return false;
    };
    if (entry_data.size() != meta.entries.size()) return fail("entry count mismatch");
    if (chunk_bytes == 0 || kv_chunks.size() * chunk_bytes < meta.kv_bytes) return fail("kv chunks too small");
    if (!private_dir_ok(path.parent_path(), error)) return false;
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
    std::string tmpl = path.string() + ".tmp.XXXXXX";
    const int fd = ::mkostemp(tmpl.data(), O_CLOEXEC);  // O_EXCL, mode 0600
    if (fd < 0) return fail("cannot create a temp file next to " + path.string());
    ::fchmod(fd, 0600);
    const std::filesystem::path tmp = tmpl;
    File out;
    out.f = ::fdopen(fd, "wb");
    if (!out.f) {
        ::close(fd);
        ::unlink(tmp.c_str());
        return fail("fdopen failed");
    }
    std::setvbuf(out.f, nullptr, _IOFBF, std::size_t(8) << 20);
    Checksum sum;
    bool ok = true, late = false;
    const auto write = [&](const void* p, std::size_t n, bool hashed) {
        if (!ok || n == 0) return ok;
        if (std::chrono::steady_clock::now() > deadline) {
            late = true;
            return ok = false;
        }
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
    std::uint64_t left = meta.kv_bytes;
    for (std::size_t c = 0; c < kv_chunks.size() && left > 0 && ok; ++c) {
        const std::size_t n = static_cast<std::size_t>(std::min<std::uint64_t>(chunk_bytes, left));
        write(kv_chunks[c], n, true);
        left -= n;
    }
    for (std::size_t i = 0; i < entry_data.size(); ++i) {
        write(entry_data[i], static_cast<std::size_t>(meta.entries[i].bytes), true);
    }
    write(&sum.h, sizeof sum.h, false);
    ok = ok && std::fflush(out.f) == 0 && ::fsync(::fileno(out.f)) == 0;
    ok = (std::fclose(out.f) == 0) && ok;
    out.f = nullptr;
    if (!ok) {
        ::unlink(tmp.c_str());
        return fail(late ? "deadline passed" : "write failed (disk full?)");
    }
    if (::rename(tmp.c_str(), path.c_str()) != 0) {
        ::unlink(tmp.c_str());
        return fail("rename failed");
    }
    if (const int dfd = ::open(path.parent_path().c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC); dfd >= 0) {
        ::fsync(dfd);
        ::close(dfd);
    }
    if (checksum) *checksum = sum.h;
    return true;
}

std::optional<PersistMeta> read_persist_file(const std::filesystem::path& path,
                                             std::string_view identity,
                                             const PersistAllocator& alloc, std::string* why,
                                             std::uint64_t* checksum) {
    const auto fail = [&](const std::string& reason) -> std::optional<PersistMeta> {
        if (why) *why = reason;
        return std::nullopt;
    };
    const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return fail("no file");
    File in;
    in.f = ::fdopen(fd, "rb");
    if (!in.f) {
        ::close(fd);
        return fail("fdopen failed");
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) return fail("not a regular file");
    if (st.st_uid != ::getuid() || (st.st_mode & 077) != 0) return fail("file is not private to this user");
    const std::uint64_t file_size = static_cast<std::uint64_t>(st.st_size);
    std::setvbuf(in.f, nullptr, _IOFBF, std::size_t(8) << 20);
    char magic[8];
    std::uint32_t format = 0;
    std::uint64_t hbytes = 0;
    if (std::fread(magic, 1, 8, in.f) != 8 || std::memcmp(magic, kMagic, 8) != 0) return fail("bad magic");
    if (std::fread(&format, sizeof format, 1, in.f) != 1 || format != kKvPersistFormat) {
        return fail("format version differs");
    }
    const std::uint64_t pre = 8 + sizeof format + sizeof hbytes;
    if (std::fread(&hbytes, sizeof hbytes, 1, in.f) != 1 || hbytes > kMaxHeader || hbytes > file_size - pre) {
        return fail("bad header size");
    }
    std::string header(static_cast<std::size_t>(hbytes), '\0');
    if (std::fread(header.data(), 1, header.size(), in.f) != header.size()) return fail("truncated header");
    Checksum sum;
    sum.add(header.data(), header.size());
    PersistMeta m;
    std::size_t at  = 0;
    std::uint64_t n = 0;
    if (!get(header, at, n) || n > header.size() - at) return fail("bad identity");
    m.identity.assign(header.data() + at, static_cast<std::size_t>(n));
    at += static_cast<std::size_t>(n);
    if (m.identity != identity) return fail("identity differs");
    if (!get(header, at, m.prompt_len) || !get(header, at, m.kv_tokens) || !get(header, at, m.kv_bytes) ||
        !get(header, at, n) || n > (header.size() - at) / sizeof(std::int32_t)) {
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
    for (const auto& e : m.entries) {
        if (e.position <= 0 || e.position > m.kv_tokens) return fail("snapshot beyond the stored KV");
    }
    std::uint64_t payload = 0;
    bool fits = add_checked(payload, m.kv_bytes);
    for (const auto& e : m.entries) fits = fits && add_checked(payload, e.bytes);
    std::uint64_t expect = pre + hbytes;
    fits = fits && add_checked(expect, payload) && add_checked(expect, sizeof(std::uint64_t));
    if (!fits || expect != file_size) return fail("file size differs");
    PersistBuffers buf;
    if (!alloc(m, buf, why)) return std::nullopt;
    if (buf.entry_data.size() != m.entries.size() || buf.chunk_bytes == 0 ||
        buf.kv_chunks.size() * buf.chunk_bytes < m.kv_bytes) {
        return fail("buffer shape mismatch");
    }
    bool ok = true;
    const auto read = [&](void* p, std::size_t len) {
        if (!ok || len == 0) return;
        ok = std::fread(p, 1, len, in.f) == len;
        if (ok) sum.add(p, len);
    };
    std::uint64_t left = m.kv_bytes;
    for (std::size_t c = 0; c < buf.kv_chunks.size() && left > 0; ++c) {
        const std::size_t len = static_cast<std::size_t>(std::min<std::uint64_t>(buf.chunk_bytes, left));
        read(buf.kv_chunks[c], len);
        left -= len;
    }
    for (std::size_t i = 0; i < buf.entry_data.size(); ++i) {
        read(buf.entry_data[i], static_cast<std::size_t>(m.entries[i].bytes));
    }
    std::uint64_t stored = 0;
    ok = ok && std::fread(&stored, sizeof stored, 1, in.f) == 1;
    if (!ok) return fail("truncated payload");
    if (stored != sum.h) return fail("checksum differs");
    if (checksum) *checksum = sum.h;
    return m;
}

} // namespace qwengine::engine
