#include "serve/fast_json.h"

#include <cerrno>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace qwengine::serve {
namespace {

constexpr int kMaxDepth = 256;

class Parser {
public:
    Parser(const char* begin, const char* end)
        : p_(reinterpret_cast<const unsigned char*>(begin)),
          end_(reinterpret_cast<const unsigned char*>(end)) {}

    bool document(RequestJson& out) {
        ws();
        if (!value(out, 0)) return false;
        ws();
        return p_ == end_;
    }

private:
    const unsigned char* p_;
    const unsigned char* end_;

    void ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\n' || *p_ == '\r' || *p_ == '\t')) ++p_;
    }

    bool literal(const char* word, std::size_t n) {
        if (std::size_t(end_ - p_) < n) return false;
        for (std::size_t i = 0; i < n; ++i) {
            if (p_[i] != static_cast<unsigned char>(word[i])) return false;
        }
        p_ += n;
        return true;
    }

    bool value(RequestJson& out, int depth) {
        if (p_ >= end_) return false;
        switch (*p_) {
        case '"': {
            std::string s;
            if (!string(s)) return false;
            out = RequestJson(std::move(s));
            return true;
        }
        case '{': return object(out, depth + 1);
        case '[': return array(out, depth + 1);
        case 't':
            if (!literal("true", 4)) return false;
            out = RequestJson(true);
            return true;
        case 'f':
            if (!literal("false", 5)) return false;
            out = RequestJson(false);
            return true;
        case 'n':
            if (!literal("null", 4)) return false;
            out = RequestJson(nullptr);
            return true;
        default: return number(out);
        }
    }

    bool object(RequestJson& out, int depth) {
        if (depth > kMaxDepth) return false;
        ++p_;  // '{'
        out       = RequestJson::object();
        auto& obj = *out.get_ptr<RequestJson::object_t*>();
        ws();
        if (p_ < end_ && *p_ == '}') {
            ++p_;
            return true;
        }
        for (;;) {
            if (p_ >= end_ || *p_ != '"') return false;
            std::string key;
            if (!string(key)) return false;
            ws();
            if (p_ >= end_ || *p_ != ':') return false;
            ++p_;
            ws();
            // nlohmann's DOM parser: operator[] (a repeated key overwrites in place).
            RequestJson& slot = obj[key];
            RequestJson v;
            if (!value(v, depth)) return false;
            slot = std::move(v);
            ws();
            if (p_ >= end_) return false;
            if (*p_ == ',') {
                ++p_;
                ws();
                continue;
            }
            if (*p_ == '}') {
                ++p_;
                return true;
            }
            return false;
        }
    }

    bool array(RequestJson& out, int depth) {
        if (depth > kMaxDepth) return false;
        ++p_;  // '['
        out       = RequestJson::array();
        auto& arr = *out.get_ptr<RequestJson::array_t*>();
        ws();
        if (p_ < end_ && *p_ == ']') {
            ++p_;
            return true;
        }
        for (;;) {
            RequestJson v;
            if (!value(v, depth)) return false;
            arr.push_back(std::move(v));
            ws();
            if (p_ >= end_) return false;
            if (*p_ == ',') {
                ++p_;
                ws();
                continue;
            }
            if (*p_ == ']') {
                ++p_;
                return true;
            }
            return false;
        }
    }

    static int hex(unsigned char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    }

    bool hex4(std::uint32_t& cp) {
        if (end_ - p_ < 4) return false;
        cp = 0;
        for (int i = 0; i < 4; ++i) {
            const int h = hex(p_[i]);
            if (h < 0) return false;
            cp = (cp << 4) | std::uint32_t(h);
        }
        p_ += 4;
        return true;
    }

    static void put_utf8(std::string& s, std::uint32_t cp) {
        if (cp < 0x80) {
            s.push_back(char(cp));
        } else if (cp < 0x800) {
            s.push_back(char(0xC0 | (cp >> 6)));
            s.push_back(char(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            s.push_back(char(0xE0 | (cp >> 12)));
            s.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back(char(0x80 | (cp & 0x3F)));
        } else {
            s.push_back(char(0xF0 | (cp >> 18)));
            s.push_back(char(0x80 | ((cp >> 12) & 0x3F)));
            s.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back(char(0x80 | (cp & 0x3F)));
        }
    }

    // One UTF-8 sequence starting at a byte >= 0x80, validated with the same table as nlohmann's
    // lexer (Unicode Table 3-7: no overlongs, no encoded surrogates, nothing above U+10FFFF).
    bool utf8(std::string& s) {
        const unsigned char c = *p_;
        int n                 = 0;
        unsigned char lo = 0x80, hi = 0xBF;
        if (c >= 0xC2 && c <= 0xDF) {
            n = 1;
        } else if (c == 0xE0) {
            n = 2, lo = 0xA0;
        } else if ((c >= 0xE1 && c <= 0xEC) || c == 0xEE || c == 0xEF) {
            n = 2;
        } else if (c == 0xED) {
            n = 2, hi = 0x9F;
        } else if (c == 0xF0) {
            n = 3, lo = 0x90;
        } else if (c >= 0xF1 && c <= 0xF3) {
            n = 3;
        } else if (c == 0xF4) {
            n = 3, hi = 0x8F;
        } else {
            return false;
        }
        if (end_ - p_ < n + 1) return false;
        if (p_[1] < lo || p_[1] > hi) return false;
        for (int i = 2; i <= n; ++i) {
            if (p_[i] < 0x80 || p_[i] > 0xBF) return false;
        }
        s.append(reinterpret_cast<const char*>(p_), std::size_t(n + 1));
        p_ += n + 1;
        return true;
    }

    bool string(std::string& s) {
        ++p_;  // '"'
        for (;;) {
            const unsigned char* run = p_;
            while (p_ < end_) {
                const unsigned char c = *p_;
                if (c < 0x20 || c >= 0x80 || c == '"' || c == '\\') break;
                ++p_;
            }
            if (p_ > run) s.append(reinterpret_cast<const char*>(run), std::size_t(p_ - run));
            if (p_ >= end_) return false;
            const unsigned char c = *p_;
            if (c == '"') {
                ++p_;
                return true;
            }
            if (c < 0x20) return false;  // control characters must be escaped
            if (c >= 0x80) {
                if (!utf8(s)) return false;
                continue;
            }
            // backslash
            ++p_;
            if (p_ >= end_) return false;
            switch (*p_++) {
            case '"': s.push_back('"'); break;
            case '\\': s.push_back('\\'); break;
            case '/': s.push_back('/'); break;
            case 'b': s.push_back('\b'); break;
            case 'f': s.push_back('\f'); break;
            case 'n': s.push_back('\n'); break;
            case 'r': s.push_back('\r'); break;
            case 't': s.push_back('\t'); break;
            case 'u': {
                std::uint32_t cp = 0;
                if (!hex4(cp)) return false;
                if (cp >= 0xD800 && cp <= 0xDBFF) {
                    if (end_ - p_ < 2 || p_[0] != '\\' || p_[1] != 'u') return false;
                    p_ += 2;
                    std::uint32_t lo = 0;
                    if (!hex4(lo) || lo < 0xDC00 || lo > 0xDFFF) return false;
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                    return false;
                }
                put_utf8(s, cp);
                break;
            }
            default: return false;
            }
        }
    }

    static bool digit(unsigned char c) { return c >= '0' && c <= '9'; }

    bool number(RequestJson& out) {
        const unsigned char* start = p_;
        const bool negative        = p_ < end_ && *p_ == '-';
        if (negative) ++p_;
        if (p_ >= end_ || !digit(*p_)) return false;
        if (*p_ == '0') {
            ++p_;
        } else {
            while (p_ < end_ && digit(*p_)) ++p_;
        }
        const std::size_t int_digits = std::size_t(p_ - start) - (negative ? 1 : 0);
        bool is_float                = false;
        if (p_ < end_ && *p_ == '.') {
            is_float = true;
            ++p_;
            if (p_ >= end_ || !digit(*p_)) return false;
            while (p_ < end_ && digit(*p_)) ++p_;
        }
        if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
            is_float = true;
            ++p_;
            if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
            if (p_ >= end_ || !digit(*p_)) return false;
            while (p_ < end_ && digit(*p_)) ++p_;
        }
        const std::string token(reinterpret_cast<const char*>(start), std::size_t(p_ - start));
        char* endptr = nullptr;
        errno        = 0;
        if (is_float) {
            const double v = std::strtod(token.c_str(), &endptr);
            // nlohmann rejects a float that overflows to infinity ("number overflow").
            if (endptr != token.c_str() + token.size() || !std::isfinite(v)) return false;
            out = RequestJson(v);
            return true;
        }
        if (int_digits > 18) return false;  // nlohmann's overflow-to-float rule: leave it to nlohmann
        if (negative) {
            const long long v = std::strtoll(token.c_str(), &endptr, 10);
            if (errno != 0 || endptr != token.c_str() + token.size()) return false;
            out = RequestJson(static_cast<RequestJson::number_integer_t>(v));
        } else {
            const unsigned long long v = std::strtoull(token.c_str(), &endptr, 10);
            if (errno != 0 || endptr != token.c_str() + token.size()) return false;
            out = RequestJson(static_cast<RequestJson::number_unsigned_t>(v));
        }
        return true;
    }
};

} // namespace

std::optional<RequestJson> fast_parse_json(std::string_view text) {
    RequestJson out;
    Parser parser(text.data(), text.data() + text.size());
    if (!parser.document(out)) return std::nullopt;
    return out;
}

bool json_identical(const RequestJson& a, const RequestJson& b) {
    if (a.type() != b.type()) return false;
    if (a.is_object()) {
        if (a.size() != b.size()) return false;
        auto ia = a.items().begin();
        auto ib = b.items().begin();
        for (; ia != a.items().end(); ++ia, ++ib) {
            if (ia.key() != ib.key() || !json_identical(ia.value(), ib.value())) return false;
        }
        return true;
    }
    if (a.is_array()) {
        if (a.size() != b.size()) return false;
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (!json_identical(a[i], b[i])) return false;
        }
        return true;
    }
    if (a.is_number_float()) {
        const double x = a.get<double>(), y = b.get<double>();
        return std::memcmp(&x, &y, sizeof(double)) == 0;
    }
    return a == b;
}

} // namespace qwengine::serve
