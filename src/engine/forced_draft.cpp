#include "engine/forced_draft.h"

#include <algorithm>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include "text/tokenizer.h"

namespace qwengine::engine {
namespace {

constexpr char kEnd = '\0';  // stands for the </tool_call> special token in completion strings
const char* const kProbes[] = {"a", "A", "/", ".", "-", " ", "\n", "1", "_", "\"", "'",
                               "(", "[", "{", "<", "*", "$", "#", "src"};

std::int32_t single_id(const text::Tokenizer& tok, const char* s) {
    const std::vector<int> ids = tok.encode(s);
    return ids.size() == 1 ? ids[0] : -1;
}

bool starts_with(std::string_view a, std::string_view b) {
    return a.size() >= b.size() && a.compare(0, b.size(), b) == 0;
}

}  // namespace

ForcedDraft::ForcedDraft(const text::Tokenizer& tokenizer, int mode) : tok_(tokenizer), mode_(mode) {
    tool_call_ = single_id(tok_, "<tool_call>");
    tool_end_  = single_id(tok_, "</tool_call>");
    im_end_    = single_id(tok_, "<|im_end|>");
}

bool ForcedDraft::begin_request(std::span<const std::int32_t> prompt) {
    if (tool_call_ < 0 || tool_end_ < 0) return false;
    if (!schema_prefix_.empty() && prompt.size() >= schema_prefix_.size() &&
        std::equal(schema_prefix_.begin(), schema_prefix_.end(), prompt.begin())) {
        return active();
    }
    tools_.clear();
    cache_.clear();
    schema_prefix_.clear();
    // The tools block sits in the first system message; decode a bounded prefix.
    const std::size_t lim = std::min<std::size_t>(prompt.size(), 16384);
    std::string text;
    std::size_t end_tok = 0;
    for (std::size_t i = 0; i < lim; ++i) {
        text += tok_.decode_token_bytes(prompt[i]);
        // "\n</tools>": the header sentence also mentions "<tools></tools>".
        if (text.size() >= 9 && text.compare(text.size() - 9, 9, "\n</tools>") == 0) {
            end_tok = i + 1;
            break;
        }
    }
    const std::size_t b = text.find("<tools>\n");
    if (end_tok == 0 || b == std::string::npos) return false;
    const std::string body = text.substr(b + 8, text.size() - 8 - (b + 8));
    std::size_t p = 0;
    try {
        while (p < body.size()) {
            std::size_t q = body.find('\n', p);
            if (q == std::string::npos) q = body.size();
            const std::string line = body.substr(p, q - p);
            p = q + 1;
            if (line.empty()) continue;
            const auto j  = nlohmann::json::parse(line);
            const auto& f = j.contains("function") ? j["function"] : j;
            Tool t;
            t.name = f.at("name").get<std::string>();
            if (f.contains("parameters")) {
                const auto& ps = f["parameters"];
                if (ps.contains("properties")) {
                    for (auto it = ps["properties"].begin(); it != ps["properties"].end(); ++it) {
                        t.props.push_back(it.key());
                    }
                }
                if (ps.contains("required")) {
                    for (const auto& r : ps["required"]) {
                        const auto k = std::find(t.props.begin(), t.props.end(), r.get<std::string>());
                        if (k != t.props.end()) t.required.push_back(int(k - t.props.begin()));
                    }
                }
            }
            if (t.props.size() > 30) continue;  // used-key mask is 32 bits
            tools_.push_back(std::move(t));
        }
    } catch (const std::exception& e) {
        spdlog::warn("forced draft: cannot parse the tools block: {}", e.what());
        tools_.clear();
        return false;
    }
    schema_prefix_.assign(prompt.begin(), prompt.begin() + std::ptrdiff_t(end_tok));
    spdlog::info("forced draft: {} tools parsed from the prompt", tools_.size());
    return active();
}

void ForcedDraft::advance(State& s, std::int32_t token) const {
    if (token == tool_call_) {
        s.in_call = true;
        s.after_end = false;
        s.text.clear();
        return;
    }
    if (s.in_call) {
        if (token == tool_end_) {
            s.in_call   = false;
            s.after_end = true;
            s.text.clear();
        } else if (token == im_end_) {
            s.in_call = false;
            s.text.clear();
        } else {
            s.text += tok_.decode_token_bytes(token);
        }
        return;
    }
    s.after_end = false;
}

std::vector<ForcedDraft::Opt> ForcedDraft::options(const Tool& t, std::uint32_t used) const {
    std::vector<Opt> out;
    for (std::size_t k = 0; k < t.props.size(); ++k) {
        if (!(used >> k & 1u)) out.push_back({int(k), "<parameter=" + t.props[k] + ">\n"});
    }
    bool done = true;
    for (const int r : t.required) done = done && (used >> r & 1u);
    if (done) out.push_back({-1, std::string("</function>\n") + kEnd});
    return out;
}

std::int32_t ForcedDraft::first_token_of(const std::vector<std::string>& completions) {
    std::int32_t first = -1;
    for (const std::string& c : completions) {
        std::int32_t t;
        if (c.empty()) return -1;
        if (c[0] == kEnd) {
            t = tool_end_;
        } else {
            const std::size_t e = c.find(kEnd);
            const std::vector<int> ids = tok_.encode(e == std::string::npos ? c : c.substr(0, e),
                                                     text::EncodeOptions{false});
            if (ids.empty()) return -1;
            t = ids[0];
        }
        if (first >= 0 && t != first) return -1;
        first = t;
    }
    return first;
}

std::int32_t ForcedDraft::forced(const State& s) {
    if (!active()) return -1;
    if (!s.in_call) return (s.after_end && mode_ >= 2) ? im_end_ : -1;
    return compute(s);
}

// The forced token or -1; first tokens are cached per structural state.
std::int32_t ForcedDraft::compute(const State& s) {
    const std::string& X = s.text;
    static const std::string H = "\n<function=";
    std::vector<std::string> comp;
    const auto with_probes = [&](const std::string& c) {
        for (const char* p : kProbes) comp.push_back(c + p);
    };
    const auto add_opts = [&](const std::string& prefix, const Tool& t, std::uint32_t used) {
        for (const Opt& o : options(t, used)) {
            if (o.key < 0) comp.push_back(prefix + o.text);
            else with_probes(prefix + o.text);
        }
    };
    const auto lookup = [&](const std::string& k, auto&& build) -> std::int32_t {
        if (const auto it = cache_.find(k); it != cache_.end()) {
            ++cache_hits;
            return it->second;
        }
        ++cache_misses;
        comp.clear();
        build();
        const std::int32_t f = first_token_of(comp);
        cache_.emplace(k, f);
        return f;
    };
    if (X.size() < H.size() || !starts_with(X, H)) {
        if (!starts_with(H, X)) return -1;
        return lookup("H|" + X, [&] {
            for (const Tool& t : tools_) add_opts(H.substr(X.size()) + t.name + ">\n", t, 0);
        });
    }
    std::string rest = X.substr(H.size());
    const std::size_t j = rest.find('>');
    if (j == std::string::npos) {
        return lookup("N|" + rest, [&] {
            for (const Tool& t : tools_) {
                if (starts_with(t.name, rest)) add_opts(t.name.substr(rest.size()) + ">\n", t, 0);
            }
        });
    }
    const std::string name = rest.substr(0, j);
    int ti = -1;
    for (std::size_t i = 0; i < tools_.size(); ++i) {
        if (tools_[i].name == name) ti = int(i);
    }
    if (ti < 0) return -1;
    const Tool& tool = tools_[std::size_t(ti)];
    rest = rest.substr(j);
    if (rest.size() < 2) {
        return lookup("C|" + std::to_string(ti) + "|" + rest, [&] {
            add_opts(std::string(">\n").substr(rest.size()), tool, 0);
        });
    }
    if (!starts_with(rest, ">\n")) return -1;
    std::size_t at = 2;
    std::uint32_t used = 0;
    static const std::string kClose = "\n</parameter>\n";
    while (true) {
        const std::string_view r(rest.data() + at, rest.size() - at);
        const std::vector<Opt> opts = options(tool, used);
        const Opt* full = nullptr;
        bool any = false;
        for (const Opt& o : opts) {
            if (starts_with(r, o.text)) full = &o;
            if (starts_with(o.text, r) || starts_with(r, o.text)) any = true;
        }
        if (full != nullptr) {
            if (full->key < 0) return -1;  // past </function>: </tool_call> already ends the call
            at += full->text.size();
            const std::size_t c = rest.find(kClose, at);
            if (c == std::string::npos) {
                if (mode_ < 2) return -1;  // inside a free value
                const std::string_view v(rest.data() + at, rest.size() - at);
                for (std::size_t n = kClose.size() - 1; n >= 3; --n) {  // "\n</" .. "\n</parameter>"
                    if (v.size() >= n && v.compare(v.size() - n, n, kClose.substr(0, n)) == 0) {
                        const std::uint32_t u2 = used | (1u << full->key);
                        return lookup("V|" + std::to_string(ti) + "|" + std::to_string(u2) + "|" +
                                          std::to_string(n),
                                      [&] { add_opts(kClose.substr(n), tool, u2); });
                    }
                }
                return -1;
            }
            used |= 1u << full->key;
            at = c + kClose.size();
            continue;
        }
        if (!any) return -1;
        const std::string rs(r);
        return lookup("S|" + std::to_string(ti) + "|" + std::to_string(used) + "|" + rs, [&] {
            for (const Opt& o : opts) {
                if (!starts_with(o.text, rs)) continue;
                const std::string tail = o.text.substr(rs.size());
                if (o.key < 0) comp.push_back(tail);
                else with_probes(tail);
            }
        });
    }
}

}  // namespace qwengine::engine
