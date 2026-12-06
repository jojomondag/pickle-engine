#include "engine/dry_penalty.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace qwengine::engine {

DryParams parse_dry_params(const char* enabled, const char* overrides) {
    DryParams p;
    p.enabled = enabled != nullptr && enabled[0] != '\0' && enabled[0] != '0';
    if (overrides != nullptr && overrides[0] != '\0') {
        int allowed = p.allowed, min_count = p.min_count, window = p.window;
        float mult = p.multiplier, base = p.base, cap = p.cap;
        const int got = std::sscanf(overrides, "%d,%d,%d,%f,%f,%f", &allowed, &min_count, &window,
                                    &mult, &base, &cap);
        if (got >= 1 && allowed >= 1) p.allowed = allowed;
        if (got >= 2 && min_count >= 1) p.min_count = min_count;
        if (got >= 3 && window >= 2) p.window = window;
        if (got >= 4 && mult >= 0.0f) p.multiplier = mult;
        if (got >= 5 && base >= 1.0f) p.base = base;
        if (got >= 6 && cap >= 0.0f) p.cap = cap;
    }
    return p;
}

const DryParams& dry_params() {
    static const DryParams p =
        parse_dry_params(std::getenv("PICKLE_DRY_THINKING"), std::getenv("PICKLE_DRY"));
    return p;
}

int dry_column(std::span<const std::int32_t> seq, std::span<const std::int32_t> tail,
               std::size_t begin, const DryParams& params, kernels::DryColumn& out) {
    out.n                = 0;
    const std::size_t ns = seq.size();
    const std::size_t L  = ns + tail.size();
    if (begin > ns || L < begin + 2) return 0;
    const auto at = [&](std::size_t i) { return i < ns ? seq[i] : tail[i - ns]; };
    const std::int32_t last = at(L - 1);
    std::size_t lo          = begin;
    if (L - 1 > static_cast<std::size_t>(params.window)) {
        lo = std::max(lo, L - 1 - static_cast<std::size_t>(params.window));
    }
    struct Hit {
        std::int32_t token;
        int longest;
        int count;
    };
    std::array<Hit, 64> hits{};  // distinct followers of a repeat >= allowed (the rest dropped)
    int n_hits = 0;
    for (std::size_t i = L - 1; i-- > lo;) {
        if (at(i) != last) continue;
        int m = 1;
        while (m < params.max_match && i >= begin + static_cast<std::size_t>(m) &&
               at(i - static_cast<std::size_t>(m)) == at(L - 1 - static_cast<std::size_t>(m))) {
            ++m;
        }
        if (m < params.allowed) continue;
        const std::int32_t t = at(i + 1);
        Hit* h               = nullptr;
        for (int j = 0; j < n_hits; ++j) {
            if (hits[std::size_t(j)].token == t) { h = &hits[std::size_t(j)]; break; }
        }
        if (h == nullptr) {
            if (n_hits == static_cast<int>(hits.size())) continue;
            h  = &hits[std::size_t(n_hits++)];
            *h = Hit{t, 0, 0};
        }
        h->longest = std::max(h->longest, m);
        ++h->count;
    }
    std::array<std::pair<float, std::int32_t>, 64> pen{};
    int n_pen = 0;
    for (int j = 0; j < n_hits; ++j) {
        const Hit& h = hits[std::size_t(j)];
        if (h.count < params.min_count) continue;
        const int e   = std::min(40, h.longest - params.allowed + h.count - params.min_count);
        const float v = std::min(params.cap, params.multiplier * std::pow(params.base, float(e)));
        if (v > 0.0f) pen[std::size_t(n_pen++)] = {v, h.token};
    }
    std::sort(pen.begin(), pen.begin() + n_pen, [](const auto& a, const auto& b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    out.n = std::min(n_pen, kernels::kDryMaxEntries);
    for (int j = 0; j < out.n; ++j) {
        out.penalty[j] = pen[std::size_t(j)].first;
        out.ids[j]     = pen[std::size_t(j)].second;
    }
    return out.n;
}

} // namespace qwengine::engine
