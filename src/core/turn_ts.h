// PICKLE_TURN_TS=1 (diagnostic, iter33-turn-fixed): one "turnts <name> <epoch_us>" log line at each
// stage boundary of a request (HTTP handler, engine thread), on the wall clock, so the stages can be
// lined up with the client's own timestamps (bench.py records time.time() at its stage boundaries).
#pragma once

#include <spdlog/spdlog.h>

#include <chrono>
#include <cstdlib>

namespace qwengine {

inline bool turn_ts_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("PICKLE_TURN_TS");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

inline void turn_ts(const char* name) {
    if (!turn_ts_enabled()) return;
    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::system_clock::now().time_since_epoch())
                        .count();
    spdlog::info("turnts {} {}", name, static_cast<long long>(us));
}

} // namespace qwengine
