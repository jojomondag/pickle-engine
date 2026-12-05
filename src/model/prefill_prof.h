#pragma once

// CUDA-event phase profiler for prefill, enabled with PICKLE_PREFILL_PROFILE=1.
// mark(stream, name) opens a phase; mark_end(stream, name) closes the most recently opened phase
// with the same name (nesting is fine: "moe" phases nest inside the "layers" phase). flush() runs
// after the chunk's stream sync, prints the chunk's phases and accumulates totals; report() prints
// the totals once at the end of prefill(). Zero cost when disabled.
//
// Notes (2026-12-05, iteration 1):
// - Events must be created WITH timing (cudaEventCreate). cudaEventDisableTiming events give
//   cudaEventElapsedTime == 0, which made every phase print 0.0 in the first run.
// - mark_end must erase the element it actually paired with. The first version computed
//   begin() + distance(rbegin(), it), which is only correct for a one-element open_ stack; with
//   nesting it erased the wrong phase, leaked/double-destroyed events and corrupted names.

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstddef>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace qwengine::model {

class PrefillProfiler {
public:
    static PrefillProfiler& get() {
        static PrefillProfiler instance{[] {
            PrefillProfiler p;
            const char* e = std::getenv("PICKLE_PREFILL_PROFILE");
            p.on_ = e != nullptr && e[0] == '1';
            return p;
        }()};
        return instance;
    }

    bool on() const { return on_; }

    void mark(cudaStream_t s, const char* name) {
        if (!on_) return;
        cudaEvent_t ev = nullptr;
        cudaEventCreate(&ev);  // timing enabled
        cudaEventRecord(ev, s);
        open_.push_back(Open{name, ev});
    }

    void mark_end(cudaStream_t s, const char* name) {
        if (!on_) return;
        cudaEvent_t ev = nullptr;
        cudaEventCreate(&ev);
        cudaEventRecord(ev, s);
        for (size_t i = open_.size(); i > 0; --i) {
            if (std::strcmp(open_[i - 1].name.c_str(), name) == 0) {
                pairs_.push_back(Pair{open_[i - 1].name, open_[i - 1].ev, ev});
                open_.erase(open_.begin() + static_cast<long>(i - 1));  // the element we paired with
                return;
            }
        }
        cudaEventDestroy(ev);  // unpaired end
    }

    void add_us(const char* name, double us) {
        if (on_) host_us_[name] += us;
    }

    // Call after the chunk's cudaStreamSynchronize: all events are complete.
    void flush() {
        if (!on_) return;
        std::fprintf(stderr, "[prefill-prof] chunk phases (us):\n");
        for (const Pair& p : pairs_) {
            float ms = 0.f;
            cudaEventElapsedTime(&ms, p.a, p.b);
            const double us = ms * 1000.0;
            total_us_[p.name] += us;
            std::fprintf(stderr, "[prefill-prof]   %-20s %10.1f\n", p.name.c_str(), us);
            cudaEventDestroy(p.a);
            cudaEventDestroy(p.b);
        }
        for (const auto& kv : host_us_) {
            std::fprintf(stderr, "[prefill-prof]   %-20s %10.1f (host)\n", kv.first.c_str(), kv.second);
        }
        pairs_.clear();
        host_us_.clear();
        for (auto& o : open_) cudaEventDestroy(o.ev);  // still-open phases
        open_.clear();
    }

    void report() const {
        if (!on_) return;
        std::fprintf(stderr, "[prefill-prof] TOTALS (us):\n");
        for (const auto& kv : total_us_) {
            std::fprintf(stderr, "[prefill-prof]   %-20s %10.1f\n", kv.first.c_str(), kv.second);
        }
    }

    template <class Clock>
    static double us_between(typename Clock::time_point a, typename Clock::time_point b) {
        return std::chrono::duration<double, std::micro>(b - a).count();
    }

private:
    struct Open {
        std::string name;
        cudaEvent_t ev;
    };
    struct Pair {
        std::string name;
        cudaEvent_t a;
        cudaEvent_t b;
    };
    explicit PrefillProfiler(bool on = false) : on_(on) {}
    bool on_;
    std::vector<Open> open_;
    std::vector<Pair> pairs_;
    std::map<std::string, double> total_us_;
    std::map<std::string, double> host_us_;
};

}  // namespace qwengine::model