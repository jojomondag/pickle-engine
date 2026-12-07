// Modified for qwengine from cinference:apps/serve/main.cpp @ 383e5db. See NOTICE.
// qwengine changes: spdlog lines instead of the operational log; StartupError → exit code 2.
#include "serve/app_support.h"
#include "serve/generation_service.h"
#include "serve/http_server.h"
#include "serve/serve_options.h"

#include <spdlog/spdlog.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

#include <pthread.h>
#include <signal.h>

namespace {

// SIGINT/SIGTERM are blocked in every thread (the mask is set before any thread starts) and
// taken by one waiter thread with sigwait, so stop() runs in a normal thread context and never
// through a pointer the main thread is about to invalidate: main joins the waiter (waking it with
// SIGUSR1) before the server goes out of scope.
sigset_t stop_signals() {
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set, SIGINT);
    sigaddset(&set, SIGTERM);
    sigaddset(&set, SIGUSR1);
    return set;
}

} // namespace

int main(int argc, char** argv) {
    {
        const sigset_t set = stop_signals();
        pthread_sigmask(SIG_BLOCK, &set, nullptr);
    }
    qwengine::serve::ServeOptions options;
    try {
        options = qwengine::serve::parse_serve_options(argc, argv);
    } catch (const std::exception& exception) {
        std::cerr << "qwengine-serve: " << exception.what() << '\n';
        std::cerr << qwengine::serve::serve_usage_text(argv[0]);
        return 1;
    }
    if (options.help_requested) {
        std::cout << qwengine::serve::serve_usage_text(argv[0]);
        return 0;
    }
    const auto logger = qwengine::serve::make_logger("qwengine-serve", options.log_level);
    // The engine logs through the default logger (conversation cache, session reuse, splice
    // checks): route it to the same sink and level, or --log-level debug shows nothing of it.
    spdlog::set_default_logger(logger);

    try {
        qwengine::serve::HttpServer server(options, logger);
        if (!server.bind()) {
            logger->error("cannot bind {}:{}", options.host, options.port);
            return 1;
        }

        qwengine::serve::GenerationService service(options);
        const qwengine::LoadSummary load       = service.load_summary();
        const qwengine::MemorySummary memory   = service.memory_summary();
        constexpr double kGiB = double(1ull << 30);
        logger->info("engine ready: {} ({:.1f} s), VRAM {:.2f} GiB weights + {:.2f} GiB state/ws",
                     load.model_name, load.load_seconds,
                     double(memory.dense_weight_bytes + memory.expert_weight_bytes) / kGiB,
                     double(memory.state_bytes + memory.workspace_bytes) / kGiB);

        using Clock          = std::chrono::steady_clock;
        const auto warmup_t0 = Clock::now();
        service.warmup();
        logger->info("warmup {:.2f} s",
                     std::chrono::duration<double>(Clock::now() - warmup_t0).count());
        server.attach(service);

        std::thread waiter([&server, &service] {
            const sigset_t set = stop_signals();
            int sig = 0;
            while (sigwait(&set, &sig) == 0) {
                if (sig != SIGUSR1) {
                    service.begin_shutdown();
                    server.stop();
                }
                return;
            }
        });
        if (!options.api_key.empty()) logger->info("bearer API key required");

        const bool ok = server.listen();
        pthread_kill(waiter.native_handle(), SIGUSR1);
        waiter.join();
        if (!ok) {
            logger->error("listen failed on {}:{}", options.host, options.port);
            return 1;
        }
        logger->info("server stopped");
        return 0;
    } catch (const qwengine::StartupError& error) {
        logger->critical("startup failed: {}", error.what());
        return error.exit_code();
    } catch (const std::exception& exception) {
        logger->critical("{}", exception.what());
        return 1;
    }
}
