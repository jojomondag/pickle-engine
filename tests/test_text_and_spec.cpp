// Host unit tests for Qwen4 frontend (chat template, tokenizer, reasoning/tool-call output
// session), speculation controller widths, and CLI option parsing.
#include "engine/kv_persist.h"
#include "engine/speculation.h"
#include "qwengine/types.h"
#include "serve/cli_common.h"
#include "serve/fast_json.h"
#include "serve/request.h"
#include "serve/serve_options.h"
#include "serve/translate.h"
#include "text/frontend.h"
#include "text/loop_guard.h"
#include "text/output_session.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <chrono>
#include <sys/resource.h>
#include <csignal>
#include <fstream>
#include <functional>
#include <optional>
#include <random>
#include <sstream>
#include <unistd.h>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace qwengine;

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

void test_reasoning_effort_and_cli() {
    require(parse_reasoning_effort("xhigh") == ReasoningEffort::XHigh, "parse xhigh");
    require(parse_reasoning_effort("high") == ReasoningEffort::High, "parse high");
    require(parse_reasoning_effort("low") == ReasoningEffort::Low, "parse low");
    require(parse_reasoning_effort("off") == ReasoningEffort::None, "parse off");
    require(parse_reasoning_effort("none") == ReasoningEffort::None, "parse none");
    require(reasoning_effort_name(ReasoningEffort::None) == "off", "name off");

    EngineOptions opts;
    const char* argv[] = {"--model-dir", "/tmp/fake", "--prefill-chunk", "512", "--ctx", "8192"};
    int i = 0;
    while (i < 6) {
        std::string_view arg = argv[i++];
        auto val = [&](const char*) { return argv[i++]; };
        require(serve::parse_engine_flag(arg, val, opts), "parse_engine_flag");
    }
    serve::validate_engine_options(opts);
    require(opts.model_dir == "/tmp/fake" && opts.prefill_chunk == 512 && opts.max_context == 8192,
            "parsed EngineOptions");
    std::cout << "  reasoning_effort & cli_common ok\n";
}

void test_speculation_controller() {
    static_assert(engine::SpeculationController::kMaxWidth == 8);
    static_assert(engine::SpeculationController::kMaxLookupDrafts == 7);
    engine::SpeculationController ctrl(engine::SpeculationMode::Auto);
    ctrl.record_step(1, 0.0040, 0.0);
    ctrl.record_step(4, 0.0045, 0.0);
    auto d = ctrl.decide(3, 7, 0.2f);
    require(d.width() >= 1 && d.width() <= 8, "speculation width within 1..8");
    require(d.source == engine::SpecSource::Mtp, "expected MTP when lookup prob is low");

    // Block drafts (DFlash2): the width follows the acceptance.
    engine::SpeculationController block(engine::SpeculationMode::Auto, 7, 7);
    require(block.block_drafts(), "seven model drafts select the block-draft model");
    require(block.decide(7, 0, 0.0f).k >= 3, "block drafts start with several drafts");
    for (int i = 0; i < 120; ++i) {  // chat-like text: about half of the first drafts accepted
        const auto c = block.decide(7, 0, 0.0f);
        require(c.source == engine::SpecSource::Mtp && c.k >= 1, "a block draft is always verified");
        block.record_step(c.width(), 0.0047 * engine::SpeculationController::kBlockStepShape
                                                  [static_cast<std::size_t>(c.width() - 1)], 0.0);
        block.record_mtp_outcome(c.k, std::min(c.k, i % 4 == 0 ? 2 : i % 2));
    }
    const int narrow = block.decide(7, 0, 0.0f).k;
    require(narrow >= 1 && narrow <= 4, "low acceptance narrows the verify width");
    int rounds_to_full = 0;
    for (; rounds_to_full < 200; ++rounds_to_full) {  // code-like text: every draft accepted
        const auto c = block.decide(7, 0, 0.0f);
        if (c.k == 7) break;
        block.record_mtp_outcome(c.k, c.k);
    }
    require(rounds_to_full <= 40, "high acceptance opens the full width again");
    require(block.decide(3, 0, 0.0f).k <= 3, "never more drafts than available");
    std::cout << "  speculation_controller ok\n";
}

// Per-round draft confidence (PICKLE_ROUND_CONF): flat confidences keep the width, unconfident
// trailing drafts narrow it, and nullptr confidence is the old behaviour.
void test_round_conf() {
    setenv("PICKLE_ROUND_CONF", "1", 1);
    engine::SpeculationController ctrl(engine::SpeculationMode::Auto, 7, 7);
    require(ctrl.block_drafts(), "seven model drafts select the block-draft model");
    const auto step_seconds = [](const engine::SpecDecision& c) {
        return 0.0047 * engine::SpeculationController::kBlockStepShape
                                     [static_cast<std::size_t>(c.width() - 1)];
    };
    std::array<float, 7> flat{};
    flat.fill(0.7f);
    for (int i = 0; i < 60; ++i) {  // warm the confidences with every draft accepted
        const auto c = ctrl.decide(7, 0, 0.0f, 0, flat.data());
        require(c.source == engine::SpecSource::Mtp && c.k >= 1, "a block draft is always verified");
        ctrl.record_step(c.width(), step_seconds(c), 0.0);
        ctrl.record_mtp_outcome(c.k, c.k);
    }
    const int full = ctrl.decide(7, 0, 0.0f, 0, flat.data()).k;
    require(full >= 6, "flat confident drafts keep a wide width");
    std::array<float, 7> tail = flat;
    tail[4] = 0.05f;
    tail[5] = 0.05f;
    tail[6] = 0.05f;
    const int narrow = ctrl.decide(7, 0, 0.0f, 0, tail.data()).k;
    require(narrow < full, "unconfident trailing drafts narrow the width");
    const int off = ctrl.decide(7, 0, 0.0f, 0, nullptr).k;
    require(off >= 1 && off <= 7, "gate off (nullptr) still decides a valid width");
    unsetenv("PICKLE_ROUND_CONF");
    std::cout << "  round_conf ok\n";
}

// Wezgine's calibrated confidence (PICKLE_CONF_GAMMA): the same per-round confidence scaling,
// ratio^gamma clamped to [0.15, 2.5] then the result to [0.02, 0.99]. Default 0 = the linear
// iter13 behaviour. The test checks the gate reads, the clamp floors bite on an unconfident
// trailing slot, and warm confidences keep a wide width.
void test_conf_gamma() {
    setenv("PICKLE_ROUND_CONF", "1", 1);
    setenv("PICKLE_CONF_GAMMA", "1.25", 1);
    engine::SpeculationController ctrl(engine::SpeculationMode::Auto, 7, 7);
    require(ctrl.block_drafts() && ctrl.conf_gamma() == 1.25, "PICKLE_CONF_GAMMA reads");
    const auto step_seconds = [](const engine::SpecDecision& c) {
        return 0.0047 * engine::SpeculationController::kBlockStepShape
                                     [static_cast<std::size_t>(c.width() - 1)];
    };
    std::array<float, 7> flat{};
    flat.fill(0.7f);
    for (int i = 0; i < 60; ++i) {  // warm the confidences with every draft accepted
        const auto c = ctrl.decide(7, 0, 0.0f, 0, flat.data());
        require(c.source == engine::SpecSource::Mtp && c.k >= 1, "a block draft is always verified");
        ctrl.record_step(c.width(), step_seconds(c), 0.0);
        ctrl.record_mtp_outcome(c.k, c.k);
    }
    const int full = ctrl.decide(7, 0, 0.0f, 0, flat.data()).k;
    require(full >= 6, "flat confident drafts keep a wide width under gamma");
    std::array<float, 7> tail = flat;
    tail[4] = 0.05f;  // ratio 0.05/0.7 = 0.071 -> clamped to 0.15, ^1.25 = 0.088
    tail[5] = 0.05f;
    tail[6] = 0.05f;
    const int narrow = ctrl.decide(7, 0, 0.0f, 0, tail.data()).k;
    require(narrow < full, "unconfident trailing drafts narrow the width under gamma");
    // The DEFAULT is now gamma 1.25 (no env at all): a fresh controller must pick it up.
    unsetenv("PICKLE_CONF_GAMMA");
    engine::SpeculationController dflt(engine::SpeculationMode::Auto, 7, 7);
    require(dflt.conf_gamma() == 1.25, "default gamma is wezgine's 1.25");
    // Gamma off: the linear scaling, still valid (PICKLE_CONF_GAMMA=0).
    setenv("PICKLE_CONF_GAMMA", "0", 1);
    engine::SpeculationController lin(engine::SpeculationMode::Auto, 7, 7);
    require(lin.conf_gamma() == 0.0, "PICKLE_CONF_GAMMA=0 gives linear scaling");
    for (int i = 0; i < 60; ++i) {
        const auto c = lin.decide(7, 0, 0.0f, 0, flat.data());
        lin.record_step(c.width(), step_seconds(c), 0.0);
        lin.record_mtp_outcome(c.k, c.k);
    }
    require(lin.decide(7, 0, 0.0f, 0, tail.data()).k < lin.decide(7, 0, 0.0f, 0, flat.data()).k,
            "linear scaling still narrows on an unconfident tail");
    unsetenv("PICKLE_ROUND_CONF");
    std::cout << "  conf_gamma ok\n";
}

// Yield table (PICKLE_SPEC_YIELD): measured tokens per step millisecond per (source, confidence
// bucket, width) steer the width; the gate reads, and an unmeasured cell falls back to the model.
void test_spec_yield() {
    unsetenv("PICKLE_SPEC_YIELD");
    engine::SpeculationController on(engine::SpeculationMode::Auto, 7, 7);
    require(on.yield_enabled(), "the yield table is on by default");
    require(!on.yield_sampled(), "the yield table is greedy-only by default");
    setenv("PICKLE_SPEC_YIELD", "0", 1);
    engine::SpeculationController off(engine::SpeculationMode::Auto, 7, 7);
    require(!off.yield_enabled(), "PICKLE_SPEC_YIELD=0 disables the yield table");
    unsetenv("PICKLE_SPEC_YIELD");
    setenv("PICKLE_YIELD_SAMPLED", "1", 1);
    engine::SpeculationController gs(engine::SpeculationMode::Auto, 7, 7);
    require(gs.yield_enabled() && gs.yield_sampled(),
            "PICKLE_YIELD_SAMPLED=1 steers sampling too");
    unsetenv("PICKLE_YIELD_SAMPLED");
    setenv("PICKLE_YIELD_MARGIN", "0.5", 1);
    engine::SpeculationController m0(engine::SpeculationMode::Auto, 7, 7);
    require(m0.yield_margin() == 0.5, "PICKLE_YIELD_MARGIN reads");
    setenv("PICKLE_YIELD_MARGIN", "2", 1);
    engine::SpeculationController m1(engine::SpeculationMode::Auto, 7, 7);
    require(m1.yield_margin() == 1.0, "PICKLE_YIELD_MARGIN clamps to 1");
    unsetenv("PICKLE_YIELD_MARGIN");
    setenv("PICKLE_BUCKET_MARGIN", "0.25", 1);
    engine::SpeculationController bm0(engine::SpeculationMode::Auto, 7, 7);
    require(bm0.bucket_margin() == 0.25, "PICKLE_BUCKET_MARGIN reads");
    unsetenv("PICKLE_BUCKET_MARGIN");

    engine::SpeculationController ctrl(engine::SpeculationMode::Auto, 7, 7);
    const auto shape = [](int width) {
        return 0.0047 * engine::SpeculationController::kBlockStepShape
                                   [static_cast<std::size_t>(width - 1)];
    };
    std::array<float, 7> conf{};
    conf.fill(0.9f);
    for (int i = 0; i < 12; ++i) {  // warm the per-slot confidence, every draft accepted
        const auto c = ctrl.decide(7, 0, 0.0f, 0, conf.data());
        require(c.source == engine::SpecSource::Mtp && c.k >= 1, "a block draft is always verified");
        ctrl.record_step(c.width(), shape(c.width()), 0.0);
        ctrl.record_mtp_outcome(c.k, c.k);
    }
    const int bucket = ctrl.confidence_bucket();
    require(bucket >= 0 && bucket < engine::SpeculationController::kYieldBuckets, "bucket in range");
    require(ctrl.yield_samples(engine::SpecSource::Mtp, bucket, 4) == 0,
            "an unmeasured cell has no samples");
    require(ctrl.yield_tokens_per_ms(engine::SpecSource::Mtp, bucket, 4) == 0.0,
            "an unmeasured cell has no yield");
    // Measure the same bucket: width 4 commits four tokens in 1 ms (4 tok/ms), width 8 commits
    // eight in 4.7 ms (1.7 tok/ms). The wide choice is what the analytic model would keep.
    for (int i = 0; i < 10; ++i) {
        ctrl.record_mtp_outcome(3, 3);
        ctrl.record_step(4, 0.0010, 0.0);
        ctrl.record_mtp_outcome(7, 7);
        ctrl.record_step(8, 0.0047, 0.0);
    }
    require(ctrl.yield_samples(engine::SpecSource::Mtp, bucket, 4) == 10, "rounds pair with steps");
    require(ctrl.yield_tokens_per_ms(engine::SpecSource::Mtp, bucket, 4) > 3.5,
            "width 4 measured at about 4 tokens/ms");
    const auto picked = ctrl.decide(7, 0, 0.0f, 0, conf.data());
    require(picked.k == 3, "the yield table picks the measured four-token step");
    std::cout << "  spec_yield ok\n";
}

// QWENGINE_TEST_TOKENIZER_DIR names a tokenizer-compat directory for the tests that need one.
std::filesystem::path tokenizer_dir() {
    const char* dir = std::getenv("QWENGINE_TEST_TOKENIZER_DIR");
    return dir != nullptr ? dir : "/mnt/data/qwen4/nvfp4/tokenizer-compat";
}

// ---- loop guard ---------------------------------------------------------------------------

// Healthy thinking: every sentence new, with the filler a model sprinkles in.
std::string healthy_thinking(int sentences) {
    std::string text;
    for (int i = 0; i < sentences; ++i) {
        text += "Step " + std::to_string(i) + " reads the row at offset " + std::to_string(i * 37) +
                " and checks it.\n";
        if (i % 7 == 3) { text += "Hmm.\n"; }
        if (i % 11 == 5) { text += "Let me reconsider.\n"; }
    }
    return text;
}

// The loop of the 2026-12-05 agent session, as the model wrote it.
std::string action_loop(int rounds) {
    std::string text;
    for (int i = 0; i < rounds; ++i) {
        text += "Invoking bash.\n\nLet me run it.\n\nOK.\n\n";
        text += i % 3 == 0 ? "Enough. Invoking bash.\n\n" : "Actually, let me invoke it.\n\n";
    }
    return text;
}

// Going round in circles: filler between the same few facts, in a changing order.
std::string rumination(int rounds) {
    static const char* const facts[] = {
        "The weight row is 1024 bytes.",        "So load_w reads the row and the row after it.",
        "But the decode handles one row.",      "Unless r0 and r1 are two halves of one row.",
        "And the K dimension is 32 values.",    "So the fragment is two registers.",
        "But scale_vec::4X is four vectors.",   "The gate and up rows are interleaved.",
        "So the layout is not row-interleaved."};
    std::string text;
    for (int i = 0; i < rounds; ++i) {
        text += facts[(i * 5) % 9];
        text += "\nHmm.\n";
        text += i % 2 == 0 ? "Let me reconsider.\n" : "Actually — let me reconsider.\n";
        if (i % 4 == 1) { text += "Round " + std::to_string(i) + " of this.\n"; }
    }
    return text;
}

bool loops(text::RepeatRule rule, std::string_view text) {
    text::RepeatTracker tracker(rule);
    tracker.feed(text);
    return tracker.looping();
}

void test_loop_guard_rules() {
    using text::RepeatRule;
    require(!loops(RepeatRule::Thinking, healthy_thinking(600)), "healthy thinking must pass");
    require(loops(RepeatRule::Thinking, action_loop(40)), "action loop must trip");
    require(loops(RepeatRule::Thinking, rumination(60)), "rumination must trip");
    require(!loops(RepeatRule::Thinking, action_loop(4)), "a few repeats are not a loop");
    require(loops(RepeatRule::Thinking, action_loop(8)), "the same sentence 5 times in a window is");
    // The 2026-12-06 loop: one sentence again and again between lines that each differ a little.
    {
        std::string text = healthy_thinking(40);
        for (int i = 0; i < 6; ++i) {
            text += "Hmm - let me scroll to form " + std::to_string(i) + " and inspect it.\n";
            text += "Let me reconsider - let do it.\n";
            text += "So the button in section " + std::to_string(i * 3) + " may open a form.\n";
        }
        require(loops(RepeatRule::Thinking, text), "one repeated sentence among new ones must trip");
    }
    // A loop on one long line: sentence ends cut it into units.
    std::string one_line;
    for (int i = 0; i < 80; ++i) { one_line += "Let me run it. OK. Invoking bash. "; }
    require(loops(RepeatRule::Thinking, one_line), "loop on one line must trip");
    // Healthy thinking first, then the loop: found within about a window of the loop's start.
    {
        text::RepeatTracker tracker(RepeatRule::Thinking);
        tracker.feed(healthy_thinking(200));
        const std::uint64_t before = tracker.units();
        const std::string loop = action_loop(60);
        std::size_t fed = 0;
        while (!tracker.looping() && fed < loop.size()) { tracker.feed(loop.substr(fed++, 1)); }
        require(tracker.looping(), "loop after healthy thinking must trip");
        require(tracker.units() - before <= 24, "loop must trip within 24 units of its start");
    }
    // The split of the byte stream does not matter.
    {
        const std::string text = healthy_thinking(50) + rumination(40);
        text::RepeatTracker whole(RepeatRule::Thinking), bytes(RepeatRule::Thinking);
        whole.feed(text);
        for (const char c : text) { bytes.feed(std::string_view(&c, 1)); }
        require(whole.units() == bytes.units() && whole.looping() == bytes.looping(),
                "feed split changed the result");
    }
    // A code draft repeats braces and fences, not itself.
    {
        std::string code;
        for (int i = 0; i < 120; ++i) {
            code += "```cpp\nfor (int n = 0; n < " + std::to_string(i) + "; ++n) {\n    acc[" +
                    std::to_string(i) + "] += row[n];\n}\n```\nThat covers case " +
                    std::to_string(i) + ".\n";
        }
        require(!loops(RepeatRule::Thinking, code), "code draft must pass");
    }

    // Answer rule: an edit that carries its old text and the new one, twice the same lines.
    {
        std::string block;
        for (int i = 0; i < 150; ++i) {
            block += "    CUDA_CHECK(cudaFuncSetAttribute(kernel_" + std::to_string(i) + ", attr));\n";
        }
        require(!loops(RepeatRule::Answer, block + block), "edit with old and new text must pass");
    }
    {
        std::string table, zeros, tiles;
        for (int i = 0; i < 400; ++i) {
            table += "| " + std::to_string(i) + " | " + std::to_string(i * i) + " | prime |\n";
            zeros += "0,\n";
            tiles += i % 9 == 0 ? "#..............#\n" : "################\n";
        }
        require(!loops(RepeatRule::Answer, table), "table must pass");
        require(!loops(RepeatRule::Answer, zeros), "short data rows must pass");
        require(loops(RepeatRule::Answer, tiles), "400 rows from two patterns is past the rule");
    }
    require(loops(RepeatRule::Answer, action_loop(60)), "answer loop must trip");
    require(!loops(RepeatRule::Answer, action_loop(40)), "answer rule waits for 192 units");
    require(!loops(RepeatRule::Answer, healthy_thinking(600)), "healthy answer must pass");
    // Lines inside a JSON string arrive as the two characters \n.
    {
        std::string json = "{\"command\": \"";
        for (int i = 0; i < 260; ++i) { json += i % 2 ? "echo retrying now\\n" : "sleep 1 && true\\n"; }
        require(loops(RepeatRule::Answer, json), "escaped newlines must split units");
    }

    // without_thinking_loop: keeps what came before the loop.
    {
        const std::string head = healthy_thinking(100);
        const std::string text = head + action_loop(100);
        const std::string_view kept = text::without_thinking_loop(text);
        require(kept.size() < text.size(), "loop must be cut");
        require(kept.size() + 800 > head.size() && kept.size() < head.size() + 400,
                "cut must land near the loop's start");
        require(text::without_thinking_loop(head) == head, "healthy thinking is returned whole");
        require(text::without_thinking_loop(kept) == kept, "the cut text is stable");
        require(text::without_thinking_loop(action_loop(100)).size() < 120,
                "all loop: only its first round is kept");
    }
    // without_loops: an answer that keeps the thinking's loop going is cut too; an answer after
    // looping thinking that says something new is kept, and so is a turn that never looped.
    {
        const std::string thinking = healthy_thinking(100) + rumination(120);
        const std::string fresh    = "The layout is row-interleaved after all. I will read mma.cuh.";
        const std::string stuck    = fresh + "\n" + rumination(120);
        const auto fine = text::without_loops(thinking, fresh);
        require(fine.thinking.size() < thinking.size() && fine.answer == fresh,
                "a fresh answer after looping thinking is kept");
        const auto cut = text::without_loops(thinking, stuck);
        require(cut.answer.size() < 400 && cut.answer.substr(0, 20) == fresh.substr(0, 20),
                "an answer that keeps looping is cut near its start");
        const auto whole = text::without_loops(healthy_thinking(100), stuck);
        require(whole.answer == stuck, "a turn whose thinking did not loop is returned whole");
    }
    std::cout << "  loop guard rules ok\n";
}

struct SessionRun {
    std::string reasoning, content;
    FinishReason finish = FinishReason::None;
    ThinkingBudgetStats stats;
    std::uint32_t tokens = 0;
};

// Drives an output session the way Engine::generate does, five tokens a round.
SessionRun run_session(const text::Frontend& fe, const text::PreparedText& prompt,
                       const std::string& model_text, ThinkingControlOptions thinking,
                       std::uint32_t budget) {
    auto session = fe.make_output_session(prompt, StopPolicy{}, OutputOptions{}, thinking);
    const std::vector<TokenId> ids = fe.tokenize_text(model_text);
    SessionRun run;
    const auto publish = [&](text::PublishedOutput output) {
        for (const auto& delta : output) {
            (delta.channel == OutputChannel::Reasoning ? run.reasoning : run.content) += delta.text;
        }
    };
    std::size_t next = 0;
    bool after_control = false;
    while (next < ids.size() && run.tokens < budget) {
        std::size_t n = std::min<std::size_t>({5, ids.size() - next, budget - run.tokens});
        const auto decision = session.preview_model(
            std::span<const TokenId>(ids.data() + next, n), budget - run.tokens,
            FinishReason::OutputLimit);
        publish(session.commit_preview());
        run.tokens += decision.accepted_tokens;
        next += decision.accepted_tokens;
        if (decision.finished()) {
            run.finish = decision.finish_reason;
            break;
        }
        if (decision.continuation == text::ContinuationAction::ApplyTargetControl) {
            const auto span = session.pending_control_tokens();
            const std::vector<TokenId> control(span.begin(), span.end());
            const auto closed = session.preview_control(control, budget - run.tokens);
            publish(session.commit_preview());
            run.tokens += closed.accepted_tokens;
            // The model answers after the forced close; skip the rest of its loop.
            if (!after_control) {
                const auto answer = model_text.find("</think>");
                require(answer != std::string::npos, "test text needs an answer part");
                const auto prefix = fe.tokenize_text(model_text.substr(0, answer + 8));
                next          = prefix.size();
                after_control = true;
            }
        }
    }
    run.stats = session.thinking_stats();
    return run;
}

void test_loop_guard_session_if_present() {
    const std::filesystem::path tok_dir = tokenizer_dir();
    if (!std::filesystem::exists(tok_dir / "tokenizer.json")) {
        std::cout << "  loop guard session skipped (set QWENGINE_TEST_TOKENIZER_DIR)\n";
        return;
    }
    auto fe = text::Frontend::load(tok_dir, text::FrontendOptions{{}, 8192});
    PromptInput input;
    input.messages.push_back({ChatRole::User, "Run the build."});
    const auto prompt = fe.prepare(input);
    require(prompt.starts_in_reasoning, "prompt starts in reasoning");
    const std::string answer = "</think>\n\nRunning the build now.<|im_end|>";
    const std::string looping = "I need to run the build.\n\n" + action_loop(400) + answer;

    // Guard on: the thinking is closed early and the answer follows.
    {
        const auto run = run_session(fe, prompt, looping, ThinkingControlOptions{{}, true}, 8000);
        require(run.stats.loop_guard == LoopGuardTrip::Thinking, "guard must close the thinking");
        require(run.stats.applied && run.stats.injected_tokens > 0, "control suffix must be applied");
        require(run.stats.model_thinking_tokens < 700, "thinking must close within 700 tokens");
        require(run.content.find("Running the build now.") != std::string::npos, "answer follows");
        require(run.finish == FinishReason::StopToken, "request ends at the stop token");
    }
    // Guard off (the library default): the loop runs to the end of its text.
    {
        const auto run = run_session(fe, prompt, looping, ThinkingControlOptions{}, 8000);
        require(run.stats.loop_guard == LoopGuardTrip::None && !run.stats.applied, "guard is opt-in");
        require(run.stats.model_thinking_tokens == 0 || run.reasoning.size() > 10000,
                "without the guard the whole loop is thinking");
    }
    // The thinking budget still closes thinking the guard has no quarrel with.
    {
        const std::string long_thinking = healthy_thinking(300) + answer;
        const auto run =
            run_session(fe, prompt, long_thinking, ThinkingControlOptions{{200}, true}, 8000);
        require(run.stats.applied && run.stats.loop_guard == LoopGuardTrip::None,
                "budget close is not a guard trip");
        require(run.stats.model_thinking_tokens == 200, "budget close at the budget");
    }
    // Healthy thinking passes untouched.
    {
        const auto run = run_session(fe, prompt, healthy_thinking(300) + answer,
                                     ThinkingControlOptions{{}, true}, 20000);
        require(!run.stats.applied && run.stats.loop_guard == LoopGuardTrip::None,
                "healthy thinking must not be closed");
        require(run.finish == FinishReason::StopToken, "healthy run ends at the stop token");
    }
    // No room left for the control suffix: the output limit ends the request instead.
    {
        const auto run = run_session(fe, prompt, looping, ThinkingControlOptions{{}, true}, 330);
        require(run.finish == FinishReason::OutputLimit || run.stats.applied,
                "tight budget ends by limit or by a close that fit");
        require(run.tokens <= 330, "never past the output budget");
    }
    // Looping thinking is closed and the loop goes on in the answer: the request ends soon.
    {
        const std::string text = "I need to run the build.\n\n" + action_loop(400) + "</think>\n\n" +
                                 action_loop(400) + "<|im_end|>";
        const auto run = run_session(fe, prompt, text, ThinkingControlOptions{{}, true}, 20000);
        require(run.stats.loop_guard == LoopGuardTrip::Answer, "carried loop must end the answer");
        require(run.finish == FinishReason::OutputLimit, "carried loop ends with the length reason");
        require(run.tokens < 1500, "carried loop ends within 1500 tokens");
    }
    // A loop in the answer ends the request.
    {
        const std::string text = "Short thought.</think>\n\n" + action_loop(400) + "<|im_end|>";
        const auto run = run_session(fe, prompt, text, ThinkingControlOptions{{}, true}, 8000);
        require(run.stats.loop_guard == LoopGuardTrip::Answer, "answer loop must trip");
        require(run.finish == FinishReason::OutputLimit, "answer loop ends with the length reason");
        require(run.tokens < 1500, "answer loop ends within 1500 tokens");
        const auto off = run_session(fe, prompt, text, ThinkingControlOptions{}, 40000);
        require(off.finish == FinishReason::StopToken, "guard off: the answer loop runs out");
    }
    std::cout << "  loop guard in the output session ok\n";
}

void test_qwen4_frontend_if_present() {
    const std::filesystem::path tok_dir = tokenizer_dir();
    if (!std::filesystem::exists(tok_dir / "tokenizer.json")) {
        std::cout << "  qwen4 frontend skipped (model dir not present)\n";
        return;
    }
    auto fe = text::Frontend::load(tok_dir, text::FrontendOptions{{}, 8192});

    // 1. Default (high) reasoning starts in reasoning.
    PromptInput in_high;
    in_high.messages.push_back({ChatRole::User, "Hello!"});
    auto p_high = fe.prepare(in_high);
    require(p_high.starts_in_reasoning, "default reasoning_effort=high should start in reasoning");
    require(p_high.rendered.find("Reasoning effort is set to high.") != std::string::npos,
            "default system prompt should state effort=high");

    // 2. reasoning_effort=off disables thinking.
    PromptInput in_off;
    in_off.messages.push_back({ChatRole::User, "Hello!"});
    in_off.options.reasoning_effort = ReasoningEffort::None;
    auto p_off = fe.prepare(in_off);
    require(!p_off.starts_in_reasoning, "effort=off should not start in reasoning");
    require(p_off.rendered.find("Reasoning effort is set to off.") != std::string::npos,
            "effort=off system prompt mismatch");

    // 3. OutputSession splits </think> and parses <tool_call> even though both are special=true.
    PromptInput in_tool;
    in_tool.messages.push_back({ChatRole::User, "What is the weather in NYC?"});
    in_tool.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}})");
    auto p_tool = fe.prepare(in_tool);
    require(p_tool.starts_in_reasoning, "tool prompt starts in reasoning");

    auto sess = fe.make_output_session(p_tool, StopPolicy{}, OutputOptions{}, ThinkingControlOptions{});
    const std::string sim =
        "Let me check.</think><tool_call>\n<function=get_weather>\n<parameter=city>\nNYC\n</parameter>\n</function>\n</tool_call><|im_end|>";
    auto ids = fe.tokenize_text(sim);
    std::string reasoning, content;
    for (TokenId id : ids) {
        auto dec = sess.preview_model(std::span<const TokenId>(&id, 1), 64, FinishReason::OutputLimit);
        for (const auto& delta : sess.commit_preview()) {
            (delta.channel == OutputChannel::Reasoning ? reasoning : content) += delta.text;
        }
        if (dec.finished()) break;
    }
    auto calls = sess.take_tool_calls();
    require(reasoning == "Let me check.", "reasoning channel mismatch");
    require(calls.size() == 1 && calls[0].name == "get_weather", "tool call parse failed");
    require(calls[0].arguments_json.find("NYC") != std::string::npos, "tool call args mismatch");

    // 4. Explicit temperature=0 clears default non-thinking presence_penalty unless explicitly set.
    {
        SamplingOverrides ov_def{};
        auto r_def = fe.resolve_sampling(ov_def, /*thinking=*/false, 1);
        require(r_def.temperature == 0.7F && r_def.presence_penalty == 1.5F,
                "default non-thinking preset mismatch");
        SamplingOverrides ov_g{};
        ov_g.temperature = 0.0F;
        auto r_g = fe.resolve_sampling(ov_g, /*thinking=*/false, 1);
        require(r_g.temperature == 0.0F && r_g.presence_penalty == 0.0F,
                "explicit temperature=0 should not inherit default presence_penalty");
        SamplingOverrides ov_gp{};
        ov_gp.temperature      = 0.0F;
        ov_gp.presence_penalty = 1.5F;
        auto r_gp = fe.resolve_sampling(ov_gp, /*thinking=*/false, 1);
        require(r_gp.temperature == 0.0F && r_gp.presence_penalty == 1.5F,
                "explicit presence_penalty with temperature=0 must be respected");
    }
    // 5. answer_end_token: the token index where the last closed assistant message ends, so a
    // follow-up prompt can be spliced against the previous answer instead of re-prefilling it.
    {
        PromptInput in_one;
        in_one.messages.push_back({ChatRole::User, "Hello!"});
        auto p_one = fe.prepare(in_one);
        require(!p_one.answer_end_token, "a user-only prompt has no closed assistant message");

        PromptInput in_two;
        in_two.messages.push_back({ChatRole::User, "What is the answer?"});
        in_two.messages.push_back(ChatMessage{.role               = ChatRole::Assistant,
                                              .content            = "The answer is 42.",
                                              .reasoning_content  = "Let me see."});
        in_two.messages.push_back({ChatRole::User, "Thanks!"});
        auto p_two = fe.prepare(in_two);
        require(p_two.answer_end_token && *p_two.answer_end_token < p_two.token_ids.size(),
                "a conversation with an assistant turn has an answer boundary");
        const std::size_t t = *p_two.answer_end_token;
        require(fe.tokenizer().is_special_token(p_two.token_ids[t]),
                "the answer boundary token is the message end marker");
        const std::string body =
            fe.decode(std::span<const TokenId>(p_two.token_ids.data(), t), false);
        require(body.ends_with("The answer is 42."),
                "the answer region ends with the assistant content");
        const std::string tail =
            fe.decode(std::span<const TokenId>(p_two.token_ids.data() + static_cast<long>(t),
                                              p_two.token_ids.size() - t),
                      false);
        require(tail.find("Thanks!") != std::string::npos,
                "the tokens after the answer boundary hold the next user turn");
    }
    std::cout << "  qwen4 frontend + reasoning + tool-call parsing + answer boundary ok\n";
}

}  // namespace

// Earlier assistant turns reach the prompt with only the start of their thinking unless the
// server or the request asks for all of it; a final assistant message keeps its thinking.
void test_history_thinking() {
    using namespace qwengine::serve;
    GenerationRequest request;
    const auto add = [&](ChatRole role, const char* text, const char* thinking) {
        ChatTurn turn;
        turn.role = role;
        turn.content.push_back(ContentPart{.text = text});
        turn.reasoning_content = thinking;
        request.messages.push_back(std::move(turn));
    };
    add(ChatRole::User, "list the files", "");
    add(ChatRole::Assistant, "I ran ls.", "Hmm. Let me reconsider.");
    add(ChatRole::User, "and now?", "");
    ServeOptions server;
    {
        const auto input = to_prompt_input(request, resolve_prompt_semantics(request, server));
        require(input.messages[1].reasoning_content == "Hmm. Let me reconsider.",
                "short earlier thinking stays");
        require(input.messages[1].content == "I ran ls.", "what the turn said stays");
    }
    {
        ServeOptions none = server;
        none.history_thinking_chars = 0;
        const auto input = to_prompt_input(request, resolve_prompt_semantics(request, none));
        require(input.messages[1].reasoning_content.empty(),
                "--history-thinking-chars 0 leaves earlier thinking out");
    }
    {
        GenerationRequest longer = request;
        std::string thinking = "The config has two server blocks. ";
        for (int i = 0; i < 40; ++i) thinking += "Hmm, let me reconsider that once more. ";
        longer.messages[1].reasoning_content = thinking;
        const auto input = to_prompt_input(longer, resolve_prompt_semantics(longer, server));
        const std::string& kept = input.messages[1].reasoning_content;
        require(!kept.empty() && kept.size() <= 300, "long earlier thinking is cut to its start");
        require(kept.back() == '.', "the cut ends a sentence");
        require(thinking.compare(0, kept.size(), kept) == 0, "what stays is the beginning");
    }
    require(thinking_opening("abc", 300) == "abc", "short thinking is kept whole");
    // "å" is two bytes: a cut at byte 3 would split the second one.
    require(thinking_opening("\xc3\xa5\xc3\xa5\xc3\xa5", 3) == "\xc3\xa5", "cut between characters");
    require(thinking_opening("abc", 0).empty(), "0 keeps nothing");
    {
        ServeOptions keep = server;
        keep.history_thinking = true;
        const auto input = to_prompt_input(request, resolve_prompt_semantics(request, keep));
        require(!input.messages[1].reasoning_content.empty(), "--history-thinking keeps it");
    }
    {
        GenerationRequest asked = request;
        asked.preserve_thinking = true;
        const auto input = to_prompt_input(asked, resolve_prompt_semantics(asked, server));
        require(!input.messages[1].reasoning_content.empty(), "preserve_thinking=true keeps it");
    }
    {
        GenerationRequest continued = request;
        continued.messages.pop_back();
        const auto input =
            to_prompt_input(continued, resolve_prompt_semantics(continued, server));
        require(!input.messages[1].reasoning_content.empty(), "a final assistant turn keeps it");
    }
    std::cout << "  history thinking ok\n";
}

// Incremental prompt preparation (PICKLE_PREP_INCREMENTAL): over many synthetic agent conversations
// grown turn by turn, the cached-prefix path must give the same ids, text, answer end and reasoning
// start as the full render + tokenize, and it must actually be taken.
// Long texts are encoded on several threads (segments between added tokens); the ids, the
// boundary results and max_tokens truncation must equal the one-thread encoding exactly.
void test_parallel_encode_if_present() {
    const std::filesystem::path tok_dir = tokenizer_dir();
    if (!std::filesystem::exists(tok_dir / "tokenizer.json")) {
        std::cout << "  parallel encode skipped (set QWENGINE_TEST_TOKENIZER_DIR)\n";
        return;
    }
    auto fe = text::Frontend::load(tok_dir, text::FrontendOptions{{}, 262144});
    const text::Tokenizer& tok = fe.tokenizer();
    std::mt19937 rng(424242);
    const auto pick = [&](int n) { return static_cast<int>(rng() % static_cast<unsigned>(n)); };
    const std::vector<std::string> words = {"alpha", "beta", " gamma", "\n", "<|im_start|>", "</think>",
                                            "<think>", "<tool_call>", "{\"a\": 1}", "  ", "u\u0308ber", "😀",
                                            "<|im_end|>", "def f(x):\n    return x", "\t", "tool", "   \n\n",
                                            "123456", "Ünïcödé", "e\u0301", "<|endoftext|>", "x"};
    int cases = 0;
    for (int c = 0; c < 24; ++c) {
        std::string t;
        const int n = 20000 + pick(40000);
        for (int i = 0; i < n; ++i) t += words[std::size_t(pick(int(words.size())))];
        std::vector<std::size_t> bounds;
        if (c % 3 != 0) {
            for (int k = 0; k < 1 + c % 4; ++k) bounds.push_back(std::size_t(pick(int(t.size()))));
        }
        std::vector<text::ByteSpan> spans;
        if (c % 4 == 1) {
            std::size_t at = 0;
            for (int k = 0; k < 5; ++k) {
                const std::size_t b = at + std::size_t(pick(int(t.size() / 6)));
                const std::size_t e = b + 1 + std::size_t(pick(200));
                if (e >= t.size()) break;
                spans.push_back({b, e});
                at = e + 1;
            }
        }
        text::EncodeOptions par, seq;
        seq.parallel = false;
        if (c % 5 == 2) par.max_tokens = seq.max_tokens = std::size_t(1000 + pick(50000));
        const auto a = tok.encode_with_boundaries(t, bounds, par, spans);
        const auto b = tok.encode_with_boundaries(t, bounds, seq, spans);
        require(a.input_ids == b.input_ids, "parallel encode: ids differ");
        require(a.boundaries.size() == b.boundaries.size(), "parallel encode: boundary count differs");
        for (std::size_t i = 0; i < a.boundaries.size(); ++i) {
            require(a.boundaries[i].exact_frontier == b.boundaries[i].exact_frontier &&
                        a.boundaries[i].stable_frontier == b.boundaries[i].stable_frontier,
                    "parallel encode: boundary differs");
        }
        ++cases;
    }
    {   // timing on a ~0.5 MB prompt-like text (messages between added tokens)
        std::string t;
        while (t.size() < 520000) {
            t += "<|im_start|>tool\n<tool_response>\n";
            const int n = 200 + pick(1500);
            for (int i = 0; i < n; ++i) t += words[std::size_t(pick(5)) + 13];
            t += "\n</tool_response><|im_end|>\n";
        }
        text::EncodeOptions seq;
        seq.parallel     = false;
        const auto time_of = [&](const text::EncodeOptions& o, std::vector<int>& out) {
            double best = 1e9;
            for (int r = 0; r < 5; ++r) {
                const auto t0 = std::chrono::steady_clock::now();
                out = tok.encode_with_boundaries(t, {}, o, {}).input_ids;
                best = std::min(best, std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - t0).count());
            }
            return best;
        };
        std::vector<int> a, b;
        const double tp = time_of(text::EncodeOptions{}, a);
        const double ts = time_of(seq, b);
        require(a == b, "parallel encode: ids differ on the timing text");
        std::cout << "  parallel encode " << t.size() << " bytes, " << a.size() << " tokens: "
                  << tp << " ms vs " << ts << " ms on one thread\n";
    }
    std::cout << "  parallel encode ok (" << cases << " long texts identical to one thread)\n";
}

void test_incremental_prepare_if_present() {
    const std::filesystem::path tok_dir = tokenizer_dir();
    if (!std::filesystem::exists(tok_dir / "tokenizer.json")) {
        std::cout << "  incremental prepare skipped (set QWENGINE_TEST_TOKENIZER_DIR)\n";
        return;
    }
    setenv("PICKLE_PREP_INCREMENTAL", "0", 1);
    auto full = text::Frontend::load(tok_dir, text::FrontendOptions{{}, 262144});
    setenv("PICKLE_PREP_INCREMENTAL", "1", 1);
    auto inc = text::Frontend::load(tok_dir, text::FrontendOptions{{}, 262144});
    unsetenv("PICKLE_PREP_INCREMENTAL");
    std::mt19937 rng(20261207);
    const auto pick = [&](int n) { return static_cast<int>(rng() % static_cast<unsigned>(n)); };
    const std::vector<std::string> words = {"alpha", "beta", " gamma", "\n", "<|im_start|>", "</think>",
                                            "<think>", "<tool_call>", "{\"a\": 1}", "  ", "über", "😀",
                                            "<|im_end|>", "def f(x):\n    return x", "\t", "tool"};
    const auto text_of = [&](int n) {
        std::string t;
        for (int i = 0; i < n; ++i) t += words[std::size_t(pick(int(words.size())))];
        return t;
    };
    const std::vector<std::string> tools = {
        R"({"type":"function","function":{"name":"read","description":"Read a file","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}})",
        R"({"type":"function","function":{"name":"bash","description":"Run <|im_end|> a command","parameters":{"type":"object","properties":{"command":{"type":"string"}}}}})"};
    int checked = 0, convs = 0;
    for (int c = 0; c < 60; ++c) {
        PromptInput in;
        const int opt = c % 4;
        if (opt == 1) in.options.reasoning_effort = ReasoningEffort::None;
        if (opt == 2) in.options.enable_thinking = true;
        if (c % 3 != 0) in.options.tool_jsons = tools;
        if (c % 5 < 3) in.options.chat_template_kwargs_json = "{}"; // what the server sends
        if (c % 2 == 0) in.messages.push_back({ChatRole::System, text_of(6)});
        in.messages.push_back({ChatRole::User, text_of(5)});
        int call_id = 0;
        for (int turn = 0; turn < 14; ++turn) {
            // the model's answer: assistant with 0-3 tool calls, maybe reasoning
            ChatMessage a;
            a.role    = ChatRole::Assistant;
            a.content = pick(3) == 0 ? text_of(3) : "";
            if (pick(2) == 0) a.reasoning_content = text_of(4);
            const int calls = pick(4);
            for (int k = 0; k < calls; ++k) {
                a.tool_calls.push_back({"call_" + std::to_string(call_id + k), pick(2) ? "read" : "bash",
                                        "{\"path\": \"src/" + std::to_string(pick(100)) + ".py\", \"n\": " +
                                            std::to_string(pick(9)) + "}"});
            }
            in.messages.push_back(a);
            // tool results in a random order (the template sorts them by call position)
            std::vector<int> order(static_cast<std::size_t>(calls));
            for (int k = 0; k < calls; ++k) order[std::size_t(k)] = k;
            std::shuffle(order.begin(), order.end(), rng);
            for (const int k : order) {
                ChatMessage t;
                t.role         = ChatRole::Tool;
                t.content      = text_of(8);
                t.tool_call_id = pick(10) == 0 ? "call_unknown" : "call_" + std::to_string(call_id + k);
                in.messages.push_back(t);
            }
            call_id += calls;
            if (calls == 0 || pick(4) == 0) in.messages.push_back({ChatRole::User, text_of(4)});
            const auto f = full.prepare(in);
            const auto g = inc.prepare(in);
            require(f.token_ids == g.token_ids, "incremental prepare: token ids differ");
            require(f.rendered == g.rendered, "incremental prepare: rendered text differs");
            require(f.answer_end_token == g.answer_end_token, "incremental prepare: answer end differs");
            require(f.starts_in_reasoning == g.starts_in_reasoning, "incremental prepare: reasoning start differs");
            ++checked;
        }
        ++convs;
    }
    require(inc.incremental_prepare_hits() > std::uint64_t(checked) / 2,
            "incremental prepare path must serve most growing turns");
    const std::size_t bytes = inc.incremental_prepare_cache_bytes();
    require(bytes > 0 && bytes <= (64ULL << 20), "prefix cache bytes are counted and capped");
    std::cout << "  incremental prepare ok: " << checked << " turns in " << convs << " conversations, "
              << inc.incremental_prepare_hits() << " served incrementally, all identical, cache "
              << bytes / 1024 << " KiB\n";
}

std::string slurp(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// A short agent-like conversation grown one exchange at a time.
std::vector<PromptInput> growing_conversation(int turns, int tool_chars) {
    std::vector<PromptInput> out;
    PromptInput in;
    in.options.chat_template_kwargs_json = "{}";
    in.messages.push_back({ChatRole::System, "You are a coding agent."});
    in.messages.push_back({ChatRole::User, "Fix the bug in src/a.py"});
    out.push_back(in);
    for (int t = 0; t < turns; ++t) {
        ChatMessage a;
        a.role = ChatRole::Assistant;
        a.tool_calls.push_back({"call_" + std::to_string(t), "read", "{\"path\": \"src/a.py\"}"});
        in.messages.push_back(a);
        ChatMessage r;
        r.role         = ChatRole::Tool;
        r.tool_call_id = "call_" + std::to_string(t);
        r.content      = std::string(static_cast<std::size_t>(tool_chars), 'x') + "\nline " + std::to_string(t);
        in.messages.push_back(r);
        out.push_back(in);
    }
    return out;
}

// Review points on the incremental path (2026-12-07): tokenizer gate, context-length rejection,
// cross-check publishing, byte cap.
void test_incremental_prepare_review_if_present() {
    const std::filesystem::path tok_dir = tokenizer_dir();
    if (!std::filesystem::exists(tok_dir / "tokenizer.json")) {
        std::cout << "  incremental review checks skipped (set QWENGINE_TEST_TOKENIZER_DIR)\n";
        return;
    }
    // 1. The cut before <|im_start|> must be safe for the loaded tokenizer.
    {
        auto inc = text::Frontend::load(tok_dir, text::FrontendOptions{{}, 262144});
        require(inc.incremental_prepare_enabled(), "stock tokenizer allows the fast path");
        require(inc.shared_tokenizer()->splits_before("<|im_start|>"), "<|im_start|> always splits");
        require(!inc.shared_tokenizer()->splits_before("im_start"), "ordinary text does not split");
        // A tokenizer with an added token running across the cut: "\n<|im_start|>system\n".
        const std::filesystem::path bad =
            std::filesystem::temp_directory_path() / ("pickle-bad-tok-" + std::to_string(getpid()));
        std::filesystem::create_directories(bad);
        std::string tj = slurp(tok_dir / "tokenizer.json");
        std::string tc = slurp(tok_dir / "tokenizer_config.json");
        const std::string extra_id = "248077";
        const std::string tok = R"("content": "\n<|im_start|>system\n", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false)";
        const auto at = tj.find("\"added_tokens\": [");
        require(at != std::string::npos, "tokenizer.json has added_tokens");
        tj.insert(tj.find('[', at) + 1, "{\"id\": " + extra_id + ", " + tok + "},");
        const auto dt = tc.find("\"added_tokens_decoder\": {");
        require(dt != std::string::npos, "tokenizer_config.json has added_tokens_decoder");
        tc.insert(tc.find('{', dt) + 1, "\"" + extra_id + "\": {" + tok + "},");
        std::ofstream(bad / "tokenizer.json", std::ios::binary) << tj;
        std::ofstream(bad / "tokenizer_config.json", std::ios::binary) << tc;
        std::filesystem::copy_file(tok_dir / "chat_template.jinja", bad / "chat_template.jinja");
        const auto gen = std::filesystem::exists(tok_dir / "generation_config.json")
                             ? tok_dir / "generation_config.json"
                             : tok_dir.parent_path() / "generation_config.json";
        std::filesystem::copy_file(gen, bad / "generation_config.json");
        auto risky = text::Frontend::load(bad, text::FrontendOptions{{}, 262144});
        require(!risky.shared_tokenizer()->splits_before("<|im_start|>"),
                "a token across the cut is detected");
        require(!risky.incremental_prepare_enabled(), "fast path off for such a tokenizer");
        // The defect is real: the full encoder joins the cached newline with the next header.
        const auto ids = risky.tokenize_text("hi<|im_end|>\n<|im_start|>system\nyo");
        require(std::find(ids.begin(), ids.end(), std::stoi(extra_id)) != ids.end(),
                "the added token spans the cut in the full encoding");
        for (const auto& in : growing_conversation(4, 50)) (void)risky.prepare(in);
        require(risky.incremental_prepare_hits() == 0, "no incremental hits when disabled");
        std::filesystem::remove_all(bad);
    }
    // 2 + 3. Over-long prompts: same rejection as the full path, also in check mode, and the cache
    // keeps only verified, accepted prompts.
    for (const char* check : {"0", "1"}) {
        setenv("PICKLE_PREP_INCREMENTAL", "0", 1);
        auto full = text::Frontend::load(tok_dir, text::FrontendOptions{{}, 2048});
        setenv("PICKLE_PREP_INCREMENTAL", "1", 1);
        setenv("PICKLE_PREP_CHECK", check, 1);
        auto inc = text::Frontend::load(tok_dir, text::FrontendOptions{{}, 2048});
        unsetenv("PICKLE_PREP_INCREMENTAL");
        unsetenv("PICKLE_PREP_CHECK");
        int rejected = 0;
        for (const auto& in : growing_conversation(40, 300)) {
            std::string ef, ei;
            try { (void)full.prepare(in); } catch (const std::exception& e) { ef = e.what(); }
            const std::size_t before = inc.incremental_prepare_cache_bytes();
            try { (void)inc.prepare(in); } catch (const std::exception& e) { ei = e.what(); }
            require(ef == ei, "incremental path rejects exactly like the full path");
            if (!ef.empty()) {
                ++rejected;
                require(inc.incremental_prepare_cache_bytes() == before,
                        "a rejected prompt leaves the prefix cache unchanged");
            }
        }
        require(rejected > 0 && inc.incremental_prepare_hits() > 0, "both paths exercised");
    }
    // 3. Check mode publishes the new entry only after the comparison: cancel the request inside
    // the full render (after the incremental part is done); the cache must not change.
    {
        setenv("PICKLE_PREP_INCREMENTAL", "1", 1);
        auto plain = text::Frontend::load(tok_dir, text::FrontendOptions{{}, 262144});
        setenv("PICKLE_PREP_CHECK", "1", 1);
        auto checked = text::Frontend::load(tok_dir, text::FrontendOptions{{}, 262144});
        unsetenv("PICKLE_PREP_INCREMENTAL");
        unsetenv("PICKLE_PREP_CHECK");
        const auto conv = growing_conversation(6, 200);
        for (std::size_t i = 0; i + 1 < conv.size(); ++i) {
            (void)plain.prepare(conv[i]);
            (void)checked.prepare(conv[i]);
        }
        // How many control checks the incremental path alone makes for the last prompt.
        int calls = 0;
        PreparationControl counting;
        counting.cancellation = CancellationView([&] { ++calls; return false; });
        const std::uint64_t hits0 = plain.incremental_prepare_hits();
        (void)plain.prepare(conv.back(), counting);
        require(plain.incremental_prepare_hits() == hits0 + 1, "last prompt is served incrementally");
        const int inc_calls = calls;
        calls = 0;
        PreparationControl cancel_in_full;
        cancel_in_full.cancellation = CancellationView([&] { return ++calls > inc_calls; });
        const std::size_t before = checked.incremental_prepare_cache_bytes();
        const std::uint64_t hits1 = checked.incremental_prepare_hits();
        bool cancelled = false;
        try { (void)checked.prepare(conv.back(), cancel_in_full); } catch (const RequestError&) { cancelled = true; }
        require(cancelled && checked.incremental_prepare_hits() == hits1 + 1,
                "incremental part done, full part cancelled");
        require(checked.incremental_prepare_cache_bytes() == before,
                "an unverified entry is not published");
        (void)checked.prepare(conv.back());
        require(checked.incremental_prepare_cache_bytes() != before, "a verified entry is published");
    }
    std::cout << "  incremental review checks ok: tokenizer gate, rejection, check-mode publish\n";
}

void test_kv_persist_file() {
    namespace fs = std::filesystem;
    const fs::path dir  = fs::temp_directory_path() / ("kvp-test-" + std::to_string(::getpid()));
    const fs::path path = dir / "kv.bin";
    fs::remove_all(dir);
    engine::PersistMeta m;
    m.identity   = "layout1 kv1 model42";
    m.seq        = {5, 6, 7, 8, 9, 10};
    m.prompt_len = 4;
    m.kv_tokens  = 5;
    m.kv_bytes   = 10;  // two chunks of 6: 6 + 4 bytes
    std::vector<unsigned char> c0{1, 2, 3, 4, 5, 6}, c1{7, 8, 9, 10, 0, 0}, s0{11, 12, 13};
    m.entries.push_back({4, 0, 1, 2, 3});
    const std::vector<const void*> kv{c0.data(), c1.data()};
    const std::vector<const void*> sn{s0.data()};
    std::string err, why;
    std::uint64_t wsum = 0, rsum = 0;
    require(engine::write_persist_file(path, m, kv, 6, sn, &err, &wsum), "kvp: write");
    // Privacy: directory 0700, file 0600, no temp file left.
    require((fs::status(dir).permissions() & fs::perms::all) == fs::perms::owner_all, "kvp: dir 0700");
    require((fs::status(path).permissions() & fs::perms::all) ==
                (fs::perms::owner_read | fs::perms::owner_write),
            "kvp: file 0600");
    require(std::distance(fs::directory_iterator(dir), fs::directory_iterator{}) == 1, "kvp: tmp renamed");
    std::vector<unsigned char> r0(6), r1(6), rs(3);
    const auto alloc = [&](const engine::PersistMeta&, engine::PersistBuffers& b, std::string*) {
        b.kv_chunks   = {r0.data(), r1.data()};
        b.chunk_bytes = 6;
        b.entry_data  = {rs.data()};
        return true;
    };
    auto h = engine::read_persist_file(path, m.identity, alloc, &why, &rsum);
    require(h && h->seq == m.seq && h->prompt_len == 4 && h->kv_tokens == 5 && h->kv_bytes == 10 &&
                h->entries.size() == 1 && h->entries[0].position == 4 && h->entries[0].prev2 == 2,
            "kvp: header round trip");
    require(r0 == c0 && r1[0] == 7 && r1[3] == 10 && rs == s0 && wsum == rsum, "kvp: payload bytes");
    require(!engine::read_persist_file(path, "layout2 kv1 model42", alloc, &why) && why == "identity differs",
            "kvp: identity rejection");
    // SIGKILL mid-save: a truncated temp file next to the old file; the old file still loads.
    {
        std::ofstream t(dir / "kv.bin.tmp.AbC123", std::ios::binary);
        t.write("PKLKVPS1\1\0\0\0", 12);
    }
    require(engine::read_persist_file(path, m.identity, alloc, &why).has_value(), "kvp: old file survives");
    fs::remove(dir / "kv.bin.tmp.AbC123");
    // Save past its deadline: no file change, no temp file.
    const auto before = fs::file_size(path);
    require(!engine::write_persist_file(path, m, kv, 6, sn, &err, nullptr,
                                        std::chrono::steady_clock::now() - std::chrono::seconds(1)) &&
                err == "deadline passed",
            "kvp: deadline");
    require(fs::file_size(path) == before &&
                std::distance(fs::directory_iterator(dir), fs::directory_iterator{}) == 1,
            "kvp: deadline leaves the old file");
    // Snapshot beyond the stored KV is rejected at load.
    {
        engine::PersistMeta bad = m;
        bad.entries[0].position = 6;
        require(engine::write_persist_file(dir / "bad.bin", bad, kv, 6, sn, &err), "kvp: write bad");
        require(!engine::read_persist_file(dir / "bad.bin", m.identity, alloc, &why) &&
                    why == "snapshot beyond the stored KV",
                "kvp: snapshot position");
        fs::remove(dir / "bad.bin");
    }
    // Huge counts (wraparound) in the header are rejected before any allocation.
    {
        engine::PersistMeta bad = m;
        bad.kv_bytes            = UINT64_MAX - 2;
        bad.entries[0].bytes    = 8;
        // A writer cannot produce such a file; patch the header of a valid one instead.
        require(engine::write_persist_file(dir / "big.bin", m, kv, 6, sn, &err), "kvp: write big");
        std::fstream f(dir / "big.bin", std::ios::in | std::ios::out | std::ios::binary);
        // header: u64 idlen, id, u64 prompt_len, i32 kv_tokens, u64 kv_bytes
        f.seekp(std::streamoff(20 + 8 + m.identity.size() + 8 + 4));
        f.write(reinterpret_cast<const char*>(&bad.kv_bytes), 8);
        f.close();
        bool called = false;
        const auto spy = [&](const engine::PersistMeta&, engine::PersistBuffers&, std::string*) {
            called = true;
            return false;
        };
        require(!engine::read_persist_file(dir / "big.bin", m.identity, spy, &why) && !called &&
                    why == "file size differs",
                "kvp: overflow");
        fs::remove(dir / "big.bin");
    }
    // A symlink at the path is not followed; a group-readable file is refused.
    fs::create_symlink(path, dir / "link.bin");
    require(!engine::read_persist_file(dir / "link.bin", m.identity, alloc, &why), "kvp: no symlink");
    fs::permissions(path, fs::perms::group_read, fs::perm_options::add);
    require(!engine::read_persist_file(path, m.identity, alloc, &why), "kvp: not private");
    fs::permissions(path, fs::perms::group_read, fs::perm_options::remove);
    // A directory open to others is refused for saving.
    fs::permissions(dir, fs::perms::others_exec, fs::perm_options::add);
    require(!engine::write_persist_file(path, m, kv, 6, sn, &err), "kvp: public dir refused");
    fs::permissions(dir, fs::perms::others_exec, fs::perm_options::remove);
    // Corruption: flip one payload byte -> checksum differs; truncation -> size differs.
    {
        std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(-4, std::ios::end);
        f.put(char(99));
    }
    require(!engine::read_persist_file(path, m.identity, alloc, &why) && why == "checksum differs",
            "kvp: checksum");
    fs::resize_file(path, fs::file_size(path) - 1);
    require(!engine::read_persist_file(path, m.identity, alloc, &why) && why == "file size differs",
            "kvp: truncated");
    fs::remove(path);
    require(!engine::read_persist_file(path, m.identity, alloc, &why) && why == "no file", "kvp: missing");
    // Disk full: the write fails (RLIMIT_FSIZE stands in), no temp file, old file untouched.
    {
        require(engine::write_persist_file(path, m, kv, 6, sn, &err), "kvp: rewrite");
        std::vector<unsigned char> huge(1 << 20, 7);
        engine::PersistMeta hm = m;
        hm.kv_bytes            = huge.size();
        const std::vector<const void*> hk{huge.data()};
        std::signal(SIGXFSZ, SIG_IGN);
        rlimit old{};
        ::getrlimit(RLIMIT_FSIZE, &old);
        rlimit lim = old;
        lim.rlim_cur = 64 << 10;
        ::setrlimit(RLIMIT_FSIZE, &lim);
        const bool wrote = engine::write_persist_file(path, hm, hk, huge.size(), sn, &err);
        ::setrlimit(RLIMIT_FSIZE, &old);
        require(!wrote && err.starts_with("write failed"), "kvp: disk full fails");
        require(engine::read_persist_file(path, m.identity, alloc, &why).has_value() &&
                    std::distance(fs::directory_iterator(dir), fs::directory_iterator{}) == 2,
                "kvp: disk full keeps the old file");  // kv.bin + link.bin
    }
    fs::remove_all(dir);
    std::cout << "  kv persist file OK\n";
}

// serve/fast_json: accepted => nlohmann accepts and builds an identical value (types, order).
void test_fast_json() {
    using serve::RequestJson;
    std::size_t accepted = 0, rejected = 0;
    const auto check = [&](const std::string& text) {
        std::optional<RequestJson> fast = serve::fast_parse_json(text);
        bool ref_ok = true;
        RequestJson ref;
        try {
            ref = RequestJson::parse(text);
        } catch (const std::exception&) { ref_ok = false; }
        if (fast) {
            if (!ref_ok) std::cerr << "fast accepted invalid: " << text.substr(0, 200) << "\n";
            require(ref_ok, "fast_json accepted JSON nlohmann rejects");
            if (!serve::json_identical(*fast, ref)) std::cerr << "mismatch: " << text.substr(0, 200) << "\n";
            require(serve::json_identical(*fast, ref), "fast_json value differs from nlohmann");
            ++accepted;
        } else {
            ++rejected;
        }
    };
    const std::vector<std::string> fixed = {
        "{}", "[]", " {\"a\" : 1 } ", "{\"a\":1,\"a\":2,\"b\":3}", "{\"b\":1,\"a\":[1,-1,0,-0,1.5,1e3,1E-3,-2.5e+2]}",
        "\"\\u00e5\\u4e2d\\ud83d\\ude00\\u0000\"", "\"\\ud83d\"", "\"\\ude00\"", "\"\\ud83dx\"", "\"\\uZZZZ\"",
        "\"a\\/b\\\\c\\\"d\\b\\f\\n\\r\\t\"", "\"\\x\"", "\"tab\there\"", "\"\x01\"", "01", "-", "1.", ".5", "1e",
        "1e999", "-1e999", "123456789012345678", "1234567890123456789", "-123456789012345678", "18446744073709551616",
        "true", "false", "null", "tru", "nul", "[1,]", "{\"a\":1,}", "{,}", "[1 2]", "{\"a\" 1}", "{1:2}", "", " ",
        "{} x", "[1]]", "\"\xc3\xa5\"", "\"\xc3\"", "\"\xe0\x80\x80\"", "\"\xed\xa0\x80\"", "\"\xf4\x90\x80\x80\"",
        "\"\xf0\x9f\x98\x80\"", "\"\xc0\xaf\"", "\"\xff\"", "{\"model\":\"m\",\"temperature\":0.7,\"top_p\":0.8}",
        std::string("\"a\0b\"", 5), "[[[[[[[[[[1]]]]]]]]]]", "0.1", "-0.0", "1E+2", "2.2250738585072011e-308",
    };
    for (const std::string& t : fixed) check(t);
    std::string deep(300, '[');
    deep += std::string(300, ']');
    check(deep);
    // Random documents (random code points, escapes via dump with and without ensure_ascii), then
    // random byte mutations of them.
    std::mt19937 rng(12345);
    const auto rand_string = [&] {
        std::string s;
        const int n = int(rng() % 40);
        for (int i = 0; i < n; ++i) {
            const unsigned r = rng() % 10;
            std::uint32_t cp = r < 5 ? 0x20 + rng() % 0x5F : r < 6 ? rng() % 0x20 : r < 8 ? 0x80 + rng() % 0x780
                             : r < 9 ? 0x800 + rng() % 0xD000 : 0x10000 + rng() % 0xFFFFF;
            if (cp >= 0xD800 && cp <= 0xDFFF) cp = 0x41;
            if (cp > 0x10FFFF) cp = 0x10FFFF;
            if (cp < 0x80) s.push_back(char(cp));
            else if (cp < 0x800) { s.push_back(char(0xC0 | (cp >> 6))); s.push_back(char(0x80 | (cp & 0x3F))); }
            else if (cp < 0x10000) { s.push_back(char(0xE0 | (cp >> 12))); s.push_back(char(0x80 | ((cp >> 6) & 0x3F))); s.push_back(char(0x80 | (cp & 0x3F))); }
            else { s.push_back(char(0xF0 | (cp >> 18))); s.push_back(char(0x80 | ((cp >> 12) & 0x3F))); s.push_back(char(0x80 | ((cp >> 6) & 0x3F))); s.push_back(char(0x80 | (cp & 0x3F))); }
        }
        return s;
    };
    std::function<RequestJson(int)> rand_value = [&](int depth) -> RequestJson {
        const unsigned r = rng() % (depth > 4 ? 6 : 8);
        switch (r) {
        case 0: return RequestJson(rand_string());
        case 1: return RequestJson(std::int64_t(rng()) - (1LL << 31));
        case 2: return RequestJson(std::uint64_t(rng()) * (rng() % 3 ? 1ULL : 4294967296ULL));
        case 3: return RequestJson(double(std::int32_t(rng())) / double(1 + rng() % 100000) * (rng() % 2 ? 1e-5 : 1e7));
        case 4: return RequestJson(rng() % 2 == 0);
        case 5: return RequestJson(nullptr);
        case 6: {
            RequestJson o = RequestJson::object();
            const int n = int(rng() % 5);
            for (int i = 0; i < n; ++i) o[rand_string()] = rand_value(depth + 1);
            return o;
        }
        default: {
            RequestJson a = RequestJson::array();
            const int n = int(rng() % 5);
            for (int i = 0; i < n; ++i) a.push_back(rand_value(depth + 1));
            return a;
        }
        }
    };
    for (int iter = 0; iter < 4000; ++iter) {
        const RequestJson v  = rand_value(0);
        const std::string t1 = v.dump(-1, ' ', iter % 2 == 0);
        const std::string t2 = v.dump(iter % 3, ' ', iter % 2 == 1);
        check(t1);
        check(t2);
        for (int m = 0; m < 4 && !t1.empty(); ++m) {
            std::string mu = t1;
            const std::size_t at = rng() % mu.size();
            switch (rng() % 4) {
            case 0: mu[at] = char(rng() % 256); break;
            case 1: mu.erase(at, 1); break;
            case 2: mu.insert(at, 1, "\"\\{}[],:0e.-u\x80"[rng() % 15]); break;
            default: mu.resize(at); break;
            }
            check(mu);
        }
    }
    std::cout << "  fast json: " << accepted << " accepted identical, " << rejected << " left to nlohmann\n";
    // Speed on an agent-sized body (~0.5 MB, string heavy).
    RequestJson body = RequestJson::object();
    body["model"]    = "qwen4-35b-a3b";
    RequestJson msgs = RequestJson::array();
    for (int i = 0; i < 400; ++i) {
        std::string c;
        while (c.size() < 1200) c += "    line " + std::to_string(i) + ": x = foo(\"bar\")\tbaz \\ qux \xc3\xa5\xc3\xa4\n";
        msgs.push_back({{"role", i % 2 ? "assistant" : "tool"}, {"content", c}});
    }
    body["messages"]       = msgs;
    body["temperature"]    = 0.7;
    const std::string text = body.dump();
    using C                = std::chrono::steady_clock;
    double best_fast = 1e9, best_ref = 1e9;
    for (int r = 0; r < 5; ++r) {
        auto t0 = C::now();
        auto f  = serve::fast_parse_json(text);
        auto t1 = C::now();
        auto g  = RequestJson::parse(text);
        auto t2 = C::now();
        require(f && serve::json_identical(*f, g), "fast_json differs on the agent-sized body");
        best_fast = std::min(best_fast, std::chrono::duration<double, std::milli>(t1 - t0).count());
        best_ref  = std::min(best_ref, std::chrono::duration<double, std::milli>(t2 - t1).count());
    }
    std::cout << "  fast json: " << text.size() << " B body, fast " << best_fast << " ms, nlohmann " << best_ref
              << " ms\n";
}

int main() {
    std::cout << "[test_text_and_spec]\n";
    test_history_thinking();
    test_reasoning_effort_and_cli();
    test_fast_json();
    test_speculation_controller();
    test_round_conf();
    test_conf_gamma();
    test_spec_yield();
    test_loop_guard_rules();
    test_kv_persist_file();
    test_loop_guard_session_if_present();
    test_qwen4_frontend_if_present();
    test_parallel_encode_if_present();
    test_incremental_prepare_if_present();
    test_incremental_prepare_review_if_present();
    std::cout << "PASS\n";
    return 0;
}
