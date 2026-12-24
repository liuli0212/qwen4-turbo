#import <Foundation/Foundation.h>
#include "agent_protocol.hpp"
#include "page_store.hpp"
#include "dflash2.hpp"
#include "diagnostics.hpp"

#include <atomic>
#include <charconv>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <pthread.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static std::atomic<bool> g_cancel{false};
// A stop string completes the prompt normally. A yield may resume it.
static std::atomic<int> g_reason{0};
static void interrupt_generation(int sig) {
    g_reason.store(sig,std::memory_order_relaxed);
    g_cancel.store(true, std::memory_order_release);
}

using namespace q4t;

static std::string env_or_home_path(const char* env_name, const char* home_rel) {
    if (const char* v = std::getenv(env_name); v && *v) return v;
    if (const char* home = std::getenv("HOME"); home && *home) return std::string(home) + home_rel;
    return "";
}

// Suppress App Nap while computing. Streaming workers stay idle between requests.
struct InferenceActivity {
    id token = nil;
    explicit InferenceActivity(bool enabled = true) {
        if (enabled) token = [[NSProcessInfo processInfo]
            beginActivityWithOptions:NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical
            reason:@"Local Metal inference"];
    }
    ~InferenceActivity() { if (token) [[NSProcessInfo processInfo] endActivity:token]; }
};

static void json_num_field(const char* prefix, double v, int precision = 3) {
    if (std::isfinite(v)) printf("%s%.*f", prefix, precision, v);
    else printf("%snull", prefix);
}

static bool parse_nonneg_int(const std::string& s, int& out) noexcept {
    if (s.empty()) return false;
    const char* end = s.data() + s.size();
    auto res = std::from_chars(s.data(), end, out, 10);
    return res.ec == std::errc{} && res.ptr == end && out >= 0;
}

static bool handle_maintenance(Qwen4Engine& eng, const std::string& command, std::istream& input) {
    bool ok;
    if (command == "RECLAIM") {
        std::string arg;
        int min_idle_seconds = -1;
        if (!(input >> arg) || !(input >> std::ws).eof() || !parse_nonneg_int(arg, min_idle_seconds))
            throw std::invalid_argument("Invalid reclaim timeout");
        @autoreleasepool {
            ok = eng.reclaim_idle(min_idle_seconds);
        }
        eng.report_store();
    } else if (command == "FLUSH" || command == "DROP") {
        // Urgent pressure can drop memory without starting new SSD writes.
        ok = eng.maintenance(command == "DROP", 0);
    } else if (command == "PACK" || command == "TRIM" || command == "IDLESAVE" || command == "SAVE") {
        ok = eng.maintenance(command == "TRIM", command == "SAVE" ? 1 : -1);
        if (ok && command == "PACK") eng.pack_idle();
    } else {
        return false;
    }
    json_num_field("IDLE {\"footprint_gib\":", phys_footprint_gb(), 2);
    printf(",\"ok\":%s}\n", ok ? "true" : "false");
    fflush(stdout);
    return true;
}

static void finish_request(Qwen4Engine& eng, const SpeculativeStats& st) {
    // A stop string completes the turn. A pause keeps staged pages for resume.
    const int reason = g_cancel.load() ? g_reason.load() : 0;
    if (!reason || reason == SIGURG) eng.persist_cache();
    else if (reason != SIGUSR2) eng.discard_staging();
    eng.complete_request(reason == SIGUSR2);
    eng.report_store();
    if (std::getenv("Q4_PERF_STATS")) {
        printf("PERF {\"prefill_tokens\":%d,\"steps\":%d,\"draft_proposed\":%d,"
               "\"draft_accepted\":%d,\"lookup_proposed\":%d,\"lookup_accepted\":%d",
               st.prefill_tokens, st.total_steps, st.draft_proposed, st.draft_accepted,
               st.lookup_proposed, st.lookup_accepted);
        json_num_field(",\"prefill_gpu_ms\":", st.prefill_gpu_ms);
        json_num_field(",\"draft_gpu_ms\":", st.total_draft_gpu_ms);
        json_num_field(",\"verify_gpu_ms\":", st.total_verify_gpu_ms);
        json_num_field(",\"rollback_gpu_ms\":", st.total_rollback_gpu_ms);
        json_num_field(",\"vision_ms\":", st.vision.ms);
        json_num_field(",\"ssd_restore_ms\":", st.ssd_restore_ms);
        printf(",\"images_total\":%d,\"images_skipped_by_kv\":%d,"
               "\"vision_encoder_calls\":%d,\"vision_lru_hits\":%d,\"vision_gpu_encodes\":%d}\n",
               st.vision.images_total, st.vision.skipped_by_kv, st.vision.encoder_calls(),
               st.vision.lru_hits, st.vision.gpu_encodes);
    }
    printf("DONE {\"cached_tokens\":%d", st.cached_tokens);
    json_num_field(",\"prefill_ms\":", st.prefill_wall_ms);
    json_num_field(",\"decode_ms\":", st.total_wall_ms);
    json_num_field(",\"avg_accept_len\":", st.avg_accept_len);
    json_num_field(",\"footprint_gib\":", phys_footprint_gb(), 2);
    puts("}");
}

static void emit_token(int token) {
    printf("TOK %d\n", token);
    fflush(stdout);
}

static void generate_greedy(Qwen4Engine& eng, const std::vector<int>& pids, int max_tokens, bool stop_on_eos) {
    eng.reset_cache();
    auto pre = eng.forward_greedy(pids);
    int cur = pre.next_token;
    emit_token(cur);
    int gen = 1;
    double dec_wall = 0.0, dec_gpu = 0.0;
    while (gen < max_tokens && !(stop_on_eos && (cur == eng.config().eos_token_id || cur == tok::im_end))) {
        auto r = eng.forward_greedy({cur});
        cur = r.next_token;
        dec_wall += r.wall_ms; dec_gpu += r.gpu_ms;
        emit_token(cur);
        gen++;
    }
    int dec_n = gen - 1;
    fprintf(stderr, "[qwen4-turbo] prompt=%zu toks (TTFT=%.1f ms, %.1f tok/s) | gen=%d toks in %.1f ms -> %.1f tok/s wall / %.1f tok/s GPU (T=1) | mem=%.2f GB\n",
            pids.size(), pre.wall_ms, pids.size() * 1000.0 / pre.wall_ms,
            gen, dec_wall, dec_wall ? dec_n * 1000.0 / dec_wall : 0., dec_gpu ? dec_n * 1000.0 / dec_gpu : 0., phys_footprint_gb());
}

static void generate(Qwen4Engine& eng, DFlash2Engine* draft, const GenerationRequest& req, bool agent) {
    const auto& pids = req.tokens;
    const int limit = eng.config().max_seq_len;
    if (req.max_tokens > limit || pids.empty() || pids.size() > size_t(limit - req.max_tokens))
        throw std::invalid_argument("Empty prompt or generation exceeds --max-seq");
    if (!draft) return generate_greedy(eng, pids, req.max_tokens, req.stop_on_eos);

    std::vector<int> out;
    auto st = draft->generate(eng, pids, req.max_tokens, out, req.sampling, req.stop_on_eos,
                              false, emit_token, agent, &g_cancel, req.cache, req.images);
    if (agent) return finish_request(eng, st);
    fprintf(stderr, "[qwen4-turbo] prompt=%zu toks (TTFT=%.1f ms, %.1f tok/s) | gen=%d toks in %.1f ms -> %.1f tok/s (DFlash2 AL=%.2f, block=%.2f, draft=%.2fms, verify=%.2fms, rb=%.2fms) | mem=%.2f GB\n",
            pids.size(), st.prefill_wall_ms, pids.size() * 1000.0 / st.prefill_wall_ms,
            (int)out.size(), st.total_wall_ms, st.tok_per_sec, st.avg_accept_len,
            st.total_steps ? double(st.total_verified) / st.total_steps : 0.0,
            st.total_steps ? st.total_draft_gpu_ms / st.total_steps : 0.0,
            st.total_steps ? st.total_verify_gpu_ms / st.total_steps : 0.0,
            st.total_steps ? st.total_rollback_gpu_ms / st.total_steps : 0.0,
            phys_footprint_gb());
}

static void run_stream(Qwen4Engine& eng, DFlash2Engine* draft, const GenerationRequest& defaults,
                       bool agent) {
    if (agent) {
        if (!draft) throw std::invalid_argument("--agent requires DFlash2");
        std::signal(SIGUSR1, interrupt_generation);
        std::signal(SIGUSR2, interrupt_generation);
        std::signal(SIGURG, interrupt_generation);
        puts("READY");
    }
    std::string line;
    while (std::getline(std::cin, line)) @autoreleasepool {
        g_cancel.store(false, std::memory_order_relaxed);
        std::istringstream input(line);
        try {
            if (!agent) {
                auto request = defaults;
                request.tokens = read_token_list(input);
                InferenceActivity busy;
                generate(eng, draft, request, false);
                puts("DONE");
                continue;
            }

            std::string first;
            if (!(input >> first) || handle_maintenance(eng, first, input)) continue;
            auto req = read_agent_request(first, input, std::cin, eng.config().max_seq_len);
            InferenceActivity busy;
            generate(eng, draft, req, true);
        } catch (const FrameError&) {
            throw; // Cannot realign the stream after a truncated binary frame.
        } catch (const std::exception& e) {
            if (!agent) throw;
            std::string message = e.what();
            for (char& c : message) if (c == '\n' || c == '\r') c = ' ';
            printf("ERR %s\n", message.c_str());
            fflush(stdout);
        }
    }
}

int main(int argc, char** argv) try {
    if (argc==2 && (std::string_view(argv[1])=="--cache-gc" ||
                    std::string_view(argv[1])=="--cache-gc-dry-run")) {
        const char* root=std::getenv("Q4_CACHE_DIR");
        if (!root || !*root) throw std::invalid_argument("Set Q4_CACHE_DIR to a private cache root");
        PageStore store;
        store.configure_gc();
        const bool preview=std::string_view(argv[1])=="--cache-gc-dry-run";
        return store.sweep_cache(root,preview ? "preview" : "maintenance",preview) ? 0 : 1;
    }
    std::string model_dir = env_or_home_path("Q4_MODEL_DIR", "/.omlx/models/mlx-community/Qwen4-35B-A3B-oQ6e-mtp");
    std::string draft_dir = env_or_home_path("Q4_DRAFT_DIR", "/.omlx/models/RadixArk/Qwen4-35B-A3B-Dflash2");
    const auto root = std::filesystem::canonical(argv[0]).parent_path().string();
    std::string shader_path = root + "/shaders/qwen4.metal";
    std::string df_shader_path = root + "/shaders/dflash2.metal";
    std::string ref_dir = root + "/tests/ref_data";
    std::string mode = "verify";
    std::string tokens_file;
    std::vector<std::string> bench_files;
    int max_seq = 0;
    GenerationRequest request;
    bool use_dflash = true, spec_only = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--budget" && i + 1 < argc) setenv("Q4_BUDGET", argv[++i], 1);
        else if (a == "--draft-vocab" && i + 1 < argc) setenv("Q4_DRAFT_VOCAB", argv[++i], 1);
        else if (a == "--chunk" && i + 1 < argc) setenv("Q4_CHUNK", argv[++i], 1);
        else if (a == "--trace") setenv("Q4_DF_DEBUG", "1", 1);
        else if (a == "--verify") mode = "verify";
        else if (a == "--profile") mode = "profile";
        else if (a == "--bench") mode = "bench";
        else if (a == "--profile-batch") mode = "profile_batch";
        else if (a == "--verify-dflash") mode = "verify_dflash";
        else if (a == "--agent") mode = "agent";
        else if (a == "--stream-ids") mode = "stream";
        else if (a == "--generate") mode = "generate";
        else if (a == "--bench-omlx" || a == "--bench-dflash") {
            spec_only = a == "--bench-dflash";
            mode = "bench_omlx";
            while (i + 1 < argc && argv[i + 1][0] != '-') bench_files.push_back(argv[++i]);
        }
        else if (a == "--tokens-file" && i + 1 < argc) { tokens_file = argv[++i]; mode = "generate"; }
        else if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--draft" && i + 1 < argc) draft_dir = argv[++i];
        else if (a == "--shader" && i + 1 < argc) shader_path = argv[++i];
        else if (a == "--max-seq" && i + 1 < argc) max_seq = std::atoi(argv[++i]);
        else if (a == "--max-tokens" && i + 1 < argc) request.max_tokens = std::atoi(argv[++i]);
        else if (a == "--no-dflash") use_dflash = false;
        else if (a == "--no-eos") request.stop_on_eos = false;
        else if (a == "--persist") setenv("Q4_PERSIST", "1", 1);
        else if (a == "--no-persist") setenv("Q4_PERSIST", "0", 1);
        else if (a == "--cache-dir" && i + 1 < argc) setenv("Q4_CACHE_DIR", argv[++i], 1);
    }

    if (max_seq == 0) max_seq = mode == "agent" ? 524288 : 20480;
    if (request.max_tokens <= 0 || max_seq <= 0 || max_seq > 1048576) throw std::invalid_argument("Invalid length or above model limit");
    if (model_dir.empty()) throw std::invalid_argument("Model path is empty; pass --model or set Q4_MODEL_DIR");
    if (use_dflash && draft_dir.empty()) throw std::invalid_argument("Draft path is empty; pass --draft or set Q4_DRAFT_DIR");
    if (mode == "bench_omlx" && (bench_files.empty() || request.max_tokens < 2))
        throw std::invalid_argument("Benchmark requires input files and at least two output tokens");
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const bool streaming = mode == "agent" || mode == "stream";
    InferenceActivity busy(!streaming);
    Qwen4Engine eng;
    eng.load(model_dir, shader_path, max_seq, root + "/shaders/vision.metal");

    if (mode == "verify") return verify(eng, ref_dir);
    if (mode == "profile") profile_decode(eng);
    else if (mode == "bench") benchmark(eng, max_seq);
    else if (mode == "profile_batch") profile_batch(eng, root);
    else {
        DFlash2Engine draft;
        if (use_dflash || mode == "verify_dflash" || mode == "bench_omlx")
            draft.load(draft_dir, df_shader_path, eng);
        if (mode == "verify_dflash") {
            verify_dflash(eng, draft);
        } else if (mode == "bench_omlx") {
            benchmark_files(eng, draft, bench_files, request.max_tokens, spec_only);
        } else if (streaming) {
            run_stream(eng, use_dflash ? &draft : nullptr, request, mode == "agent");
        } else {
            request.tokens = tokens_file.empty() ? default_prompt_ids() : load_token_ids(tokens_file);
            generate(eng, use_dflash ? &draft : nullptr, request, false);
        }
    }
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "[qwen4-turbo] %s\n", e.what());
    return 1;
}
