#import <Foundation/Foundation.h>
#include "agent_protocol.hpp"
#include "page_store.hpp"
#include "dflash2.hpp"
#include "diagnostics.hpp"

#include <map>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <pthread.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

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
    @autoreleasepool {
        if (command == "RECLAIM") {
            std::string arg;
            int min_idle_seconds = -1;
            if (!(input >> arg) || !(input >> std::ws).eof() || !parse_nonneg_int(arg, min_idle_seconds))
                throw std::invalid_argument("Invalid reclaim timeout");
            ok = eng.reclaim_idle(min_idle_seconds);
        } else if (command == "FLUSH" || command == "DROP") {
            // Urgent pressure can drop memory without starting new SSD writes.
            ok = eng.maintenance(command == "DROP", 0);
        } else if (command == "PACK" || command == "TRIM" || command == "IDLESAVE" || command == "SAVE") {
            ok = eng.maintenance(command == "TRIM", command == "SAVE" ? 1 : -1);
            if (ok && command == "PACK") eng.pack_idle();
        } else {
            return false;
        }
    }
    json_num_field("IDLE {\"footprint_gib\":", phys_footprint_gb(), 2);
    eng.report_store();
    printf(",\"ok\":%s}\n", ok ? "true" : "false");
    fflush(stdout);
    return true;
}

static void finish_request(Qwen4Engine& eng, const SpeculativeStats& st) {
    printf("CLOSED {\"cached_tokens\":%d", st.cached_tokens);
    printf(",\"restored_tokens\":%d", st.ssd_restore_ms > 0 ? st.cached_tokens : 0);
    if (st.ssd_candidates >= 0) printf(",\"ssd_candidates\":%d", st.ssd_candidates);
    eng.report_store();
    if (std::getenv("Q4_PERF_STATS")) {
        printf(",\"perf\":{\"prefill_tokens\":%d,\"steps\":%d,\"draft_proposed\":%d,"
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
               "\"vision_encoder_calls\":%d,\"vision_lru_hits\":%d,\"vision_gpu_encodes\":%d}",
               st.vision.images_total, st.vision.skipped_by_kv, st.vision.encoder_calls(),
               st.vision.lru_hits, st.vision.gpu_encodes);
    }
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

static void generate(Qwen4Engine& eng, DFlash2Engine* draft, const GenerationRequest& req) {
    const auto& pids = req.tokens;
    const int limit = eng.config().max_seq_len;
    if (req.max_tokens > limit || pids.empty() || pids.size() > size_t(limit - req.max_tokens))
        throw std::invalid_argument("Empty prompt or generation exceeds --max-seq");
    if (!draft) return generate_greedy(eng, pids, req.max_tokens, req.stop_on_eos);

    auto session = draft->open(eng, req, false);
    int count = 0;
    for (;;) {
        auto result = draft->step(eng, *session);
        for (int token : result.tokens) emit_token(token);
        count += int(result.tokens.size());
        if (result.ended) break;
    }
    auto st = draft->close(eng, *session, true);
    fprintf(stderr, "[qwen4-turbo] prompt=%zu toks (TTFT=%.1f ms, %.1f tok/s) | gen=%d toks in %.1f ms -> %.1f tok/s (DFlash2 AL=%.2f, block=%.2f, draft=%.2fms, verify=%.2fms, rb=%.2fms) | mem=%.2f GB\n",
            pids.size(), st.prefill_wall_ms, pids.size() * 1000.0 / st.prefill_wall_ms,
            count, st.total_wall_ms, st.tok_per_sec, st.avg_accept_len,
            st.total_steps ? double(st.total_verified) / st.total_steps : 0.0,
            st.total_steps ? st.total_draft_gpu_ms / st.total_steps : 0.0,
            st.total_steps ? st.total_verify_gpu_ms / st.total_steps : 0.0,
            st.total_steps ? st.total_rollback_gpu_ms / st.total_steps : 0.0,
            phys_footprint_gb());
}

static void run_stream(Qwen4Engine& eng, DFlash2Engine* draft, const GenerationRequest& defaults,
                       bool agent) {
    using Session = DFlash2Engine::Session;
    std::map<uint64_t, std::shared_ptr<Session>> sessions;
    std::unique_ptr<InferenceActivity> busy;
    uint64_t next = 0;
    if (agent) {
        if (!draft) throw std::invalid_argument("--agent requires DFlash2");
        printf("READY 1 %d %d\n", slot::count, eng.config().max_seq_len);
    }
    std::string line;
    while (std::getline(std::cin, line)) @autoreleasepool {
        std::istringstream input(line);
        if (!agent) {
            auto request = defaults;
            request.tokens = read_token_list(input);
            InferenceActivity activity;
            generate(eng, draft, request);
            puts("DONE");
            continue;
        }

        try {
            std::string command;
            input >> command;
            if (command == "OPEN") {
                auto req = read_agent_request(input, std::cin, eng.config().max_seq_len);
                if (sessions.size() >= slot::count) throw std::invalid_argument("No free session");
                auto session = draft->open(eng, std::move(req));
                if (sessions.empty()) busy = std::make_unique<InferenceActivity>();
                sessions.emplace(++next, std::move(session));
                printf("OK %llu\n", (unsigned long long)next);
                continue;
            }
            if (command != "STEP" && command != "CLOSE") {
                if (!sessions.empty() || !handle_maintenance(eng, command, input))
                    throw std::invalid_argument("Unknown command or busy");
                continue;
            }
            uint64_t handle;
            if (!(input >> handle) || !sessions.contains(handle))
                throw std::invalid_argument("Invalid session");
            auto& session = *sessions.at(handle);
            if (command == "STEP") {
                auto result = draft->step(eng, session);
                printf("%s", result.ended ? "END" : "MORE");
                for (int token : result.tokens) printf(" %d", token);
                putchar('\n');
            } else {
                std::string mode;
                if (!(input >> mode) || (mode != "finish" && mode != "abort"))
                    throw std::invalid_argument("Invalid close mode");
                auto st = draft->close(eng, session, mode == "finish");
                sessions.erase(handle);
                if (sessions.empty()) busy.reset();
                finish_request(eng, st);
            }
        } catch (const FrameError&) {
            throw;
        } catch (const std::invalid_argument& e) {
            std::string message = e.what();
            for (char& c : message) if (c == '\n' || c == '\r') c = ' ';
            printf("ERR %s\n", message.c_str());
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
            generate(eng, use_dflash ? &draft : nullptr, request);
        }
    }
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "[qwen4-turbo] %s\n", e.what());
    return 1;
}
