#import <Foundation/Foundation.h>
#include "engine.hpp"
#include "dflash2.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <pthread.h>
#include <iostream>
#include <mach/mach.h>
#include <map>
#include <sstream>
#include <string>
#include <vector>

static std::atomic<bool> g_cancel{false};
// A stop string completes the prompt normally. A yield may resume it.
static std::atomic<int> g_reason{0};
static void interrupt_generation(int sig) {
    g_reason.store(sig,std::memory_order_relaxed);
    g_cancel.store(true, std::memory_order_release);
}

static double phys_footprint_gb() {
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) == KERN_SUCCESS) {
        return double(info.phys_footprint) / (1024.0 * 1024.0 * 1024.0);
    }
    return 0.0;
}

static std::vector<int> load_token_ids(const std::string& path) {
    std::vector<int> ids;
    std::istream* in = &std::cin;
    std::ifstream fin;
    if (path != "-") {
        fin.open(path);
        if (!fin) throw std::runtime_error("Cannot open tokens file: " + path);
        in = &fin;
    }
    std::string tok;
    while (*in >> tok) {
        std::replace(tok.begin(), tok.end(), ',', ' ');
        std::istringstream ss(tok);
        int id;
        while (ss >> id) ids.push_back(id);
    }
    return ids;
}

using namespace q4t;

static std::vector<float> load_npy_f32(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open npy: " + path);
    char magic[6];
    f.read(magic, 6);
    uint8_t major = 0, minor = 0;
    f.read((char*)&major, 1);
    f.read((char*)&minor, 1);
    uint32_t hlen = 0;
    if (major == 1) {
        uint16_t h16 = 0;
        f.read((char*)&h16, 2);
        hlen = h16;
    } else {
        f.read((char*)&hlen, 4);
    }
    std::string header(hlen, '\0');
    f.read(header.data(), hlen);
    std::streampos pos = f.tellg();
    f.seekg(0, std::ios::end);
    size_t rem = (size_t)(f.tellg() - pos);
    f.seekg(pos);
    std::vector<float> data(rem / sizeof(float));
    f.read((char*)data.data(), rem);
    return data;
}

static void compare_vec(const std::string& label, const float* got, const std::vector<float>& ref, size_t n) {
    if (ref.size() != n) {
        printf("  [MISMATCH SIZE] %s: got=%zu ref=%zu\n", label.c_str(), n, ref.size());
        return;
    }
    double dot = 0, n1 = 0, n2 = 0, max_abs = 0, sum_abs = 0;
    for (size_t i = 0; i < n; ++i) {
        double a = got[i], b = ref[i];
        dot += a * b;
        n1 += a * a;
        n2 += b * b;
        double d = std::fabs(a - b);
        if (d > max_abs) max_abs = d;
        sum_abs += d;
    }
    double cos_sim = dot / (std::sqrt(n1) * std::sqrt(n2) + 1e-12);
    double mae = sum_abs / (double)n;
    printf("  %-20s | cos=%.6f | mae=%.5f | max_abs=%.5f | rms_got=%.4f rms_ref=%.4f\n",
           label.c_str(), cos_sim, mae, max_abs, std::sqrt(n1 / n), std::sqrt(n2 / n));
}

static std::string env_or_home_path(const char* env_name, const char* home_rel) {
    if (const char* v = std::getenv(env_name); v && *v) return v;
    if (const char* home = std::getenv("HOME"); home && *home) return std::string(home) + home_rel;
    return "";
}

int main(int argc, char** argv) try {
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
    int max_tokens = 512;
    bool use_dflash = true, spec_only = false;
    bool stop_on_eos = true;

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
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
        else if (a == "--no-dflash") use_dflash = false;
        else if (a == "--no-eos") stop_on_eos = false;
    }

    if (max_seq == 0) max_seq = mode == "agent" ? 524288 : 20480;
    if (max_tokens <= 0 || max_seq <= 0 || max_seq > 1048576) throw std::invalid_argument("Invalid length or above model limit");
    if (model_dir.empty()) throw std::invalid_argument("Model path is empty; pass --model or set Q4_MODEL_DIR");
    if (use_dflash && draft_dir.empty()) throw std::invalid_argument("Draft path is empty; pass --draft or set Q4_DRAFT_DIR");
    if (mode == "bench_omlx" && (bench_files.empty() || max_tokens < 2))
        throw std::invalid_argument("Benchmark requires input files and at least two output tokens");
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
    // Avoid App Nap coalescing the short GPU completion wakeups between drafts.
    id activity = (mode == "stream" || mode == "agent") ? nil : [[NSProcessInfo processInfo]
        beginActivityWithOptions:NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical
        reason:@"Local Metal inference"];
    setvbuf(stdout, nullptr, _IOLBF, 0);
    Qwen4Engine eng;
    eng.load(model_dir, shader_path, max_seq);

    // Exact prompt & reference generated tokens from dump_ref.py
    std::vector<int> prompt_ids = {
        248045, 846, 198, 7734, 264, 4778, 351, 992, 3841, 6646, 709, 321,
        10033, 1141, 854, 22373, 13, 248046, 198, 248045, 74455, 198
    };
    std::vector<int> ref_gen = {
        248068, 760, 1156, 6587, 264, 4778, 351, 992, 3841, 6646, 7873, 5346,
        449, 15673, 314, 854, 22373, 13, 6558, 728, 3165, 264, 1603, 11,
        14542, 7873, 1892, 2414, 421, 579, 3404, 4778
    };

    if (mode == "verify") {
        printf("\n=== VERIFY PREFILL (22 tokens) ===\n");
        eng.reset_cache();
        auto r0 = eng.forward_greedy(prompt_ids, [&](const std::string& tag, const float* data, size_t n) {
            if (tag == "embed_H") {
                // Compare stream 0 against prefill_embed.npy
                auto ref = load_npy_f32(ref_dir + "/prefill_embed.npy");
                std::vector<float> s0(22 * 2048);
                for (int t = 0; t < 22; ++t) std::memcpy(&s0[t * 2048], data + t * 8192, 2048 * sizeof(float));
                compare_vec("prefill_embed", s0.data(), ref, s0.size());
            } else if (tag == "layer1_after_ple") {
                auto l0 = load_npy_f32(ref_dir + "/prefill_layer0.npy");
                auto ple = load_npy_f32(ref_dir + "/prefill_layer1_ple.npy");
                std::vector<float> ref(l0.size());
                for (size_t i = 0; i < l0.size(); ++i) ref[i] = l0[i] + ple[i];
                compare_vec("prefill_l1_ple", data, ref, n);
            } else if (tag.rfind("layer", 0) == 0 || tag == "final_h") {
                auto ref = load_npy_f32(ref_dir + "/prefill_" + tag + ".npy");
                compare_vec("prefill_" + tag, data, ref, n);
            }
        });
        printf("Prefill next_token=%d (ref=%d) max_logit=%.4f (ref=36.0000)\n", r0.next_token, ref_gen[0], r0.max_logit);

        printf("\n=== VERIFY DECODE STEP 1 ===\n");
        auto r1 = eng.forward_greedy({r0.next_token}, [&](const std::string& tag, const float* data, size_t n) {
            if (tag == "embed_H") {
                auto ref = load_npy_f32(ref_dir + "/decode1_embed.npy");
                compare_vec("decode1_embed", data, ref, 2048);
            } else if (tag == "layer1_after_ple") {
                auto l0 = load_npy_f32(ref_dir + "/decode1_layer0.npy");
                auto ple = load_npy_f32(ref_dir + "/decode1_layer1_ple.npy");
                std::vector<float> ref(l0.size());
                for (size_t i = 0; i < l0.size(); ++i) ref[i] = l0[i] + ple[i];
                compare_vec("decode1_l1_ple", data, ref, n);
            } else if (tag.rfind("layer", 0) == 0 || tag == "final_h") {
                auto ref = load_npy_f32(ref_dir + "/decode1_" + tag + ".npy");
                compare_vec("decode1_" + tag, data, ref, n);
            }
        });
        printf("Decode1 next_token=%d (ref=%d) max_logit=%.4f (ref=23.8750)\n", r1.next_token, ref_gen[1], r1.max_logit);

        printf("\n=== VERIFY 32-TOKEN GREEDY GENERATION ===\n");
        eng.reset_cache();
        std::vector<int> gen;
        auto s0 = eng.forward_greedy(prompt_ids);
        gen.push_back(s0.next_token);
        int cur = s0.next_token;
        double sum_gpu = 0, sum_wall = 0;
        for (int step = 1; step < 32; ++step) {
            auto s = eng.forward_greedy({cur});
            gen.push_back(s.next_token);
            cur = s.next_token;
            if (step >= 3) { sum_gpu += s.gpu_ms; sum_wall += s.wall_ms; }
        }
        int exact = 0;
        for (int i = 0; i < 32; ++i) {
            if (gen[i] == ref_gen[i]) exact++;
        }
        printf("Exact token match: %d / 32\n", exact);
        printf("Got: "); for (int x : gen) printf("%d ", x); printf("\n");
        printf("Ref: "); for (int x : ref_gen) printf("%d ", x); printf("\n");
        int n_meas = 29;
        printf("T=1 Decode Speed (greedy): GPU=%.2f ms/tok (%.1f tok/s), Wall=%.2f ms/tok (%.1f tok/s)\n",
               sum_gpu / n_meas, 1000.0 * n_meas / sum_gpu,
               sum_wall / n_meas, 1000.0 * n_meas / sum_wall);
        if (exact != 32 || r0.next_token != ref_gen[0] || r1.next_token != ref_gen[1] || !std::isfinite(r0.max_logit) || !std::isfinite(r1.max_logit)) return 1;
    } else if (mode == "profile") {
        eng.reset_cache();
        auto s0 = eng.forward_greedy(prompt_ids);
        // Warmup 5 decode steps
        int cur = s0.next_token;
        for (int i = 0; i < 5; ++i) cur = eng.forward_greedy({cur}).next_token;

        // 1. Single-CB full decode timing (50 steps)
        std::vector<double> gpu_times, wall_times;
        for (int i = 0; i < 50; ++i) {
            auto s = eng.forward_greedy({cur});
            cur = s.next_token;
            gpu_times.push_back(s.gpu_ms);
            wall_times.push_back(s.wall_ms);
        }
        std::sort(gpu_times.begin(), gpu_times.end());
        std::sort(wall_times.begin(), wall_times.end());
        double med_gpu = gpu_times[gpu_times.size() / 2];
        double best_gpu = gpu_times[0];
        double med_wall = wall_times[wall_times.size() / 2];
        printf("\n=== SINGLE-CB T=1 DECODE (50 steps, ctx=%d) ===\n", eng.current_pos());
        printf("Median GPU:  %.3f ms/tok -> %.2f tok/s (eff BW: %.1f GB/s = %.1f%% of 546 GB/s)\n",
               med_gpu, 1000.0 / med_gpu, 3.297 / (med_gpu * 1e-3), (3.297 / (med_gpu * 1e-3)) / 546.0 * 100.0);
        printf("Best GPU:    %.3f ms/tok -> %.2f tok/s (eff BW: %.1f GB/s = %.1f%% of 546 GB/s)\n",
               best_gpu, 1000.0 / best_gpu, 3.297 / (best_gpu * 1e-3), (3.297 / (best_gpu * 1e-3)) / 546.0 * 100.0);
        printf("Median Wall: %.3f ms/tok -> %.2f tok/s\n", med_wall, 1000.0 / med_wall);

        // 2. Per-kernel GPU breakdown (average of 5 profiled steps)
        ProfileBreakdown avg{};
        for (int it = 0; it < 5; ++it) {
            auto p = eng.profile_decode_step(cur);
            avg.total_ms += p.total_ms;
            avg.embed_ms += p.embed_ms;
            avg.ple_ms += p.ple_ms;
            avg.hc_norm_ms += p.hc_norm_ms;
            avg.hc_down_inj_ms += p.hc_down_inj_ms;
            avg.hc_up_mix_ms += p.hc_up_mix_ms;
            avg.linear_proj_ms += p.linear_proj_ms;
            avg.linear_conv_recur_ms += p.linear_conv_recur_ms;
            avg.linear_out_ms += p.linear_out_ms;
            avg.full_proj_ms += p.full_proj_ms;
            avg.full_attn_ms += p.full_attn_ms;
            avg.full_out_ms += p.full_out_ms;
            avg.moe_router_ms += p.moe_router_ms;
            avg.moe_gate_up_ms += p.moe_gate_up_ms;
            avg.moe_down_sh_ms += p.moe_down_sh_ms;
            avg.final_hc_ms += p.final_hc_ms;
            avg.lm_head_ms += p.lm_head_ms;
        }
        auto pr = [&](const char* name, double ms, double mb) {
            double m = ms / 5.0;
            double bw = (mb > 0 && m > 0) ? (mb / m) : 0.0; // MB/ms == GB/s
            printf("  %-22s | %6.3f ms (%5.1f%%) | %7.1f MB | %6.1f GB/s (%5.1f%%)\n",
                   name, m, 100.0 * m / (avg.total_ms / 5.0), mb, bw, bw / 546.0 * 100.0);
        };
        printf("\n=== PER-STAGE GPU PROFILE (split-CB, avg of 5 steps) ===\n");
        printf("  %-22s | %9s (%5s) | %10s | %11s (%5s)\n", "Stage", "Time", "Share", "Active MB", "Achieved BW", "%Peak");
        printf("  -------------------------------------------------------------------------\n");
        pr("linear_proj (30x)",    avg.linear_proj_ms,       30 * 26.88);
        pr("linear_conv_recur",    avg.linear_conv_recur_ms, 30 * 4.2);
        pr("linear_out+inj (30x)", avg.linear_out_ms,        30 * 8.91);
        pr("full_proj (10x)",      avg.full_proj_ms,         10 * 21.45);
        pr("full_attn (10x)",      avg.full_attn_ms,         10 * 0.5);
        pr("full_out+inj (10x)",   avg.full_out_ms,          10 * 8.91);
        pr("hc_norm (80x)",        avg.hc_norm_ms,           80 * 0.05);
        pr("hc_down_inj (80x)",    avg.hc_down_inj_ms,       80 * 2.26);
        pr("hc_up_mix (80x)",      avg.hc_up_mix_ms,         80 * 2.23);
        pr("moe_router (40x)",     avg.moe_router_ms,        40 * 1.05);
        pr("moe_gate_up+sh (40x)", avg.moe_gate_up_ms,       40 * 15.80);
        pr("moe_down+sh+inj(40x)", avg.moe_down_sh_ms,       40 * 7.90);
        pr("ple (1x)",             avg.ple_ms,               22.3);
        pr("final_hc (1x)",        avg.final_hc_ms,          4.45);
        pr("lm_head_argmax (1x)",  avg.lm_head_ms,           540.34);
        pr("embed (1x)",           avg.embed_ms,             0.01);
        printf("  -------------------------------------------------------------------------\n");
        printf("  SUM (split-CB)         | %6.3f ms\n", avg.total_ms / 5.0);
    } else if (mode == "bench") {
        // 1. Verify T=8 batch greedy parity vs sequential T=1!
        printf("\n=== VERIFY T=8 BATCH PARITY & LATENCY ===\n");
        eng.reset_cache();
        auto r0 = eng.forward_greedy(prompt_ids);
        std::vector<int> cand8 = {r0.next_token, ref_gen[1], ref_gen[2], ref_gen[3], ref_gen[4], ref_gen[5], ref_gen[6], ref_gen[7]};
        std::vector<int> batch_out;
        double m8_ms_warm = eng.forward_batch_greedy(cand8, batch_out, true);
        int match8 = 0;
        for (int i = 0; i < 8; ++i) if (batch_out[i] == ref_gen[i + 1]) match8++;
        printf("T=8 Batch Parity: %d / 8 tokens matched (1st run %.2f ms)\n", match8, m8_ms_warm);
        printf("Got8: "); for (int x : batch_out) printf("%d ", x); printf("\n");
        printf("Ref8: "); for (int i = 1; i <= 8; ++i) printf("%d ", ref_gen[i]); printf("\n");

        // Measure steady-state T=8 batch latency (10 runs)
        std::vector<double> m8_times;
        for (int it = 0; it < 10; ++it) {
            m8_times.push_back(eng.forward_batch_greedy(cand8, batch_out, true));
        }
        std::sort(m8_times.begin(), m8_times.end());
        printf("T=8 Verify Latency: Median GPU=%.2f ms (%.1f tok/s if 8/8, %.1f tok/s at AL=5.0!)\n",
               m8_times[5], 8000.0 / m8_times[5], 5000.0 / m8_times[5]);

        // 2. Prefill Benchmark (pp = 1024, 4096, 16384)
        printf("\n=== PREFILL BENCHMARK (pp=1024, 4096, 16384) ===\n");
        for (int pp : {1024, 4096, 16384}) {
            if (pp > max_seq - 64) continue;
            std::vector<int> ptoks(pp);
            for (int i = 0; i < pp; ++i) ptoks[i] = prompt_ids[i % prompt_ids.size()];
            eng.reset_cache();
            auto res = eng.forward_greedy(ptoks);
            printf("  pp=%5d | GPU=%7.1f ms | Wall=%7.1f ms | Prefill=%7.1f tok/s (Wall) / %7.1f tok/s (GPU)\n",
                   pp, res.gpu_ms, res.wall_ms, pp * 1000.0 / res.wall_ms, pp * 1000.0 / res.gpu_ms);
        }
    } else if (mode == "profile_batch") {
        auto print_pb = [&](const char* title, const ProfileBreakdown& p) {
            printf("\n=== %s (SUM=%.3f ms) ===\n", title, p.total_ms);
            auto r = [&](const char* n, double v) { printf("  %-22s | %7.3f ms (%5.1f%%)\n", n, v, 100.0 * v / p.total_ms); };
            r("linear_proj (30x)",    p.linear_proj_ms);
            r("linear_conv_recur",    p.linear_conv_recur_ms);
            r("linear_out+inj (30x)", p.linear_out_ms);
            r("full_proj (10x)",      p.full_proj_ms);
            r("full_attn (10x)",      p.full_attn_ms);
            r("full_out+inj (10x)",   p.full_out_ms);
            r("hc_norm (80x)",        p.hc_norm_ms);
            r("hc_down_inj (80x)",    p.hc_down_inj_ms);
            r("hc_up_mix (80x)",      p.hc_up_mix_ms);
            r("moe_router+sh (40x)",  p.moe_router_ms);
            r("moe_gate_up (40x)",    p.moe_gate_up_ms);
            r("moe_down (40x)",       p.moe_down_sh_ms);
            r("ple (1x)",             p.ple_ms);
            r("final_hc (1x)",        p.final_hc_ms);
            r("lm_head_argmax (1x)",  p.lm_head_ms);
        };
        eng.reset_cache();
        eng.forward_greedy(prompt_ids);
        std::vector<int> cand8 = {248068, 760, 1156, 6587, 264, 4778, 351, 992};
        eng.profile_batch(cand8, true); // warmup
        print_pb("T=8 VERIFY PROFILE", eng.profile_batch(cand8, true));

        eng.reset_cache();
        auto p16k = load_token_ids(root + "/bench/prompts/code_python_16384.txt");
        std::vector<int> c0(p16k.begin(), p16k.begin() + 2048);
        print_pb("T=2048 PREFILL CHUNK (past=0)", eng.profile_batch(c0, false));
        // Advance to past=14336 and profile the final 2048 chunk!
        std::vector<int> mid(p16k.begin() + 2048, p16k.begin() + 14336);
        eng.forward_greedy(mid);
        std::vector<int> c_last(p16k.begin() + 14336, p16k.end());
        print_pb("T=2048 PREFILL CHUNK (past=14336)", eng.profile_batch(c_last, false));
    } else if (mode == "verify_dflash") {
        DFlash2Engine df;
        df.load(draft_dir, df_shader_path, eng);

        // Prompt 1: Direct code prompt (matches our Python AL=4.47 test!)
        // "<|im_start|>user\nWrite a fast C++ quicksort function and explain its time complexity.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n\n"
        std::vector<int> code_prompt = prompt_ids;
        code_prompt.push_back(248068); code_prompt.push_back(198); code_prompt.push_back(248069);
        code_prompt.push_back(198); code_prompt.push_back(198);

        if (std::getenv("Q4_DF_DIAG")) {
            printf("\n=== DETERMINISM DIAGNOSTIC ===\n");
            std::map<std::string, std::vector<float>> snapA;
            eng.reset_cache();
            auto rA = eng.forward_greedy(code_prompt, [&](const std::string& tag, const float* data, size_t n) {
                snapA[tag].assign(data, data + n);
            }, true);
            eng.reset_cache();
            auto rB = eng.forward_greedy(code_prompt, [&](const std::string& tag, const float* data, size_t n) {
                const auto& a = snapA[tag];
                double max_d = 0;
                for (size_t i = 0; i < n; ++i) max_d = std::max(max_d, std::fabs(double(a[i]) - double(data[i])));
                printf("  [runA vs runB] %-14s | max_diff=%.7f\n", tag.c_str(), max_d);
            }, true);
            printf("  prefill next_token: rA=%d (%.5f) vs rB=%d (%.5f)\n", rA.next_token, rA.max_logit, rB.next_token, rB.max_logit);
            return 0;
        }

        // 1. Run pure T=1 greedy for 128 tokens as ground truth
        printf("\n=== 1. PURE T=1 BASELINE (128 tokens on C++ code prompt) ===\n");
        eng.reset_cache();
        std::vector<int> base_toks;
        auto b0 = eng.forward_greedy(code_prompt);
        base_toks.push_back(b0.next_token);
        int cur = b0.next_token;
        double base_wall = 0.0, base_gpu = 0.0;
        for (int i = 1; i < 128; ++i) {
            auto r = eng.forward_greedy({cur});
            base_toks.push_back(r.next_token);
            cur = r.next_token;
            base_wall += r.wall_ms; base_gpu += r.gpu_ms;
        }
        printf("Pure T=1: 127 decode toks in %.1f ms wall (%.1f tok/s) / %.1f ms GPU (%.1f tok/s)\n",
               base_wall, 127000.0 / base_wall, base_gpu, 127000.0 / base_gpu);

        // 2. Run DFlash2 Speculative Decoding (128 tokens) and measure agreement with T=1.
        for (bool is_c : {false, true}) {
            printf("\n=== 2. NATIVE GPU DFLASH2 (128 tokens, is_causal=%s) ===\n", is_c ? "true" : "false");
            std::vector<int> spec_toks;
            auto st = df.generate_greedy(eng, code_prompt, 128, spec_toks, false, is_c);
            int exact = 0, first_diff = -1;
            for (int i = 0; i < (int)std::min(base_toks.size(), spec_toks.size()); ++i) {
                if (base_toks[i] == spec_toks[i]) exact++;
                else if (first_diff < 0) first_diff = i;
            }
            printf("T=1 COMPARISON: %d / %d tokens matched (first_diff=%d)\n", exact, (int)base_toks.size(), first_diff);
            if (first_diff >= 0) {
                printf("  Around diff %d: base=%d spec=%d\n", first_diff, base_toks[first_diff], spec_toks[first_diff]);
            }
            printf("Steps=%d | AL=%.2f / 8.0 | Wall=%.1f ms -> %.1f tok/s (%.2fx T=1)\n",
                   st.total_steps, st.avg_accept_len, st.total_wall_ms, st.tok_per_sec,
                   st.tok_per_sec / (127000.0 / base_wall));
            printf("Per-step GPU avg: draft=%.2f ms | verify=%.2f ms | rollback=%.2f ms | total=%.2f ms\n",
                   st.total_draft_gpu_ms / st.total_steps,
                   st.total_verify_gpu_ms / st.total_steps,
                   st.total_rollback_gpu_ms / st.total_steps,
                   (st.total_draft_gpu_ms + st.total_verify_gpu_ms + st.total_rollback_gpu_ms) / st.total_steps);
        }

        // 3. Also test 256 tokens on the original thinking prompt!
        printf("\n=== 3. NATIVE GPU DFLASH2 (256 tokens on original thinking prompt) ===\n");
        std::vector<int> think_toks;
        auto st2 = df.generate_greedy(eng, prompt_ids, 256, think_toks, false, false);
        printf("Steps=%d | AL=%.2f / 8.0 | Wall=%.1f ms -> %.1f tok/s\n",
               st2.total_steps, st2.avg_accept_len, st2.total_wall_ms, st2.tok_per_sec);
        printf("Per-step GPU avg: draft=%.2f ms | verify=%.2f ms | rollback=%.2f ms\n",
               st2.total_draft_gpu_ms / st2.total_steps,
               st2.total_verify_gpu_ms / st2.total_steps,
               st2.total_rollback_gpu_ms / st2.total_steps);
    } else if (mode == "generate" || mode == "stream" || mode == "agent") {
        DFlash2Engine df;
        if (use_dflash) df.load(draft_dir, df_shader_path, eng);
        SamplingParams sp{};
        auto generate = [&](const std::vector<int>& pids, double vision_ms = 0.0, const CacheRequest& request = {}) {
            if (max_tokens > max_seq || pids.empty() || pids.size() > size_t(max_seq - max_tokens))
                throw std::invalid_argument("Empty prompt or generation exceeds --max-seq");
            if (use_dflash) {
                std::vector<int> out;
                auto st = df.generate(eng, pids, max_tokens, out, sp, stop_on_eos, false, [](int tok) {
                    printf("TOK %d\n", tok);
                    fflush(stdout);
                }, mode == "agent", &g_cancel, request);
                if (mode == "agent") {
                    if (!g_cancel.load() || g_reason.load()==SIGURG) eng.persist_cache();
                    else if (g_reason.load()!=SIGUSR2) eng.discard_staging();
                    eng.report_store();
                    if (std::getenv("Q4_PERF_STATS")) {
                        printf("PERF1 %d %d %d %d %d %d %.3f %.3f %.3f %.3f %.3f %.3f\n",
                               st.prefill_tokens, st.total_steps, st.draft_proposed, st.draft_accepted,
                               st.lookup_proposed, st.lookup_accepted, st.prefill_gpu_ms,
                               st.total_draft_gpu_ms, st.total_verify_gpu_ms, st.total_rollback_gpu_ms,
                               vision_ms, st.ssd_restore_ms);
                    }
                    printf("DONE %d %.3f %.3f %.3f %.2f\n", st.cached_tokens, st.prefill_wall_ms,
                           st.total_wall_ms, st.avg_accept_len, phys_footprint_gb());
                    return;
                }
                fprintf(stderr, "[qwen4-turbo] prompt=%zu toks (TTFT=%.1f ms, %.1f tok/s) | gen=%d toks in %.1f ms -> %.1f tok/s (DFlash2 AL=%.2f, block=%.2f, draft=%.2fms, verify=%.2fms, rb=%.2fms) | mem=%.2f GB\n",
                        pids.size(), st.prefill_wall_ms, pids.size() * 1000.0 / st.prefill_wall_ms,
                        (int)out.size(), st.total_wall_ms, st.tok_per_sec, st.avg_accept_len,
                        st.total_steps ? double(st.total_verified) / st.total_steps : 0.0,
                        st.total_steps ? st.total_draft_gpu_ms / st.total_steps : 0.0,
                        st.total_steps ? st.total_verify_gpu_ms / st.total_steps : 0.0,
                        st.total_steps ? st.total_rollback_gpu_ms / st.total_steps : 0.0,
                        phys_footprint_gb());
            } else {
                eng.reset_cache();
                auto pre = eng.forward_greedy(pids);
                int cur = pre.next_token;
                printf("TOK %d\n", cur); fflush(stdout);
                int gen = 1;
                double dec_wall = 0.0, dec_gpu = 0.0;
                while (gen < max_tokens && !(stop_on_eos && (cur == eng.config().eos_token_id || cur == 248046))) {
                    auto r = eng.forward_greedy({cur});
                    cur = r.next_token;
                    dec_wall += r.wall_ms; dec_gpu += r.gpu_ms;
                    printf("TOK %d\n", cur); fflush(stdout);
                    gen++;
                }
                int dec_n = gen - 1;
                fprintf(stderr, "[qwen4-turbo] prompt=%zu toks (TTFT=%.1f ms, %.1f tok/s) | gen=%d toks in %.1f ms -> %.1f tok/s wall / %.1f tok/s GPU (T=1) | mem=%.2f GB\n",
                        pids.size(), pre.wall_ms, pids.size() * 1000.0 / pre.wall_ms,
                        gen, dec_wall, dec_wall ? dec_n * 1000.0 / dec_wall : 0., dec_gpu ? dec_n * 1000.0 / dec_gpu : 0., phys_footprint_gb());
            }
        };
        if (mode == "stream" || mode == "agent") {
            if (mode == "agent") {
                if (!use_dflash) throw std::invalid_argument("--agent requires DFlash2");
                std::signal(SIGUSR1, interrupt_generation);
                std::signal(SIGUSR2, interrupt_generation);
                std::signal(SIGURG, interrupt_generation);
                puts("READY");
            }
            std::string line;
            while (std::getline(std::cin, line)) @autoreleasepool {
                g_cancel.store(false, std::memory_order_relaxed);
                sp = SamplingParams{};
                bool stream_fatal = false;
                auto send_err = [&](const char* msg) {
                    std::string s = msg ? msg : "Request failed";
                    for (char& c : s) if (c == '\n' || c == '\r') c = ' ';
                    printf("ERR %s\n", s.c_str());
                    fflush(stdout);
                };
                try {
                    CacheRequest request;
                    std::istringstream input(line);
                    if (mode == "agent") {
                        std::string first;
                        if (!(input >> first)) continue;
                        if (first=="RECLAIM") {
                            int slot;
                            if (!(input >> slot) || !(input >> std::ws).eof() || !slot::is_text(slot))
                                throw std::invalid_argument("Invalid reclaim slot");
                            const bool ok = eng.reclaim_slot(slot);
                            eng.report_store();
                            printf("IDLE %.2f %d\n",phys_footprint_gb(),int(ok));
                            fflush(stdout);
                            continue;
                        }
                        if (first=="PACK" || first=="TRIM" || first=="FLUSH" ||
                            first=="IDLESAVE" || first=="SAVE" || first=="DROP") {
                            // DROP is for urgent pressure. FLUSH only drains the queue.
                            const int spacing=(first=="FLUSH" || first=="DROP") ? 0 : first=="SAVE" ? 1 : -1;
                            bool ok=eng.maintenance(first=="TRIM" || first=="DROP", spacing);
                            if (first=="PACK" && ok) eng.pack_idle();
                            printf("IDLE %.2f %d\n",phys_footprint_gb(),int(ok));
                            fflush(stdout);
                            continue;
                        }
                        request.transient = first == "TRANSIENT";
                        if (request.transient && !(input >> first))
                            throw std::invalid_argument("Missing transient request");
                        auto& original = request.original_length;
                        if (first == "BASE" && (!(input >> original >> first) || original <= 0 || original >= max_seq))
                            throw std::invalid_argument("Invalid original prompt length");
                        auto& boundary = request.boundary;
                        if (first == "ANCHOR" && (!(input >> boundary >> first) || boundary <= 0 || boundary >= max_seq))
                            throw std::invalid_argument("Invalid prompt boundary");
                        if (first == "R") {
                            if (!(input >> request.reserved_slot >> first) || first != "S" ||
                                !slot::is_text(request.reserved_slot))
                                throw std::invalid_argument("Invalid slot request");
                        }
                        if (first == "S") {
                            std::string seed_tok;
                            if (!(input >> max_tokens >> stop_on_eos >> sp.temperature >> sp.top_p >> sp.top_k >> seed_tok))
                                throw std::invalid_argument("Expected sampling params");
                            if (seed_tok == "-1" || seed_tok == "none") {
                                sp.has_seed = false;
                                sp.seed = 0;
                            } else {
                                if (seed_tok.empty() || seed_tok[0] == '-')
                                    throw std::invalid_argument("Invalid seed");
                                size_t pos = 0;
                                sp.seed = std::stoull(seed_tok, &pos, 10);
                                if (pos != seed_tok.size())
                                    throw std::invalid_argument("Invalid seed");
                                sp.has_seed = true;
                            }
                        } else {
                            max_tokens = std::stoi(first);
                            if (!(input >> stop_on_eos))
                                throw std::invalid_argument("Expected limit and EOS flag");
                        }
                    }
                    std::vector<int> ids;
                    // The local server sends an int32 frame after a short ASCII
                    // header. Preserve the line-oriented mode for diagnostics.
                    std::vector<VisionImageInput> images;
                    if (mode == "agent" && (input >> std::ws).peek() == '@') {
                        static_assert(sizeof(int) == 4);
                        input.get();
                        int count;
                        if (!(input >> count) || count < 1 || count > max_seq || !input.eof()) {
                            stream_fatal = true;
                            throw std::invalid_argument("Bad binary frame length");
                        }
                        ids.resize(count);
                        if (!std::cin.read(reinterpret_cast<char*>(ids.data()), ids.size()*sizeof(int))) {
                            stream_fatal = true;
                            throw std::invalid_argument("Truncated binary frame");
                        }
                        try {
                            images = load_vision_bundle(std::cin);
                        } catch (...) {
                            stream_fatal = true;
                            throw;
                        }
                    } else {
                        int token;
                        while (input >> token) ids.push_back(token);
                        if (!input.eof()) throw std::invalid_argument("Malformed token list");
                    }
                    id busy = [[NSProcessInfo processInfo]
                        beginActivityWithOptions:NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical
                        reason:@"Local Metal inference"];
                    try {
                        double vision_ms = 0.0;
                        if (mode == "agent") {
                            auto vt0 = std::chrono::steady_clock::now();
                            eng.set_images(ids,images,model_dir,root+"/shaders/vision.metal");
                            if (!images.empty()) {
                                vision_ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - vt0).count();
                            }
                        }
                        generate(ids, vision_ms, request);
                    } catch (...) {
                        [[NSProcessInfo processInfo] endActivity:busy];
                        throw;
                    }
                    [[NSProcessInfo processInfo] endActivity:busy];
                    if (mode == "stream") puts("DONE");
                } catch (const std::exception& e) {
                    if (mode != "agent" || stream_fatal) throw;
                    send_err(e.what());
                }
            }
        } else {
            generate(tokens_file.empty() ? prompt_ids : load_token_ids(tokens_file));
        }
    } else if (mode == "bench_omlx") {
        DFlash2Engine df;
        df.load(draft_dir, df_shader_path, eng);
        // Warmup Metal pipelines & GPU clocks before timing
        { std::vector<int> wout; df.generate_greedy(eng, prompt_ids, 16, wout, false, false); }
        printf("\n==========================================================================================\n");
        printf("  QWEN4-TURBO FULL BENCHMARK (tg=%d, phys_footprint=%.2f GB)\n", max_tokens, phys_footprint_gb());
        printf("==========================================================================================\n");
        for (const auto& bf : bench_files) {
            auto pids = load_token_ids(bf);
            int pp = (int)pids.size();
            if (!spec_only) {
                // 1. Pure T=1
                eng.reset_cache();
                auto pre = eng.forward_greedy(pids);
                int cur = pre.next_token;
                double t1_wall = 0.0, t1_gpu = 0.0;
                for (int k = 1; k < max_tokens; ++k) {
                    auto r = eng.forward_greedy({cur});
                    cur = r.next_token;
                    t1_wall += r.wall_ms; t1_gpu += r.gpu_ms;
                }
                double t1_tps = (max_tokens - 1) * 1000.0 / t1_wall;
                double t1_gpu_tps = (max_tokens - 1) * 1000.0 / t1_gpu;
                double pp_tps = pp * 1000.0 / pre.wall_ms;
                double t1_e2e = (pre.wall_ms + t1_wall) / 1000.0;
                printf("\n[pp=%5d, tg=%d] PURE T=1:\n", pp, max_tokens);
                printf("  TTFT=%7.1f ms (%7.1f tok/s) | Gen=%6.1f tok/s Wall (%6.1f GPU) | TPOT=%.2f ms | E2E=%.3fs | Footprint=%.2f GB\n",
                       pre.wall_ms, pp_tps, t1_tps, t1_gpu_tps, t1_wall / (max_tokens - 1), t1_e2e, phys_footprint_gb());
            }

            // 2. Native GPU DFlash2
            std::vector<int> out;
            auto st = df.generate_greedy(eng, pids, max_tokens, out, false, false);
            double df_e2e = (st.prefill_wall_ms + st.total_wall_ms) / 1000.0;
            printf("[pp=%5d, tg=%d] NATIVE GPU DFLASH2:\n", pp, max_tokens);
            printf("  TTFT=%7.1f ms (%7.1f tok/s) | Gen=%6.1f tok/s Wall (AL=%.2f, block=%.2f) | TPOT=%.2f ms | E2E=%.3fs | Footprint=%.2f GB\n",
                   st.prefill_wall_ms, pp * 1000.0 / st.prefill_wall_ms, st.tok_per_sec, st.avg_accept_len,
                   double(st.total_verified) / st.total_steps, st.total_wall_ms / st.total_generated, df_e2e, phys_footprint_gb());
            printf("  Step GPU breakdown (%d steps): draft=%.2f ms | verify=%.2f ms | rollback=%.2f ms | total=%.2f ms\n",
                   st.total_steps, st.total_draft_gpu_ms / st.total_steps,
                   st.total_verify_gpu_ms / st.total_steps, st.total_rollback_gpu_ms / st.total_steps,
                   (st.total_draft_gpu_ms + st.total_verify_gpu_ms + st.total_rollback_gpu_ms) / st.total_steps);
        }
    }
    if (activity) [[NSProcessInfo processInfo] endActivity:activity];
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "[qwen4-turbo] %s\n", e.what());
    return 1;
}
