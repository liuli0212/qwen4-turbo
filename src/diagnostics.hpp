#pragma once

#include "dflash2.hpp"
#include <string>
#include <vector>

namespace q4t {

double phys_footprint_gb();
const std::vector<int>& default_prompt_ids();
std::vector<int> load_token_ids(const std::string& path);

int verify(Qwen4Engine& eng, const std::string& ref_dir);
void profile_decode(Qwen4Engine& eng);
void benchmark(Qwen4Engine& eng, int max_seq);
void profile_batch(Qwen4Engine& eng, const std::string& root);
void verify_dflash(Qwen4Engine& eng, DFlash2Engine& df);
void benchmark_files(Qwen4Engine& eng, DFlash2Engine& df,
                     const std::vector<std::string>& bench_files, int max_tokens, bool spec_only);

} // namespace q4t
