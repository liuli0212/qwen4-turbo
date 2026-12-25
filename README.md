# Qwen4 Turbo

A native **Apple Silicon Metal** inference engine and local OpenAI-compatible HTTP server for **Qwen4-35B-A3B** (with **DFlash2** speculative decoding, **ToolDraft** history lookup, multi-slot cooperative scheduling, and persistent **SSD KV cache**).

面向 **Apple Silicon** 的原生 **Metal** Qwen4-35B-A3B 推理引擎与本机 OpenAI 兼容服务，内置 **DFlash2** 投机采样、工具调用历史草稿查表、多槽位协同调度及 **SSD KV 磁盘缓存恢复**。

---

## Features / 核心特性

- **Native Metal Engine (`src/`, `shaders/`)**
  - Custom C++20 / Objective-C++ runtime and Metal compute shaders (`qwen4.metal`, `dflash2.metal`, `vision.metal`) with zero Python/MLX dependency in the hot GPU loop.
  - Supports Q6 quantized weights, Gated DeltaNet + sparse attention (QSA), PLE embeddings, and inline vision encoding (PNG / JPEG / WebP base64).
- **Speculative Decoding & Tool Lookup (`src/speculative.cpp`, `src/dflash2.mm`, `src/tool_draft.hpp`)**
  - `speculative.cpp` coordinates draft proposals, target verification and cache commits. `sampling.hpp` handles greedy and sampled acceptance.
  - `dflash2.mm` shares one Metal dispatch sequence between inference and profiling. `draft_window.hpp` tracks which context rows each slot can reuse after a rewind.
  - Greedy tool-call suffix lookup (`ToolDraft`) accelerates repeated/continued tool-call patterns with full target-model verification.
- **Cooperative Scheduling & Multi-Slot KV Cache (`runtime.py`, `request_policy.py`)**
  - Preemptible chunked prefill & decode scheduling across up to 16 concurrent admissions and 3 equal KV slots. Each supports up to 524,288 tokens including the output budget. KV pages grow on demand and conversations stay in their slot as they grow.
  - Request priority (`foreground` / `normal` / `background`), read-only cache policies for background tasks (compression, titles, memory/review), and branch boundary protection.
- **Incremental SSD KV & State Persistence (`src/page_store.hpp`, `src/cold_kv.hpp`)**
  - Stores verified v8 (`QGP5`) KV pages, `ImageSpan` metadata, and DeltaNet/model state snapshots incrementally on disk (`~/.cache/qwen4-turbo/pages/`), with hash/prefix verification, atomic index updates, and automatic stale/capacity eviction across both text and multimodal sessions.
- **Local OpenAI-Compatible API & Monitoring (`agent_api.py`, `status.py`, `monitor.html`)**
  - Loopback-only (`127.0.0.1:8317`) `/v1/chat/completions`, `/v1/models`, `/v1/metrics`, `/v1/cache/{save,flush,trim,unload}`, and `/health`.
  - Streaming SSE, JSON-Schema-validated tool calls, reasoning effort control (`none` / `low` / `high` / `xhigh` / `auto`), daily JSONL inference logs (`inference_log.py`), and macOS SMART SSD write telemetry (`src/ssd_health.c`).

---

## Requirements / 运行环境与依赖

- **Hardware / OS**: Apple Silicon Mac (macOS; long simultaneous conversations benefit from 96–128 GiB of unified memory. Three fully allocated 512K slots use about 30.94 GiB for KV pages plus one shared set of IK rings (10.01 MiB with the default chunk size), in addition to weights, snapshots and scratch buffers)
- **Toolchain**: Xcode Command Line Tools (`clang++`, `clang`, `make`, `Foundation`, `Metal`, `IOKit`, `CoreFoundation`)
- **Python**: Python 3.11 recommended (tested with `tokenizers==0.22.2`, see `requirements.txt`)

### Model Weights / 模型准备

Model weights and tokenizers are **not** included in this repository. By default, tools look under `~/.omlx/models/` (overridable via CLI flags or environment variables):

- **Target model (`Q4_MODEL_DIR`)**: `~/.omlx/models/mlx-community/Qwen4-35B-A3B-oQ6e-mtp`
- **Draft model (`Q4_DRAFT_DIR`)**: `~/.omlx/models/RadixArk/Qwen4-35B-A3B-Dflash2`

> **Note**: `agent_api.py` loads `encoding_qwen4.py` and `tokenizer-compat/tokenizer.json` (falling back to `tokenizer.json`) from `Q4_MODEL_DIR`, and verifies the SHA-256 checksum of `encoding_qwen4.py` before execution.

---

## Build / 如何编译

Requires macOS on Apple Silicon with Xcode Command Line Tools (`xcode-select --install`). From the repository root:

在 Apple Silicon Mac 上安装 Xcode 命令行工具（`xcode-select --install`）后，在仓库根目录执行：

```bash
make
```

This compiles two native binaries (both must remain alongside the `shaders/` directory at runtime):
- `qwen4_turbo` — C++20 / Objective-C++ Metal inference engine (`-O3`, links `Foundation` and `Metal`)
- `ssd_health` — IOKit SMART SSD telemetry helper (`src/ssd_health.c`)

To clean and rebuild / 清理并重编：

```bash
make clean && make
```

Install Python runtime dependencies for the HTTP API server, CLI wrapper, and monitoring tools:

安装 HTTP 服务、CLI 包装与监控脚本所需的 Python 依赖（Python 3.11+）：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## How to Run / 如何运行

### 1. Standalone CLI (`qwen4_cli.py` / `./qwen4_turbo`)

Single prompt or interactive resident mode in the terminal (keeps weights loaded across lines; `/exit` or `Ctrl-D` to quit):

终端单次推理或常驻交互模式（`-i` 常驻加载权重，逐行独立请求，不保留多轮历史）：

```bash
# Single prompt
python3 qwen4_cli.py "Implement binary search in Python"

# Interactive resident mode
python3 qwen4_cli.py -i --max-tokens 1024

# Custom model/draft paths or pure target-only decoding (disable DFlash2)
python3 qwen4_cli.py --model /path/to/model --draft /path/to/dflash2 --no-dflash "Hello"

# Native binary diagnostic modes (requires local weights; --verify requires tests/ref_data)
./qwen4_turbo --verify
./qwen4_turbo --bench
```

### 2. Local OpenAI-Compatible API Server (`agent_api.py`)

**Local privacy & SSD protection / 本机隐私与 SSD 写保护** — SSD KV persistence is **disabled by default** (`Q4_PERSIST=0`) to protect SSD endurance during tests and ad-hoc runs. Pass `--persist` to `agent_api.py` (or set `Q4_PERSIST=1`) when starting a production service that should persist KV cache pages, `ImageSpan` metadata (8-byte raw image SHA-256 prefix, token position, and vision grid dimensions — **no raw image pixels**), prompt token IDs, and recurrent model state under `~/.cache/qwen4-turbo/pages/` without separate encryption. Keep this directory private and outside synced folders. Direct `qwen4_turbo` runs likewise require `--persist` (or `Q4_PERSIST=1`) together with `Q4_CACHE_DIR` before opening the SSD store. Existing cache files and separate performance logs remain on disk; diagnostic logs and write ledgers never record raw image bytes or base64 payloads.

为保护测试及临时运行时的 SSD 寿命，磁盘 KV 持久化**默认关闭**（`Q4_PERSIST=0`）。线上常驻服务需显式传入 `agent_api.py --persist` 或设置 `Q4_PERSIST=1` 才会启用持久化；开启后，长文本及多模态请求会把可还原对话的 token ID、`ImageSpan` 元数据（原图 SHA-256 前 8 字节指纹、token 位置与网格尺寸，**不含原图像素**）、KV cache 页和递归模型状态保存到本机私有目录 `~/.cache/qwen4-turbo/pages/`，缓存文件未单独加密。直接运行 `qwen4_turbo` 同样需要同时提供 `--persist`（或 `Q4_PERSIST=1`）与 `Q4_CACHE_DIR` 才会打开磁盘缓存。请勿分享或同步缓存目录；诊断日志与写量账本绝不写入原图字节或 base64 内容。详见 [HERMES.md](HERMES.md)。

1. Create a private bearer key on first use. If the key already exists, reuse it. The server requires at least 32 characters.

```bash
export Q4_API_KEY_FILE="${Q4_API_KEY_FILE:-$HOME/.hermes/qwen-turbo.key}"
python3 - <<'PYKEY'
import os, secrets
from pathlib import Path

key = Path(os.environ["Q4_API_KEY_FILE"]).expanduser()
key.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
try:
    fd = os.open(key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
except FileExistsError:
    print("Keeping existing key file. Check that only you can read it.")
else:
    with os.fdopen(fd, "w") as f:
        print(secrets.token_hex(32), file=f)
PYKEY
```

2. Start the loopback server (binds strictly to `127.0.0.1:8317` by default; loads weights lazily on the first inference request):

```bash
# Optional: override model paths if not stored under ~/.omlx/models/
export Q4_MODEL_DIR="$HOME/.omlx/models/mlx-community/Qwen4-35B-A3B-oQ6e-mtp"
export Q4_DRAFT_DIR="$HOME/.omlx/models/RadixArk/Qwen4-35B-A3B-Dflash2"

# RAM-only by default (SSD writes disabled); pass --persist or Q4_PERSIST=1 for production SSD caching
python3 agent_api.py --persist
```

3. Verify & call the API / 验证与调用：

```bash
# Health check (no auth required)
curl -sS http://127.0.0.1:8317/health

# List models / Chat completion
KEY="$(cat "${Q4_API_KEY_FILE:-$HOME/.hermes/qwen-turbo.key}")"
curl -sS -H "Authorization: Bearer $KEY" http://127.0.0.1:8317/v1/models
curl -sS -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  http://127.0.0.1:8317/v1/chat/completions \
  -d '{
    "model": "Qwen4-35B-A3B-oQ6e-mtp",
    "messages": [{"role": "user", "content": "Say OK."}],
    "temperature": 0,
    "reasoning_effort": "none"
  }'
```

For notes on an existing Hermes CLI and LaunchAgent setup, request routing (`q4_task`, `q4_priority`, `q4_persist`), and API limits, see [HERMES.md](HERMES.md).

### 3. Status & Performance Telemetry (`status.py`)

```bash
python3 status.py              # Current runtime & SSD write snapshot / 当前服务与写入状态
python3 status.py --watch      # Live terminal refresh / 终端实时刷新
python3 status.py --dashboard  # Local web dashboard (monitor.html) / 打开本机监控面板
python3 status.py --last 10    # Last 10 requests from JSONL logs / 最近 10 次请求明细
python3 status.py --perf 24    # 24h performance summary / 最近 24 小时性能汇总
```

Maintenance commands (when persistent disk cache is enabled):

```bash
python3 status.py --save       # Persist eligible branches immediately
python3 status.py --flush      # Wait for queued background writes
python3 status.py --trim       # Trim idle RAM KV cache while keeping weights
python3 status.py --unload     # Unload model weights from memory
```

---

## Typical Benchmarks & Resource Footprint / 典型数据与性能参考

All numbers below are measured locally on **Apple M4 Max (128 GiB Unified Memory)** with `Qwen4-35B-A3B-oQ6e-mtp` + `DFlash2` (`temperature=0`, `thinking=off`; full conditions and caveats in [HERMES_RESULTS.md](HERMES_RESULTS.md) and [OPTIMIZATION.md](OPTIMIZATION.md)). Actual speed varies with chip tier, memory bandwidth, prompt compressibility, and reasoning length.

以下为本机 **Apple M4 Max（128 GiB 统一内存）** 在 `Qwen4-35B-A3B-oQ6e-mtp` + `DFlash2`（`temperature=0`、关闭思考）下的实测典型值；完整测试口径与边界条件见 [HERMES_RESULTS.md](HERMES_RESULTS.md) 与 [OPTIMIZATION.md](OPTIMIZATION.md)。实际表现会随芯片带宽、文本可预测性和思考长度变化。

### 1. Short/Medium Single-Request Code Generation (`512` generated tokens)

| Input Context | Prefill Speed (incl. TTFT) | Decode Speed (Median) | TTFT | End-to-End |
|---:|---:|---:|---:|---:|
| `1,024` tokens | `~1,631 tok/s` | `156.2 tok/s` (`153.1–157.2`) | `628 ms` | `3.900 s` |
| `4,096` tokens | `~1,775 tok/s` | `154.9 tok/s` (`124.9–170.0`) | `2,307 ms` | `5.605 s` |
| `16,384` tokens | `~1,734 tok/s` | `186.8 tok/s` (`185.9–188.4`) | `9,450 ms` | `12.185 s` |

> In sustained multi-turn / long-context active prefill (`prefill_tokens / prefill_active_ms`, excluding DFlash2 init), typical prompt processing reaches **`~1,740–1,950 tok/s`** from `1K` to `128K` context (`./qwen4_turbo --bench` also reports raw engine prefill at `1K / 4K / 16K`).

### 2. Decode Throughput at `~208K` Context (`384` generated tokens, full KV hit)

| Task Type | Decode Speed (`tok/s`) |
|---|---:|
| JSON task list | `203.33` |
| Python & tests | `198.63` |
| Chinese ops report | `106.96` |
| Chinese prose | `86.19` |

> Target-only `T=1` greedy reference decode (without DFlash2, short 22-token prompt): `~98.7 tok/s` wall (`~101.0 tok/s` GPU).

### 3. Long-Context Prefill, Incremental Growth, Replay & 512K SSD Recovery

End-to-end HTTP streaming timing (`bench/long_context.py`, memory-only comparison):

| Stage / Operation | Context / New Tokens | Effective Rate | End-to-End Time |
|---|---:|---:|---:|
| Cold prefill (`grow128`, +16 tok) | `130,624` new tokens | `~1,948 tok/s` | `67.069 s` |
| Incremental grow to 256K (+16 tok) | `+131,072` tokens (`-> 261,696`) | `~1,832 tok/s` | `71.562 s` |
| Incremental grow to 512K (+16 tok) | `+262,144` tokens (`-> 523,840`) | `~1,670 tok/s` | `156.981 s` |
| Exact KV replay (`128K` / `256K` / `512K`) | up to `523,840` cached | — | `0.037 s` / `0.048 s` / `0.073 s` |
| Follow-up generation (`128` tok after `512K`) | `523,843` cached | — | `0.517 s` (`0.122 s` first visible text) |

Cross-process v7 SSD checkpoint persistence (`524,224` tokens, synthetic transcript):
- **Cold 512K prefill** (0 -> `524,224` tokens, with background SSD save): `351.56 s` TTFT (`~1,491 tok/s` average across the full 512K span)
- **Cold restart & restore from SSD** (including loading model weights, `524,223 / 524,224` tokens reused): `8.28 s` TTFT (~42× faster than recompute)

### 4. Tool Calling, Concurrency & Resource Usage

- **Sequential tool calling (`bench/agent_turns.py`, 11 turns)**: `6.096 s` total (`3.648 s` for turns 2–11, greedy lookup + DFlash2).
- **Multi-client concurrency**: 6 concurrent clients × 48 mixed SSE/JSON short requests passed (`median 348–395 ms`, `P95 867–879 ms`); a short interactive request inserted 100 ms into a long decode stream reached first visible token in `~97 ms`.
- **Typical memory footprint**: `~31–35 GiB` with model weights loaded and standard sessions; `~43.6–44.5 GiB` when holding a full `512K` context.
- **Typical v7 SSD checkpoint size**: `~11.9–12.6 GiB` for a full `512K` snapshot (incremental writes afterwards store only newly added 1,024-token pages + latest state).

### 5. Vision Encoding & Multimodal TTFT (`1179×2556` Phone Screenshot, Fresh Uncached Image)

The current grid fits whole 32×32 tiles within the pixel cap. With default settings this screenshot uses 987 visual tokens at high detail, 253 at medium and 84 at low. The timings below were measured before strict grid rounding.

| `image_url.detail` | Target Pixels | Visual Tokens | ViT Encode | LLM Prefill | End-to-End Client TTFT |
|---|---:|---:|---:|---:|---:|
| `high` / `auto` (default) | `1,048,576` | `1,034` (`1,081` total) | `468.6 ms` | `550.4 ms` | `1,113.2 ms` |
| `medium` | `262,144` | `264` (`311` total) | `92.6 ms` | `207.3 ms` | `320.4 ms` |
| `low` | `98,304` | `84` (`129` total) | `41.3 ms` | `129.2 ms` | `178.1 ms` |

> Same-image follow-up turns hit the KV / vision cache (`0.1 ms` vision encode, `~120–173 ms` TTFT). Pass `"detail": "low" | "medium" | "high" | "auto"` on OpenAI `image_url` / `input_image` parts to choose the resolution tier per image.

---

## Key Environment Variables / 常用环境变量

| Variable | Default | Description / 说明 |
|---|---|---|
| `Q4_MODEL_DIR` | `~/.omlx/models/mlx-community/Qwen4-35B-A3B-oQ6e-mtp` | Target model directory / 主模型目录 |
| `Q4_DRAFT_DIR` | `~/.omlx/models/RadixArk/Qwen4-35B-A3B-Dflash2` | DFlash2 draft model directory / 草稿模型目录 |
| `Q4_PORT` | `8317` | Loopback HTTP port / 本机 HTTP 端口 |
| `Q4_API_KEY_FILE` | `~/.hermes/qwen-turbo.key` | Bearer key file path / Bearer 密钥文件路径 |
| `Q4_DEFAULT_MAX_TOKENS` | `32768` | Default `max_tokens` reservation / 默认输出预留长度 |
| `Q4_TEMPERATURE` | `0.6` | Sampling temperature, 0–2. Zero selects greedy decoding / 采样温度，0 为贪心解码 |
| `Q4_TOP_P` | `0.95` | Nucleus threshold in (0, 1] / 累计概率阈值，1 关闭 |
| `Q4_TOP_K` | `20` | Candidate count, 0–248320 / 候选数，0 关闭 |
| `Q4_AUTO_EFFORT` | `0` | Enable automatic reasoning effort (`1` to enable) / 自动思考档位 |
| `Q4_PERSIST` | `0` | Enable v8 SSD KV persistence (`1` or `--persist` to enable) / 磁盘缓存开关（默认关闭，需显式开启） |
| `Q4_CACHE_MIN` | `16384` | API checkpoint threshold in tokens. Shorter idle sessions can be reclaimed even in RAM-only mode. Standalone native `--persist` retains its 256-token default. / 服务落盘门槛，关闭磁盘缓存时仍用于回收短会话 |
| `Q4_SLOT_IDLE_SECONDS` | `1800` | Check parked slots for eviction after this many idle seconds, 0 disables / 单会话闲置回收秒数，0 关闭 |
| `Q4_CACHE_DIR` | `~/.cache/qwen4-turbo/pages` | SSD KV page store directory / 磁盘缓存目录 |
| `Q4_CACHE_MAX_GB` | `32` | Shared SSD cache budget across versions (1–512 GiB) / 各版本共用的磁盘缓存预算 |
| `Q4_CACHE_GC_SECONDS` | `600` | API background scan interval, 0 disables the timer / 后台扫描间隔秒数，0 仅关闭定时扫描 |
| `Q4_CACHE_STALE_DAYS` | `7` | Expire idle directories, 0 disables age-based cleanup / 整目录过期天数，0 仅关闭过期清理 |
| `Q4_PRELOAD_VISION` | `0` | Eagerly load vision tower weights at engine startup (`1` to avoid cold first-image latency) / 启动时预加载视觉塔权重 |
| `Q4_VISION_LOW_PIXELS` | `98304` | Pixel budget for `image_url.detail="low"` / `detail="low"` 像素上限 |
| `Q4_VISION_MEDIUM_PIXELS` | `262144` | Pixel budget for `image_url.detail="medium"` / `detail="medium"` 像素上限 |
| `Q4_VISION_MAX_PIXELS` | `1048576` | Pixel budget for `image_url.detail="high"` (and default `auto`) / `detail="high"` 及默认像素上限 |
| `Q4_VISION_DEFAULT_PIXELS` | `Q4_VISION_MAX_PIXELS` | Override default pixel budget when `detail` is `"auto"` or omitted / 未指定 `detail` 时的默认像素上限 |
| `Q4_PERF_DIR` | `~/.local/state/qwen4-turbo/performance` | Daily inference JSONL log directory / 推理日志目录 |

The API reads sampling defaults at startup. Each request can override `temperature`, `top_p`, and `top_k` independently. Omitted or null fields inherit the server defaults. See `/v1/metrics` → `policy` for configured values and the inference JSONL for effective values. Sampling retains DFlash2 verification. Tool history lookup runs only with greedy decoding. The Python scheduler owns the worker pipe. OPEN sends the prompt once, STEP advances one prefill chunk or one verified decode block, and CLOSE releases a session while retaining reusable KV. Seeded sampling keeps its RNG state across switches. When the queue is empty and the model is loaded, the scheduler sends MAINTAIN AUTO every ten seconds. The engine checks memory pressure and idle time and reports when Python should unload the model. SSD garbage collection runs independently. The private protocol requires matching Python and native builds. A worker failure terminates open sessions without replaying output. Unopened requests can proceed on the next worker.

The writer checks its own cache on commit. Global GC scans at open, when writes may exceed the last measured headroom, and on the API timer even with the model unloaded. It expires stale directories first and reclaims unreferenced files and least recently used idle checkpoints under pressure. Locked directories count toward the budget but are protected from external GC, so usage can temporarily exceed the target. Inspect `SSD_GC` on stderr for actual deletions and remaining excess. Preview with the same root and budget as the service (example for 64 GiB).

```bash
Q4_CACHE_DIR="$HOME/.cache/qwen4-turbo/pages" Q4_CACHE_MAX_GB=64 ./qwen4_turbo --cache-gc-dry-run
```

See [HERMES.md](HERMES.md) and [OPTIMIZATION.md](OPTIMIZATION.md) for additional tuning flags (`Q4_CHUNK`, `Q4_BUDGET`, `Q4_DRAFT_VOCAB`, `Q4_ADAPTIVE`, `Q4_IDLE_INT8`, cache/idle timers).

---

## Tests & Benchmarks / 测试与基准

Unit tests without loading model weights:

```bash
clang++ -std=c++20 tests/agent_protocol.cpp src/agent_protocol.cpp -o /tmp/q4-protocol && /tmp/q4-protocol
clang++ -std=c++20 tests/slot_policy.cpp -o /tmp/q4-slot-policy && /tmp/q4-slot-policy
clang++ -std=c++20 tests/speculative.cpp -o /tmp/q4-speculative && /tmp/q4-speculative
clang++ -std=c++20 tests/tool_draft.cpp -o /tmp/q4-tool-draft && /tmp/q4-tool-draft
clang++ -std=c++20 tests/page_store_lru.cpp -o /tmp/q4-page-store-lru && /tmp/q4-page-store-lru
clang++ -std=c++20 tests/stage_lease.cpp -o /tmp/q4-stage-lease && /tmp/q4-stage-lease

make qwen4_turbo
python3 tests/cache_gc.py
python3 tests/cache_gc_timer.py
Q4_PERF_DIR=/tmp/q4-test-perf python3 tests/inference_log_test.py
python3 tests/schema_cache.py
python3 tests/decode_metrics.py
python3 tests/idle_policy.py
python3 tests/write_monitor_test.py
python3 tests/ssd_guard_test.py
```

Additional prerequisites for integration tests

- `python3 tests/protocol_extended.py` uses the target model’s encoder and tokenizer. It can validate the installed tokenizer API without loading weights.
- `tests/policy_unit.py` also imports `openai` and Hermes Agent modules. Run it with the Python interpreter in the Hermes Agent checkout’s own `venv` (for example, `~/.hermes/hermes-agent/venv/bin/python tests/policy_unit.py`).
- `tests/dump_ref.py` requires `mlx` and a compatible `mlx_vlm` with the Qwen4 and DFlash2 modules.

Engine, Metal, and live API tests (requires local weights / running server):

- **SSD write protection**: Tests skip or disable SSD KV writes by default. Pass `--ssd` (or `--allow-ssd`, or set `Q4_TEST_SSD=1`) to run SSD persistence tests (`tests/page_store.py`, `tests/ik_tail.py`, `tests/balanced_cache.py`, `tests/kv_boundary.py`, `tests/prefix_checkpoint.py`, `tests/idle_api.py`, `tests/slot_memory.py`, `tests/slot_idle_api.py`, `tests/review_cache.py`, `tests/review_policy_live.py`, `tests/policy_live.py`, `tests/stable_resume.py`, `tests/branch_protection.py`, `tests/unified_vision_kv.py`, and the SSD restart check in `tests/test_agent.py --metal --ssd`).
- `tests/slot_memory.py --ssd` and `tests/slot_idle_api.py --ssd` use temporary SSD caches. The latter starts a private HTTP server and uses a five-second slot timeout.
- `tests/metal_smoke.py`, `tests/test_agent.py --metal`, `tests/page_store.py`, `tests/balanced_cache.py`, `tests/review_cache.py`, `tests/secondary_320k.py`
- `tests/api_regression.py`, `tests/policy_live.py`, `tests/review_api.py`, `tests/retry_api.py`, `tests/scheduler.py`
- Reference tensor dump & verify: `python3 tests/dump_ref.py && ./qwen4_turbo --verify`

---

## Documentation / 详细文档

- [HERMES.md](HERMES.md) — Hermes CLI/gateway integration, request policy, cache rules, API limits, and monitoring
- [OPTIMIZATION.md](OPTIMIZATION.md) — Metal kernel, speculative decoding, and prefill/decode optimization notes
- [HERMES_RESULTS.md](HERMES_RESULTS.md) — Local verification runs, long-context & concurrency benchmarks
- [HERMES_RESULTS_20261218.md](HERMES_RESULTS_20261218.md) — Earlier Dec 18 baseline evaluation records

---

## License

Released under the [MIT License](LICENSE). The benchmark prompts include tokenized MLX-VLM source code. See [third-party notices](THIRD_PARTY_NOTICES.md).
