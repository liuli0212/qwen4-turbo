# Qwen4 Turbo 接入 Hermes

> 以下记录了一台已配置好的 Mac。`hermes-turbo`、`qwen-turbo-status`、`custom:qwen_turbo` 和 LaunchAgent 均为本机配置，仓库没有提供这些启动脚本、提供商注册或服务安装程序。首次运行请按 [README](README.md) 启动 `python3 agent_api.py`，监控命令可用 `python3 status.py` 加相同参数。

这台 Mac 上运行的本地模型是 Qwen4-35B-A3B-oQ6e-mtp 标准版，使用 DFlash2 和 Metal。Hermes 已注册提供商 `custom:qwen_turbo`。专用命令只影响当前会话，普通 `hermes` 与现有聊天网关继续使用原设置。

[查看本机验收结果与历史 oMLX 对照](HERMES_RESULTS.md)

## 使用

```bash
hermes-turbo
hermes-turbo -Q -q '请解释当前项目的构建方式'
hermes-turbo --resume SESSION_ID
```

启动命令默认使用高强度思考。直接指定提供商时可以使用下面的命令。

```bash
hermes chat --provider custom:qwen_turbo -m Qwen4-35B-A3B-oQ6e-mtp --reasoning none
```

如果要从其他本机客户端接入，使用 `http://127.0.0.1:8317/v1`，读取 `~/.hermes/qwen-turbo.key` 作为 Bearer 密钥。请勿将密钥复制到聊天或代码仓库。

## 自动思考、优先级和缓存

全局 Hermes 模型配置保持原样。单个聊天可在对应平台的 `channel_overrides` 中单独指定 `custom:qwen_turbo`。

- `hermes-turbo` 默认传入 `--reasoning medium`。可用 `--reasoning none` 直答、`--reasoning low` 轻量思考、`--reasoning high` 或 `--reasoning xhigh` 深度思考。默认关闭自动切档（`Q4_AUTO_EFFORT=0`），`medium` 固定映射为 `high` 以避免多轮对话切换思维强度导致 KV Cache 前缀失效；未指定思考选项时仍默认关闭。如需按轮自动切档，可显式传 `auto` 或设置服务环境变量 `Q4_AUTO_EFFORT=1`。
- 自动策略根据本轮用户文本的关键词和长度、任务类型及强制工具选择判断。简单查询、读取文件、指定工具、摘要通常直答，普通代码走 low，复杂调试和长问题走 high。它是启发式规则。工具返回的内容不参与关键词判断。自动模式的对话与复查在展开图片后的实际上下文达到 16,384 token 后统一保持 high 模板（覆盖纯文本与图文请求），直答时预填结束思考标记，原本判为 low 的请求提升到 high。此举保留模型开头的思考指令，降低长会话中途插图或续轮时的重算风险。跨过阈值、显式更换档位、变更工具说明或系统消息仍可能引起一次重算。
- 流式聊天、带工具的主任务优先，独立非流式请求和可识别的子任务为普通级，Hermes 压缩、标题、定时任务及技能整理为后台级。识别依赖特定的 Hermes 提示开头，不能保证覆盖所有客户端或自定义模板。请求体可用 `q4_task` 指定 chat、subagent、compression、title、memory、review、curator 或 cron，用 `q4_priority` 强制 foreground、normal 或 background。两者仅供本地接口使用。
- Hermes 的记忆复查、技能复查和联合复查归为 `review`。带工具的请求须同时匹配最新一条用户消息的模板开头与末尾工具限制。工具续轮沿用该消息，出现新用户消息后重新判断。带有明确用户指定复查重点的指令跳过自动识别。未提供重点的手动 `/refine` 可能与自动复查完全相同，模板变更也可能导致漏判。指定 `q4_task=chat` 可绕过模板分类，`q4_priority` 只覆盖优先级。分类不改写对话、工具或客户端明确指定的思考强度。
- 后台最多占 14 个准入位置，总数仍为 16。槽位选择与图文前缀匹配由原生引擎统一决定，每个任务通过 `JOB <id>` 标识，续传时沿用同一 ID。请求通过 `HOLD <id1,id2>` 列出其他挂起任务，引擎会保留这些任务的槽位。前台和普通任务遇到后台等待时，通常分别在运行 5 秒和 2 秒后让出 GPU。后台遇到其他级别任务时，运行 250 毫秒后即可请求让出，须等当前计算块结束。等待越久优先级越高。贪心解码和未指定随机种子的采样请求均可让出 GPU（`SIGUSR2`）。带图请求和指定了随机种子的非贪心采样会连续运行。
- 压缩、标题、复查及显式标为 memory 的任务默认只读磁盘缓存，预填充分块上限为 2,048。先复用已有内存前缀，保留父会话的可用边界时不让更长的 SSD 恢复点覆盖它。没有可用父边界时允许从 SSD 恢复，不更新索引时间。正常、暂停恢复、手动保存、空闲、卸载均跳过这类分支的磁盘持久化。请求头 `X-oMLX-Cache-Store: off` 可单独禁用写入。请求体布尔值 `q4_persist` 优先于该请求头与任务默认值，服务关闭持久化时无法强制开启。这个选项不控制 Hermes 会话记录，也不阻止后续请求将相同内容作为新历史保存。普通请求继续使用原有保存间距。默认策略下，解码暂停重送的后缀不再推进磁盘恢复点。
- 各槽最多保留 7 个内存快照。保护当前输入及锚点，并尽量保留已有的 16,384 位置，以供其他请求复用。复查分支可以继续追加并调用工具，主会话回到共同前缀时按 token 比对回退。超过容量时最旧的边界仍可淘汰。整槽被替换、前缀更改、清理内存或重启后不保证内存命中。此保护与客户端名称无关。
- 只有真实溢出返回 `context_length_exceeded`。工具修复重试保留累计 usage，同时给出 `initial_prompt_tokens` 和 `initial_cached_tokens` 供 Hermes 计算窗口。仅支持文本 response_format。json_object 与 json_schema 在开启 SSE 前返回 400 unsupported_parameter，支持降级的 Hermes 辅助调用可去掉约束重试。需要强制结构化结果时可使用带参数校验的工具。
- `qwen-turbo-status --perf 24` 按优先级和首轮缓存结果汇总。JSONL 中的 `requested_effort` 是映射后的策略，`template_effort` 为模板，`effort` 为实际生成档。另有 `priority`、`task`、`transient` 及视觉细分计数（`images_total`、`images_skipped_by_kv`、`vision_encoder_calls`、`vision_lru_hits`、`vision_gpu_encodes`）。缓存结果包括 ram、ssd、transient、ram_miss、no_candidate、prefix_mismatch、store_error（纯文本与图文统一上报）。ssd_candidates 是本轮可尝试的不同索引长度数。可用 `python3 bench/cache_diff.py OLD.idx NEW.idx` 只读比较两个 v8 索引，只输出计数与图片位置元数据。索引本身包含消息 token 与图片指纹元数据，请妥善保管。

使用本机 Hermes 虚拟环境依次运行 `tests/policy_unit.py`、`tests/policy_live.py`、`tests/stable_resume.py` 和 `tests/mixed_service.py`。第一项验证 Hermes 错误分类、格式降级和两种重试计数，后三项使用独立进程、临时缓存和合成输入。

使用相同环境运行 `tests/review_policy_live.py` 检查 HTTP 复查分类和只读恢复，运行 `tests/branch_protection.py` 检查真实 Metal 长解码后的两槽回退。两项均使用临时目录和合成输入。

## 接口与限制

- 提供 `GET /v1/models`、`POST /v1/chat/completions` 和无需认证的 `GET /health`。支持 SSE、非流式回复、工具调用、停止词、温度、top-p、top-k 和独立的推理内容。接口只产生调用参数，由 Hermes 决定是否执行。指定函数或 required 时会限制工具列表并引导模型，模型仍可能没有发出合格的调用。遇到调用失败请检查错误信息或结束原因。
- 服务最多同时接纳 16 个生成请求。贪心文本任务和未指定随机种子的采样文本任务可在预填充块和解码步之间暂停，为其他任务让出 GPU。同级队列优先估算新增量小的请求，等待时间会提高优先级。同级新到的短请求（估算新增量至多 1,024 个 token）在第一段解码开始约 100 毫秒后即可触发调度，其他阶段通常为 250 毫秒。同级恢复中的请求及长请求按 1 秒间隔参与切换，实际响应还需等待当前计算块完成。图片、指定了随机种子的非零温度请求及无法同时容纳的超长任务仍可能串行。每次 GPU 计算处理一个请求。
- 三个槽位均支持 524,288 个 token，包含输出预算。预留 32,768 个输出 token 时，每个槽位最多可接收 491,520 个输入 token。可在 `/v1/metrics` 的 `max_seq_len` 和 `max_concurrent` 核对每个槽位的长度上限和槽位数。原 `Q4_SECONDARY_LIMIT` 不再生效。
- KV 按实际用量扩容，预留输出预算不会提前分配对应的 KV。三个槽位都增长到上限时，未压缩 KV 页合计约 30.94 GiB，权重、快照和计算缓冲区另计。三个槽共用 10 层 IK 环形缓冲区，默认合计约 10.01 MiB，随最大批次调整。快照保存每层未合成的 0 到 3 行。新版 SSD 分页移除了历史 IK，首次使用需重新建立缓存。若没有命中任何内存恢复点，旧容量至少为 32,768 且新输入不超过旧容量的四分之一，引擎会在重新计算或载入 SSD 前释放该槽旧 KV。
- 工具调用需通过函数名和 JSON Schema 校验，不加载网络引用。未对外输出时遇到不合格调用可重试一次，参数不完整时不会执行。工具选择和一次性重试指令放在主对话之后，缓存保留临时指令前的共同位置。修改工具列表、顺序或聊天模板会改变实际前缀。暂停恢复时，ToolDraft 按原始输入长度重建思考和工具调用进度，只从原始输入查找历史调用。主模型仍逐个验证草稿 token。
- HTTP 服务启动时读取 `Q4_TEMPERATURE`（默认 0.6，范围 0 至 2）、`Q4_TOP_P`（默认 0.95，大于 0 且不超过 1）和 `Q4_TOP_K`（默认 20，整数 0 至 248320）。使用 LaunchAgent 时，在 plist 的 `EnvironmentVariables` 中设置并重新加载服务。非法配置会阻止服务启动。
- 每次请求可单独覆盖 `temperature`、`top_p`、`top_k`。省略或传 null 的字段使用服务默认值。`temperature=0` 使用贪心解码，`top_k=0` 和 `top_p=1` 分别取消对应筛选。采样保留 DFlash2 验证，工具历史片段查找仅用于贪心解码。推理强度独立控制。可从 `/v1/metrics` 的 `policy` 查看默认值，从推理日志查看每次请求的实际参数。
- 未指定输出上限时，普通对话（含短问题）、工具调用、记忆与摘要默认预留 32,768 个 token，包含思考。标题默认最多 256 个。可用 `Q4_DEFAULT_MAX_TOKENS` 调整默认值，客户端显式设置的 `max_completion_tokens` 或 `max_tokens` 优先。
- 输入加输出上限为 524,288 个 token。接口会把输出预算限制在剩余空间。长历史首次导入可能要几分钟，尽量保留稳定的系统提示和工具列表。窗口容量不能保证模型能检索任意位置的内容。
- 图片通过本机视觉编码器处理，接收内嵌 base64 PNG、JPEG、WebP。单次至多 8 张，总计至多 8,192 个视觉 token。每个 token 对应 32×32 像素。图像按 `detail` 档位缩放，对齐网格后仍遵守像素上限。拒绝外部链接和文件路径。客户端若独立配置了其他视觉或辅助模型，仍遵循其自身设置。
- 首次请求加载权重，默认空闲 2 小时卸载。健康检查中 `loaded=false` 表示模型还没有常驻。文本和图文请求共用三个对等槽位，会话在原槽扩容。优先选择可复用位置最深的槽位。未命中时依次选择空槽、没有已提交父会话的临时任务、至多 1,024 个 token 的请求、其余不足 16,384 个 token 的请求、长会话。同一档优先替换最久未使用的槽位。暂停任务占用的槽位不参与替换。前缀复用按 token 序列与 `ImageSpan`（原图 SHA-256 前 8 字节指纹 + 位置 + 网格尺寸）联合匹配，已命中的历史图片会跳过视觉编码器，仅对新增图片按需编码。
- 单会话回收默认开启。各槽位独立计时，最近选中的会话保留。其余会话闲置满 30 分钟后，每 10 秒检查一次，按闲置时间从长到短每次最多回收一个。检查时要求引擎已空闲至少 5 秒，且没有排队或暂停的请求。全局清理、补存和内存压力处理优先。设置 `Q4_SLOT_IDLE_SECONDS=0` 可单独关闭这项策略。
- 普通长会话沿用空闲补存间隔。回收前检查已提交的索引、输入前缀和各文件大小，恢复时再完整校验内容。关闭磁盘缓存、恢复点缺失或补存失败时保留相关长会话，5 分钟后重试。纯临时任务和低于 `Q4_CACHE_MIN` 门槛的普通会话允许直接释放，后续使用时可能重算。服务默认门槛为 16,384 个 token，关闭磁盘缓存后仍然生效。复查任务不补写，已有父会话受保护。系统内存压力下的紧急处理仍可能清空全部会话。
- `qwen-turbo-status`、`--dashboard` 和 `GET /v1/metrics` 的 `memory` 字段显示最近一次引擎报告。每个槽位分别列出 token 数、容量、KV 字节、快照数量和分配字节。压缩数据已计入 KV。共享计分区和快照池另列。累计回收量按释放的 KV 及快照分配计算，物理内存还受模型权重、页驻留和分配器影响。性能日志 `memory` 保存请求最后一个计算段的分配明细，不包含提示词。槽位会动态分配，不代表固定客户端。
- 默认保持原始精度。引擎最近报告的占用超过 64 GiB 且空闲满 30 分钟时，清理运行缓存并尽量保留权重。64 GiB 是空闲回收阈值，运行中的请求允许超过它。空闲 2 小时卸载模型。系统内存紧张时会提前释放，可能跳过补存。
- 磁盘 KV 持久化默认关闭（`Q4_PERSIST=0`）以在测试时保护 SSD。线上服务需在 LaunchAgent 中传入 `--persist`（或设置 `Q4_PERSIST=1`）开启持久化；开启后，非临时请求（纯文本与多模态统一适用）达到 16,384 个 token 后，将 prompt token IDs、`ImageSpan` 元数据（原图 SHA-256 前 8 字节指纹、位置与网格尺寸，**不含原图像素**）、KV cache 页与递归模型状态写入本机私有目录 `~/.cache/qwen4-turbo/pages/`。文件没有单独加密，可能还原对话内容。不要分享、同步或加入代码仓库。移除 `--persist` 或设置 `Q4_PERSIST=0` 可关闭持久化。诊断日志与写量账本只记耗时、长度、字节增量与计数，绝不写入原图字节或 base64 内容，Hermes 仍会单独保存会话。
- 每 1,024 个 token 共用一段数据。默认每新增至少 16,384 个稳定输入 token 后在请求结束时提交恢复点（纯文本与图文统一遵守此间距），后台写入成功后才可跨进程使用。空闲满 5 分钟、有至少 4,096 个新增 token 的分支再补存一次。服务每 10 秒检查。正常清理和卸载沿用补存门槛，不重复保存相同位置。首次导入期间可分段写入，直到提交索引才可用于恢复。首次长输入仍需完整计算。缓存按模型与版本隔离，同一根目录下所有受管版本共用一个容量预算（默认 32 GiB），提交后按时间回收旧索引和孤立数据。恢复会校验文件和整个图文前缀，失败后重算。模板、工具列表及系统消息变更会影响命中。
- 分支首次保存长输入时，如果空间充足，主索引提交成功后最多再保存一个较短的恢复点。例如输入锚点在 22,138，下次请求只共享前 20,703 个 token，重启后仍可从 20,480 处恢复。优先选择本次实际复用的预填充快照，否则选最接近主锚点的合格快照。候选位置至少为 16,384，同时满足落盘门槛、计算分块和整段 KV 对齐，且不能切开图片。两个恢复点共享 KV 页，额外的状态和索引约占 150 MB。后续保存间隔仍从主恢复点计算。
- 调度暂停保留未提交分段，真正取消会异步清理未被其他分支或有效索引引用的分段。遇到相同内容时先校验，正确文件不再重写。释放磁盘空间无法撤回已发生的写入。命中停止词正常完成，可按原策略保存稳定输入。
- 当前缓存目录名以 v8- 开头（索引格式 `QGP5`），依据权重路径、分片名称和修改时间、目标着色器 `qwen4.metal`、视觉着色器 `vision.metal` 及预处理/格式版本生成。旧版本（v6/v7）分段无法直接复用。命中索引后会更新时间，默认间隔至少 600 秒。全局 GC 统计 v6、v7、v8 缓存文件的逻辑大小。先清理目录和所有文件均至少 7 天未更新的空闲目录。仍超预算时，先移除孤立文件，再按索引最近使用时间从旧到新淘汰空闲恢复点。最后一个引用消失后才删除共享页和状态。设置 `Q4_CACHE_STALE_DAYS=0` 可关闭过期清理，显式设置的 `Q4_CACHE_STALE_SECONDS` 优先。容量回收独立生效。
- 全局扫描需要取得目录中已有的独占锁。占用中的缓存计入总量，由自身写入线程管理，外部 GC 跳过。遇到未知文件、链接、所有者不符或缺锁时跳过该目录。按容量回收时也会跳过索引无法校验的目录，因而可能暂时超额。
- 引擎打开缓存时扫描全局，后续累计写入可能耗尽剩余额度时再扫描。服务默认每 600 秒独立扫描一次，即使模型已卸载。设置 `Q4_CACHE_GC_SECONDS=0` 仅关闭定时扫描，正值最少 10 秒。`Q4_PERSIST=0` 关闭服务的持久化和自动扫描。
- 用 `grep 'SSD_GC ' ~/.hermes/logs/qwen-turbo.log | tail` 核对清理结果。`scope=active` 表示当前版本的写入线程，`scope=global` 表示全局扫描。`deleted_files` 和 `deleted_bytes` 记录成功删除的文件数和逻辑字节数，`over_bytes` 是仍超出的字节数。`busy=1` 表示未取得根目录锁，本轮未扫描。日志不含提示词和路径。
- 可在程序目录执行 `Q4_CACHE_DIR="$HOME/.cache/qwen4-turbo/pages" Q4_CACHE_MAX_GB=64 ./qwen4_turbo --cache-gc-dry-run` 只读预演。按服务实际配置指定目录、容量与过期时间。预演的 `planned_bytes` 和 `after_bytes` 分别表示预计删除量和剩余量。改为 `--cache-gc` 会实际删除缓存文件。
- 修改后的代码不保证与旧版本逐 token 相同。建议对涉及写文件、终端或对外发送的操作继续使用 Hermes 的权限确认。

## 日常监控

```bash
qwen-turbo-status
qwen-turbo-status --json
qwen-turbo-status --watch
qwen-turbo-status --dashboard
```

面板只在本机临时端口运行，按 Ctrl+C 关闭。统计最近 40 个请求，重启接口服务后清零。首 token 计时包含排队，可能先产生推理或工具参数。内存显示引擎最近一次报告的物理占用。磁盘占用由服务按实际缓存目录统计各版本分段、状态、索引与临时文件的逻辑大小。完成数包含命中停止词的请求，停止词与取消分开显示。一次工具重试对应两次模型生成。

“解码 token/s”按引擎时间计，排除排队、首 token 和其他请求占用的时间。每次让出 GPU 再恢复都会开启一个新计算段。每段首 token 来自预填充，余下的原始 token 才计入解码。按所有计算段的解码总量除以解码总时间计算，包含推理、工具和停止标记。没有可计时的解码时显示横线。JSON 明细字段为 `decode_tokens`、`decode_ms` 和 `decode_tps`。

### 查看历史推理性能

```bash
qwen-turbo-status --last 10
qwen-turbo-status --perf 24
qwen-turbo-status --perf 168
```

这几条命令直接读本机日志，无需加载模型。第一条按完成顺序显示最近 10 次请求，后两条汇总最近 24 小时和 7 天。分组按原始上下文长度划分，1K 对应 1,024 个 token。工具调用组与长度分组会重叠。百分位按请求计算，吞吐量用总 token 数除以总耗时，接受率按草稿数量加权。失败、取消和计数不完整的请求单列，不拉低成功样本的速度。短样本和完整缓存命中较多时，优先对照同长度、近似新增量和同类型任务。

每个通过鉴权的聊天请求在结束时写一条 JSON 记录。默认位置为 `~/.local/state/qwen4-turbo/performance/inference-YYYY-MM-DD.jsonl`，每日首次写入时保留最近 30 个本地自然日。可用 `Q4_PERF_DIR` 指定目录。使用自定义 `Q4_CACHE_DIR` 时默认放在其 `.monitor/performance` 下。服务和读取命令应使用相同的目录设置。日志包含请求 ID、模型、版本、长度、时间、计数和运行选项，不含消息、生成内容、图片数据、工具名称、参数或密钥。重启后保留，启用前的请求没有补录。

| 指标 | 口径 |
|---|---|
| TTFT | `model_ttft_ms` 从服务开始处理聊天请求到收到模型首 token，包含准备、排队和冷加载。引擎列 `engine_ttft_ms` 从提交生成任务到首 token，扣除当时的排队和加载，含进程通信、视觉处理及前缀恢复。 |
| 可见 | `visible_ttft_ms` 仅记录流式接口首次发出正文或完整工具调用的时间。推理首段另记 `reasoning_ttft_ms`。均不含 QQ 投递时间。 |
| prefill | `prefill_tokens` 为各次尝试实际计算的输入量，包含工具重试。速度只用有新增 token 的预填充耗时 `prefill_active_ms`。全命中时留空。缓存率仅用首次请求的上下文和复用量。 |
| decode | 每个计算段的首个 token 由预填充产生。其余引擎 token 合计除以各段解码总时间。生成开始后暂停再恢复时，重送前缀的成本单列在 `resume_tokens` 和 `resume_ms` 中。 |
| 草稿与每步产出 | `draft_accepted / draft_proposed` 表示实际采用的 DFlash 草稿占送验草稿的比例，不含主模型给出的额外 token。工具查表单列为 `lookup_acceptance`。没有草稿时留空。每步产出为解码 token 数除以总步数，包含主模型额外 token。 |
| 输出与资源 | `completion_tokens` 统计接口生成器接收量，包括重试。停止词、取消等情况下已计算但未传给生成器的数量单列为 `discarded_tokens`。引擎内存为各段结束时采样。缓存写入为两次引擎报告之间的计数增量，可能含异步写入，全天写入量以 SSD 监控为准。 |

### SSD 写入量

命令行与面板均显示两组数据。接口 `/v1/metrics` 的 `writes.cache` 和 `writes.ssd` 返回字节，`policy` 返回当前服务参数。统计以本机日期为准，显示的 MB、GB、TB 按十进制换算。

- Turbo 统计缓存分段、状态与索引的实际写入字节，包含重试和未提交的数据。另列今日成功提交的恢复点次数。运行目录外的 `~/.local/state/qwen4-turbo/writes-YYYY-MM-DD.log` 仅追加字节数和提交次数。异常退出可能遗漏尚未记账的一小段。模型卸载和服务重启不清零。面板不统计 Hermes 自身的日志和会话库。
- 整机内置 SSD 每 60 秒只读采样一次 SMART 主机写入量，包含系统和其他应用。累计值来自控制器。今日、本月的增量从各自周期首次实际采样起算，面板显示起点。换日时可能有不到一个采样周期的空档，服务停止期间跨日开机会从新一天首次采样起算。基线文件为同目录的 `smart-start.json`。寿命消耗是设备估算。读取失败显示暂无采样。
- 应用写入与主机写入的统计层次和时间不同，不能相加或据此推断 NAND 实际磨损。使用自定义 Q4_CACHE_DIR 时，统计文件放在对应目录的 .monitor 子目录，便于独立测试。


```bash
qwen-turbo-status --save
qwen-turbo-status --flush
qwen-turbo-status --trim
qwen-turbo-status --unload
```

四条命令依次用于手动立即保存、等待已排队的后台写入、清理内存缓存并保留权重、卸载权重。`--save` 可跳过新增量门槛，仍要求已有符合首次保存条件的非临时输入（纯文本或图文均可）。它等到写入完成才返回，没有变化则跳过。只缓存稳定输入，最近一轮生成在成为下轮输入前不会被当作稳定前缀。可以在重启前用这条命令。服务忙时拒绝维护操作。卸载或清内存不会清除磁盘文件。需要关闭持久化时，在 LaunchAgent 的 EnvironmentVariables 中将 Q4_PERSIST 设为字符串 0 并在空闲时重新加载。关闭后已有文件仍会保留。若需清除，可先卸载模型、停服，再移走上述 pages 目录。

## 服务与维护

```bash
curl -sS http://127.0.0.1:8317/health
tail -n 15 ~/.hermes/logs/qwen-turbo.log
launchctl print gui/$(id -u)/local.qwen4.turbo
```

服务由当前用户的 LaunchAgent 管理，登录时启动。若按部署目录运行，副本通常位于 `~/.local/share/qwen4-turbo/` 下，当前版本以 `~/Library/LaunchAgents/local.qwen4.turbo.plist` 的 `WorkingDirectory` 为准。开发目录的源码改动不会实时替换已部署的运行副本。升级时需要一起发布二进制、Python 接口（含 `inference_log.py` 和 `request_policy.py`）和全部着色器，避免参数布局不匹配。重启会中断正在运行的任务并清空内存缓存，空闲时可执行 `launchctl kickstart -k gui/$(id -u)/local.qwen4.turbo`。

切回原模型直接使用 `hermes`。要停用本地服务，可在没有任务时执行下列第一行。第二行可恢复启动。

```bash
launchctl bootout gui/$(id -u) ~/Library/LaunchAgents/local.qwen4.turbo.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/local.qwen4.turbo.plist
```

升级或调整本机 Hermes 配置时，建议先备份现有配置与运行目录，升级后不要直接覆盖后续的 Hermes 配置更改。

## 在工程目录内复测

测试默认不向 SSD 写入 KV 缓存：引擎与 API 默认关闭持久化，涉及磁盘缓存写入的测试脚本默认跳过 SSD 写入步骤（访问线上服务的长测试与基准脚本默认附加 `q4_persist=False`）。如需专门测试 SSD 持久化，可显式传 `--ssd`（或设置环境变量 `Q4_TEST_SSD=1`）。

用 Hermes 虚拟环境运行 `tests/secondary_320k.py` 可在独立 Metal 进程中复测 237,613 个合成输入 token 的调度与内存重放。测试禁用磁盘缓存，并在后台长请求暂停期间验证前台会话可继续使用原槽。加 `--quick` 可改用 22,500 个输入 token 和 400,000 个输出 token 的预算，验证容量按实际使用量增长。

```bash
make
python3 tests/metal_smoke.py
~/.hermes/hermes-agent/venv/bin/python tests/inference_log_test.py
~/.hermes/hermes-agent/venv/bin/python tests/test_agent.py --metal
~/.hermes/hermes-agent/venv/bin/python tests/api_regression.py
~/.hermes/hermes-agent/venv/bin/python tests/disconnect.py
python3 tests/hermes_smoke.py
python3 tests/hermes_smoke.py --default-tools
python3 tests/hermes_copy.py
python3 tests/hermes_workflows.py
python3 tests/test_stability.py
python3 tests/cache_gc.py
python3 tests/cache_gc_timer.py
python3 tests/page_store.py
python3 tests/balanced_cache.py
python3 tests/prefix_checkpoint.py
clang++ -O2 -std=c++20 -Isrc -fobjc-arc -framework Metal -framework Foundation tests/vision_frames.mm src/vision.mm src/safetensors.cpp -o /tmp/q4-vision-frames
/tmp/q4-vision-frames "${Q4_MODEL_DIR:-$HOME/.omlx/models/mlx-community/Qwen4-35B-A3B-oQ6e-mtp}"
python3 tests/write_monitor_test.py
~/.hermes/hermes-agent/venv/bin/python tests/review_cache.py
~/.hermes/hermes-agent/venv/bin/python tests/review_api.py
~/.hermes/hermes-agent/venv/bin/python tests/retry_api.py
clang++ -std=c++20 tests/stage_lease.cpp -o /tmp/q4-stage-lease && /tmp/q4-stage-lease
~/.hermes/hermes-agent/venv/bin/python tests/idle_api.py
~/.hermes/hermes-agent/venv/bin/python tests/idle_policy.py
~/.hermes/hermes-agent/venv/bin/python tests/protocol_extended.py
~/.hermes/hermes-agent/venv/bin/python tests/scheduler.py
~/.hermes/hermes-agent/venv/bin/python tests/decode_queue.py
~/.hermes/hermes-agent/venv/bin/python tests/parallel_clients.py
~/.hermes/hermes-agent/venv/bin/python tests/queue_policy.py
~/.hermes/hermes-agent/venv/bin/python tests/long_branches.py
```

review_cache 验证恢复点和中断，review_api 验证图像切换及停止词，retry_api 在临时本机服务中模拟首次校验失败并检验下一轮工具结果复用。balanced_cache 和 idle_api 在临时目录另启引擎测试保存与重启，idle_api 还检查本机 SMART 采样。Metal、test_agent、test_stability 和 page_store 测试会另启引擎，protocol_extended 只测试协议，idle_policy 用模拟时钟验证回收策略。接口和 Hermes 测试访问正在运行的服务。scheduler 会清理运行缓存，建议在独立测试服务上运行。断流测试会中止一条流式回复并核对后续请求。Hermes 测试在临时目录用随机值验证真实读文件和恢复会话，默认只加载文件工具，加入 --default-tools 后使用日常工具集。`hermes_copy.py` 在临时目录验证读取源文件、写入副本和复读核对。可选的 `tests/long_api.py` 用本机 Hermes 虚拟环境运行，首次处理可能用时数分钟。它分别记录首轮、追加和重放的结果，用于检验容量与缓存。


### 长上下文解码复测

以下三项独立运行。第一项无需加载模型。第二项用合成权重校验词表投影、分块边界和同分选择。第三项启动独立引擎，使用合成日志，禁用磁盘恢复点。长测试会占用 GPU，建议在服务空闲时运行。

```bash
~/.hermes/hermes-agent/venv/bin/python tests/decode_metrics.py
clang++ -std=c++20 -O2 -fobjc-arc -framework Foundation -framework Metal tests/draft_head.mm -o /tmp/draft_head && /tmp/draft_head
~/.hermes/hermes-agent/venv/bin/python bench/long_decode.py --tokens 208000 --generate 384 --repeats 2
```

使用 `--binary` 指向另一个运行目录的可执行文件即可复测其他版本。每个目录应包含匹配的着色器。对照时检查输入长度、命中量和输出的 SHA-256。基准固定生成长度，若 `eos` 非空，代表模型已提前给出结束标记。不要将这类结果当作正常完整回答的速度。

### 同机长上下文和并发测试

对照测试应使用独立的本机服务，依次运行模型并关闭磁盘会话缓存。可在项目目录启动测试用 Turbo 服务，另开终端执行后两条命令。更换服务时修改端口和 OPENAI_API_KEY。测试只发送合成文本，不执行工具。长输入会占用 GPU 数分钟，启用持久化的服务可能写入大量缓存。

```bash
Q4_PERSIST=0 Q4_PORT=18317 ~/.hermes/hermes-agent/venv/bin/python agent_api.py
OPENAI_API_KEY="$(cat ~/.hermes/qwen-turbo.key)" ~/.hermes/hermes-agent/venv/bin/python bench/long_context.py --port 18317 --max-k 512
OPENAI_API_KEY="$(cat ~/.hermes/qwen-turbo.key)" ~/.hermes/hermes-agent/venv/bin/python bench/interactive.py --port 18317
```

长输入测试依次追加到 128K、256K、512K 附近，每段测量追加、重放和短追问。并发测试在长回答首次输出文本 100 毫秒后提交短任务。两项均报告首段可见文本和端到端用时，单位为秒。

## 实验选项

- 服务启动时可设置 Q4_IDLE_INT8=1 对大于等于 16K 的空闲缓存启用分组 8 位压缩，最近至少 8,192 个 token 保持 BF16。恢复时需要解压，模型输出可能改变。默认关闭。压缩后的状态不会覆盖精确磁盘缓存。
- Q4_ADAPTIVE=1 额外按近期草稿命中率调整验证长度。默认按当前草稿置信度决定。Q4_CHUNK 可设为 2048 至 8192，默认 4096。
- Q4_CACHE_DIR、Q4_CACHE_MIN、Q4_CACHE_STRIDE 和 Q4_CACHE_MAX_GB 分别指定磁盘目录、最低长度、保存间距和跨版本总容量预算（GiB）。用私有目录。Q4_IDLE_STRIDE 和 Q4_SAVE_SECONDS 控制补存门槛和等待秒数。Q4_TRIM_GIB、Q4_TRIM_SECONDS 和 Q4_UNLOAD_SECONDS 控制内存阈值和空闲时间。若更改缓存目录，面板仍按默认路径计算磁盘占用。
