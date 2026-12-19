# Qwen4 Turbo 本机使用说明

本文记录早期单次推理的优化。日常使用请看 [Hermes 接入说明](HERMES.md) 与 [多轮测试结果](HERMES_RESULTS.md)。

这份构建针对 Apple M4 Max，使用本机的 Qwen4-35B-A3B-oQ6e-mtp 与 DFlash2 草稿模型。模型目录和 oMLX 设置保持不变。

## 运行

在项目目录中执行以下命令。Python CLI 使用 tokenizers 读取本机 tokenizer.json，并增量解码 UTF-8。

```bash
make
python3 qwen4_cli.py "用 Python 实现二分查找"
python3 qwen4_cli.py -i --max-tokens 512
python3 qwen4_cli.py --no-dflash "请解释二分查找"
```

常驻模式 `-i` 逐行读取独立请求，复用模型权重，每行重置缓存，不保留对话历史。输入 `/exit` 或按 Ctrl-D 退出。

## 改动与限制

- 修复预填充阶段专家网络误读激活值的问题。路由、共享专家和分组专家现在读取匹配的 FP16 数据。注意力和最终输出仍使用 FP32 混合结果。
- CPU 并行读取 PLE 嵌入页，与第 0 层 GPU 计算重叠。17 到 112 个 token 的短输入使用小批次，保留全部草稿上下文。长输入默认每块最多 4096 个 token，并为草稿模型保留最后的滑动窗口。
- 草稿模型先在 65536 个基础词、提示词、特殊词和新增主模型 token 中选候选。高编号 token 较多时扩大到 155648 个基础词。按候选概率动态确定每轮验证长度，主模型始终使用完整词表。要禁用这两项启发式优化，可加 `--draft-vocab 248320 --budget 0`。
- 批量验证和逐 token 内核的浮点运算不同，当前专家聚合和分块输出均按固定顺序累加。生成结果可能分叉，重复测试的接受长度和解码速度也会变化。需要逐 token 路径时使用 `--no-dflash`。
- 运行时从二进制所在目录加载着色器。请同步更新二进制、源码和着色器。

## 验证和测速

```bash
python3 tests/metal_smoke.py
./qwen4_turbo --verify-dflash
./qwen4_turbo --bench-omlx bench/prompts/code_python_{1024,4096,16384}.txt --max-tokens 512
```

`--bench-omlx` 只运行本引擎的逐 token 和 DFlash2 模式。若只测 DFlash2，可用以下命令复测三轮。

```bash
files=(bench/prompts/code_python_{1024,4096,16384}.txt)
./qwen4_turbo --bench-dflash "${files[@]}" "${files[@]}" "${files[@]}" --max-tokens 512
```

测试使用本地固定 token 文件，加载及预热后逐条清空缓存，忽略 EOS，生成 512 个 token。TTFT 计入 DFlash2 的请求初始化。解码速度按首个 token 后的 511 个 token 和实际耗时计算。E2E 为引擎的预填充与解码耗时之和，不包括模型加载、Python 分词或 HTTP。Footprint 为采样时的进程占用，单位 GiB。

## 2026-12-18 实测

本机 M4 Max、128 GB，代码输入，单请求。下表的优化版数据取最终构建三轮中位数。oMLX 采用本机 12 月 4 日保存的 0.8.5 版 oq6e-on 测试记录，模型、输入场景和长度相同，未同步重跑或核实采样参数及每个输入 token。因此差值仅供参考。

| 输入 | 本次解码范围 tok/s | 中位 tok/s | oMLX tok/s | 本次 TTFT | 本次 E2E | oMLX E2E |
|---|---:|---:|---:|---:|---:|---:|
| 1024 | 153.1–157.2 | 156.2 | 123.9 | 628 ms | 3.900 s | 4.780 s |
| 4096 | 124.9–170.0 | 154.9 | 113.4 | 2307 ms | 5.605 s | 6.908 s |
| 16384 | 185.9–188.4 | 186.8 | 99.8 | 9450 ms | 12.185 s | 15.214 s |

原目录中的初始版本实测分别为 54.4、51.8、51.5 tok/s，三组草稿平均接受长度均为 1。该版本存在激活值格式错误，不适合作为同质量的速度基线。调试阶段其他构建的 16K 解码曾低至 138.4 tok/s，最终三轮的 16K 增幅不能外推到所有任务。
