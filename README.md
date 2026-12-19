# Qwen4 Turbo

面向 Apple Silicon 的本地 Qwen4 推理引擎。使用 Metal 和 DFlash2，提供 Hermes 可用的本机聊天接口，支持流式输出、工具调用、图像输入和增量缓存恢复。

## 构建

在安装了 Xcode 命令行工具的 Mac 上，进入项目根目录运行 `make`。构建产物包括推理程序 `qwen4_turbo` 和 SSD 监控工具 `ssd_health`。

仓库保留了原开发机的模型和测试路径。换机运行前，请检查 `src/main.mm`、`qwen4_cli.py`、`agent_api.py` 和基准脚本的路径，另行准备模型权重、分词器、Hermes 运行环境和本机密钥。模型、密钥、编译产物、生成的参考张量和会话缓存均不随源码提交。

## 文档

- [Hermes 配置、使用和监控](HERMES.md)
- [本机验收与历史性能对照](HERMES_RESULTS.md)
- [优化记录](OPTIMIZATION.md)
