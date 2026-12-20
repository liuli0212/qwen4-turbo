# Third-party notices

## MLX-VLM

The following benchmark inputs contain tokenized Python source from
[MLX-VLM](https://github.com/Neywa-Labs/mlx-vlm), matching version 0.8.1.
The table lists the source files relative to
`mlx_vlm/speculative/drafters/`. Some inputs repeat or truncate the source
to fit the benchmark's token budget.

| Benchmark input | MLX-VLM source files |
| --- | --- |
| `bench/prompts/code_python_1024.txt` | `dflash2/dflash2.py` |
| `bench/prompts/code_python_4096.txt` | `dflash2/dflash2.py`, `qwen3_dflash/dflash.py` |
| `bench/prompts/code_python_16384.txt` | `dflash2/dflash2.py`, `qwen3_dflash/dflash.py` |

The following [upstream license](https://github.com/Neywa-Labs/mlx-vlm/blob/main/LICENSE)
applies to the included MLX-VLM code.

```text
MIT License

Copyright © 2025 Prince Canuma

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
