"""Time fixed-length native greedy decoding on four synthetic long conversations.

Run from the repository root. Each process holds one model and disables disk
checkpoints. No real messages, network service or running agent are needed.
"""
import argparse
from array import array
import hashlib
import json
import os
from pathlib import Path
import statistics
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent_api import Encoder

LIMIT = 524288
TASKS = {
    "code": "Write a complete Python script implementing a local offline calendar class "
            "with recurring tasks and a suite of ten unit tests. Produce only the fully commented code.",
    "prose": "请写一篇1500字的中文文章，详细解释海洋潮汐、月球运动和小型港口的潮汐观测办法，分成五节。",
    "json": "Generate a JSON array of 100 detailed project tasks each containing id, name, "
            "dependencies and status. No explanation.",
    "agent": "请作为运维助手，写一份可直接给经理看的系统运行复盘报告，列出数据质量、不同模块的现象、"
             "潜在风险、监控告警的改进方式和接下来的两周任务分工，约1500字。只使用前述日志作为依据，不要调用任何工具。",
}


def prompts(size):
    enc = Encoder()
    source = "".join(
        f"Record {i}: subsystem {i%79} reported {i%251} events and {i%13} warnings, "
        f"status {('green', 'amber', 'blue')[i%3]}.\n" for i in range(size // 18 + 500)
    )
    ids = enc.data.encode(source, add_special_tokens=False).ids
    data = enc.data.decode(ids[:size - 80])
    prefix = [
        dict(role="user", content="Here are archived logs. Acknowledge them briefly.\n"
             + data + "\nEnd of reports. Reply OK."),
        dict(role="assistant", content="OK."),
    ]
    yield "warmup", enc.encode([dict(role="user", content="hi")])
    for name, text in {"fill": "Start", **TASKS}.items():
        yield name, enc.encode(prefix + [dict(role="user", content=text)])


def request(proc, ids, count):
    # Fixed length even after EOS. Flag those rows so the speed can be
    # distinguished from a normal answer ending at the first stop token.
    proc.stdin.write(f"S {count} 0 0 1 0 -1 @{len(ids)}\n".encode())
    proc.stdin.write(array("i", ids).tobytes() + struct.pack("<II", 0x56345131, 0))
    proc.stdin.flush()
    tokens = []
    for line in proc.stdout:
        if line.startswith(b"ERR"):
            raise RuntimeError(line.decode().strip())
        if line.startswith(b"TOK "):
            tokens.append(int(line.split()[1]))
        if line.startswith(b"DONE "):
            done = json.loads(line[5:])
            hit = done["cached_tokens"]
            prefill = done["prefill_ms"]
            decode = done["decode_ms"]
            accepted = done["avg_accept_len"]
            mem = done["footprint_gib"]
            if len(tokens) != count or float(decode) <= 0:
                raise RuntimeError(f"incomplete generation: {len(tokens)}/{count}")
            return dict(prompt=len(ids), cached=int(hit), generated=count,
                        prefill_ms=float(prefill), decode_ms=float(decode),
                        tokens_s=round((count - 1) * 1000 / float(decode), 2),
                        accepted=float(accepted), memory_gib=float(mem),
                        eos=next((i for i, t in enumerate(tokens) if t in (248044, 248046)), None),
                        sha256=hashlib.sha256(str(tokens).encode()).hexdigest())
    raise RuntimeError("engine exited during generation")


def measure(args):
    cases = dict(prompts(args.tokens))
    if max(map(len, cases.values())) + args.generate > LIMIT:
        raise ValueError("prompt and generation exceed the context limit")
    env = os.environ.copy()
    for key in ("Q4_CACHE_DIR", "Q4_DF_PROF", "Q4_DF_DEBUG", "Q4_DRAFT_VOCAB", "Q4_ADAPTIVE", "Q4_BUDGET"):
        env.pop(key, None)
    with subprocess.Popen([args.binary.resolve(), "--agent", "--max-seq", str(LIMIT)],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env) as proc:
        for line in proc.stdout:
            if line.strip() == b"READY":
                break
        else:
            raise RuntimeError("engine failed to start")
        request(proc, cases["warmup"], 12)
        print(json.dumps(dict(case="fill", **request(proc, cases["fill"], 8))), flush=True)
        for name in TASKS:
            ids = cases[name]
            request(proc, ids, 8)
            rows = []
            for i in range(args.repeats):
                row = request(proc, ids, args.generate)
                print(json.dumps(dict(case=name, repeat=i + 1, **row)), flush=True)
                if rows and row["sha256"] != rows[0]["sha256"]:
                    raise RuntimeError(f"{name}: greedy replay changed")
                rows.append(row)
            speed = statistics.median(x["tokens_s"] for x in rows)
            print(f"{name} median {speed:.2f} token/s", file=sys.stderr)
        proc.stdin.close()
        if proc.wait(timeout=30):
            raise RuntimeError("engine failed at shutdown")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "qwen4_turbo")
    parser.add_argument("--tokens", type=int, default=208000, help="approximate prompt length")
    parser.add_argument("--generate", type=int, default=384)
    parser.add_argument("--repeats", type=int, default=2)
    options = parser.parse_args()
    if not 256 <= options.tokens < LIMIT or not 2 <= options.generate < LIMIT or options.repeats < 1:
        parser.error("require 256 <= tokens < 524288, 2 <= generate < 524288 and repeats >= 1")
    measure(options)
