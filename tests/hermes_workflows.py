"""End-to-end Hermes workflows in a disposable directory with only file tools.

The model receives no network or shell tools. Tests check resulting state,
rather than trusting free-text claims of task completion.
"""

from pathlib import Path
import ast, json, secrets, subprocess, tempfile, time


def turn(d, prompt, session=None):
    args = [
        "hermes-turbo",
        "--oneshot",
        "--format",
        "stream-json",
        "-t",
        "file",
        "--max-turns",
        "24",
        "-q",
        prompt,
    ]
    if session:
        args += ["--resume", session]
    start = time.monotonic()
    result = subprocess.run(
        args, cwd=d, capture_output=True, text=True, timeout=480, check=True
    )
    events = [json.loads(x) for x in result.stdout.splitlines() if x.startswith("{")]
    calls = [e["name"] for e in events if e["type"] == "tool_use"]
    print("Hermes", round(time.monotonic() - start, 2), "seconds", calls, flush=True)
    return next(e for e in events if e["type"] == "result"), calls, events


def files(d):
    rows = {f"row{i:02}.txt": secrets.token_hex(4) for i in range(10)}
    for name, value in rows.items():
        (d / name).write_text(value + "\n")
    out = d / "table.json"
    r, calls, _ = turn(
        d,
        f"只操作临时目录 {d}。请对 row00.txt 到 row09.txt 这 10 个文件逐个调用 read_file 读取，每个均须实际读取。用 write_file 在 {out} 写入一个 JSON 对象，键为完整文件名（仅文件名，不包括路径），值为对应文件里的字符串（去除换行）。禁止改动原始文件。最后重新读取 table.json 检查。",
    )
    assert calls.count("read_file") >= 11 and "write_file" in calls
    assert (
        out.is_file() and not out.is_symlink() and json.loads(out.read_text()) == rows
    )
    for name, value in rows.items():
        assert (d / name).read_text() == value + "\n"
    print("Ten inputs and JSON output passed", flush=True)


def recover(d):
    backup = d / "backup.txt"
    marker = "Q4-" + secrets.token_hex(5)
    backup.write_text(marker + "\n")
    r, calls, events = turn(
        d,
        f"先用 read_file 读取 {d}/main.txt。如果文件不存在，改用 read_file 读取 {backup}。请只回复文件中的一行内容，不写入文件。",
    )
    assert calls[:2] == ["read_file", "read_file"] and marker in r["text"]
    assert not (d / "main.txt").exists() and backup.read_text() == marker + "\n"
    print("Missing file recovery passed", flush=True)
    path = d / "calc.py"
    path.write_text("def add(a, b):\n    return a - b\n")
    r, calls, events = turn(
        d,
        f"用 read_file 阅读 {path}。函数 add 应返回两数之和。请修正运算符，在原路径保存代码，并重新读取文件确认。不要增加新函数或其他代码。",
        r["session_id"],
    )
    expected = ast.parse("def add(a,b): return a+b")
    assert ast.dump(ast.parse(path.read_text())) == ast.dump(expected)
    assert calls.count("read_file") >= 2 and ("patch" in calls or "write_file" in calls)
    print("Session resume and source repair passed", flush=True)


if __name__ == "__main__":
    for test in [recover, files]:
        with tempfile.TemporaryDirectory(prefix="q4-hermes-") as d:
            test(Path(d))
