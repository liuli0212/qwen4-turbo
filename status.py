"""Metrics only. The browser never receives the model key or any prompts."""

from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import argparse, json, os, secrets, sys, time, webbrowser

BASE = f"http://127.0.0.1:{int(os.getenv('Q4_PORT', '8317'))}/v1"
KEY = Path(os.getenv("Q4_API_KEY_FILE") or (Path.home() / ".hermes/qwen-turbo.key")).expanduser()
_client = None


def get_client():
    global _client
    if _client is None:
        import httpx

        _client = httpx.Client(
            trust_env=False,
            timeout=60,
            headers={"Authorization": "Bearer " + KEY.read_text().strip()},
        )
    return _client


def sample(action=None):
    client = get_client()
    r = (
        client.post(BASE + "/cache/" + action)
        if action
        else client.get(BASE + "/metrics")
    )
    if r.status_code == 409:
        raise RuntimeError("维护未完成，请检查任务队列、持久化状态和缓存错误。")
    r.raise_for_status()
    return r.json()


def amount(n):
    for factor, unit in ((1e12,"TB"),(1e9,"GB"),(1e6,"MB"),(1e3,"KB")):
        if n >= factor:
            return f"{n/factor:.2f} {unit}"
    return f"{n} B"


def console(s):
    state = "生成中" if s["active"] else "就绪" if s["loaded"] else "待机，已卸载"
    print(
        f"Qwen4 Turbo  ·  {state}    内存 {s['footprint_gib']:.2f} GiB    磁盘 {s['disk_gib']:.2f} GiB"
    )
    print(
        f"完成 {s['completed']}（含停止词 {s['stopped']}）    取消 {s['cancelled']}    排队 {s['queued']}    让出 GPU {s['yields']}    异常 {s['errors']}    无效工具组 {s['invalid_calls']}"
    )
    if s.get("slot_limits"):
        limits = " / ".join(f"{n:,}" for n in s["slot_limits"])
        print(f"会话上限    主会话 / 辅助会话 / 短请求    {limits} token（含输出预算）")
    mem = s.get("memory", {})
    if mem.get("slots"):
        print(f"会话 KV {mem['kv_bytes']/2**30:.2f} GiB    快照 {mem['snapshot_bytes']/2**30:.2f} GiB"
              f"    计分区 {mem['score_bytes']/2**30:.2f} GiB    快照池 {mem['pool_bytes']/2**30:.2f} GiB"
              f"    单独回收 {mem['reclaimed']} 次")
        for row in mem["slots"]:
            if not (row["kv_bytes"] or row["snapshot_bytes"]):
                continue
            label = ("主会话", "辅助会话", "短请求", "图像")[row["slot"]]
            if row["packed_bytes"]:
                label += "（压缩）"
            idle = row["idle_seconds"]
            age = "最近使用" if row["slot"] == mem["active_slot"] else (
                "未使用" if idle is None else f"闲置 {idle} 秒")
            print(f"  {label}    {row['tokens']:,} / {row['capacity_tokens']:,} token"
                  f"    KV {row['kv_bytes']/2**20:,.1f} MiB"
                  f"    快照 {row['snapshots']} 份共 {row['snapshot_bytes']/2**20:,.1f} MiB    {age}")
    caches, drive = s["writes"]["cache"], s["writes"]["ssd"]
    print(f"缓存写入    今日 {amount(caches['today_bytes'])}    本月 {amount(caches['month_bytes'])}"
          f"    今日保存 {caches['today_commits']} 次    缓存错误 {s['store'].get('errors', 0)}"
          + ("    统计不完整" if caches['incomplete'] else ""))
    if s["loaded"] and s["store"] and not s["store"].get("enabled"):
        print("当前引擎未启用磁盘缓存")
    if drive:
        print(f"整机 SSD    今日 {amount(drive['today_bytes'])}    本月 {amount(drive['month_bytes'])}"
              f"    累计 {amount(drive['lifetime_bytes'])}    寿命消耗估算 {drive['wear_percent']}%")
        print(f"SMART 采样 {drive['sampled'][11:19]}    今日起点 {drive['today_since'][11:19]}"
              f"    本月起点 {drive['month_since'][:16].replace('T',' ')}")
        if drive["warning"] or drive["media_errors"]:
            print(f"SMART 告警 {drive['warning']}    介质错误 {drive['media_errors']}")
    else:
        print("整机 SSD    暂无 SMART 采样")
    print(
        "   输入量     复用量    生成量   排队 ms   首个 token ms  解码 token/s    总耗时 ms   分段"
    )
    for r in s["recent"][-10:]:
        speed = "-" if r.get("decode_tps") is None else f"{r['decode_tps']:.1f}"
        print(
            f"{r['prompt']:9,} {r['cached']:10,} {r['generated']:8,} {r['queue_ms']:9} {str(r['first_ms'] or '-'):14} {speed:12} {r['total_ms']:12} {r['slices']:5}"
        )


def dashboard():
    path = "/" + secrets.token_urlsafe(24)
    page = Path(__file__).with_name("monitor.html").read_bytes()

    class Page(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            if self.headers.get("Host") != address or self.path not in (
                path,
                path + "/metrics",
            ):
                return self.send_error(404)
            try:
                html = self.path == path
                body = page if html else json.dumps(sample()).encode()
            except Exception:
                return self.send_error(503)
            self.send_response(200)
            self.send_header(
                "Content-Type",
                ("text/html" if html else "application/json") + "; charset=UTF-8",
            )
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cache-Control", "no-store")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'",
            )
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), Page) as server:
        address = f"127.0.0.1:{server.server_port}"
        link = f"http://{address}{path}"
        print("按 Ctrl+C 关闭监控面板。", link, flush=True)
        webbrowser.open(link)
        server.serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    opts = p.add_mutually_exclusive_group()
    for k in ("watch", "dashboard", "json", "trim", "save", "flush", "unload"):
        opts.add_argument("--" + k, action="store_true")
    opts.add_argument(
        "--perf",
        nargs="?",
        const=24,
        type=int,
        metavar="HOURS",
        help="summarize local inference logs (default: 24 hours)",
    )
    opts.add_argument(
        "--last",
        nargs="?",
        const=10,
        type=int,
        metavar="N",
        help="show the last N inference requests (default: 10)",
    )
    a = p.parse_args()
    if a.last is not None:
        if not 1 <= a.last <= 10000:
            p.error("count must be 1..10000")
        from inference_log import last_requests

        last_requests(a.last)
        sys.exit(0)
    if a.perf is not None:
        if not 1 <= a.perf <= 720:
            p.error("hours must be 1..720")
        from inference_log import report

        report(a.perf)
        sys.exit(0)
    import httpx

    try:
        if a.dashboard:
            dashboard()
        else:
            action = next(
                (k for k in ("trim", "save", "flush", "unload") if getattr(a, k)), None
            )
            while True:
                s = sample(action)
                if a.watch:
                    print("\033[H\033[J", end="")
                if a.json:
                    print(json.dumps(s))
                else:
                    console(s)
                if not a.watch:
                    break
                time.sleep(2)
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, httpx.HTTPError) as e:
        raise SystemExit(str(e))
