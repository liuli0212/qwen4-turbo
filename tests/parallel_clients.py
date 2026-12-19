"""Exercise authenticated SSE/JSON work with different simultaneous clients."""

from scheduler import c, url, stats
from concurrent.futures import ThreadPoolExecutor
import json, time, statistics


def trial(i):
    started = time.monotonic()
    value = i % 8 + 1
    opts = dict(
        model="Qwen4-35B-A3B-oQ6e-mtp",
        messages=[
            dict(role="user", content=f"Return only the numeral for {value}+10.")
        ],
        max_tokens=18,
        stream=i % 2 == 0,
    )
    if opts["stream"]:
        text = ""
        done = False
        with c.stream("POST", url, json=opts) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if line == "data: [DONE]":
                    done = True
                    break
                if not line.startswith("data: "):
                    continue
                event = json.loads(line[6:])
                text += event["choices"][0]["delta"].get("content", "")
        assert done
    else:
        text = (
            c.post(url, json=opts)
            .raise_for_status()
            .json()["choices"][0]["message"]["content"]
        )
    assert str(value + 10) in text, (i, text)
    return time.monotonic() - started


if __name__ == "__main__":
    start = stats()
    with ThreadPoolExecutor(6) as pool:
        times = sorted(pool.map(trial, range(48)))
    end = stats()
    assert end["queued"] == 0 and not end["active"]
    assert (
        end["errors"] == start["errors"] and end["completed"] - start["completed"] == 48
    )
    print(
        "48/48 mixed clients passed, concurrency 6, p50 %.3fs p95 %.3fs"
        % (statistics.median(times), times[45])
    )
