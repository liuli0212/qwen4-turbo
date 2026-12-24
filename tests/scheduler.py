"""Loopback-only stress and correctness tests. Never dispatch a model's tool calls."""

import httpx, os, time, json, concurrent.futures
from pathlib import Path
from ssd_guard import ssd_allowed

ALLOW_SSD = ssd_allowed()

base = "http://127.0.0.1:" + os.getenv("Q4_PORT", "8317") + "/v1"
url = base + "/chat/completions"
c = httpx.Client(
    trust_env=False,
    timeout=900,
    headers={
        "Authorization": "Bearer "
        + (Path.home() / ".hermes/qwen-turbo.key").read_text().strip()
    },
)


def stats():
    return c.get(base + "/metrics").raise_for_status().json()


def run(text, n=32, **kwargs):
    if not ALLOW_SSD:
        kwargs.setdefault("q4_persist", False)
    t = time.monotonic()
    r = c.post(
        url,
        json=dict(
            model="Qwen4-35B-A3B-oQ6e-mtp",
            messages=[dict(role="user", content=text)],
            max_tokens=n,
            **kwargs,
        ),
    )
    if r.status_code != 200:
        print(r.status_code, r.text[:180])
    d = r.raise_for_status().json()
    m = d["choices"][0]["message"]
    print(round(time.monotonic() - t, 3), d["usage"], str(m)[:98], flush=True)
    return m, d["usage"], time.monotonic()


def maintain(action):
    return c.post(base + "/cache/" + action).raise_for_status().json()


if __name__ == "__main__":
    run("Only reply 5")
    test = (
        "Run "
        + str(time.monotonic_ns())
        + "\n"
        + "".join(
            f"Record {i}: {i % 17} apples, {i % 13} pears.\n"
            for i in range(1300 + int.from_bytes(os.urandom(1), "big"))
        )
        + "\nRegardless of the records above, compute 25+58. Reply with the number only."
    )
    y = stats()["yields"]
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        slow = pool.submit(run, test)
        time.sleep(1.5)
        assert stats()["active"]
        assert c.post(base + "/cache/trim").status_code == 409
        fast = pool.submit(run, "只回答 9 加 8 的结果")
        medium = pool.submit(run, "Hello. " * 1350 + "Only reply with the code K37.")
        a, b, d = fast.result(), medium.result(), slow.result()
        assert (
            "17" in a[0]["content"]
            and "K37" in b[0]["content"]
            and "83" in d[0]["content"]
        )
        assert a[2] < d[2] and stats()["yields"] > y
    print("Scheduling", stats()["recent"][-3:])
    if ALLOW_SSD:
        maintain("flush")
        maintain("trim")
        x = run(test)
        assert x[1]["prompt_tokens_details"]["cached_tokens"] >= d[1]["prompt_tokens"] - 1
        assert x[0]["content"] == d[0]["content"]
    else:
        print("[SSD guard] Skipping trim + SSD restore check (pass --ssd or set Q4_TEST_SSD=1 to enable)")
    schema = dict(
        type="function",
        function=dict(
            name="get_record",
            description="Get record by number",
            parameters=dict(
                type="object",
                properties=dict(id=dict(type="integer", minimum=1)),
                required=["id"],
                additionalProperties=False,
            ),
        ),
    )
    m, _, _ = run(
        "Use get_record for id 73.",
        128,
        tools=[schema],
        tool_choice=dict(type="function", function=dict(name="get_record")),
    )
    assert json.loads(m["tool_calls"][0]["function"]["arguments"]) == dict(id=73)
    print("PASS", stats()["store"])
