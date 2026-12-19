"""Measure short-request latency while a long response is being streamed.

Run with OPENAI_API_KEY set. Each trial starts the short request 100 ms after
the first text of the long response. Verify both responses and report the
time until both requests finish, including the first request's startup time.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import threading
import time

import httpx

from long_context import run


def user(text):
    return [dict(role="user", content=text)]


def benchmark(client):
    run(client, user("Say OK."), 12)
    # Both comma styles satisfy the prompt. A fixed token budget may cut
    # through the last number, so compare a prefix of the complete list.
    sequences = [sep.join(map(str, range(1, 501))) for sep in (",", ", ")]
    with ThreadPoolExecutor(max_workers=1) as pool:
        for i, word in enumerate(("ORANGE", "PURPLE", "GREEN")):
            ready = threading.Event()
            prompt = user(f"Run {40+i}. Print consecutive decimal integers from 1 to 500 "
                          "separated by commas, with no intro.")
            start = time.monotonic()
            slow = pool.submit(run, client, prompt, 768, ready)
            if not ready.wait(35):
                if slow.done():
                    slow.result()
                raise TimeoutError("No first text received")
            time.sleep(0.1)
            if slow.done():
                raise RuntimeError("Expected a long response still in progress")
            text, urgent = run(client, user(f"Only reply with exactly this word: {word}."), 16)
            numbers, long = slow.result()
            elapsed = round(time.monotonic() - start, 4)
            valid = (long["generated"] == 768 and len(numbers.strip()) > 0
                     and any(s.startswith(numbers.strip()) for s in sequences))
            yield dict(trial=i+1, short=urgent, long=long, short_ok=text.strip() == word,
                       sequence_ok=valid, wall_s=elapsed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8317)
    args = parser.parse_args()
    headers = {"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]}
    with httpx.Client(base_url=f"http://127.0.0.1:{args.port}/v1", headers=headers,
                      trust_env=False, timeout=120) as client:
        passed = True
        for row in benchmark(client):
            print(json.dumps(row), flush=True)
            passed &= row["short_ok"] and row["sequence_ok"]
        if not passed:
            raise SystemExit("One or more responses failed verification")


if __name__ == "__main__":
    main()
