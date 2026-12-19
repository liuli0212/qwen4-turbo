"""Interrupt active decode for a short job and verify the full SSE sequence."""

from scheduler import c, url, run, stats
import concurrent.futures, time, json, re


def stream():
    chunks = []
    finish = []
    prompt = "Write every consecutive integer from 1 to 250 in order, separated by spaces. Only the numbers. Do not skip or abbreviate."
    data = dict(
        model="Qwen4-35B-A3B-oQ6e-mtp",
        messages=[dict(role="user", content=prompt)],
        stream=True,
        max_tokens=950,
    )
    with c.stream("POST", url, json=data) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if line == "data: [DONE]":
                break
            if not line.startswith("data: "):
                continue
            e = json.loads(line[6:])["choices"][0]
            if e.get("finish_reason"):
                finish.append(e["finish_reason"])
            chunks.append(e["delta"].get("content", ""))
    seq = list(map(int, re.findall("[0-9]+", "".join(chunks))))
    assert seq == list(range(1, 251)), (len(seq), seq[:6], seq[-6:])
    assert finish == ["stop"]
    return time.monotonic()


if __name__ == "__main__":
    run("Answer 3")
    y = stats()["yields"]
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        a = pool.submit(stream)
        time.sleep(0.6)
        b = pool.submit(run, "Respond only with the word ORANGE.")
        m, _, t = b.result()
        assert "ORANGE" in m["content"].upper()
        assert t < a.result()
    assert stats()["yields"] > y
    print("Decode resumption with no missing or duplicated numbers passed")
