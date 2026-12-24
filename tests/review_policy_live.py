"""Private HTTP regression for automatic review classification and SSD read-only forks."""
import os
from pathlib import Path
import sys
import tempfile

from idle_api import client, post, service, stats
from ssd_guard import require_ssd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent_api import MODEL  # noqa: E402

tools = [dict(type="function", function=dict(
    name="memory", parameters=dict(type="object", properties={})))]
history = [dict(role="user", content=" test" * 3072 + " Say OK.")]
review = history + [
    dict(role="assistant", content="OK"),
    dict(role="user", content=(
        "Review the conversation above and update two things:\n\n" + " test" * 2048
        + "\n\nYou can only call memory and skill management tools. "
        "Other tools will be denied at runtime — do not attempt them.")),
]


def ask(messages, headers=None, **options):
    client.post("/v1/chat/completions", json=dict(
        model=MODEL, messages=messages, tools=tools, max_tokens=1,
        reasoning_effort="high", **options), headers=headers).raise_for_status()
    return stats()["recent"][-1]


require_ssd("review_policy_live SSD persistence test")
with tempfile.TemporaryDirectory() as tmp:
    os.environ.update(Q4_CACHE_MIN="256", Q4_CACHE_STRIDE="1024", Q4_PERF_DIR=tmp)
    with service(tmp, persist=True):
        first = ask(history)
        saved = post("flush")["store"]["written_bytes"]
        assert saved > 0
        post("trim")
        branch = ask(review)
        assert branch["task"] == "review" and branch["priority"] == "background"
        assert branch["transient"] and branch["cached"] >= first["prompt"] - 5
        assert post("save")["store"]["written_bytes"] == saved
        sibling = history + [dict(role="assistant", content="OK"),
                             dict(role="user", content=" more" * 2200)]
        headers = {"X-oMLX-Cache-Store": "OFF"}
        row = ask(sibling, headers)
        assert row["transient"] and row["priority"] == "foreground"
        assert row["cached"] >= first["prompt"] - 5
        assert post("save")["store"]["written_bytes"] == saved
        assert not ask(sibling, headers, q4_persist=True)["transient"]
        assert post("flush")["store"]["written_bytes"] > saved
        assert stats()["errors"] == 0
        print("Review, read-only SSD hit, header opt-out and explicit re-enable passed")
