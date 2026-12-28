"""Exercise disconnect and idle-ownership checks without starting a model."""
import asyncio
import json

import httpx
import pytest

from weaveinfer.research.experiments.soak import _prompts, run

URL = "http://127.0.0.1:8080"


class FirstEvent(httpx.AsyncByteStream):
    def __init__(self, server, key):
        self.server = server
        self.key = key

    async def __aiter__(self):
        body = {"id": self.key, "choices": [{"finish_reason": None, "text": "5"}]}
        yield ("data: " + json.dumps(body) + "\n\n").encode()
        raise AssertionError("the client should have dropped the connection")

    async def aclose(self):
        self.server.closed += 1


class FakeWeaveInfer:
    def __init__(self, issue=None):
        self.issue = issue
        self.submitted = self.closed = self.pending = 0

    def health(self):
        problem = self.issue if self.closed else None
        cold = {"entries": 2, "free": 1, "capacity": 3, "bytes_per_slot": 1024, "used_bytes": 2048,
                "offloads": self.closed + 7, "restores": self.closed, "prefetches": self.closed,
                "prefetch_hits": self.closed, "prefetch_waits": 0}
        return {
            "status": "ok", "fault": "failed" if problem == "fault" else None,
            "requests_total": self.submitted, "requests_completed": self.submitted,
            "requests_cancelled": 0 if problem == "cancel" else self.closed,
            "running": 0, "waiting": 0, "cache_used_blocks": 6,
            "prefix_shared_blocks": 5 if problem == "kv" else 6, "cache_free_blocks": 2,
            "prefix_cache_hits": self.closed * 2, "prefix_evictions": self.closed,
            "hybrid_state": {"backend": "pool", "capacity": 4, "free": 1 if problem == "slots" else 2,
                             "snapshots": 2, "active": 0, "leases": 0, "pending": self.pending,
                             "aborts": 0, "duplicate_releases": 0},
            "checkpoints": {"hot_entries": 2, "entries": 4, "radix": {"entries": 4}, "cold": cold},
        }

    async def __call__(self, request):
        if request.url.path == "/readyz":
            return httpx.Response(200, json={"ready": True, "model": "test"})
        if request.url.path == "/healthz":
            health = self.health()
            self.pending = 0
            return httpx.Response(200, json=health)
        assert request.url.path == "/v1/completions"
        req = json.loads(request.content)
        if req["max_tokens"] == 0:
            return httpx.Response(422)
        if not req["prompt"]:
            return httpx.Response(400)
        self.submitted += 1
        key = str(self.submitted)
        if req.get("stream"):
            self.pending = 1
            return httpx.Response(200, stream=FirstEvent(self, key))
        return httpx.Response(200, json={"id": key, "model": "test", "choices": [{"finish_reason": "length"}],
                                        "usage": {"prompt_tokens": 77, "completion_tokens": req["max_tokens"]}})


def test_soak_covers_disconnect_and_queue_with_independent_cycles(tmp_path):
    server = FakeWeaveInfer()
    output = tmp_path / "reports" / "soak.json"
    report = asyncio.run(run(URL, "test", 2, 4, output, transport=httpx.MockTransport(server)))
    assert report == json.loads(output.read_text())
    assert report["status"] == "passed"
    assert report["accepted"] == 14 and report["completed"] == 12
    assert report["rejected_invalid"] == report["cancelled"] == server.closed == 2
    assert [c["invalid_status"] for c in report["cycles"]] == [400, 422]
    assert report["cold_delta"]["offloads"] == report["cold_delta"]["restores"] == 2
    assert report["prefix_hits"] == 4 and report["evictions"] == 2
    assert all(c["drained"]["pending"] == c["drained"]["unaccounted_kv"] == 0 for c in report["cycles"])
    with pytest.raises(FileExistsError):
        asyncio.run(run(URL, "test", 1, 4, output, transport=httpx.MockTransport(server)))


@pytest.mark.parametrize(("issue", "match"), [
    ("kv", "KV blocks"), ("slots", "state slots"), ("fault", "engine fault"), ("cancel", "cancellation"),
])
def test_leaks_and_missing_cancellation_leave_failed_artifact(tmp_path, issue, match):
    output = tmp_path / "bad.json"
    with pytest.raises(ValueError, match=match):
        asyncio.run(run(URL, "test", 1, 1, output, transport=httpx.MockTransport(FakeWeaveInfer(issue))))
    assert json.loads(output.read_text())["status"] == "failed"


def test_prompts_share_a_prefix_and_reject_nonlocal_urls(tmp_path):
    prime, fork, stream, batch = _prompts(1, 4)
    assert prime[:200] == fork[:200] == stream[:200] and len(prime) > len(fork)
    assert len(set(batch)) == 4
    assert _prompts(1, 4) == (prime, fork, stream, batch) != _prompts(2, 4)
    with pytest.raises(ValueError, match="loopback"):
        asyncio.run(run("https://example.com", "test", 1, 1, tmp_path / "unused.json"))
