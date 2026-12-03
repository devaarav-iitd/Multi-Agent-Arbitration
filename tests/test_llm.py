import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

from arbiter import llm
from arbiter.agents import LLMAgent
from arbiter.tasks import load_tasks


def test_env_file_loading(monkeypatch):
    for k in ("OPENAI_API_KEY", "CHEAP_MODEL", "LLM_PROVIDER"):
        monkeypatch.setenv(k, "x")      # so monkeypatch restores them afterwards
        monkeypatch.delenv(k)
    env = Path(__file__).with_name("_test.env")   # no temp dir needed
    env.write_text("# comment\nOPENAI_API_KEY='sk-test'\nCHEAP_MODEL=my-model\n", encoding="utf-8")
    try:
        llm.load_env(env)
    finally:
        env.unlink()
    assert llm.os.environ["OPENAI_API_KEY"] == "sk-test"
    monkeypatch.setattr(llm, "load_env", lambda path=None: None)
    assert llm.provider() == "openai" and llm.model("cheap") == "my-model"


class FakeResponses:
    async def create(self, **kw):
        assert kw["model"] and kw["instructions"] and kw["input"]
        out = json.dumps({"answer": 42, "confidence": 0.9, "claims": [{"expr": "6*7", "value": 42}]})
        return SimpleNamespace(output_text=out, usage=SimpleNamespace(input_tokens=10, output_tokens=5))


def test_openai_agent_path(monkeypatch, tmp_cache):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    agent = LLMAgent("reasoning_specialist", "reasoning")
    agent.llm.client = SimpleNamespace(responses=FakeResponses())
    task = next(t for t in load_tasks() if t["kind"] == "numeric")
    r = asyncio.run(agent.solve(task))
    assert r.error is None and r.answer == 42 and r.tokens == 15


class Err(Exception):
    def __init__(self, code, msg):
        super().__init__(msg)
        self.status_code = code


def test_classify_errors():
    assert llm.classify(Err(429, "Rate limit reached ... requests per day (RPD): Limit 50")) == "quota"
    assert llm.classify(Err(429, "You exceeded your current quota (insufficient_quota)")) == "quota"
    assert llm.classify(Err(429, "Rate limit reached for requests per min")) == "retry"
    assert llm.classify(Err(404, "model not found")) == "fatal"
    assert llm.classify(Err(503, "overloaded")) == "retry"


def test_quota_stops_instead_of_scoring(monkeypatch, tmp_cache):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    class Quota:
        async def create(self, **kw):
            raise Err(429, "Rate limit reached on requests per day (RPD)")

    agent = LLMAgent("reasoning_specialist", "reasoning")
    agent.llm.client = SimpleNamespace(responses=Quota())
    task = next(t for t in load_tasks() if t["kind"] == "numeric")
    try:
        asyncio.run(agent.solve(task))
        assert False, "should have raised"
    except llm.QuotaExhausted:
        pass


def test_retry_then_cache(monkeypatch, tmp_cache):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    async def no_sleep(_):
        return None
    monkeypatch.setattr(llm.asyncio, "sleep", no_sleep)
    calls = {"n": 0}

    class Flaky(FakeResponses):
        async def create(self, **kw):
            calls["n"] += 1
            if calls["n"] == 1:
                raise Err(503, "overloaded")
            return await super().create(**kw)

    agent = LLMAgent("reasoning_specialist", "reasoning")
    agent.llm.client = SimpleNamespace(responses=Flaky())
    task = next(t for t in load_tasks() if t["kind"] == "numeric")
    assert asyncio.run(agent.solve(task)).answer == 42 and calls["n"] == 2
    assert asyncio.run(agent.solve(task)).answer == 42 and calls["n"] == 2   # served from cache
