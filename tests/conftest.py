import pytest

from arbiter import agents


@pytest.fixture
def tmp_cache(monkeypatch):
    """Point the LLM response cache at a throwaway file inside tests/."""
    from pathlib import Path
    f = Path(__file__).with_name("_test_cache.jsonl")
    monkeypatch.setattr(agents, "CACHE_FILE", f)
    monkeypatch.setattr(agents, "_CACHE", None)
    yield f
    if f.exists():
        f.unlink()
