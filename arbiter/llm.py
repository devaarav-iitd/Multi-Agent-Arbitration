"""Small LLM client that works with OpenAI or Anthropic.

Keys and settings come from environment variables or a local .env file
(see .env.example). The .env file is git-ignored; never commit it.

    LLM_PROVIDER   openai | anthropic   (default: openai if OPENAI_API_KEY is set)
    OPENAI_API_KEY / ANTHROPIC_API_KEY
    CHEAP_MODEL    model for specialists / generalist
    STRONG_MODEL   model for the judge
"""
from __future__ import annotations

import asyncio
import os
import random
from pathlib import Path

DEFAULTS = {
    "openai": {"cheap": "gpt-6-luna", "strong": "gpt-6.1-sol"},
    "anthropic": {"cheap": "claude-haiku-5-5", "strong": "claude-sonnet-5-5"},
}


def load_env(path: str | Path | None = None) -> None:
    """Read KEY=VALUE lines from .env without overriding real env vars."""
    p = Path(path) if path else Path(__file__).resolve().parents[1] / ".env"
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def provider() -> str:
    load_env()
    p = os.environ.get("LLM_PROVIDER", "").lower()
    if p:
        return p
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    raise RuntimeError("No API key found. Copy .env.example to .env and set OPENAI_API_KEY.")


def model(tier: str = "cheap") -> str:
    env = {"cheap": "CHEAP_MODEL", "strong": "STRONG_MODEL"}[tier]
    return os.environ.get(env) or DEFAULTS[provider()][tier]


class QuotaExhausted(RuntimeError):
    """Daily / billing quota used up. Retrying won't help until it resets."""


class ApiFatal(RuntimeError):
    """Bad key, unknown model, no access. Retrying won't help."""


def classify(e: Exception) -> str:
    """'quota', 'fatal' or 'retry'."""
    msg = str(e).lower()
    code = getattr(e, "status_code", None)
    if code == 429:
        if "per day" in msg or "insufficient_quota" in msg or "billing" in msg or "quota" in msg:
            return "quota"
        return "retry"
    if code in (400, 401, 403, 404):
        return "fatal"
    return "retry"           # 5xx, timeouts, dropped connections


class AsyncLLM:
    max_retries = 6

    def __init__(self, model_name: str | None = None, tier: str = "cheap"):
        self.provider = provider()
        self.model = model_name or model(tier)
        if self.provider == "openai":
            from openai import AsyncOpenAI
            self.client = AsyncOpenAI()
        elif self.provider == "anthropic":
            import anthropic
            self.client = anthropic.AsyncAnthropic()
        else:
            raise ValueError(f"unknown LLM_PROVIDER {self.provider!r}")

    async def complete(self, system: str, user: str, max_tokens: int = 1500) -> tuple[str, int]:
        """Returns (text, total tokens). Retries rate limits and server errors
        with backoff; raises QuotaExhausted / ApiFatal when retrying is pointless."""
        for attempt in range(self.max_retries):
            try:
                return await self._call(system, user, max_tokens)
            except Exception as e:
                kind = classify(e)
                if kind == "quota":
                    raise QuotaExhausted(str(e)) from e
                if kind == "fatal" or attempt == self.max_retries - 1:
                    raise ApiFatal(str(e)) from e
                await asyncio.sleep(min(60.0, 2 ** attempt + random.random()))

    async def _call(self, system: str, user: str, max_tokens: int) -> tuple[str, int]:
        if self.provider == "openai":
            r = await self.client.responses.create(model=self.model, instructions=system, input=user,
                                                   max_output_tokens=max_tokens)
            u = r.usage
            return r.output_text, (u.input_tokens + u.output_tokens) if u else 0
        r = await self.client.messages.create(model=self.model, max_tokens=max_tokens, system=system,
                                              messages=[{"role": "user", "content": user}])
        return r.content[0].text, r.usage.input_tokens + r.usage.output_tokens
