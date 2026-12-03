"""Specialist agents.

See docs/design.md for details.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import random
import re
import time
from pathlib import Path
from dataclasses import dataclass, field

from .tasks import render_prompt

ROLES = {
    "reasoning": "You are a careful math word-problem solver. Show each calculation as a claim.",
    "coding": "You are an expert Python engineer. Write correct, complete functions.",
    "security": "You are a cybersecurity specialist (CISSP-level).",
    "architecture": "You are a senior distributed-systems architect.",
    "generalist": "You are a strong generalist problem solver.",
}

FORMAT = {
    "numeric": ('Reply with JSON only: {"claims": [{"text": "...", "expr": "16-3-4", "value": 9}, ...], '
                '"answer": <final number>, "confidence": <0-1>}. Every calculation must be a claim with '
                'a plain arithmetic expr.'),
    "mcq": ('Reply with JSON only: {"claims": [{"option": "A", "verdict": true|false, "text": "why"}, '
            '... one per option], "answer": "<letter>", "confidence": <0-1>}.'),
    "code": ('Reply with JSON only: {"answer": "<full python function as a string>", '
             '"claims": [{"text": "key assumption or edge case"}], "confidence": <0-1>}.'),
}


@dataclass
class AgentResponse:
    agent: str
    answer: object
    confidence: float
    claims: list = field(default_factory=list)
    latency_ms: float = 0.0
    tokens: int = 0
    error: str | None = None


def _parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0)) if m else {}


CACHE_FILE = Path(__file__).resolve().parents[1] / "results" / "llm_cache.jsonl"
_CACHE: dict | None = None


def _cache() -> dict:
    global _CACHE
    if _CACHE is None:
        _CACHE = {}
        if CACHE_FILE.exists():
            for line in CACHE_FILE.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    d = json.loads(line)
                    _CACHE[d["key"]] = d
    return _CACHE


class LLMAgent:
    """Real LLM agent (OpenAI or Anthropic, see llm.py).

    Successful responses are cached in results/llm_cache.jsonl, so a run that
    stops (quota, crash, Ctrl+C) resumes where it left off.
    """

    def __init__(self, name: str, role: str, tier: str = "cheap"):
        from .llm import AsyncLLM
        self.name, self.role = name, role
        self.llm = AsyncLLM(tier=tier)
        self.model = self.llm.model

    async def solve(self, task: dict) -> AgentResponse:
        from .llm import ApiFatal, QuotaExhausted
        key = f"{self.llm.provider}|{self.model}|{self.role}|{task['id']}"
        hit = _cache().get(key)
        if hit:
            return AgentResponse(self.name, hit["answer"], hit["confidence"], hit["claims"],
                                 hit["latency_ms"], hit["tokens"])
        t0 = time.perf_counter()
        try:
            text, tokens = await self.llm.complete(
                ROLES[self.role], render_prompt(task) + "\n\n" + FORMAT[task["kind"]])
        except (QuotaExhausted, ApiFatal):
            raise                                   # stop the run, don't score it as wrong
        lat = (time.perf_counter() - t0) * 1000
        try:
            d = _parse_json(text)
            r = AgentResponse(self.name, d.get("answer"), float(d.get("confidence", 0.5)),
                              d.get("claims", []), lat, tokens)
        except Exception as e:                      # the model's output was malformed: a real failure
            return AgentResponse(self.name, None, 0.0, [], lat, tokens, f"parse: {e}")
        entry = {"key": key, "answer": r.answer, "confidence": r.confidence, "claims": r.claims,
                 "latency_ms": lat, "tokens": tokens}
        _cache()[key] = entry
        CACHE_FILE.parent.mkdir(exist_ok=True)
        with open(CACHE_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str) + "\n")
        return r


def _u(*keys) -> float:
    """Deterministic uniform(0,1) from keys."""
    h = hashlib.sha256("|".join(map(str, keys)).encode()).hexdigest()
    return int(h[:12], 16) / 16 ** 12


def _mutate_code(canonical: str, entry: str, prompt: str, seed: float) -> str:
    muts = [("<=", "<"), ("<", "<="), (">=", ">"), (">", ">="), ("+ 1", ""), ("- 1", ""),
            ("True", "False"), ("==", "!="), ("[1:]", "[2:]"), ("0", "1")]
    order = sorted(muts, key=lambda m: _u(seed, m))
    for a, b in order:
        if a in canonical:
            return canonical.replace(a, b, 1)
    return "    return None\n"


class SimAgent:
    """Offline agent. P(correct) = sigmoid(logit(skill[category]) - 2.5*(difficulty-0.5)),
    where difficulty is shared by all agents for a task (errors are correlated).
    Confidence is informative but noisy and shifted by `overconfidence`.
    Wrong numeric answers usually come with one corrupted calculation claim
    (detectable); some are 'consistent but wrong setup' (not detectable)."""

    def __init__(self, name: str, skills: dict, latency_ms: float, overconfidence: float = 0.0,
                 time_scale: float = 1.0, seed: int = 0):
        self.name, self.skills, self.latency_ms = name, skills, latency_ms
        self.overconf, self.time_scale, self.seed = overconfidence, time_scale, seed

    async def solve(self, task: dict) -> AgentResponse:
        rnd = random.Random(f"{self.seed}|{self.name}|{task['id']}")
        lat = self.latency_ms * math.exp(rnd.gauss(0, 0.25)) * self.time_scale   # actual sleep, ms
        t0 = time.perf_counter()
        await asyncio.sleep(lat / 1000)
        lat = (time.perf_counter() - t0) * 1000

        diff = _u("difficulty", task["id"])
        s = min(0.995, max(0.005, self.skills[task["category"]]))
        p = 1 / (1 + math.exp(-(math.log(s / (1 - s)) - 2.5 * (diff - 0.5))))
        correct = rnd.random() < p
        conf = min(1.0, max(0.0, (rnd.betavariate(7, 2) if correct else rnd.betavariate(3.5, 3)) + self.overconf))

        kind = task["kind"]
        if kind == "numeric":
            steps = [dict(s_) for s_ in task["meta"]["reference_steps"]] or [{"expr": str(task["gold"]), "value": task["gold"]}]
            ans = task["gold"]
            if not correct:
                delta = rnd.choice([-1, 1]) * max(1, round(abs(task["gold"]) * rnd.uniform(0.05, 0.5)))
                ans = task["gold"] + delta
                last = steps[-1]
                if rnd.random() < 0.6:                  # arithmetic slip: claim value is wrong (detectable)
                    last["value"] = ans
                else:                                   # wrong setup: arithmetic is consistent (undetectable)
                    last["expr"], last["value"] = f"({last['expr']}) + ({delta})", ans
            claims = [{"text": f"{x['expr']} = {x['value']}", **x} for x in steps]
            return AgentResponse(self.name, ans, conf, claims, lat)

        if kind == "mcq":
            opts = list(task["meta"]["options"])
            if correct:
                ans = task["gold"]
            else:
                wrong = [o for o in opts if o != task["gold"]]
                trap = wrong[int(_u("trap", task["id"]) * len(wrong))]   # shared attractive distractor
                ans = trap if rnd.random() < 0.5 else rnd.choice(wrong)
            claims = [{"option": o, "verdict": o == ans} for o in opts]
            if rnd.random() < 0.3:                      # partially-right reasoning: also endorses the key
                claims = [{"option": o, "verdict": o in (ans, task["gold"])} for o in opts]
            return AgentResponse(self.name, ans, conf, claims, lat)

        entry = task["meta"]["entry_point"]
        body = task["meta"]["canonical"] if correct else _mutate_code(task["meta"]["canonical"], entry, task["prompt"], rnd.random())
        return AgentResponse(self.name, body, conf, [{"text": "handles edge cases"}], lat)


def build_roster(backend: str = "sim", time_scale: float = 0.05) -> dict:
    """Agent pool: one specialist per category, a generalist and a judge."""
    if backend == "llm":
        roster = {f"{c}_specialist": LLMAgent(f"{c}_specialist", c)
                  for c in ("reasoning", "coding", "security", "architecture")}
        roster["generalist"] = LLMAgent("generalist", "generalist")
        roster["judge"] = LLMAgent("judge", "generalist", tier="strong")
        return roster

    base = {"reasoning": 0.55, "coding": 0.55, "security": 0.60, "architecture": 0.60}
    roster = {}
    for c, lat in [("reasoning", 1400), ("coding", 2200), ("security", 900), ("architecture", 900)]:
        sk = {k: (0.82 if k == c else v) for k, v in base.items()}
        roster[f"{c}_specialist"] = SimAgent(f"{c}_specialist", sk, lat, 0.0, time_scale)
    roster["generalist"] = SimAgent("generalist", {k: 0.72 for k in base}, 1600, 0.10, time_scale)
    roster["judge"] = SimAgent("judge", {k: 0.86 for k in base}, 3000, -0.05, time_scale)
    return roster
