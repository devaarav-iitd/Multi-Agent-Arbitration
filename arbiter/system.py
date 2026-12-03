"""Adaptive orchestrator.

See docs/design.md for details.
"""
from __future__ import annotations

import asyncio
import json

from .arbitration import arbitrate, evidence_factor, majority_vote
from .reliability import AdaptiveThresholds, Reliability
from .verify import grade, normalize


class Orchestrator:
    def __init__(self, roster: dict, parallel: bool = True, min_reliability: float = 0.60):
        self.roster, self.parallel, self.min_rel = roster, parallel, min_reliability
        self.rel = Reliability()
        self.th = AdaptiveThresholds()
        self.cache: dict[tuple[str, str], object] = {}
        self.ev_cache: dict[str, dict] = {}

    async def _call(self, agent: str, task: dict):
        k = (agent, task["id"])
        if k not in self.cache:
            self.cache[k] = await self.roster[agent].solve(task)
        return self.cache[k]

    async def _stage(self, agents: list[str], task: dict) -> tuple[list, float]:
        """Run a stage. Its latency is computed from each call's recorded
        latency (slowest call if parallel, sum if sequential), so runs that
        resume from the response cache still report real API latencies."""
        if self.parallel:
            res = list(await asyncio.gather(*(self._call(a, task) for a in agents)))
        else:
            res = [await self._call(a, task) for a in agents]
        lat = [r.latency_ms for r in res]
        return res, (max(lat) if self.parallel else sum(lat))

    async def _deliberate(self, task: dict, arb: dict, responses: list):
        judge = self.roster["judge"]
        if hasattr(judge, "deliberate"):
            return await judge.deliberate(task, arb, responses)
        # Default: the judge's own answer wins if it is among the candidates,
        # else the arbitration winner stands.
        jr = next((r for r in responses if r.agent == "judge"), None)
        cands = {d["answer"] for d in arb["details"] if d["answer"] is not None}
        if jr is not None and normalize(task, jr.answer) in cands and evidence_factor(task, jr, self.ev_cache.setdefault(task["id"], {}))[0] >= 0.5:
            return jr.answer
        return arb["answer"]

    async def solve(self, task: dict) -> dict:
        cat = task["category"]
        spec = f"{cat}_specialist"
        trace = {"task_id": task["id"], "category": cat}
        (r1,), t1 = await self._stage([spec], task)
        ef, ev = evidence_factor(task, r1, self.ev_cache.setdefault(task["id"], {}))
        accept = (r1.confidence >= self.th.accept[cat] and ef >= 0.95
                  and self.rel.mean(spec, cat) >= self.min_rel)
        calls, wall, responses = 1, t1, [r1]
        if accept:
            final, path, arb = r1.answer, "accepted_stage1", None
        else:
            more, t2 = await self._stage(["generalist", "judge"], task)
            responses += more
            calls += 2
            wall += t2
            arb = arbitrate(task, responses, self.rel, self.ev_cache.setdefault(task["id"], {}))
            final, path = arb["answer"], "arbitrated"
            if arb["answer"] is None or arb["margin"] < self.th.margin[cat]:
                final = await self._deliberate(task, arb, responses)
                path = "judge_deliberation"

        correct = grade(task, final)
        self._pending = (task, responses, path, arb, correct)

        trace.update({"path": path, "calls": calls, "correct": correct,
                      "latency_ms": round(wall, 1),
                      "sequential_latency_ms": round(sum(r.latency_ms for r in responses), 1),
                      "stage1_confidence": round(r1.confidence, 3), "stage1_evidence": ev,
                      "contradictions": len(arb["contradictions"]) if arb else 0,
                      "margin": arb["margin"] if arb else None,
                      "tokens": sum(r.tokens for r in responses)})
        return trace

    def learn(self) -> None:
        """Update reliability and thresholds from the last task's graded outcome."""
        task, responses, path, arb, correct = self._pending
        cat = task["category"]
        for r in responses:
            self.rel.update(r.agent, cat, grade(task, r.answer))
        if path == "accepted_stage1":
            self.th.record_accept(cat, correct)
        else:
            self.th.record_arbitration(cat, arb["margin"], correct)

    async def baselines(self, task: dict) -> dict:
        cat = task["category"]
        panel = [f"{cat}_specialist", "generalist", "judge"]
        rs, _ = await self._stage(panel, task)
        g = {r.agent: grade(task, r.answer) for r in rs}
        return {"task_id": task["id"], "category": cat,
                "specialist_only": g[panel[0]], "judge_only": g["judge"],
                "ensemble_majority": grade(task, majority_vote(task, rs)),
                "ensemble_arbitrated": grade(task, arbitrate(task, rs, self.rel, self.ev_cache.setdefault(task["id"], {}))["answer"]),
                "ensemble_calls": 3,
                "ensemble_sequential_ms": round(sum(r.latency_ms for r in rs), 1),
                "ensemble_parallel_ms": round(max(r.latency_ms for r in rs), 1)}
