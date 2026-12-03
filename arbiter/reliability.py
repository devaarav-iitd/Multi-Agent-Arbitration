"""Reliability tracking and adaptive thresholds.

See docs/design.md for details.
"""
from __future__ import annotations

from collections import defaultdict, deque


class Reliability:
    def __init__(self, prior: tuple[float, float] = (2.0, 2.0)):
        self.ab = defaultdict(lambda: list(prior))

    def mean(self, agent: str, cat: str) -> float:
        a, b = self.ab[(agent, cat)]
        return a / (a + b)

    def n(self, agent: str, cat: str) -> float:
        a, b = self.ab[(agent, cat)]
        return a + b

    def update(self, agent: str, cat: str, correct: bool) -> None:
        self.ab[(agent, cat)][0 if correct else 1] += 1

    def snapshot(self) -> dict:
        return {f"{a}|{c}": round(v[0] / sum(v), 3) for (a, c), v in sorted(self.ab.items())}


class AdaptiveThresholds:
    def __init__(self, accept_conf: float = 0.80, margin: float = 0.15, target_precision: float = 0.92,
                 window: int = 25, step: float = 0.02):
        self.accept = defaultdict(lambda: accept_conf)
        self.margin = defaultdict(lambda: margin)
        self.target, self.step = target_precision, step
        self.acc_hist = defaultdict(lambda: deque(maxlen=window))
        self.arb_hist = defaultdict(lambda: deque(maxlen=window))

    def record_accept(self, cat: str, correct: bool) -> None:
        h = self.acc_hist[cat]
        h.append(correct)
        if len(h) >= 8:
            prec = sum(h) / len(h)
            if prec < self.target:
                self.accept[cat] = min(0.99, self.accept[cat] + self.step)
            else:
                self.accept[cat] = max(0.50, self.accept[cat] - self.step / 4)

    def record_arbitration(self, cat: str, margin: float, correct: bool) -> None:
        h = self.arb_hist[cat]
        h.append((margin, correct))
        narrow = [c for m, c in h if m < self.margin[cat] * 2]
        if len(narrow) >= 5:
            if sum(narrow) / len(narrow) < self.target:
                self.margin[cat] = min(0.6, self.margin[cat] + self.step)
            else:
                self.margin[cat] = max(0.02, self.margin[cat] - self.step / 4)

    def snapshot(self) -> dict:
        return {"accept_conf": {k: round(v, 3) for k, v in self.accept.items()},
                "margin": {k: round(v, 3) for k, v in self.margin.items()}}
