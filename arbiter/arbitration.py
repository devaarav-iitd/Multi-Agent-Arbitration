"""Claim-level arbitration with evidence verification and contradiction detection.

See docs/design.md for details.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations

from .verify import check_arithmetic_claim, check_public_examples, normalize, parse_number


def evidence_factor(task: dict, r, cache: dict) -> tuple[float, dict]:
    if r.answer is None or r.error:
        return 0.0, {"error": r.error or "no answer"}
    kind = task["kind"]
    if kind == "numeric":
        checks = [check_arithmetic_claim(c) for c in r.claims if isinstance(c, dict)]
        checkable = [c for c in checks if c is not None]
        bad = sum(c is False for c in checkable)
        ans = parse_number(r.answer)
        vals = [parse_number(c.get("value")) for c in r.claims if isinstance(c, dict) and "value" in c]
        consistent = ans is not None and any(v is not None and abs(v - ans) < 1e-6 for v in vals)
        f = 1.0 if bad == 0 else 0.15
        f *= 1.0 if consistent or not vals else 0.5
        return f, {"claims_checked": len(checkable), "claims_failed": bad, "answer_matches_claim": consistent}
    if kind == "code":
        key = normalize(task, r.answer)
        if key not in cache:
            cache[key] = check_public_examples(task, key)
        frac = cache[key]
        return (0.6 if frac is None else 0.15 + 0.85 * frac), {"public_examples_pass": frac}
    choice = normalize(task, r.answer)
    verdicts = {c.get("option"): bool(c.get("verdict")) for c in r.claims if isinstance(c, dict) and "option" in c}
    if verdicts and not verdicts.get(choice, False):
        return 0.4, {"self_contradiction": True}
    return 1.0, {"self_contradiction": False}


def detect_contradictions(task: dict, responses: list) -> list[dict]:
    out = []
    for a, b in combinations(responses, 2):
        na, nb = normalize(task, a.answer), normalize(task, b.answer)
        if na is not None and nb is not None and na != nb:
            out.append({"type": "final_answer", "agents": [a.agent, b.agent]})
        if task["kind"] == "mcq":
            va = {c.get("option"): c.get("verdict") for c in a.claims if isinstance(c, dict) and "option" in c}
            vb = {c.get("option"): c.get("verdict") for c in b.claims if isinstance(c, dict) and "option" in c}
            for o in set(va) & set(vb):
                if bool(va[o]) != bool(vb[o]):
                    out.append({"type": "option_verdict", "option": o, "agents": [a.agent, b.agent]})
        if task["kind"] == "numeric":
            ea = {str(c.get("expr")).replace(" ", ""): parse_number(c.get("value")) for c in a.claims if isinstance(c, dict) and "expr" in c}
            eb = {str(c.get("expr")).replace(" ", ""): parse_number(c.get("value")) for c in b.claims if isinstance(c, dict) and "expr" in c}
            for e in set(ea) & set(eb):
                if ea[e] is not None and eb[e] is not None and abs(ea[e] - eb[e]) > 1e-6:
                    out.append({"type": "claim_value", "expr": e, "agents": [a.agent, b.agent]})
    return out


def arbitrate(task: dict, responses: list, reliability, cache: dict | None = None) -> dict:
    cache = {} if cache is None else cache
    cat = task["category"]
    scores = defaultdict(float)
    rep = {}
    details = []
    for r in responses:
        ef, ev = evidence_factor(task, r, cache)
        w = reliability.mean(r.agent, cat) * max(0.05, r.confidence) * ef
        details.append({"agent": r.agent, "answer": normalize(task, r.answer), "confidence": round(r.confidence, 3),
                        "reliability": round(reliability.mean(r.agent, cat), 3), "evidence": ev, "weight": round(w, 4)})
        if task["kind"] == "mcq":
            for c in r.claims:
                if isinstance(c, dict) and c.get("option") and c.get("verdict"):
                    scores[c["option"]] += w * 0.5            # claim-level support
            key = normalize(task, r.answer)
            if key:
                scores[key] += w                              # final-answer support
                rep.setdefault(key, r.answer)
        else:
            key = normalize(task, r.answer)
            if key is not None:
                scores[key] += w
                rep.setdefault(key, r.answer)

    if not scores:
        return {"answer": None, "margin": 0.0, "details": details, "contradictions": []}
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    total = sum(v for _, v in ranked) or 1.0
    margin = (ranked[0][1] - (ranked[1][1] if len(ranked) > 1 else 0.0)) / total
    return {"answer": rep.get(ranked[0][0], ranked[0][0]), "margin": round(margin, 4),
            "n_candidates": len(ranked), "details": details,
            "contradictions": detect_contradictions(task, responses)}


def majority_vote(task: dict, responses: list):
    """Baseline: unweighted vote, ties broken by the first responder."""
    votes = defaultdict(int)
    rep = {}
    for r in responses:
        k = normalize(task, r.answer)
        if k is not None:
            votes[k] += 1
            rep.setdefault(k, r.answer)
    if not votes:
        return None
    return rep[max(votes, key=votes.get)]
