"""The 500-task evaluation set.

See docs/design.md for details.
"""
from __future__ import annotations

import gzip
import json
import random
import re
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
COUNTS = {"reasoning": 150, "coding": 164, "security": 146, "architecture": 40}


def _gsm8k_steps(solution: str) -> list[dict]:
    """GSM8K solutions annotate each calculation as <<expr=value>>."""
    out = []
    for expr, val in re.findall(r"<<([^=<>]+)=([^<>]+)>>", solution):
        try:
            out.append({"expr": expr.strip(), "value": float(val.replace(",", ""))})
        except ValueError:
            pass
    return out


def load_tasks(seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    tasks: list[dict] = []

    gsm = [json.loads(l) for l in open(DATA / "raw" / "test.jsonl", encoding="utf-8")]
    for i, r in enumerate(rng.sample(gsm, COUNTS["reasoning"])):
        gold = float(r["answer"].split("####")[-1].strip().replace(",", ""))
        tasks.append({"id": f"reasoning-{i:03d}", "category": "reasoning", "kind": "numeric",
                      "prompt": r["question"], "gold": gold,
                      "meta": {"reference_steps": _gsm8k_steps(r["answer"])}})

    with gzip.open(DATA / "raw" / "HumanEval.jsonl.gz", "rt", encoding="utf-8") as f:
        he = [json.loads(l) for l in f]
    for r in he[: COUNTS["coding"]]:
        tasks.append({"id": r["task_id"].replace("/", "-").lower(), "category": "coding", "kind": "code",
                      "prompt": r["prompt"], "gold": None,
                      "meta": {"entry_point": r["entry_point"], "test": r["test"],
                               "canonical": r["canonical_solution"]}})

    cm = json.load(open(DATA / "raw" / "CyberMetric-500-v1.json", encoding="utf-8"))["questions"]
    for i, r in enumerate(rng.sample(cm, COUNTS["security"])):
        tasks.append({"id": f"security-{i:03d}", "category": "security", "kind": "mcq",
                      "prompt": r["question"], "gold": r["solution"].strip().upper()[:1],
                      "meta": {"options": r["answers"]}})

    arch = json.load(open(DATA / "architecture_mcq.json", encoding="utf-8"))
    for i, r in enumerate(arch[: COUNTS["architecture"]]):
        tasks.append({"id": f"architecture-{i:03d}", "category": "architecture", "kind": "mcq",
                      "prompt": r["q"], "gold": r["a"], "meta": {"options": r["o"]}})
    return tasks


def render_prompt(task: dict) -> str:
    if task["kind"] == "mcq":
        opts = "\n".join(f"{k}. {v}" for k, v in task["meta"]["options"].items())
        return f"{task['prompt']}\n{opts}"
    if task["kind"] == "code":
        return ("Complete this Python function. Return the full function definition.\n\n"
                + task["prompt"])
    return task["prompt"]
