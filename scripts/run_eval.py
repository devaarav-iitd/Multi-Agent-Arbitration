"""Evaluate the adaptive multi-agent system on the 500-task set.

See docs/design.md for details.
"""
import argparse
import asyncio
import json
import random
import statistics as st
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from arbiter.agents import build_roster  # noqa: E402
from arbiter.system import Orchestrator  # noqa: E402
from arbiter.tasks import load_tasks  # noqa: E402


def acc(rows, key):
    return round(sum(r[key] for r in rows) / len(rows), 4)


async def main(a):
    tasks = load_tasks(seed=0)
    random.Random(a.order_seed).shuffle(tasks)        # interleave categories for online learning
    if a.limit:
        tasks = tasks[: a.limit]
    orch = Orchestrator(build_roster(a.backend, a.time_scale), parallel=not a.sequential)
    rows = []
    t0 = time.time()
    try:
        from arbiter.llm import ApiFatal, QuotaExhausted
    except Exception:                       # sim backend without SDKs installed
        ApiFatal = QuotaExhausted = ()
    for i, t in enumerate(tasks):
        try:
            tr = await orch.solve(t)
            base = await orch.baselines(t)
        except (QuotaExhausted, ApiFatal) as e:
            kind = "Daily/billing quota reached" if isinstance(e, QuotaExhausted) else "API error"
            print(f"\nSTOPPED at task {i}/{len(tasks)}: {kind}.\n  {str(e)[:300]}\n"
                  "Nothing was scored. Successful responses are saved in results/llm_cache.jsonl;\n"
                  "run the same command again after fixing the limit and it resumes from there.")
            sys.exit(2)
        orch.learn()
        tr.update({k: v for k, v in base.items() if k not in ("task_id", "category")})
        rows.append(tr)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(tasks)}  acc={acc(rows, 'correct'):.3f}  ({time.time() - t0:.0f}s)", flush=True)

    resp = list(orch.cache.values())
    errors = sum(1 for r in resp if r.error)
    calls = sum(r["calls"] for r in rows)
    ens_calls = sum(r["ensemble_calls"] for r in rows)
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    paths = defaultdict(int)
    for r in rows:
        paths[r["path"]] += 1
    lat = [r["latency_ms"] for r in rows]
    seq = [r["sequential_latency_ms"] for r in rows]
    ens_seq = [r["ensemble_sequential_ms"] for r in rows]
    evidence_cov = sum(1 for r in rows if (r["stage1_evidence"].get("claims_checked", 0) > 0
                                            or r["stage1_evidence"].get("public_examples_pass") is not None
                                            or "self_contradiction" in r["stage1_evidence"])) / len(rows)
    summary = {
        "backend": a.backend,
        "note": ("SIMULATED agents: accuracy/calls reflect the simulator's skill settings, "
                 "not real LLMs. Use --backend llm for reportable numbers.") if a.backend == "sim" else "real LLM run",
        "models": {k: getattr(v, "model", "sim") for k, v in orch.roster.items()},
        "agent_calls": len(resp),
        "agent_call_errors": errors,
        "warning": (f"{errors}/{len(resp)} agent calls returned no usable answer; check traces"
                    if resp and errors / len(resp) > 0.05 else None),
        "tasks": len(rows),
        "tasks_by_category": {k: len(v) for k, v in by_cat.items()},
        "llm_invocations": {"adaptive": calls, "fixed_ensemble": ens_calls,
                            "avoided_pct": round(100 * (1 - calls / ens_calls), 1),
                            "per_task_adaptive": round(calls / len(rows), 3)},
        "decision_paths": dict(paths),
        "accuracy": {"specialist_only": acc(rows, "specialist_only"), "judge_only": acc(rows, "judge_only"),
                     "ensemble_majority": acc(rows, "ensemble_majority"),
                     "ensemble_arbitrated": acc(rows, "ensemble_arbitrated"),
                     "adaptive_system": acc(rows, "correct")},
        "accuracy_by_category": {k: {"specialist_only": acc(v, "specialist_only"),
                                     "ensemble_majority": acc(v, "ensemble_majority"),
                                     "adaptive_system": acc(v, "correct")} for k, v in by_cat.items()},
        "latency_ms": {"adaptive_mean": round(st.mean(lat), 1),
                       "adaptive_same_calls_sequential_mean": round(st.mean(seq), 1),
                       "parallel_vs_sequential_reduction_pct": round(100 * (1 - st.mean(lat) / st.mean(seq)), 1),
                       "fixed_ensemble_sequential_mean": round(st.mean(ens_seq), 1),
                       "adaptive_vs_sequential_ensemble_reduction_pct": round(100 * (1 - st.mean(lat) / st.mean(ens_seq)), 1),
                       "time_scale": a.time_scale if a.backend == "sim" else 1.0},
        "contradictions_detected": sum(r["contradictions"] for r in rows),
        "evaluation_coverage": {"auto_graded_pct": 100.0, "evidence_check_applicable_pct": round(100 * evidence_cov, 1)},
        "final_thresholds": orch.th.snapshot(),
        "final_reliability": orch.rel.snapshot(),
    }
    ar = summary["accuracy"]
    summary["accuracy"]["gain_vs_specialist_pp"] = round(100 * (ar["adaptive_system"] - ar["specialist_only"]), 1)
    summary["accuracy"]["gain_vs_majority_pp"] = round(100 * (ar["adaptive_system"] - ar["ensemble_majority"]), 1)
    summary["accuracy"]["arbitration_vs_majority_pp"] = round(100 * (ar["ensemble_arbitrated"] - ar["ensemble_majority"]), 1)

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    tag = a.backend
    (out / f"summary_{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(out / f"traces_{tag}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["sim", "llm"], default="sim")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--time-scale", type=float, default=0.05, help="sim only: scales simulated latencies")
    ap.add_argument("--order-seed", type=int, default=1)
    ap.add_argument("--sequential", action="store_true", help="run stage-2 agents one after another")
    asyncio.run(main(ap.parse_args()))
