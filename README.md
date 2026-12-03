# Adaptive Multi-Agent LLM Orchestration & Arbitration

Specialist LLM agents (reasoning, coding, security, architecture), a generalist
and a stronger judge. A **reliability-aware router** sends each task to its
specialist first and only escalates when confidence, evidence or track record
is weak. Escalated tasks run the extra agents **in parallel**, and a
**claim-level arbiter** decides between them. It re-checks claims against
evidence and detects contradictions between agents, and its thresholds adapt
online.

```
task ─► router ─► specialist ──(confident + evidence passes + reliable)──► ACCEPT (1 call)
                     │ otherwise
                     ▼
         generalist ║ judge   (parallel)
                     ▼
   claim-level arbitration: weight = reliability × confidence × evidence
   contradiction detection · margin check ─(margin < adaptive threshold)─► judge deliberation
                     ▼
     grade ─► update Beta reliability + adaptive thresholds (after the decision)
```

## Evaluation set (500 tasks, all auto-graded)

| category | source | n | grader | evidence available to the arbiter |
|---|---|---|---|---|
| reasoning | GSM8K test (`openai/grade-school-math`) | 150 | exact number | each calculation claim is re-computed (safe AST eval) |
| coding | HumanEval (`openai/human-eval`) | 164 | hidden unit tests, executed | the examples in the prompt's docstring (70 tasks have them) |
| security | CyberMetric-500 (`cybermetric/CyberMetric`) | 146 | answer key | per-option verdict consistency |
| architecture | authored for this repo (`data/architecture_mcq.json`) | 40 | answer key | per-option verdict consistency |

The arbiter never sees gold answers or hidden tests. They are used only to score
each decision and, after the decision, to update reliability. Evaluation is
prequential (decide first, then learn).

## Run

```bash
pip install -r requirements.txt
python -m pytest -q
python scripts/run_eval.py --backend sim                        # offline pipeline check, no API key
ANTHROPIC_API_KEY=... python scripts/run_eval.py --backend claude --limit 100
ANTHROPIC_API_KEY=... python scripts/run_eval.py --backend claude          # all 500
```

`claude` backend: specialists and the generalist use `ARBITER_CHEAP_MODEL`
(default `claude-haiku-5-5`), and the judge uses `ARBITER_STRONG_MODEL`
(default `claude-sonnet-5-5`).

## What is measured (`results/summary_<backend>.json`)

- **LLM invocations avoided**: adaptive calls compared with a fixed 3-agent
  ensemble (specialist + generalist + judge on every task).
- **Accuracy** of five setups on the same agent outputs:
  - specialist only
  - judge only
  - majority vote over the ensemble
  - ensemble with claim-level arbitration
  - the full adaptive system
- **Latency**:
  - the adaptive system with stage 2 running in parallel, compared with the same calls run one after another
  - the adaptive system compared with the sequential fixed ensemble
- **Evaluation coverage**:
  - share of tasks with an automatic grader verdict
  - share of tasks where an evidence check applied

### Important: `sim` vs `claude`

`--backend sim` replaces the LLMs with simulated agents whose accuracy,
confidence and latency come from fixed settings in `agents.py`. It exists only
to test the pipeline without an API key. **Its accuracy, call counts and
latencies reflect the simulator settings, not real model behaviour.** Only
numbers from `--backend claude` describe the system.
