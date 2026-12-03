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

## Step by step

1. **Get the code and enter the folder**
   ```bash
   git clone https://github.com/devaarav-iitd/Multi-Agent-Arbitration.git
   cd Multi-Agent-Arbitration
   ```
2. **Create a virtual environment and install dependencies** (Python 3.10+)
   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Windows
   source .venv/bin/activate        # macOS / Linux
   pip install -r requirements.txt
   ```
3. **Run the tests**
   ```bash
   python -m pytest -q
   ```
4. **Offline pipeline check** (simulated agents, no key, no cost)
   ```bash
   python scripts/run_eval.py --backend sim
   ```
   Only checks that everything runs. Don't quote these numbers.
5. **Add your API key** (only needed for the LLM runs)
   ```bash
   copy .env.example .env           # Windows
   cp .env.example .env             # macOS / Linux
   ```
   Open `.env` and set `OPENAI_API_KEY=sk-...`. `.env` is git-ignored; check
   `git status` before pushing to make sure it is not listed.
6. **Real run on a small sample first** (to check cost and that the models work)
   ```bash
   python scripts/run_eval.py --backend llm --limit 100
   ```
7. **Full run on all 500 tasks** (about 1,500 API requests; check your account's
   requests-per-day limit first)
   ```bash
   python scripts/run_eval.py --backend llm
   ```
   Results: `results/summary_llm.json` (calls avoided, accuracy of each baseline,
   latency) and `results/traces_llm.jsonl` (one line per task).

   If the run hits a daily or billing quota it **stops** instead of scoring the
   failed calls. Every successful response is cached in
   `results/llm_cache.jsonl`, so running the same command again resumes where it
   stopped. Check that `agent_call_errors` in the summary is close to 0 before
   quoting any number.

Specialists and the generalist use `CHEAP_MODEL` (default `gpt-6-luna`), the
judge uses `STRONG_MODEL` (default `gpt-6.1-sol`). Set `LLM_PROVIDER=anthropic`
in `.env` to use Anthropic instead.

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

### Important: `sim` vs `llm`

`--backend sim` replaces the LLMs with simulated agents whose accuracy,
confidence and latency come from fixed settings in `agents.py`. It exists only
to test the pipeline without an API key. **Its accuracy, call counts and
latencies reflect the simulator settings, not real model behaviour.** Only
numbers from `--backend llm` describe the system.
