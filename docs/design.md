# Design notes

## `arbiter/agents.py`

Specialist agents.

Every agent returns the same structured response:

    {"answer": ..., "confidence": 0..1,
     "claims": [ {"text": ..., "expr": "16-3-4", "value": 9}          # reasoning
               | {"option": "B", "verdict": true/false}               # MCQ
               | {"text": ...} ]}

Two backends:
* ClaudeAgent  - real LLM calls (anthropic SDK, ANTHROPIC_API_KEY). Use this
                 for any number you report.
* SimAgent     - offline stand-in with a fixed skill profile, used to test the
                 pipeline without an API key. Its accuracy is set by the
                 simulator, so results from it say nothing about real LLMs.

## `arbiter/arbitration.py`

Claim-level arbitration with evidence verification and contradiction detection.

For each agent response:
1. Evidence check (no gold answers used):
   - reasoning: every {expr, value} claim is re-computed; the final answer
     must equal one of the agent's own claim values.
   - coding: candidate is executed against the examples in the prompt's
     docstring (not the hidden tests).
   - MCQ: per-option verdict claims must be internally consistent with the
     chosen answer.
2. Weight = reliability(agent, category) x confidence x evidence factor.
3. Claim-level aggregation:
   - numeric / code: weighted vote over normalised answers (code grouped by
     identical normalised source).
   - MCQ: each option scored by weighted per-option verdicts from all agents,
     so an agent that answered wrongly but endorsed the right option still
     contributes evidence for it.
4. Contradiction detection: pairs of agents whose final answers differ or
   whose verdict claims on the same option conflict; same-expression claims
   with different values.
5. Margin between the top two candidates is returned; the orchestrator
   escalates to the judge if it is below the adaptive margin threshold.

## `arbiter/reliability.py`

Reliability tracking and adaptive thresholds.

* Reliability: Beta(alpha, beta) posterior of P(agent correct | category),
  updated *after* each decision from graded feedback (prequential: decide
  first, learn second - never peeks at the current task's answer).
* Adaptive thresholds, per category:
    - accept_conf: minimum specialist confidence to accept a single-agent
      answer without escalating. Raised when accepted answers fall below the
      target precision, lowered slowly when they beat it.
    - margin: minimum winning margin for an arbitration verdict to stand
      without calling the judge. Raised when narrow verdicts turn out wrong.

## `arbiter/system.py`

Adaptive orchestrator.

Policy for one task (category c):

  stage 1   route to the c-specialist (1 call)
            ACCEPT if confidence >= accept_conf[c]
                   and evidence factor >= 0.95 (claims verify / examples pass)
                   and reliability(specialist, c) >= min_reliability
  stage 2   otherwise run generalist + judge IN PARALLEL (2 calls),
            arbitrate over all three responses at claim level
  stage 3   if the arbitration margin < margin[c] or no candidate survives,
            the judge deliberates over the candidates + contradictions (1 call)

After the decision the task is graded and the reliability posteriors and
adaptive thresholds are updated (prequential: the current task's answer is
never used for its own decision).

Responses are cached per (agent, task) so the fixed-ensemble baselines are
scored on exactly the same agent outputs.

## `arbiter/tasks.py`

The 500-task evaluation set.

| category      | source                              | n   | graded by                      |
|---------------|-------------------------------------|-----|--------------------------------|
| reasoning     | GSM8K test (openai/grade-school-math)| 150 | exact numeric answer           |
| coding        | HumanEval (openai/human-eval)       | 164 | hidden unit tests, executed    |
| security      | CyberMetric-500 (cybermetric/CyberMetric) | 146 | multiple-choice key       |
| architecture  | authored for this project (data/architecture_mcq.json) | 40 | multiple-choice key |

Sampling is seeded so the same 500 tasks are used for every run.

## `scripts/run_eval.py`

Evaluate the adaptive multi-agent system on the 500-task set.

    python scripts/run_eval.py --backend sim              # offline pipeline test (no API key)
    python scripts/run_eval.py --backend claude --limit 100   # real LLMs (ANTHROPIC_API_KEY)

Reported:
  * LLM invocations: adaptive vs fixed 3-agent ensemble   -> "unnecessary calls avoided"
  * accuracy: specialist-only, judge-only, ensemble majority vote,
              ensemble + claim-level arbitration, adaptive system
  * latency: adaptive (parallel stage 2) vs the same calls run sequentially,
             and vs the sequential fixed ensemble
  * evaluation coverage: tasks with an automatic grader verdict, and tasks
    where at least one evidence check (claim re-computation, public examples,
    verdict consistency) was applicable
