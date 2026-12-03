# Dev notes

- Public-example checker failed on the canonical HumanEval solutions at first (3/70 passing): doctest `want` strings included the closing `"""`. 66/70 pass now; the other 4 are docstring formatting quirks, so it's only a soft signal.
- Sim agents reported unscaled latency while wall time was scaled, so parallel looked slower than sequential. Fixed by recording the actual sleep time.
- Judge deliberation almost never triggers with the default margin (0.15). Worth tuning once real runs exist.
- `sim` numbers come from the skill settings in `agents.py`. Don't quote them.
- First real run (OpenAI, all 500): accuracy came out at 5%. It wasn't the models: the account had a 50 requests/day limit, so 493 tasks got HTTP 429 and the code scored every failed call as a wrong answer. Fixes: retry transient errors with backoff, stop the run on a daily/billing quota error instead of scoring it, cache every successful response in `results/llm_cache.jsonl` so reruns resume, report `agent_call_errors` in the summary, and compute stage latency from recorded per-call latencies so resumed runs still report real API times.
- TODO: rerun `--backend llm` once the account limit is high enough (~1,500 requests).
