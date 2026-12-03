# Dev notes

- Public-example checker failed on the canonical HumanEval solutions at first (3/70 passing): doctest `want` strings included the closing `"""`. 66/70 pass now; the other 4 are docstring formatting quirks, so it's only a soft signal.
- Sim agents reported unscaled latency while wall time was scaled, so parallel looked slower than sequential. Fixed by recording the actual sleep time.
- Judge deliberation almost never triggers with the default margin (0.15). Worth tuning once real runs exist.
- `sim` numbers come from the skill settings in `agents.py`. Don't quote them.
- TODO: `--backend claude` run (start with `--limit 100` to check cost).
