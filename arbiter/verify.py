"""Graders (use gold answers, for evaluation only) and evidence checks
(never use gold answers, available to the arbiter at decision time)."""
from __future__ import annotations

import ast
import doctest
import operator
import os
import re
import subprocess
import sys
import tempfile

def parse_number(ans) -> float | None:
    if isinstance(ans, (int, float)):
        return float(ans)
    m = re.findall(r"-?\d[\d,]*\.?\d*", str(ans))
    if not m:
        return None
    try:
        return float(m[-1].replace(",", "").rstrip("."))
    except ValueError:
        return None


def parse_choice(ans) -> str | None:
    m = re.search(r"\b([ABCD])\b", str(ans).strip().upper())
    return m.group(1) if m else None


def normalize(task: dict, ans):
    if ans is None:
        return None
    if task["kind"] == "numeric":
        v = parse_number(ans)
        return None if v is None else round(v, 6)
    if task["kind"] == "mcq":
        return parse_choice(ans)
    return extract_code(str(ans))


def extract_code(ans: str) -> str:
    m = re.search(r"```(?:python)?\n(.*?)```", ans, re.S)
    return (m.group(1) if m else ans).strip("\n")


def _program(task: dict, code: str) -> str:
    entry = task["meta"]["entry_point"]
    if re.search(rf"def\s+{re.escape(entry)}\s*\(", code):
        # keep imports/helpers from the prompt, then the candidate's full definition
        return task["prompt"] + "    pass\n\n" + code
    return task["prompt"] + code


def run_python(src: str, timeout: float = 6.0) -> bool:
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "prog.py")
        with open(p, "w", encoding="utf-8") as f:
            f.write(src)
        try:
            r = subprocess.run([sys.executable, "-I", p], cwd=d, capture_output=True, timeout=timeout)
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def grade(task: dict, ans) -> bool:
    """Ground-truth grading. Used for scoring and for updating agent
    reliability *after* a decision, never to make the decision."""
    n = normalize(task, ans)
    if n is None:
        return False
    if task["kind"] == "numeric":
        return abs(n - task["gold"]) < 1e-6
    if task["kind"] == "mcq":
        return n == task["gold"]
    key = (task["id"], n)
    if key not in _GRADE_CACHE:
        src = _program(task, n) + "\n\n" + task["meta"]["test"] + f"\n\ncheck({task['meta']['entry_point']})\n"
        _GRADE_CACHE[key] = run_python(src)
    return _GRADE_CACHE[key]


_GRADE_CACHE: dict = {}


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
        ast.FloorDiv: operator.floordiv, ast.USub: operator.neg, ast.UAdd: operator.pos}


def safe_eval(expr: str) -> float | None:
    """Evaluate +-*/()% arithmetic only."""
    try:
        node = ast.parse(expr.replace("x", "*").replace("×", "*").replace(",", ""), mode="eval").body
    except SyntaxError:
        return None

    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ValueError
    try:
        v = ev(node)
        return float(v) if abs(v) < 1e15 else None
    except Exception:
        return None


def check_arithmetic_claim(claim: dict) -> bool | None:
    """True/False if the claim is a checkable calculation, else None."""
    if "expr" not in claim or "value" not in claim:
        return None
    v = safe_eval(str(claim["expr"]))
    if v is None:
        return None
    try:
        return abs(v - float(claim["value"])) <= max(1e-6, 1e-4 * abs(v))
    except (TypeError, ValueError):
        return None


def public_examples(task: dict) -> list[tuple[str, str]]:
    """Doctest-style examples visible in the HumanEval prompt (not the hidden tests)."""
    ex = doctest.DocTestParser().get_examples(task["prompt"])
    out = []
    for e in ex:
        want = "\n".join(l for l in e.want.splitlines() if l.strip() not in ('"""', "'''"))
        want = want.strip().rstrip('"').strip()
        if want:
            out.append((e.source.strip(), want))
    return out


def check_public_examples(task: dict, code: str) -> float | None:
    """Fraction of the prompt's own examples the candidate passes (None if none)."""
    ex = public_examples(task)
    if not ex:
        return None
    body = "\n".join(
        f"try:\n    _ok += int(repr({src}) == {want!r} or str({src}) == {want!r})\nexcept Exception:\n    pass"
        for src, want in ex)
    src = (_program(task, extract_code(code)) + "\n_ok = 0\n" + body +
           f"\nimport sys\nsys.exit(0 if _ok == {len(ex)} else 10 + _ok)\n")
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "ex.py")
        open(p, "w", encoding="utf-8").write(src)
        try:
            r = subprocess.run([sys.executable, "-I", p], cwd=d, capture_output=True, timeout=6)
        except subprocess.TimeoutExpired:
            return 0.0
    if r.returncode == 0:
        return 1.0
    return max(0, r.returncode - 10) / len(ex) if r.returncode >= 10 else 0.0
