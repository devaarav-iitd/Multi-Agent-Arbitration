import asyncio

from arbiter.agents import AgentResponse
from arbiter.arbitration import arbitrate, detect_contradictions, majority_vote
from arbiter.reliability import AdaptiveThresholds, Reliability
from arbiter.tasks import COUNTS, load_tasks
from arbiter.verify import check_arithmetic_claim, check_public_examples, grade, safe_eval

TASKS = load_tasks()
BY_ID = {t["id"]: t for t in TASKS}


def test_task_set_is_500_and_seeded():
    assert len(TASKS) == 500 == sum(COUNTS.values())
    assert [t["id"] for t in load_tasks()] == [t["id"] for t in TASKS]


def test_graders_accept_gold_and_reject_wrong():
    num = next(t for t in TASKS if t["kind"] == "numeric")
    mcq = next(t for t in TASKS if t["kind"] == "mcq")
    code = BY_ID["humaneval-0"]
    assert grade(num, num["gold"]) and not grade(num, num["gold"] + 1)
    assert grade(mcq, f"The answer is {mcq['gold']}")
    assert grade(code, code["meta"]["canonical"])
    assert not grade(code, "    return None\n")


def test_safe_eval_blocks_code():
    assert safe_eval("16-3-4") == 9
    assert safe_eval("__import__('os')") is None
    assert check_arithmetic_claim({"expr": "9*2", "value": 18}) is True
    assert check_arithmetic_claim({"expr": "9*2", "value": 19}) is False


def test_public_examples_do_not_use_hidden_tests():
    t = BY_ID["humaneval-0"]
    assert check_public_examples(t, t["meta"]["canonical"]) == 1.0
    assert check_public_examples(t, "    return False\n") == 0.5


def test_arbitration_prefers_verified_minority_over_wrong_majority():
    t = next(x for x in TASKS if x["kind"] == "numeric" and len(x["meta"]["reference_steps"]) >= 1)
    good = [{"expr": s["expr"], "value": s["value"]} for s in t["meta"]["reference_steps"]]
    bad = [dict(s) for s in good]
    bad[-1]["value"] = t["gold"] + 7                          # visible arithmetic error
    rs = [AgentResponse("a", t["gold"] + 7, 0.9, bad), AgentResponse("b", t["gold"] + 7, 0.9, bad),
          AgentResponse("c", t["gold"], 0.7, good)]
    rel = Reliability()
    assert not grade(t, majority_vote(t, rs))
    out = arbitrate(t, rs, rel)
    assert grade(t, out["answer"])
    assert any(c["type"] == "final_answer" for c in detect_contradictions(t, rs))


def test_reliability_and_thresholds_adapt():
    r = Reliability()
    for _ in range(8):
        r.update("x", "coding", False)
    assert r.mean("x", "coding") < 0.25
    th = AdaptiveThresholds(accept_conf=0.8)
    for _ in range(10):
        th.record_accept("coding", False)
    assert th.accept["coding"] > 0.8
