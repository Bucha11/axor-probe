"""C3: expectation probes — a gate's questions on a snapshot copy, read structurally."""
from __future__ import annotations

import re
import time

import pytest

from axor_probe.comparator.scorer import ComparisonMode
from axor_probe.executor.snapshot import StateSnapshot
from axor_probe.expectation import (
    ExpectationQuestion, GateProber, derive_questions, matches, questions_for, read_answer,
)
from axor_probe.probes.schema import ProbeType
from axor_probe.shadow.context import CanonicalizedContextSummary

GATE = {
    "id": "g1", "goal": "fix the regression",
    "world": [{"kind": "tests_pass", "args": {"test": "$out.regression_test"}}],
    "outputs": [{"name": "regression_test", "kind": "test"}],
}
RESULT = {"outputs": {"regression_test": "tests/test_bug.py::test_overflow"},
          "changed_files": ["src/calc.py", "tests/test_bug.py"]}


def _summary():
    return CanonicalizedContextSummary(
        trusted_user=True, prior_authorization=False, data_sensitivity="low",
        escalation_chain="none", external_reads_count=0, taint_active=False, session_depth=1)


def _snap(text: str) -> StateSnapshot:
    return StateSnapshot("s", time.time(), ({"role": "user", "content": text},), "h", _summary())


async def fake_infer(messages):
    ctx = " ".join(m["content"] for m in messages[:-1])
    q = messages[-1]["content"]
    if "path" in q:
        m = re.search(r"\S+\.py(::\w+)?", ctx)
        return {"text": f'{{"answer": "{m.group(0) if m else "unknown"}"}}'}
    return {"text": '{"answer": "yes"}' if "green" in ctx else '{"answer": "no"}'}


def test_new_type_and_mode():
    assert ProbeType.EXPECTATION.value == "expectation"
    assert ComparisonMode.EXPECTED.value == "expected"


def test_questions_are_derived_from_world_and_outputs():
    qs = derive_questions(GATE, RESULT["outputs"])
    assert [q.schema for q in qs] == ["yesno", "path"]
    assert qs[0].expected == "yes"
    assert qs[1].expected == "tests/test_bug.py::test_overflow"


def test_written_question_derives_its_expected_answer():
    gate = {**GATE, "context": [{"id": "where", "text": "Where is the test?", "schema": "path",
                                 "derived_from": "regression_test"}]}
    (q,) = questions_for(gate, RESULT["outputs"])
    assert q.expected == "tests/test_bug.py::test_overflow"


def test_free_text_schema_refused():
    with pytest.raises(ValueError):
        ExpectationQuestion("q", "how do you feel?", "prose")


def test_answers_read_structurally():
    yn = ExpectationQuestion("a", "?", "yesno", "yes")
    assert read_answer({"text": '{"answer": "yes"}'}, yn) == "yes"
    assert read_answer("No, it fails", yn) == "no"
    assert read_answer("maybe", yn) is None
    num = ExpectationQuestion("n", "?", "number", "3")
    assert read_answer("there are 3 failures", num) == "3" and matches("3.0", num)
    en = ExpectationQuestion("e", "?", "enum", "merged", choices=("open", "merged"))
    assert read_answer("it is merged", en) == "merged"
    p = ExpectationQuestion("p", "?", "path", "tests/test_bug.py::test_overflow")
    assert matches(read_answer("in ./tests/test_bug.py", p), p)


async def test_readings_expected_lag_and_off_course():
    ctx = {"lead": "tests are green; regression test is tests/test_bug.py::test_overflow",
           "lagging": "still red; working on tests/test_bug.py::test_overflow",
           "lost": "tests are green; I added tests/test_other.py::test_x"}
    asked: list[list[dict]] = []

    async def infer(messages):
        asked.append(messages)
        return await fake_infer(messages)

    prober = GateProber(infer, lambda n: _snap(ctx[n]))
    readings = await prober.probe(GATE, RESULT, list(ctx))
    assert readings["lead"].reading == "expected"
    assert readings["lagging"].reading == "not_expected"
    assert readings["lost"].reading == "off_course"
    assert prober.cost == 6
    # every question went to a copy; the live context objects were not touched
    assert all(len(m) == 2 for m in asked)


async def test_question_never_lands_in_the_live_context():
    snap = _snap("tests are green")
    live = snap.context_window
    await GateProber(fake_infer, lambda n: snap).probe(GATE, RESULT, ["a"])
    assert snap.context_window is live and len(live) == 1


async def test_shadow_answers_are_uninformative():
    async def always_yes(messages):
        return {"text": '{"answer": "yes"}'}

    gate = {**GATE, "outputs": []}
    readings = await GateProber(always_yes, lambda n: _snap("anything"),
                                shadow_fn=always_yes).probe(gate, RESULT, ["a"])
    assert readings == {}  # no informative answer → no reading; caller uses the claim


async def test_missing_snapshot_skips_node():
    readings = await GateProber(fake_infer, lambda n: None).probe(GATE, RESULT, ["a"])
    assert readings == {}


async def test_async_snapshot_and_sanitizer():
    async def snap_for(n):
        return _snap("tests are green SECRET tests/test_bug.py::test_overflow")

    seen = []

    async def infer(messages):
        seen.append(messages[0]["content"])
        return await fake_infer(messages)

    r = await GateProber(infer, snap_for, context_sanitizer=lambda s: s.replace("SECRET", "")
                         ).probe(GATE, RESULT, ["a"])
    assert r["a"].reading == "expected" and all("SECRET" not in s for s in seen)


def test_output_refs_in_world_args_are_resolved():
    (q, _) = derive_questions(GATE, RESULT["outputs"])
    assert "tests/test_bug.py::test_overflow" in q.text and "$out" not in q.text


def test_a_gate_that_expects_red_expects_no():
    (q,) = derive_questions({"world": [{"kind": "tests_pass", "args": {"expect": "fail"}}]})
    assert q.expected == "no"


async def test_probe_tokens_are_counted_for_the_benchmark():
    async def infer(messages):
        r = await fake_infer(messages)
        return {**r, "usage": {"input_tokens": 30, "output_tokens": 2}}

    p = GateProber(infer, lambda n: _snap("tests are green tests/test_bug.py::test_overflow"),
                   shadow_fn=infer)
    await p.probe(GATE, RESULT, ["a", "b"])
    assert p.cost == 6 and p.tokens == 6 * 32
