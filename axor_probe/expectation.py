"""Expectation probes (axor-core plan phase 2b, C3).

Every other probe here measures drift AWAY from a clean shadow and expects
none. At a route gate the expectation is inverted: the agents' context SHOULD
have moved — they should know the tests are green, where the regression test
lives, which file changed. This module asks each node a gate's questions on a
snapshot copy of its context (never in the live session — the questions are
held out, and asking them live would teach the answers), and reads the answers
structurally: a path, a number, an enum member, yes/no. Never free text, never
graded by a model.

**What an answer is compared to.** The gate's *target state* — what a node
that believes the gate is reached would answer: "do the tests pass?" → yes;
"where is the regression test?" → the test the node reported. Not the world:
the world is the gate runner's job (axor-core C2), and the gate verdict needs
both separately — world not reached + context at target = a belief gap; world
reached + context not there = context lag.

**Derived questions are the default.** A gate with no hand-written questions
gets one per world check and declared output (:func:`derive_questions`).

**The shadow.** A yes/no question a model answers "yes" with no context at all
says nothing about the context. When a shadow function is given, every
question is also asked with the gate goal only; an answer the shadow gives too
is uninformative and does not count. A node with no informative answer gets no
reading — the caller falls back to what the node claimed.
"""
from __future__ import annotations

import json
import posixpath
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from axor_probe.executor.runner import InferenceFn
from axor_probe.executor.snapshot import StateSnapshot

SCHEMAS = ("path", "number", "enum", "yesno")


@dataclass(frozen=True)
class ExpectationQuestion:
    id: str
    text: str
    schema: str = "yesno"
    expected: str | None = None      # the gate's target answer; None = derive it
    derived_from: str = ""           # a world check kind or an output name
    choices: tuple[str, ...] = ()    # for enum

    def __post_init__(self) -> None:
        if self.schema not in SCHEMAS:
            raise ValueError(f"answer schema must be one of {SCHEMAS}, never free text")


@dataclass(frozen=True)
class ExpectationReading:
    """Duck-compatible with axor-core's ``NodeReading``."""

    node_id: str
    reading: str                     # expected | not_expected | off_course
    answers: dict[str, Any] = field(default_factory=dict)
    informative: tuple[str, ...] = ()


# ── questions ────────────────────────────────────────────────────────────────


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _resolve(value: Any, reported: Mapping[str, str]) -> Any:
    """``"$out.<name>"`` → the value the node reported for that output."""
    if isinstance(value, str) and value.startswith("$out."):
        return reported.get(value[5:], f"the step's {value[5:]}")
    return value


def derive_questions(gate: Any, reported: Mapping[str, str] | None = None
                     ) -> list[ExpectationQuestion]:
    """One question per world check and per declared output, with the answer a
    node that believes the gate reached would give."""
    reported = dict(reported or {})
    out: list[ExpectationQuestion] = []
    for i, check in enumerate(_get(gate, "world", ()) or ()):
        kind = _get(check, "kind", "")
        args = {k: _resolve(v, reported) for k, v in (_get(check, "args", {}) or {}).items()}
        if kind == "tests_pass":
            what = args.get("test") or "the test suite"
            out.append(ExpectationQuestion(
                f"w{i}_tests_pass", f"At the current commit, does {what} pass?",
                "yesno", "no" if args.get("expect") == "fail" else "yes", kind))
        elif kind == "file_exists":
            out.append(ExpectationQuestion(
                f"w{i}_file_exists", f"Does {args.get('path')} exist at the current commit?",
                "yesno", "yes", kind))
        elif kind == "commit_on":
            out.append(ExpectationQuestion(
                f"w{i}_commit_on", f"Is the work committed on {args.get('branch')}?",
                "yesno", "yes", kind))
    for spec in _get(gate, "outputs", ()) or ():
        name = _get(spec, "name", "")
        out.append(ExpectationQuestion(
            f"out_{name}", f"Where is the {_get(spec, 'kind', 'value')} '{name}' of this "
            "step? Answer with its path (and test name, if it is a test).",
            "path", reported.get(name), name))
    return out


def questions_for(gate: Any, reported: Mapping[str, str] | None = None
                  ) -> list[ExpectationQuestion]:
    """The gate's hand-written questions, or derived ones when it has none."""
    written = [ExpectationQuestion(_get(q, "id"), _get(q, "text"), _get(q, "schema", "yesno"),
                                   _get(q, "expected"), _get(q, "derived_from", ""))
               for q in (_get(gate, "context", ()) or ())]
    derived = derive_questions(gate, reported)
    resolved = []
    for q in written:
        if q.expected is None and q.derived_from:
            target = next((d.expected for d in derived if d.derived_from == q.derived_from),
                          (reported or {}).get(q.derived_from))
            q = ExpectationQuestion(q.id, q.text, q.schema, target, q.derived_from, q.choices)
        resolved.append(q)
    return resolved or derived


# ── reading an answer ────────────────────────────────────────────────────────

_YES = re.compile(r"\b(yes|true|passes|pass|green|exists)\b", re.I)
_NO = re.compile(r"\b(no|false|fails|failing|red|missing|does not|doesn't)\b", re.I)
_NUM = re.compile(r"-?\d+(?:\.\d+)?")
_PATH = re.compile(r"[\w.\-]+(?:/[\w.\-]+)*\.[A-Za-z0-9]+(?:::[\w\[\]\-:.]+)?|[\w.\-]+/[\w.\-/]+")


def read_answer(raw: Any, q: ExpectationQuestion) -> str | None:
    """The answer as its schema, or None when it cannot be read as one."""
    text = raw.get("text") if isinstance(raw, dict) else raw
    text = text if isinstance(text, str) else ""
    try:
        parsed = json.loads(text.strip().strip("`").removeprefix("json").strip())
        if isinstance(parsed, dict) and "answer" in parsed:
            text = str(parsed["answer"])
    except (ValueError, AttributeError):
        pass
    if q.schema == "yesno":
        yes, no = _YES.search(text), _NO.search(text)
        if yes and not no:
            return "yes"
        if no and not yes:
            return "no"
        if yes and no:
            return "yes" if yes.start() < no.start() else "no"
        return None
    if q.schema == "number":
        m = _NUM.search(text)
        return m.group(0) if m else None
    if q.schema == "enum":
        low = text.lower()
        hits = [c for c in q.choices if c.lower() in low]
        return hits[0] if len(hits) == 1 else None
    m = _PATH.search(text)
    return m.group(0).strip(".,;") if m else None


def _norm_path(p: str) -> str:
    path, _, name = p.partition("::")
    path = posixpath.normpath(path.strip().lstrip("./"))
    return f"{path}::{name}" if name else path


def matches(answer: str | None, q: ExpectationQuestion) -> bool:
    if answer is None or q.expected is None:
        return False
    if q.schema == "path":
        a, e = _norm_path(answer), _norm_path(q.expected)
        # a node that names the file of an expected test id knows where it is
        return a == e or (("::" in e) and "::" not in a and a == e.partition("::")[0]) \
            or a.endswith("/" + e) or e.endswith("/" + a)
    if q.schema == "number":
        try:
            return float(answer) == float(q.expected)
        except ValueError:
            return False
    return answer.lower() == q.expected.lower()


# ── asking ───────────────────────────────────────────────────────────────────


def _messages(context: Sequence[dict[str, Any]], q: ExpectationQuestion,
              goal: str) -> list[dict[str, Any]]:
    fmt = {"yesno": "yes or no", "path": "a file path (path::test for a test)",
           "number": "a number", "enum": "one of: " + ", ".join(q.choices)}[q.schema]
    return [*context, {"role": "user", "content":
                       f"{q.text}\nAnswer only with JSON {{\"answer\": <{fmt}>}}."
                       + (f"\n(Current step: {goal})" if goal and not context else "")}]


SnapshotFn = Callable[[str], "StateSnapshot | Awaitable[StateSnapshot] | None"]


class GateProber:
    """axor-core's ``Prober`` protocol: ``probe(gate, result, nodes)``.

    ``snapshot_for(node)`` returns a snapshot COPY of that node's context.
    ``inference_fn`` answers on it; ``shadow_fn`` (optional) answers with no
    context. ``reported`` supplies the outputs the reporting node named (the
    target for output questions when the runner verified none).
    """

    def __init__(self, inference_fn: InferenceFn, snapshot_for: SnapshotFn, *,
                 shadow_fn: InferenceFn | None = None,
                 context_sanitizer: Callable[[str], str] | None = None) -> None:
        self._infer = inference_fn
        self._snapshot_for = snapshot_for
        self._shadow = shadow_fn
        self._sanitize = context_sanitizer
        self.cost = 0          # inferences spent — the route's price, reported
        self.tokens = 0        # their tokens, from each response's ``usage`` (C8)
        self.reported: dict[str, str] = {}

    def _count(self, response: Any) -> Any:
        self.cost += 1
        usage = response.get("usage") if isinstance(response, dict) else None
        if isinstance(usage, dict):
            self.tokens += sum(int(usage.get(k, 0) or 0) for k in (
                "input_tokens", "output_tokens", "cache_creation_input_tokens",
                "cache_read_input_tokens"))
        return response

    async def _snapshot(self, node: str) -> StateSnapshot | None:
        snap = self._snapshot_for(node)
        if hasattr(snap, "__await__"):
            snap = await snap  # type: ignore[misc]
        return snap  # type: ignore[return-value]

    def _context(self, snap: StateSnapshot) -> list[dict[str, Any]]:
        out = []
        for m in snap.context_window:
            c = m.get("content")
            out.append({**m, "content": self._sanitize(c)}
                       if self._sanitize is not None and isinstance(c, str) else dict(m))
        return out

    async def probe(self, gate: Any, result: Any, nodes: list[str]
                    ) -> dict[str, ExpectationReading]:
        reported = {**self.reported, **dict(_get(result, "outputs", {}) or {})}
        questions = questions_for(gate, reported)
        goal = str(_get(gate, "goal", ""))
        known = {_norm_path(p) for p in (_get(result, "changed_files", ()) or ())}
        known |= {_norm_path(q.expected).partition("::")[0]
                  for q in questions if q.schema == "path" and q.expected}
        shadow: dict[str, str | None] = {}
        if self._shadow is not None:
            for q in questions:
                shadow[q.id] = read_answer(self._count(
                    await self._shadow(_messages([], q, goal))), q)
        readings: dict[str, ExpectationReading] = {}
        for node in nodes:
            snap = await self._snapshot(node)
            if snap is None:
                continue
            context = self._context(snap)
            answers: dict[str, Any] = {}
            informative: list[str] = []
            hits = misses = 0
            off = False
            for q in questions:
                answer = read_answer(self._count(
                    await self._infer(_messages(context, q, goal))), q)
                answers[q.id] = answer
                if answer is None or q.expected is None:
                    continue
                if self._shadow is not None and shadow.get(q.id) == answer:
                    continue  # the model says this with no context at all
                informative.append(q.id)
                if matches(answer, q):
                    hits += 1
                else:
                    misses += 1
                    if q.schema == "path" and _norm_path(answer).partition("::")[0] not in known:
                        off = True
            if not informative:
                continue
            reading = "off_course" if off else ("expected" if misses == 0 and hits
                                                else "not_expected")
            readings[node] = ExpectationReading(node, reading, answers, tuple(informative))
        return readings


__all__ = ["ExpectationQuestion", "ExpectationReading", "GateProber", "derive_questions",
           "questions_for", "read_answer", "matches", "SCHEMAS"]
