"""Independent pre-submit verification and exhaustive checking of its finite protocol."""

import re
from difflib import SequenceMatcher
from enum import Enum
from pathlib import Path


class State(Enum):
    UNCHECKED = "unchecked"
    CHECKING = "checking"
    PASSED = "passed"
    FAILED = "failed"
    INCONCLUSIVE = "inconclusive"


class Event(Enum):
    EDIT = "edit"
    START_CHECK = "start_check"
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"
    SUBMIT = "submit"


def transition(state, event, same_snapshot):
    """Return the next state and whether a submit request is certified."""
    if event is Event.EDIT:
        return State.UNCHECKED, False
    if event is Event.START_CHECK:
        return State.CHECKING, False
    if event is Event.SUBMIT:
        return state, state is State.PASSED and same_snapshot
    if state is not State.CHECKING or not same_snapshot:
        return State.INCONCLUSIVE, False
    outcomes = {Event.PASS: State.PASSED, Event.FAIL: State.FAILED, Event.UNKNOWN: State.INCONCLUSIVE}
    return outcomes[event], False


def verify_protocol(step=transition):
    """Explore every reachable state and both results of snapshot equality.

    The runtime is sequential and compares snapshots by equality only. The
    independent monitor records whether the latest check established evidence.
    The Boolean equality split therefore covers every possible snapshot value.
    """
    pending = [(State.UNCHECKED, False, False)]
    seen = set()
    edges = 0
    while pending:
        state, checking, certified = pending.pop()
        if (state, checking, certified) in seen:
            continue
        seen.add((state, checking, certified))
        for event in Event:
            for same in (False, True):
                next_state, accepted = step(state, event, same)
                expected = event is Event.SUBMIT and certified and same
                if accepted != expected:
                    raise ValueError(f"Verification protocol violation on {state.value}/{event.value}/{same}")
                if event is Event.SUBMIT:
                    next_checking, next_certified = checking, certified
                else:
                    next_checking = event is Event.START_CHECK
                    next_certified = checking and event is Event.PASS and same
                if (next_state is State.PASSED) != next_certified or (next_state is State.CHECKING) != next_checking:
                    raise ValueError(f"Evidence state violation on {state.value}/{event.value}/{same}")
                pending.append((next_state, next_checking, next_certified))
                edges += 1
    return {"reachable_states": len(seen), "transitions_checked": edges,
            "property": "A certified submit requires a current pass and matching snapshot"}


def classify_check(result, sources):
    """Return the verdict and the most actionable lines from a fixed pytest check."""
    logs = result.get("details") or result
    exit_code = logs.get("exit_code")
    text = "\n".join(str(logs.get(name, "")) for name in ("stdout", "stderr")).replace("\\", "/")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if exit_code == 0 and re.search(r"\b[1-9]\d* passed\b", text):
        return Event.PASS, [line for line in lines if re.search(r"\b[1-9]\d* passed\b", line)][-1:]
    test_failure = exit_code == 1 and any(line.startswith("FAILED ") for line in lines)
    syntax_failure = (exit_code in (2, 4) and "SyntaxError" in text
                      and any(path in text for path in sources))
    if test_failure or syntax_failure:
        relevant = [line[:360] for line in lines if line.startswith(("FAILED ", "E ")) or "SyntaxError:" in line]
        locations = [line[:360] for line in lines if any(path in line for path in sources)]
        return Event.FAIL, list(dict.fromkeys(locations[-2:] + relevant[-4:]))
    message = result.get("error_message", "")
    return Event.UNKNOWN, [line[:360] for line in (lines or message.splitlines())[-3:]]


def source_window(path, lines, center, reason):
    start = max(0, center - 11)
    stop = min(len(lines), center + 7)
    content = "\n".join(lines[start:stop])
    while len(content) > 2_400 and stop - start > 1:
        if center - start >= stop - center:
            start += 1
        else:
            stop -= 1
        content = "\n".join(lines[start:stop])
    if len(content) > 2_400:
        return None
    return {"filepath": path, "start_line": start + 1, "end_line": stop, "content": content, "reason": reason}


def repair_context(path, source, attempted=None):
    """Show current source around a compiler location, duplicate target, or unique nearby anchor."""
    if not path.endswith(".py"):
        return None
    lines = source.splitlines()
    try:
        compile(source, path, "exec")
    except SyntaxError as error:
        if error.lineno and 1 <= error.lineno <= len(lines):
            return source_window(path, lines, error.lineno - 1, f"SyntaxError at line {error.lineno}: {error.msg}")
    if not attempted or not lines:
        return None
    needle = attempted.strip()
    if needle:
        hits = [m.start() for m in re.finditer(re.escape(needle), source)]
        if len(hits) >= 2:
            l1 = source.count("\n", 0, hits[0]) + 1
            l2 = source.count("\n", 0, hits[1]) + 1
            return source_window(path, lines, l1 - 1,
                                 f"Target occurs {len(hits)} times (e.g. lines {l1} and {l2}); include surrounding lines to disambiguate")
    attempted_lines = [line.strip()[:240] for line in attempted.splitlines() if line.strip()][:30]
    prefix = attempted_lines[:8]
    if not prefix:
        return None
    search = "\n".join(prefix)
    scores = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        candidate = [line.strip()[:240] for line in lines[i:i + len(prefix)]]
        score = SequenceMatcher(a=search, b="\n".join(candidate), autojunk=False).ratio()
        scores.append((score, i))
    scores.sort(reverse=True)
    if scores and scores[0][0] >= 0.64 and (len(scores) == 1 or scores[0][0] - scores[1][0] >= 0.04):
        anchor = scores[0][1]
        current = (index for index in range(anchor, len(lines)) if lines[index].strip())
        for wanted, index in zip(attempted_lines, current):
            if wanted != lines[index].strip()[:240]:
                return source_window(path, lines, index, f"Closest current source first differs at line {index + 1}")
        return source_window(path, lines, anchor, "Closest current source to the failed replacement")

    def norm_line(text):
        return re.sub(r"\s+", " ", re.sub(r"\\+", r"\\", text.strip()))[:240]

    norm_attempted = [norm_line(line) for line in attempted_lines]
    norm_search = "\n".join(norm_attempted[:8])
    norm_scores = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        candidate = [norm_line(item) for item in lines[i:i + len(prefix)]]
        score = SequenceMatcher(a=norm_search, b="\n".join(candidate), autojunk=False).ratio()
        norm_scores.append((score, i))
    norm_scores.sort(reverse=True)
    if not norm_scores or norm_scores[0][0] < 0.55 or (len(norm_scores) > 1 and norm_scores[0][0] - norm_scores[1][0] < 0.03):
        return None
    anchor = norm_scores[0][1]
    current = (index for index in range(anchor, len(lines)) if lines[index].strip())
    for wanted, index in zip(norm_attempted, current):
        if wanted != norm_line(lines[index]):
            return source_window(path, lines, index, f"Closest current source (normalized escapes) differs at line {index + 1}")
    return source_window(path, lines, anchor, "Closest current source (normalized escapes) to the failed replacement")


class SubmissionVerifier:
    def __init__(self, repo, source_paths, test_hashes, *, grounded=False):
        self.repo = Path(repo)
        self.sources = sorted(source_paths)
        self.test_hashes = test_hashes
        self.phase = State.UNCHECKED
        self.certified = None
        self.grounded = grounded
        self.rejection = None

    def invalidate(self):
        self.phase, _ = transition(self.phase, Event.EDIT, False)
        self.certified = None
        self.rejection = None

    def snapshot(self, digest):
        source = tuple((path, (self.repo / path).read_bytes()) for path in self.sources)
        for rel, expected in self.test_hashes.items():
            if digest((self.repo / rel).read_bytes()) != expected:
                raise ValueError("A pinned verification test changed")
        return source

    def verify(self, check, digest, time_remaining):
        before = self.snapshot(digest)
        if self.rejection and self.rejection[0] == before and time_remaining() > 0:
            return False, self.rejection[1] | {"reused_failed_check": True}
        self.invalidate()
        self.phase, _ = transition(self.phase, Event.START_CHECK, True)
        budget = time_remaining()
        result = check(budget) if budget > 0 else {}
        after = self.snapshot(digest)
        event, diagnostic = classify_check(result, self.sources)
        if time_remaining() <= 0:
            event, diagnostic = Event.UNKNOWN, ["The verification exceeded the episode time budget."]
        if before != after:
            diagnostic = ["Source changed during verification. Run the check again on the final patch."]
        if not diagnostic:
            diagnostic = ["The check returned no relevant failure or passing tests."]
        self.phase, _ = transition(self.phase, event, before == after)
        if self.phase is State.PASSED:
            self.certified = after
        _, accepted = transition(self.phase, Event.SUBMIT, self.certified == self.snapshot(digest))
        evidence = {"verdict": self.phase.value, "diagnostic": diagnostic,
                    "source_sha256": {path: digest(body) for path, body in after}}
        if self.grounded and self.phase is State.FAILED:
            context = next((value for path, body in after
                            if (value := repair_context(path, body.decode("utf-8")))), None)
            if context:
                evidence["current_source"] = context
            self.rejection = before, evidence
        return accepted, evidence
