import hashlib
import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from existing_test_verification import preservation_hooks, verify_checkpoint_protocol
from generated_contract_verification import (
    Observation, check_protocol, compact_public_issue, generated_hooks, make_synthesizer, parse_check,
)
from issue_source_hints import issue_references, source_hints
from native_tool_verification import ALREADY_APPLIED_EDIT, REPEATED_EDIT, compact_failed_replacements, scope_edit_feedback
from remote_v45_repair_rollouts import Episode, attach_behavioral_contract
from submission_verification import Event, State, SubmissionVerifier, repair_context, transition, verify_protocol


def digest(data):
    return hashlib.sha256(data).hexdigest()


PASSING = {"status": "ok", "exit_code": 0, "stdout": "3 passed in 0.5s"}


class ProtocolTest(unittest.TestCase):
    def test_source_location_hint_avoids_repeating_visible_definitions(self):
        class Context:
            container_id = "trial"
            remaining_time_seconds = 180
            task = SimpleNamespace(repo="owner/package", problem_statement="Fix `Widget` and its method `render_item`")
            reads = 0

            def __init__(self):
                self.docker = self

            def exec(self, _sandbox, _command, *, timeout):
                self.reads += 1
                return SimpleNamespace(exit_code=0, stdout=json.dumps([
                    {"path": "package/module.py", "line": 8, "symbol": "Widget"},
                    {"path": "package/module.py", "line": 22, "symbol": "Widget.render_item"},
                ]))

        native_reply = json.dumps({"status": "ok", "filepath": "package/module.py", "start_line": 1, "end_line": 12})
        read = source_hints(lambda *_a, **_kw: native_reply)
        context = Context()
        self.assertIn("Widget.render_item", issue_references(context.task.problem_statement)[0])
        first = json.loads(read(context, "package/module.py"))
        self.assertEqual([row["line"] for row in first["issue_source_locations"]], [22])
        self.assertEqual(read(context, "package/module.py"), native_reply)
        self.assertEqual(context.reads, 1)

    def test_existing_test_gate_rechecks_an_edited_patch(self):
        class Context:
            remaining_time_seconds = 180
            container_id = "trial"
            submitted_patch = None
            patch_submitted = False
            task = SimpleNamespace(test_files=[])
            diff = "+++ b/package/module.py\n+first\n"
            verdict = "failed"
            public_check = False
            checks = 0

            def __init__(self):
                self.docker = self

            def exec(self, _sandbox, command, *, timeout):
                if "PRESERVATION_RESULT" not in command:
                    return SimpleNamespace(exit_code=0, stdout=self.diff)
                self.checks += 1
                report = json.dumps({"status": self.verdict, "diagnostic": "tests/test_module.py"})
                return SimpleNamespace(exit_code=0, stdout=f"PRESERVATION_RESULT {report}")

        def submit(context):
            context.submitted_patch = context.diff
            context.patch_submitted = True
            return json.dumps({"status": "ok", "generated_verification": {
                "status": "checked" if context.public_check else "unqualified"}})

        context = Context()
        native_reply = json.dumps({"status": "ok", "exit_code": 0, "stdout": ""})
        guard, command = preservation_hooks(submit, lambda *_: native_reply, lambda diff, **_: diff)
        self.assertEqual(command(context, "git diff"), native_reply)
        self.assertEqual(context.checks, 0)
        feedback = json.loads(command(context, "git diff --check"))
        self.assertEqual(feedback["exit_code"], 0)
        self.assertEqual(feedback["preservation_verification"]["status"], "failed")
        self.assertIn("Fix the regression", feedback["message"])
        decline = json.loads(guard(context))
        self.assertEqual(decline["error_type"], "ExistingTestRegression")
        self.assertIsNone(context.submitted_patch)
        fallback = json.loads(guard(context))["preservation_verification"]
        self.assertEqual(fallback["disposition"], "accepted_on_retry")
        self.assertEqual(fallback["status"], "failed")
        self.assertEqual(context.checks, 1)

        context.diff = "+++ b/package/module.py\n+fixed\n"
        context.verdict = "passed"
        reply = json.loads(guard(context))
        self.assertEqual(reply["preservation_verification"]["status"], "passed")
        self.assertEqual(context.submitted_patch, context.diff)
        self.assertEqual(context.checks, 2)

        context.diff = "+++ b/package/module.py\n+intended change\n"
        context.verdict = "failed"
        context.public_check = True
        conflict = json.loads(guard(context))
        self.assertIn("The public issue check passed", conflict["error_message"])
        self.assertEqual(conflict["preservation_verification"]["disposition"], "warned")
        self.assertEqual(context.submitted_patch, "+++ b/package/module.py\n+fixed\n")
        intended = json.loads(guard(context))["preservation_verification"]
        self.assertEqual(intended["disposition"], "accepted_on_retry")
        self.assertTrue(intended["public_check_passed"])
        self.assertEqual(intended["status"], "failed")
        self.assertEqual(context.submitted_patch, context.diff)

    def test_verified_checkpoint_survives_a_later_failing_patch(self):
        self.assertEqual(verify_checkpoint_protocol()["cases_checked"], 82)

        class Context:
            remaining_time_seconds = 180
            container_id = "trial"
            submitted_patch = None
            patch_submitted = False
            task = SimpleNamespace(test_files=[])
            diff = "+++ b/package/module.py\n+verified\n"
            verdict = "passed"

            def __init__(self):
                self.docker = self

            def exec(self, _sandbox, command, *, timeout):
                if "PRESERVATION_RESULT" not in command:
                    return SimpleNamespace(exit_code=0, stdout=self.diff)
                report = json.dumps({"status": self.verdict, "diagnostic": "tests/test_module.py"})
                return SimpleNamespace(exit_code=0, stdout=f"PRESERVATION_RESULT {report}")

        def submit(context):
            context.submitted_patch = context.diff
            context.patch_submitted = True
            return json.dumps({"status": "ok"})

        def pytest(context, _command):
            return json.dumps(PASSING | {"generated_verification": {
                "status": "checked", "patch_sha256": digest(context.diff.encode())}})

        context = Context()
        checkpoint = context.diff
        guard, command = preservation_hooks(submit, pytest, lambda diff, **_: diff)
        result = json.loads(command(context, "pytest tests/test_module.py"))
        self.assertIn("Saved this exact patch", result["message"])
        self.assertFalse(context.patch_submitted)

        context.diff = "+++ b/package/module.py\n+regression\n"
        context.verdict = "failed"
        self.assertEqual(json.loads(guard(context))["error_type"], "ExistingTestRegression")
        retained = json.loads(guard(context))
        self.assertEqual(retained["generated_verification"]["disposition"], "restored_checkpoint")
        self.assertEqual(retained["preservation_verification"]["status"], "passed")
        self.assertEqual(context.submitted_patch, checkpoint)
        self.assertIn("regression", context.diff)

    def test_compact_replacement_feedback_is_tied_to_current_source(self):
        attempts = []

        def editor(content, old, new, path, multiple):
            attempts.append((content, path))
            if old not in content:
                raise ValueError("Exact source and line range")
            return SimpleNamespace(new_content=content.replace(old, new))

        guarded = compact_failed_replacements(editor)
        with self.assertRaisesRegex(ValueError, "Exact source and line range"):
            guarded("first revision", "target", "fixed", "pkg.py")
        with self.assertRaisesRegex(ValueError, REPEATED_EDIT):
            guarded("first revision", "target", "fixed", "pkg.py")
        with self.assertRaisesRegex(ValueError, "Exact source and line range"):
            guarded("first revision", "target", "fixed", "other.py")
        fixed = guarded("second target revision", "target", "fixed", "pkg.py").new_content
        self.assertEqual(fixed, "second fixed revision")
        self.assertEqual(len(attempts), 3)
        with self.assertRaisesRegex(ValueError, ALREADY_APPLIED_EDIT):
            guarded(fixed, "target", "fixed", "pkg.py")
        with self.assertRaisesRegex(ValueError, ALREADY_APPLIED_EDIT):
            guarded(fixed, "target", "fixed", "pkg.py")
        with self.assertRaisesRegex(ValueError, "Exact source and line range"):
            guarded(fixed + "\n# Changed since then", "target", "fixed", "pkg.py")

    def test_edit_feedback_history_stays_within_one_agent_session(self):
        class Context:
            pass

        def editor(content, old, new, path, multiple):
            if old not in content:
                raise ValueError("Old text absent")
            return SimpleNamespace(new_content=content.replace(old, new))

        def native_edit(ctx, content):
            return apply(content, "old", "new", "module.py", False)

        apply, tool = scope_edit_feedback(editor, native_edit)
        first, second = Context(), Context()
        self.assertEqual(tool(first, "old content").new_content, "new content")
        with self.assertRaisesRegex(ValueError, ALREADY_APPLIED_EDIT):
            tool(first, "new content")
        with self.assertRaisesRegex(ValueError, "Old text absent"):
            tool(second, "new content")

    def test_generated_certificate_requires_an_original_failure(self):
        self.assertEqual(check_protocol()["cases_checked"], 36)

        def trust_candidate_only(baseline, candidate, same_probe, same_source):
            return candidate is Observation.PASS and same_probe and same_source

        with self.assertRaisesRegex(ValueError, "Regression certificate violation"):
            check_protocol(trust_candidate_only)

    def test_generated_check_accepts_short_source_without_json_escaping(self):
        source = 'from rich.text import Text\nassert Text("sample").plain == "sample"'
        self.assertEqual(parse_check(source), source)
        self.assertEqual(parse_check(f"```python\n{source}\n```"), source)
        with self.assertRaisesRegex(ValueError, "bounded Python check"):
            parse_check(source + "\nprint(0)" * 23)
        with self.assertRaisesRegex(ValueError, "supported offline test modules"):
            parse_check("import subprocess\nassert subprocess.call(['local']) == 0")

    def test_check_generator_uses_public_issue_source_locations_when_available(self):
        source = 'from rich.text import Text\nassert Text("sample").plain == "sample"'
        response = {"choices": [{"finish_reason": "stop", "message": {"content": source}}]}
        location = {"path": "rich/text.py", "line": 122, "symbol": "Text"}
        synthesize = make_synthesizer("http://localhost:8000/v1", "fixture")
        with patch("generated_contract_verification.urlopen", return_value=BytesIO(json.dumps(response).encode())) as call:
            self.assertEqual(synthesize("Textualize/rich", "Public issue", "+++ b/rich/table.py\n",
                                        locations=[location]), source)
        request = json.loads(call.call_args.args[0].data)
        self.assertEqual(json.loads(request["messages"][1]["content"]), {
            "repository": "Textualize/rich", "public_issue": "Public issue", "public_issue_source_locations": [location]})

    def test_issue_compaction_keeps_public_behavior_and_reproduction(self):
        issue = ("Change table output\r\n\r\n## Type of changes\r\n\r\n- [x] Bug fix\r\n"
                 "\r\n## Checklist\r\n- [ ] Run formatter\r\n\r\n"
                 "## Description\r\nPreserve the visible row style.\r\n"
                 "```python\r\nassert make_table().rows\r\n```\r\n")
        self.assertEqual(compact_public_issue(issue), "Change table output\r\n\r\n## Description\r\n"
                         "Preserve the visible row style.\r\n```python\r\nassert make_table().rows\r\n```")

    def test_generated_gate_reuses_only_current_patch_evidence(self):
        class Context:
            remaining_time_seconds = 180
            container_id = "trial"
            submitted_patch = None
            patch_submitted = False
            task = SimpleNamespace(repo="owner/repo", problem_statement="Public issue", test_files=[])

            def __init__(self):
                self.diff = "old patch"
                self.docker = self

            def exec(self, _sandbox, _command, *, timeout):
                return SimpleNamespace(exit_code=0, stdout=self.diff)

        def submit(context):
            context.submitted_patch = context.diff.split("!protected edit")[0]
            context.patch_submitted = True
            return json.dumps({"status": "ok"})

        context = Context()
        synthesize = Mock(return_value="assert 2 == 3")
        gate, run = generated_hooks(submit, lambda *_: json.dumps(PASSING), synthesize,
                                    lambda diff, **_: diff.split("!protected edit")[0])
        with patch("generated_contract_verification.run_check", side_effect=[
            (Observation.ASSERTION, "original defect"),
            (Observation.ASSERTION, "partial patch"),
            (Observation.PASS, ""),
        ]) as check:
            self.assertEqual(json.loads(run(context, "git diff")), PASSING)
            first = json.loads(run(context, "pytest tests/test_sample.py"))
            self.assertEqual(first["generated_verification"]["status"], "failed")
            self.assertFalse(context.patch_submitted)
            self.assertEqual(json.loads(gate(context))["error_type"], "IssueCheckFailed")
            self.assertIsNone(context.submitted_patch)
            context.diff += "!protected edit on the same source"
            fallback = json.loads(gate(context))["generated_verification"]
            self.assertEqual(fallback["status"], "failed")
            self.assertEqual(fallback["disposition"], "accepted_on_retry")
            self.assertEqual(check.call_count, 2)
            self.assertEqual(check.call_args.kwargs, {"patch": "old patch"})
            synthesize.assert_called_once_with("owner/repo", "Public issue", "old patch")
            context.diff = "fixed patch!protected edit"
            self.assertEqual(json.loads(gate(context))["generated_verification"]["status"], "checked")
            self.assertEqual(context.submitted_patch, "fixed patch")
            self.assertEqual(check.call_count, 3)
            self.assertEqual(check.call_args.kwargs, {"patch": "fixed patch"})

    def test_behavioral_contract_is_pinned_and_preserves_original_check(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tests").mkdir()
            row = {"command": "python -m pytest tests/test_existing.py", "test_sha256": {"prior": "hash"}}
            source = "def test_probe():\n    assert True\n"
            attached = attach_behavioral_contract(row, root, source)
            name = "tests/test_wsp_public_contract.py"
            self.assertEqual(attached["command"], row["command"])
            self.assertEqual(attached["verification_command"], row["command"] + " " + name)
            self.assertEqual(attached["test_sha256"], row["test_sha256"] | {name: digest(source.encode())})
            self.assertEqual((root / name).read_bytes(), source.encode())
            with self.assertRaises(FileExistsError):
                attach_behavioral_contract(row, root, "raise AssertionError")

    def test_python_edit_validation_precedes_source_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.py"
            original = b"def sample():\n    return 1\n"
            source.write_bytes(original)
            row = {"initial_source_sha256": {source.name: digest(original)}, "test_sha256": {}}
            run = Episode(row, root, root, root, [], 0, None, verify_before_submit=True,
                          validate_python_edits=True, require_source_change=True)
            run.passing_check = True
            invalid = "def sample():\n    else: return 2\n"
            reply = run.handle("write_file", {"filepath": source.name, "content": invalid})
            self.assertEqual(reply["error_type"], "InvalidPythonEdit")
            self.assertIn("line 2", reply["error_message"])
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual(run.edits, 0)
            self.assertTrue(run.passing_check)
            reply = run.handle("submit_patch", {})
            self.assertEqual(reply["error_type"], "VerificationRequired")
            self.assertIn("matches the starting source", reply["error_message"])

            reply = run.handle("write_file", {"filepath": source.name, "content": "def sample():\n    return 2\n"})
            self.assertEqual(reply["status"], "ok")
            self.assertEqual(run.edits, 1)
            self.assertFalse(run.passing_check)
            self.assertIn(b"return 2", source.read_bytes())

            reply = run.handle("write_file", {"filepath": source.name, "content": original.decode()})
            self.assertEqual(reply["status"], "ok")
            reply = run.handle("submit_patch", {})
            self.assertEqual(reply["error_type"], "VerificationRequired")
            self.assertEqual(source.read_bytes(), original)

    def test_grounded_source_preserves_exact_lines(self):
        source = 'def sample(o):\n    total = len(o)\n    elif hasattr(o, "len"):\n        return o.len\n'
        context = repair_context("source.py", source, "no longer present")
        self.assertEqual(context["content"], source.rstrip("\n"))
        self.assertEqual(context["end_line"], 4)
        self.assertIn("line 3", context["reason"])

    def test_repeated_rejection_is_bound_to_exact_source_and_invalidated_by_edit(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.py"
            path.write_bytes(b"broken")
            gate = SubmissionVerifier(directory, {"source.py"}, {}, grounded=True)
            failure = {"status": "error", "exit_code": 1, "stdout": "FAILED tests/test_example.py::test_one"}
            self.assertFalse(gate.verify(lambda _: failure, digest, lambda: 10)[0])
            accepted, evidence = gate.verify(lambda _: self.fail("Identical failing check reran"), digest, lambda: 10)
            self.assertFalse(accepted)
            self.assertTrue(evidence["reused_failed_check"])
            path.write_bytes(b"repaired")
            gate.invalidate()
            self.assertTrue(gate.verify(lambda _: PASSING, digest, lambda: 10)[0])

    def test_reachable_transitions_and_counterexample(self):
        self.assertEqual(verify_protocol()["transitions_checked"], 60)

        def accept_stale(state, event, same):
            if state is State.PASSED and event is Event.SUBMIT:
                return state, True
            return transition(state, event, same)

        with self.assertRaisesRegex(ValueError, "passed/submit/False"):
            verify_protocol(accept_stale)

    def test_source_mutation_during_check_invalidates_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.py"
            path.write_bytes(b"before")
            gate = SubmissionVerifier(directory, {"source.py"}, {})

            def check(_budget):
                path.write_bytes(b"after")
                return PASSING

            accepted, evidence = gate.verify(check, digest, lambda: 10)
            self.assertFalse(accepted)
            self.assertEqual(evidence["verdict"], "inconclusive")
            self.assertIsNone(gate.certified)

    def test_success_requires_tests_and_live_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "source.py").write_bytes(b"source")
            gate = SubmissionVerifier(directory, {"source.py"}, {})
            self.assertFalse(gate.verify(lambda _: {"exit_code": 0}, digest, lambda: 10)[0])
            self.assertTrue(gate.verify(lambda _: PASSING, digest, lambda: 10)[0])
            gate.invalidate()
            self.assertIsNone(gate.certified)
            self.assertEqual(gate.phase, State.UNCHECKED)
            self.assertFalse(gate.verify(lambda _: self.fail("Expired check executed"), digest, lambda: 0)[0])
