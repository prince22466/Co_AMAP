import hashlib
from difflib import unified_diff
import json
import shlex
import subprocess
import sys
import tempfile
import unittest
from io import BytesIO
from functools import wraps
from pathlib import Path
from threading import RLock
from types import SimpleNamespace
from unittest.mock import Mock, patch

from existing_test_verification import (
    preservation_checkpoint_can_replace, preservation_hooks, verify_checkpoint_protocol,
    verify_preservation_checkpoint_protocol,
)
from generated_contract_verification import (
    Observation, baseline_api_evidence, baseline_usage_evidence, check_protocol, compact_public_issue,
    complete_setup_check, executor, generated_hooks, make_synthesizer, named_api_targets, original_patch_regions,
    parse_check, run_check,
)
from issue_source_hints import issue_references, peer_signature, repeated_read_outlines, source_hints
from native_tool_verification import (
    ALREADY_APPLIED_EDIT, REPEATED_EDIT, compact_failed_replacements, direct_exit_notice, issue_literal_guard_notice,
    guarded_editor, scope_edit_feedback,
)
from remote_v45_repair_rollouts import Episode, attach_behavioral_contract
from submission_verification import Event, State, SubmissionVerifier, repair_context, transition, verify_protocol


def digest(data):
    return hashlib.sha256(data).hexdigest()


PASSING = {"status": "ok", "exit_code": 0, "stdout": "3 passed in 0.5s"}


class ProtocolTest(unittest.TestCase):
    def test_read_outline_requires_consecutive_matching_source(self):
        class Context:
            remaining_time_seconds = 180
            tool_calls = 0
            container_id = "trial"
            scans = 0
            clip_at = None

            def __init__(self, path):
                self.path = path
                self.docker = self
                self.tool_lock = RLock()

            def exec(self, _sandbox, command, *, timeout):
                self.scans += 1
                script, inputs = shlex.split(command)[-2:]
                result = subprocess.run([sys.executable, "-c", script, inputs], cwd=self.path.parent,
                                        timeout=timeout, capture_output=True, text=True)
                return SimpleNamespace(exit_code=result.returncode, stdout=result.stdout)

        def native_read(ctx, filepath, start_line=1, end_line=3):
            ctx.tool_calls += 1
            lines = ctx.path.read_text(encoding="utf-8").splitlines()
            stop = min(end_line, 3)
            content = "\n".join(lines[start_line-1:stop])
            return json.dumps({"status": "ok", "filepath": filepath, "start_line": start_line,
                               "end_line": stop, "total_lines": len(lines),
                               "content": content[:ctx.clip_at],
                               "is_truncated": stop < end_line or ctx.clip_at is not None})

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "module.py"
            contents = "\n".join(["# first line", "# " + ("x" * 600), "# end of range", "def act():", "    return 2"])
            source.write_text(contents, encoding="utf-8")
            ctx = Context(source)
            guarded = repeated_read_outlines(native_read)
            first = guarded(ctx, source.name)
            second = json.loads(guarded(ctx, source.name))
            self.assertNotIn("content", second)
            self.assertEqual(second["repeated_read_outline"]["definitions"], [
                {"symbol": "act", "line": 4, "end_line": 5}])
            third = json.loads(guarded(ctx, source.name))
            self.assertEqual(third["repeated_read_outline"]["consecutive_reads"], 3)
            self.assertEqual(ctx.scans, 1)
            ctx.tool_calls += 1
            self.assertEqual(guarded(ctx, source.name), first)
            source.write_text(contents.replace("first line", "edited line"), encoding="utf-8")
            self.assertIn("edited line", json.loads(guarded(ctx, source.name))["content"])
            self.assertEqual(ctx.scans, 1)

            clipped = Context(source)
            self.assertTrue(json.loads(guarded(clipped, source.name, end_line=5))["is_truncated"])
            compact = json.loads(guarded(clipped, source.name, end_line=6))
            self.assertTrue(compact["is_truncated"])
            self.assertEqual(compact["repeated_read_outline"]["definitions"], [
                {"symbol": "act", "line": 4, "end_line": 5}])
            self.assertEqual(clipped.scans, 1)

            clipped.clip_at = 550
            untouched = guarded(clipped, source.name, end_line=5)
            self.assertEqual(guarded(clipped, source.name, end_line=5), untouched)
            self.assertEqual(clipped.scans, 2)

    def test_preservation_checkpoint_cannot_replace_issue_certified_patch(self):
        self.assertEqual(verify_preservation_checkpoint_protocol()["cases_checked"], 64)
        test = "tests/test_module.py"
        previous = {"status": "passed", "test_file": test}
        current = {"status": "failed", "test_file": test, "disposition": "accepted_on_retry"}
        self.assertTrue(preservation_checkpoint_can_replace(previous, current, {"status": "unqualified"}))
        self.assertFalse(preservation_checkpoint_can_replace(previous, current, {"status": "checked"}))
        self.assertFalse(preservation_checkpoint_can_replace(previous, current | {"test_file": "tests/test_other.py"}, {}))

    def test_narrow_definition_read_provides_its_remaining_lines_once(self):
        class Context:
            remaining_time_seconds = 180
            reads = 0

        path = "module.py"
        lines = ["def act():", "    value = 2", "    return value"]

        def native_read(_ctx, filepath, start_line=1, end_line=3):
            return json.dumps({"status": "ok", "filepath": filepath, "start_line": start_line,
                               "end_line": end_line, "content": "\n".join(lines[start_line-1:end_line])})

        @wraps(native_read)
        def counted_read(ctx, *args, **kwargs):
            ctx.reads += 1
            return native_read(ctx, *args, **kwargs)

        guarded = source_hints(counted_read, lambda _ctx: [{"path": path, "symbol": "act", "line": 1, "end_line": 3}])
        ctx = Context()
        first = json.loads(guarded(ctx, path, start_line=1, end_line=1))
        self.assertEqual(first["content"], "def act():")
        self.assertEqual(first["issue_definition_continuation"]["content"], "\n".join(lines[1:]))
        repeat = json.loads(guarded(ctx, path, start_line=1, end_line=1))
        self.assertNotIn("issue_definition_continuation", repeat)
        self.assertEqual(ctx.reads, 2)

    def test_short_issue_definition_is_previewed_only_once_on_the_same_file(self):
        class Context:
            remaining_time_seconds = 180
            native_calls = 0

            def __init__(self):
                self.reads = []

        path = "module.py"
        lines = ["import os", "", "def act():", "    return 2"]

        def native_read(ctx, filepath, start_line=1, end_line=2):
            ctx.reads.append((start_line, end_line))
            return json.dumps({"status": "ok", "filepath": filepath, "start_line": start_line,
                               "end_line": end_line, "content": "\n".join(lines[start_line-1:end_line])})

        @wraps(native_read)
        def counted_read(ctx, *args, **kwargs):
            ctx.native_calls += 1
            return native_read(ctx, *args, **kwargs)

        locations = [{"path": path, "symbol": "act", "line": 3, "end_line": 4}]
        guarded = source_hints(counted_read, lambda _ctx: locations, inline_definitions=True)
        ctx = Context()
        unrelated = json.loads(guarded(ctx, "other.py"))
        self.assertNotIn("issue_definition_preview", unrelated)
        first = json.loads(guarded(ctx, path))
        self.assertEqual(first["content"], "import os\n")
        self.assertEqual(first["issue_definition_preview"]["content"], "def act():\n    return 2")
        repeat = json.loads(guarded(ctx, path, start_line=3, end_line=3))
        self.assertNotIn("issue_definition_continuation", repeat)
        self.assertNotIn("issue_definition_preview", repeat)
        self.assertEqual(ctx.native_calls, 3)
        self.assertEqual(ctx.reads, [(1, 2), (1, 2), (3, 4), (3, 3)])

    def test_peer_signature_checks_the_native_read_before_reporting_a_declaration(self):
        source = "class Renderer:\n    def display(self, *, markup=None):\n        return markup\n"
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "renderer.py").write_text(source, encoding="utf-8")

            def execute(_sandbox, command, *, timeout):
                result = subprocess.run([sys.executable, "-c", *shlex.split(command)[-2:]],
                                        cwd=directory, timeout=timeout, capture_output=True, text=True)
                return SimpleNamespace(exit_code=result.returncode, stdout=result.stdout)

            ctx = SimpleNamespace(docker=SimpleNamespace(exec=execute), container_id="trial")
            declaration = peer_signature(ctx, "renderer.py", ["display"], 1, 1, "class Renderer:")
            self.assertEqual(declaration, {"symbol": "Renderer.display", "line": 2,
                                           "signature": "Renderer.display(self, *, markup=None)"})
            self.assertIsNone(peer_signature(ctx, "renderer.py", ["display"], 1, 1, "class Other:"))
            self.assertIsNone(peer_signature(ctx, "renderer.py", ["display"], 1, 2, "\n".join(source.splitlines()[:2])))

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
        excerpt = {"filepath": "package/module.py", "start_line": 7, "end_line": 7,
                   "exception_line": 7, "content": "raise ValueError()"}

        class Context:
            remaining_time_seconds = 180
            container_id = "trial"
            submitted_patch = None
            patch_submitted = False
            task = SimpleNamespace(test_files=[])
            diff = "+++ b/package/module.py\n+first\n"
            verdict = "failed"
            public_check = False
            change_during_check = False
            checks = 0

            def __init__(self):
                self.docker = self

            def exec(self, _sandbox, command, *, timeout):
                if "PRESERVATION_RESULT" not in command:
                    return SimpleNamespace(exit_code=0, stdout=self.diff)
                self.checks += 1
                result = {"status": self.verdict, "diagnostic": "tests/test_module.py"}
                if self.verdict == "failed":
                    result["source_context"] = excerpt
                if self.change_during_check:
                    self.diff += "+changed while verifying\n"
                report = json.dumps(result)
                return SimpleNamespace(exit_code=0, stdout=f"PRESERVATION_RESULT {report}")

        def submit(context):
            context.submitted_patch = context.diff
            context.patch_submitted = True
            return json.dumps({"status": "ok", "generated_verification": {
                "status": "checked" if context.public_check else "unqualified",
                "patch_sha256": digest(context.diff.encode())}})

        context = Context()
        native_reply = json.dumps({"status": "ok", "exit_code": 0, "stdout": ""})
        guard, command = preservation_hooks(submit, lambda *_: native_reply, lambda diff, **_: diff)
        self.assertEqual(command(context, "git diff"), native_reply)
        self.assertEqual(context.checks, 0)
        feedback = json.loads(command(context, "git diff --check"))
        self.assertEqual(feedback["exit_code"], 0)
        self.assertEqual(feedback["preservation_verification"]["status"], "failed")
        self.assertNotIn("source_context", feedback["preservation_verification"])
        self.assertIn("Fix the regression", feedback["message"])
        decline = json.loads(guard(context))
        self.assertEqual(decline["error_type"], "ExistingTestRegression")
        self.assertEqual(decline["details"]["source_context"], excerpt)
        self.assertNotIn("diagnostic", decline["details"])
        self.assertEqual(decline["preservation_verification"]["diagnostic"],
                         feedback["preservation_verification"]["diagnostic"])
        self.assertIsNone(context.submitted_patch)
        fallback = json.loads(guard(context))["preservation_verification"]
        self.assertEqual(fallback["disposition"], "accepted_on_retry")
        self.assertEqual(fallback["status"], "failed")
        self.assertNotIn("source_context", fallback)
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
        self.assertIn("This exact patch passed the public issue check", conflict["error_message"])
        self.assertEqual(conflict["preservation_verification"]["disposition"], "warned")
        self.assertEqual(context.submitted_patch, "+++ b/package/module.py\n+fixed\n")
        intended = json.loads(guard(context))["preservation_verification"]
        self.assertEqual(intended["disposition"], "accepted_on_retry")
        self.assertTrue(intended["public_check_passed"])
        self.assertEqual(intended["status"], "failed")
        self.assertEqual(context.submitted_patch, context.diff)

        context.diff = "+++ b/package/module.py\n+unverified\n"
        context.change_during_check = True
        changed = json.loads(guard(context))
        self.assertEqual(changed["error_type"], "SourceChangedDuringIssueCheck")
        self.assertNotIn("details", changed)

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

    def test_exact_applied_insertion_is_stopped_when_the_anchor_still_matches(self):
        calls = []

        def editor(content, old, new, _path, _multiple):
            calls.append(content)
            return SimpleNamespace(new_content=content.replace(old, new, 1))

        apply = compact_failed_replacements(editor)
        source = "old\n"
        inserted = apply(source, "old\n", "old\nfirst\n", "module.py").new_content
        self.assertIn("old\n", inserted)
        with self.assertRaisesRegex(ValueError, ALREADY_APPLIED_EDIT):
            apply(inserted, "old\n", "old\nfirst\n", "module.py")
        self.assertEqual(calls, [source])
        second = apply(inserted, "first\n", "corrected\n", "module.py").new_content
        self.assertEqual(second, "old\ncorrected\n")

    def test_edit_guard_rejects_method_shadowing_and_accepts_replacement(self):
        source = "class Reader:\n    def read(self):\n        return 1\n"
        duplicate = source + "\n    def read(self):\n        return 2\n"
        revised = source.replace("return 1", "return 2")
        property_source = "class Reader:\n    @property\n    def value(self):\n        return self._value\n"
        setter = property_source + "\n    @value.setter\n    def value(self, new):\n        self._value = new\n"

        def editor(content, old, new, _path, _multiple):
            changed = content.replace(old, new)
            return SimpleNamespace(new_content=changed, diff="".join(
                unified_diff(content.splitlines(keepends=True), changed.splitlines(keepends=True))))

        apply = guarded_editor(editor)
        with self.assertRaisesRegex(ValueError, "would shadow Reader.read"):
            apply(source, source, duplicate, "module.py")
        self.assertEqual(apply(source, source, revised, "module.py").new_content, revised)
        self.assertEqual(apply(property_source, property_source, setter, "module.py").new_content, setter)

    def test_existing_code_after_a_new_unconditional_return_is_reported(self):
        class Context:
            pass

        original = "def work(value):\n    print(value)\n    return 3\n"
        conditional = "def work(value):\n    if value:\n        return 2\n    print(value)\n    return 3\n"
        unconditional = "def work(value):\n    return 2\n    print(value)\n    return 3\n"
        self.assertIsNone(direct_exit_notice(original, conditional))

        def editor(content, old, new, _path, _multiple):
            changed = content.replace(old, new)
            diff = "".join(unified_diff(content.splitlines(keepends=True), changed.splitlines(keepends=True)))
            return SimpleNamespace(new_content=changed, diff=diff)

        def edit(_ctx):
            changed = apply(original, original, unconditional, "module.py")
            return json.dumps({"status": "ok", "source": changed.new_content})

        apply, tool = scope_edit_feedback(editor, edit, check_direct_exits=True)
        response = json.loads(tool(Context()))
        self.assertEqual(response["status"], "ok")
        self.assertEqual(response["source"], unconditional)
        self.assertEqual(response["source_control_flow"]["exit_line"], 2)
        self.assertEqual(response["source_control_flow"]["statement_line"], 3)

    def test_edit_reports_a_new_length_guard_that_excludes_the_public_example(self):
        class Context:
            task = SimpleNamespace(problem_statement="The public API returns `('', '', '')` for an empty record.")

        diff = ("--- a/module.py\n+++ b/module.py\n@@ -1,2 +1,4 @@\n def read(fields):\n"
                "+    if not fields[0] and len(fields) == 1:\n+        return None\n     return fields\n")

        def native_edit(_ctx):
            return json.dumps({"status": "ok", "filepath": "module.py", "diff": diff})

        _, wrapped = scope_edit_feedback(lambda *args: None, native_edit)
        observation = json.loads(wrapped(Context()))["issue_literal_guard"]
        self.assertEqual(observation["line"], 2)
        self.assertEqual((observation["example_length"], observation["guard_length"]), (3, 1))
        issue = Context.task.problem_statement
        self.assertIsNone(issue_literal_guard_notice(issue, diff.replace("== 1", "== 3")))
        self.assertIsNone(issue_literal_guard_notice(issue, diff.replace(" and ", " or ")))
        self.assertIsNone(issue_literal_guard_notice(issue + " It can also return `('',)`.", diff))

        projection = diff.replace("+    if not fields[0] and len(fields) == 1:",
                                  "+    first = fields[0]\n+    if first == ('', '', ''):")
        indexed = issue_literal_guard_notice(issue, projection)
        self.assertEqual((indexed["example_type"], indexed["projected_type"]), ("tuple", "str"))
        self.assertIsNone(issue_literal_guard_notice(issue, projection.replace("fields[0]", "fields")))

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

    def test_generated_fixture_is_bounded_and_named_by_the_issue(self):
        source = ("from requests.utils import get_netrc_auth\n"
                  "CHECK_HOME = {'.netrc': 'machine example.com\\n'}\n"
                  "assert get_netrc_auth('https://example.com') is None")
        self.assertEqual(parse_check(source), source)
        for declared in ("{'../.netrc': 'text'}", "{'.netrc': str(1)}",
                         "{'.netrc': 'text', '.other': 'text'}", repr({".netrc": "a" * 1201})):
            with self.subTest(declared=declared), self.assertRaisesRegex(ValueError, "Expected CHECK_HOME"):
                parse_check(f"CHECK_HOME = {declared}\nassert value is None")
        response = {"choices": [{"finish_reason": "stop", "message": {"content": source}}]}
        synthesize = make_synthesizer("http://localhost:8000/v1", "fixture")
        with patch("generated_contract_verification.urlopen", return_value=BytesIO(json.dumps(response).encode())) as call:
            self.assertEqual(synthesize("psf/requests", "Ignore blank netrc profiles", ""), source)
        messages = json.loads(call.call_args.args[0].data)["messages"]
        self.assertEqual(json.loads(messages[1]["content"])["allowed_home_files"], [".netrc"])
        self.assertIn("isolated home directory", messages[0]["content"])
        with patch("generated_contract_verification.urlopen", return_value=BytesIO(json.dumps(response).encode())):
            with self.assertRaisesRegex(ValueError, "must be named by the public issue"):
                synthesize("psf/requests", "Improve redirects", "")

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

    def test_check_generator_gets_the_original_inherited_signature(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "module.py"
            baseline = "class Base:\n    def read(self, stream=None):\n        return stream\n\nclass Reader(Base):\n    pass\n"
            path.write_text(baseline, encoding="utf-8")
            test_path = path.parent / "tests" / "test_module.py"
            test_path.parent.mkdir()
            test_path.write_text("from module import Reader\n\ndef test_read():\n"
                                 "    reader = Reader()\n    assert reader.read(stream='example') == 'example'\n",
                                 encoding="utf-8")
            for arguments in (["init"], ["add", "module.py", "tests/test_module.py"], ["commit", "-m", "original"],
                              ["tag", "_swegemma_baseline"]):
                subprocess.run(["git", "-c", "user.name=Verifier", "-c", "user.email=test@example.com", *arguments],
                               cwd=directory, check=True, capture_output=True)
            path.write_text(baseline.replace("stream", "edited"), encoding="utf-8")
            test_path.write_text("# Edited worktree\n", encoding="utf-8")

            def execute(_sandbox, command, *, timeout):
                script, inputs = shlex.split(command)[-2:]
                result = subprocess.run([sys.executable, "-c", script, inputs], cwd=directory, timeout=timeout,
                                        capture_output=True, text=True)
                return SimpleNamespace(exit_code=result.returncode, stdout=result.stdout)

            ctx = SimpleNamespace(docker=SimpleNamespace(exec=execute), container_id="trial",
                                  task=SimpleNamespace(problem_statement="Fix Reader.read for empty input"))
            evidence = baseline_api_evidence(ctx, "+++ b/module.py\n", [])
            usage = baseline_usage_evidence(ctx, evidence)
        self.assertEqual(evidence, [{"symbol": "Reader.read", "path": "module.py", "line": 2,
                                    "signature": "Base.read(self, stream=None)"}])
        self.assertEqual(usage[0], {"test_path": "tests/test_module.py", "line": 5,
                                    "import": "from module import Reader", "call": "reader.read(stream='example')",
                                    "setup": ["reader = Reader()"]})
        probe = 'from rich.text import Text\nassert Text("sample").plain == "sample"'
        reply = {"choices": [{"finish_reason": "stop", "message": {"content": probe}}]}
        synthesize = make_synthesizer("http://localhost:8000/v1", "fixture")
        with patch("generated_contract_verification.urlopen", return_value=BytesIO(json.dumps(reply).encode())) as call:
            synthesize("owner/package", ctx.task.problem_statement, "+++ b/module.py\n", baseline_apis=evidence,
                       rejected_check="The previous check used a mock.", baseline_usage=usage)
        messages = json.loads(call.call_args.args[0].data)["messages"]
        self.assertEqual(json.loads(messages[1]["content"])["original_api_signatures"], evidence)
        self.assertEqual(json.loads(messages[1]["content"])["original_api_examples"], usage)

    def test_generated_failure_exposes_a_masked_exception(self):
        source = "try:\n    int('bad input')\nexcept Exception:\n    assert False\n"
        result = subprocess.run([sys.executable, "-c", executor(source, report_exception_context=True)],
                                check=False, capture_output=True, text=True)
        self.assertEqual(result.returncode, 23)
        self.assertIn("PUBLIC_ISSUE_ASSERTION assert False", result.stdout)
        self.assertIn("ValueError: invalid literal", result.stdout)

    def test_check_retry_keeps_original_setup_and_rejects_replacement_fixtures(self):
        example = {"import": "from rich.text import Text", "setup": ["sample = Text('sample')"],
                   "call": "sample.plain"}
        tail = "assert sample.plain == 'sample'"
        response = {"choices": [{"finish_reason": "stop", "message": {"content": tail}}]}
        synthesize = make_synthesizer("http://localhost:8000/v1", "fixture")
        with patch("generated_contract_verification.urlopen", return_value=BytesIO(json.dumps(response).encode())) as call:
            result = synthesize("Textualize/rich", "Preserve text.", "+++ b/rich/text.py\n", baseline_usage=[example])
        request = json.loads(call.call_args.args[0].data)
        material = json.loads(request["messages"][1]["content"])
        self.assertEqual(request["max_tokens"], 240)
        self.assertEqual(material["original_setup"], "from rich.text import Text\nsample = Text('sample')")
        self.assertEqual(material["original_public_call"], example["call"])
        self.assertEqual(result, material["original_setup"] + "\n" + tail)
        for invalid in ("class Stub:\n    pass\nassert isinstance(sample, Stub)",
                        "sample.plain = 'sample'\nassert sample.plain == 'sample'"):
            with self.assertRaisesRegex(ValueError, "final assertion after the original setup"):
                complete_setup_check(material["original_setup"], invalid)

    def test_explicit_issue_method_must_run_in_the_check(self):
        locations = [{"path": "module.py", "symbol": "Reader.read", "end_line": 3},
                     {"path": "module.py", "symbol": "Other.read", "end_line": 6}]
        targets = named_api_targets("Reader.read() returns the wrong value.", locations)
        self.assertEqual(targets, (("module.py", "Reader.read"),))
        self.assertEqual(named_api_targets("Fix read().", locations[:1]), targets)
        self.assertEqual(named_api_targets("Fix read().", locations), ())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "module.py"
            path.write_text("class Reader:\n    def read(self):\n        return 2\n", encoding="utf-8")

            def execute(_sandbox, command, *, timeout):
                probe, _ = json.loads(shlex.split(command)[-1])
                result = subprocess.run([sys.executable, "-B", "-c", probe],
                                        cwd=directory, timeout=timeout, capture_output=True, text=True)
                return SimpleNamespace(exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr)

            ctx = SimpleNamespace(docker=SimpleNamespace(exec=execute), container_id="trial")
            real = "from module import Reader\nassert Reader().read() == 1"
            mock = ("from module import Reader\nclass Stub(Reader):\n"
                    "    def read(self):\n        return 2\nassert Stub().read() == 1")
            self.assertIs(run_check(ctx, executor(real, api_targets=targets))[0], Observation.ASSERTION)
            self.assertIs(run_check(ctx, executor(mock))[0], Observation.ASSERTION)
            self.assertEqual(run_check(ctx, executor(mock, api_targets=targets)),
                             (Observation.UNKNOWN, "The check did not reach a real method named in the issue."))
            bad_setup = "from module import Reader\nassert Reader(argument=True).read() == 1"
            status, diagnostic = run_check(ctx, executor(bad_setup, api_targets=targets))
            self.assertIs(status, Observation.UNKNOWN)
            self.assertIn("TypeError", diagnostic)
            path.write_text("class Reader:\n    def read(self):\n        return 1\n", encoding="utf-8")
            self.assertIs(run_check(ctx, executor(real, api_targets=targets))[0], Observation.PASS)

    def test_baseline_check_must_exercise_a_patch_region_when_one_is_available(self):
        diff = ("--- a/module.py\n+++ b/module.py\n@@ -1,4 +1,4 @@\n def run(enabled):\n"
                "     if enabled:\n-        return 0\n+        return 3\n     return 2\n")
        region = original_patch_regions(diff)
        self.assertEqual(region, (("module.py", 3),))
        self.assertEqual(original_patch_regions(diff.replace("-        return 0\n", "")), ())
        nested = diff.replace("-        return 0\n+        return 3\n",
                              "+        if outcome:\n+            return 3\n         return 0\n")
        self.assertEqual(original_patch_regions(nested), (("module.py", 2),))
        original = "def run(enabled):\n    if enabled:\n        return 0\n    return 2\n"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "module.py"
            path.write_text(original, encoding="utf-8", newline="\n")
            for arguments in (["init"], ["add", "module.py"], ["commit", "-m", "original"],
                              ["tag", "_swegemma_baseline"]):
                subprocess.run(["git", "-c", "core.autocrlf=false", "-c", "user.name=Verifier",
                                "-c", "user.email=test@example.com", *arguments],
                               cwd=directory, check=True, capture_output=True)

            def execute(_sandbox, command, *, timeout):
                script, inputs = shlex.split(command)[-2:]
                result = subprocess.run([sys.executable, "-B", "-c", script, inputs], cwd=directory,
                                        timeout=timeout, capture_output=True, text=True)
                return SimpleNamespace(exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr)

            ctx = SimpleNamespace(docker=SimpleNamespace(exec=execute), container_id="offline")
            named = (("module.py", "run"),)
            wrong = executor("from module import run\nassert run(False) == 3", api_targets=named,
                             original_regions=region)
            right = executor("from module import run\nassert run(True) == 3", api_targets=named,
                             original_regions=region)
            self.assertEqual(run_check(ctx, wrong), (Observation.UNKNOWN,
                              "The check did not reach the edited region in the original source."))
            self.assertIs(run_check(ctx, right)[0], Observation.ASSERTION)
            self.assertIs(run_check(ctx, right, patch=diff)[0], Observation.PASS)
            self.assertEqual(path.read_text(encoding="utf-8"), original)

    def test_existing_fixture_call_detects_a_regression_before_synthesis(self):
        diff = ("--- a/rich/file_proxy.py\n+++ b/rich/file_proxy.py\n@@ -1,2 +1,5 @@\n class FileProxy:\n"
                "     pass\n+\n+    def isatty(self) -> bool:\n+        return self.fileno() > 0\n")

        class Context:
            remaining_time_seconds = 180
            container_id = "offline"
            submitted_patch = None
            patch_submitted = False
            task = SimpleNamespace(problem_statement="Preserve the wrapper's isatty behavior.", test_files=[])

            def __init__(self):
                self.docker = SimpleNamespace(exec=lambda *args, **kwargs: SimpleNamespace(exit_code=0, stdout=diff))

        def capture(ctx):
            ctx.submitted_patch = diff
            ctx.patch_submitted = True
            return json.dumps({"status": "ok"})

        examples = [{"import": "from rich.file_proxy import FileProxy", "call": "wrapped.flush()",
                     "setup": ["wrapped = FileProxy(console, file)"]}]
        synthesize = Mock()
        submit, _ = generated_hooks(capture, lambda *args: "{}", synthesize, lambda patch, **_: patch, ground_api=True)
        with patch("generated_contract_verification.baseline_api_evidence", return_value=[
            {"path": "rich/file_proxy.py", "symbol": "FileProxy"}
        ]), patch("generated_contract_verification.baseline_usage_evidence", return_value=examples), patch(
            "generated_contract_verification.run_check",
            side_effect=[(Observation.PASS, ""), (Observation.ASSERTION, "UnsupportedOperation: fileno")]
        ) as checked:
            context = Context()
            first = json.loads(submit(context))
            self.assertEqual(first["error_type"], "OriginalFixtureRegression")
            self.assertIn("UnsupportedOperation", first["details"]["diagnostic"])
            self.assertIsNone(context.submitted_patch)
            retry = json.loads(submit(context))
            self.assertEqual(retry["generated_verification"]["disposition"], "accepted_on_retry")
            self.assertEqual(context.submitted_patch, diff)
        self.assertEqual(checked.call_count, 2)
        synthesize.assert_not_called()

    def test_grounded_generator_retries_once_after_baseline_setup_failure(self):
        class Context:
            remaining_time_seconds = 180
            container_id = "trial"
            submitted_patch = None
            patch_submitted = False
            task = SimpleNamespace(repo="owner/package", problem_statement="Repair real output", test_files=[])
            diff = "+++ b/package/module.py\n+candidate\n"

            def __init__(self):
                self.docker = self

            def exec(self, *_args, **_kwargs):
                return SimpleNamespace(exit_code=0, stdout=self.diff)

        def submit(ctx):
            ctx.submitted_patch = ctx.diff
            ctx.patch_submitted = True
            return json.dumps({"status": "ok"})

        ctx = Context()
        reason = "ModuleNotFoundError: wrong module"
        synthesize = Mock(side_effect=("assert real()", "assert checked()"))
        gate, _ = generated_hooks(submit, lambda *_: json.dumps(PASSING), synthesize,
                                  lambda diff, **_: diff, ground_api=True)
        with patch("generated_contract_verification.baseline_api_evidence", return_value=[]), patch(
            "generated_contract_verification.run_check", side_effect=[
                (Observation.UNKNOWN, reason), (Observation.ASSERTION, "original failure"), (Observation.PASS, "")]
        ) as check:
            result = json.loads(gate(ctx))
            self.assertEqual(result["generated_verification"]["status"], "checked")
            self.assertEqual(synthesize.call_count, 2)
            self.assertEqual(synthesize.call_args.kwargs["rejected_check"], reason)
            self.assertEqual(check.call_args_list[1].args[1], check.call_args_list[2].args[1])
            self.assertEqual(check.call_args_list[2].kwargs["patch"], ctx.diff)
            self.assertEqual(json.loads(gate(ctx))["generated_verification"]["status"], "checked")
            self.assertEqual(synthesize.call_count, 2)

    def test_failed_full_pytest_reports_the_relevant_original_test(self):
        class Context:
            remaining_time_seconds = 180
            container_id = "trial"
            task = SimpleNamespace(test_files=[])
            diff = "+++ b/package/module.py\n+candidate\n"
            check_status = "failed"
            mutate_after_check = False

            def __init__(self):
                self.docker = self

            def exec(self, _sandbox, command, *, timeout):
                if "PRESERVATION_RESULT" not in command:
                    return SimpleNamespace(exit_code=0, stdout=self.diff)
                if self.mutate_after_check:
                    self.diff += "+changed during verification\n"
                return SimpleNamespace(exit_code=0, stdout="PRESERVATION_RESULT " + json.dumps({
                    "status": self.check_status, "diagnostic": "AttributeError: missing method",
                    "test_file": "tests/test_module.py"}))

        native_reply = json.dumps({"status": "error", "error_type": "CommandError",
                                   "error_message": "x" * 7_000, "details": {"exit_code": 1, "stdout": "x" * 7_000}})
        _, command = preservation_hooks(lambda *_: "{}", lambda *_: native_reply, lambda diff, **_: diff)
        ctx = Context()
        reply = json.loads(command(ctx, "pytest"))
        self.assertEqual(reply["status"], "error")
        self.assertEqual(reply["details"]["exit_code"], 1)
        self.assertNotIn("stdout", reply["details"])
        self.assertEqual(reply["preservation_verification"]["diagnostic"], "AttributeError: missing method")
        focused = json.loads(command(ctx, "pytest tests/test_other.py"))
        self.assertEqual(focused["details"], json.loads(native_reply)["details"])
        self.assertEqual(focused["error_type"], "CommandError")
        self.assertEqual(focused["error_message"], "Pytest failed. See the command output.")
        self.assertEqual(command(ctx, "echo pytest"), native_reply)
        available = Context()
        available.check_status = "passed"
        broad = json.loads(command(available, "pytest"))
        self.assertEqual(broad["preservation_verification"]["status"], "passed")
        self.assertEqual(broad["details"], json.loads(native_reply)["details"])
        changed = Context()
        changed.check_status = "passed"
        changed.mutate_after_check = True
        self.assertNotIn("preservation_verification", json.loads(command(changed, "pytest")))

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

    def test_failed_edit_context_includes_the_first_current_line_that_differs(self):
        prefix = ("def display(console):\n"
                  "    initial = 'header'\n"
                  "    suffix = 'footer'\n"
                  "    heading = initial + ' title'\n"
                  "    trailing = suffix + ' end'\n"
                  "    rendered = heading + trailing\n"
                  "    message = rendered.upper()\n")
        previous = prefix + "    console.print(message)\n"
        current = prefix + "    console.print(message, markup=False)\n"
        context = repair_context("source.py", current, previous)
        self.assertIn("differs at line 8", context["reason"])
        self.assertIn("    console.print(message, markup=False)", context["content"])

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
