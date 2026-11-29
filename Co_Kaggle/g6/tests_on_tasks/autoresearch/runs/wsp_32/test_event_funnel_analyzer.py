import unittest

from event_funnel_analyzer import analyze_tool_trace


COMMAND = "python -m pytest -q tests/test_requests.py"
SOURCE = "src/requests/utils.py"
SYNTAX_ERROR = (
    'ImportError while loading conftest "/workspace/tests/conftest.py".\n'
    'E     File "/workspace/src/requests/utils.py", line 142\n'
    'E       elif hasattr(o, "len"):\n'
    'E       ^^^^\n'
    'E   SyntaxError: invalid syntax\n'
)


def edited_source():
    return {"tool_name": "edit_file", "arguments": {"filepath": SOURCE}, "status": "ok"}


def pytest_run(exit_code, *, stdout="", stderr=""):
    return {"tool_name": "run_command", "arguments": {"command": COMMAND},
            "result": {"details": {"exit_code": exit_code, "stdout": stdout, "stderr": stderr}}}


def submitted():
    return {"tool_name": "submit_patch", "status": "ok"}


class PytestCollectionTest(unittest.TestCase):
    def test_edited_source_syntax_error_counts_as_repairable_failure(self):
        episode = analyze_tool_trace("requests_6589", [
            edited_source(), pytest_run(4, stderr=SYNTAX_ERROR), edited_source(),
            pytest_run(0, stdout="1 passed"), submitted(),
        ], resolved=True, meta={})
        self.assertTrue(episode["s3_defect_exposed"])
        self.assertTrue(episode["s4_post_fail_ok_edit"])
        self.assertEqual(episode["post_edit_tests"][0]["failure_evidence"], "traceback")
        self.assertTrue(episode["same_pytest_source_repair_solved"])

    def test_wrong_path_does_not_count_as_exposed_defect(self):
        episode = analyze_tool_trace("requests_6589", [
            edited_source(), pytest_run(4, stderr="ERROR: file or directory not found: tests/wrong.py"), submitted(),
        ], resolved=False, meta={})
        self.assertFalse(episode["s3_defect_exposed"])
        self.assertEqual(episode["mode"], "BAD_TEST_PATH_SUBMIT")

    def test_syntax_error_in_dependency_does_not_count_as_edited_source(self):
        evidence = SYNTAX_ERROR.replace('E     File "/workspace/src/requests/utils.py", line 142\n',
                                        '  File "/workspace/src/requests/utils.py", line 1\n'
                                        '    import external_dependency\n'
                                        'E     File "/deps/external_dependency.py", line 142\n')
        episode = analyze_tool_trace("requests_6589", [
            edited_source(), pytest_run(4, stderr=evidence), submitted(),
        ], resolved=False, meta={})
        self.assertFalse(episode["s3_defect_exposed"])


if __name__ == "__main__":
    unittest.main()
