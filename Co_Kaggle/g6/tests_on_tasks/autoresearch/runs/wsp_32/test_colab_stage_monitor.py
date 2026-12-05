import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import provision_and_step2 as provision
import run_step3_and_step4 as stages


class ColabMonitorTest(unittest.TestCase):
    def test_cli_subprocess_uses_utf8(self):
        reply = "\U0001f4d6\nWSP_OK\n"
        with patch.object(provision.subprocess, "run") as run:
            run.return_value = subprocess.CompletedProcess([], 0, reply.encode("utf-8"))
            self.assertEqual(provision.remote_exec("pass"), reply)
        self.assertEqual(run.call_args.kwargs["env"]["PYTHONIOENCODING"], "utf-8")

    def test_retries_observation_and_accepts_only_the_status_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            log = directory / "monitor-test.log"
            done = directory / "monitor-test.rc"
            log.write_text("\U0001f4d6\nSTAGE_RC=0\nstatus-looking log content", encoding="utf-8")
            invocations = []

            def simulate_remote(code, **_options):
                invocations.append(code)
                if len(invocations) == 1:
                    return "Started monitor-test"
                if len(invocations) == 2:
                    raise subprocess.TimeoutExpired("temporary observation failure", 1)
                if len(invocations) == 4:
                    done.write_text("0", encoding="utf-8")
                code = code.replace("'/content/wsp/monitor-test.log'", repr(str(log)))
                code = code.replace("'/content/wsp/monitor-test.rc'", repr(str(done)))
                result = subprocess.run(
                    [sys.executable, "-c", code], check=True, capture_output=True,
                    env=dict(os.environ, PYTHONIOENCODING="gbk"),
                )
                return result.stdout.decode("ascii")

            with patch.object(stages, "remote_exec", side_effect=simulate_remote), patch.object(stages.time, "sleep"):
                status = stages.run_remote_stage("monitor-test", "unused", timeout_sec=20)

        self.assertEqual(status.splitlines()[0], "STAGE_RC=0")
        self.assertIn(r"\U0001f4d6", status)
        self.assertEqual(len(invocations), 4)


if __name__ == "__main__":
    unittest.main()
