"""Re-audit the immutable completed panel and its reported summary, without a new rollout."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
V70 = BENCH.parents[0]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify():
    manifest = read(HERE / "manifest.json")["files"]
    for name, metadata in manifest.items():
        p = HERE / name
        require(p.resolve().is_relative_to(HERE), f"invalid evidence path: {name}")
        require(p.stat().st_size == metadata["bytes"] and sha(p) == metadata["sha256"],
                f"wrong evidence hash: {name}")
    complete = read(HERE / "complete.json")
    freeze = read(BENCH / "execution_freeze.json")
    queue = read(HERE / "queue_plan.json")
    lane = read(HERE / "lane_extension_plan.json")
    last = read(HERE / "last_lane_schedule.json")
    require(complete["frozen"] == freeze["v70_sha256"] ==
            "1a63ce295a4a9a41f2880a28674c20954d375a831700ab4d4e6b9f0d060313ce",
            "model hash differs from frozen V70")
    require(sha(HERE / "comparison.json") == complete["comparison_sha256"],
            "comparison digest mismatch")
    require(sha(V70 / "freeze.json") == freeze["publication_freeze_sha256"],
            "publication freeze digest mismatch")
    require(queue["frozen"] == freeze and
            sha(BENCH / "execution_freeze.json") == lane["freeze_sha256"] == last["freeze_sha256"],
            "execution freeze digest mismatch")
    require(sha(HERE / "queue_plan.json") == lane["initial_queue_plan_sha256"] == last["queue_sha256"]
            and sha(HERE / "lane_extension_plan.json") == last["previous_lane_plan_sha256"],
            "queue plan mismatch")
    require(sha(BENCH / "panel.json") == freeze["panel_sha256"] and
            sha(BENCH / "environment.json") == freeze["environment_sha256"],
            "panel or environment hash differs")
    for path, digest in queue["bench_and_queue_sources"].items():
        require(sha(BENCH / path) == digest == lane["source_hashes_unchanged"][path],
                f"runner hash changed: {path}")
    require(sha(BENCH / "expand_locked_queue.py") == lane["supplemental_scheduler_sha256"]
            and sha(BENCH / "release_final_lane.py") == last["runner_sha256"],
            "scheduler hash changed")
    files = [HERE / p for p in complete["actual_completions"]]
    require(len(files) == 8 and len(set(files)) == 8, "eight completed receipts required")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        compared = folder / "comparison.json"
        subprocess.run([sys.executable, str(BENCH / "compare.py"), "--phase", "holdout",
                        "--out", str(compared), *map(str, files)], check=True)
        require(compared.read_bytes() == (HERE / "comparison.json").read_bytes(),
                "recomputed locked comparison differs")
        for i in range(1, 5):
            out = folder / f"case{i}-terminal.json"
            case = HERE / f"case{i}"
            subprocess.run([sys.executable, str(BENCH / "pair_terminal.py"), str(case / "v68/receipt.json"),
                            str(case / "v70/receipt.json"), "--out", str(out)], check=True)
            for v in (67, 68):
                require(out.read_bytes() == (case / f"terminal-vs{v}.json").read_bytes(),
                        f"terminal comparison case{i} vs V{v} differs")
        report = folder / "final_readout.json"
        subprocess.run([sys.executable, str(BENCH / "final_readout.py"), str(HERE),
                        "--out", str(report)], check=True)
        require(report.read_bytes() == (HERE / "final_readout.json").read_bytes(),
                "recomputed final readout differs")
    readout = read(HERE / "final_readout.json")
    require(not readout["promotion_passed"], "frozen promotion decision differs")
    return {"all_manifest_hashes_match": True, "manifest_entries": len(manifest),
            "queue_panel_environment_and_source_hashes_match": True,
            "model_sha256": freeze["v70_sha256"],
            "comparison_sha256": complete["comparison_sha256"],
            "comparison_bytes_match": True,
            "trace_audits_verified": readout["independent_trace_audits"],
            "terminal_comparisons_bytes_match": 8,
            "final_readout_bytes_match": True,
            "promotion_passed": False, "relative_loss_reductions": readout["relative_loss_reductions"]}


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, sort_keys=True))
