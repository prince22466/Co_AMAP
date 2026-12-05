"""Replay a staged native-verification notebook in the Colab evaluator environment."""

import argparse
import hashlib
import json
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path


ROOT = Path("/content/wsp")
SETUP_ONLY_CELLS = (1, 9)
WORKER_REPORT = "native_verification_quick20.json"


def load_cells(notebook, staging):
    body = notebook.read_bytes()
    receipt = json.loads(staging.read_bytes())
    if hashlib.sha256(body).hexdigest() != receipt["notebook_sha256"]:
        raise ValueError("Notebook does not match the staging receipt")
    cells = ["".join(cell["source"]) for cell in json.loads(body)["cells"]]
    if (
        len(cells) != 14
        or "WHEELHOUSE_DIR =" not in cells[1]
        or "sample_task = tasks[0]" not in cells[9]
        or "expected_ids = TASK_IDS" not in cells[13]
    ):
        raise ValueError("Unsupported native-verification notebook layout")
    return cells, receipt


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unexpected staged cell structure for {old!r}")
    return source.replace(old, new, 1)


def evaluation_code(cells, *, worker=False):
    for index, source in enumerate(cells):
        if index == 1:
            source = source.split("WHEELHOUSE_DIR =", 1)[0]
        elif index == 9:
            source = "\n".join(
                line for line in source.splitlines()
                if line.startswith(("from swegemma import graph", "GRAPH_DIR =", "EMBEDDINGS_DIR ="))
            )
        if worker and index == 8:
            source = replace_once(source, "WORKING_DIR = Path('/kaggle/working')", "WORKING_DIR = worker_output")
        if worker and index == 10:
            source = replace_once(source, "server_instance.start()", "attach_shared_server(server_instance)")
        if worker and index == 13:
            source = replace_once(
                source, "TASK_IDS = list(provenance) if stage_name in {'pilot', 'quick20'} else []",
                "TASK_IDS = [issue for issue in provenance if issue in worker_task_ids]",
            )
            source = replace_once(source, "    server_instance.stop()", "    pass  # The parent owns the server.")
        yield compile(source, f"<native-verification-cell-{index}>", "exec")


def mount(source, target):
    if not source.exists():
        raise FileNotFoundError(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.is_symlink() and not target.exists():
        target.symlink_to(source, target_is_directory=source.is_dir())
    if target.resolve() != source.resolve():
        raise ValueError(f"{target} points to a different input")


def check_quick20_snapshots(data_dir, provenance):
    if len(provenance) != 20:
        raise ValueError("The QUICK_20 receipt must contain 20 distinct task IDs")
    snapshots = data_dir / "snapshots"
    missing = [task_id for task_id in provenance if not (snapshots / f"{task_id}.tgz").is_file()]
    if missing:
        raise FileNotFoundError(f"Missing published snapshots: {', '.join(missing)}")


def run_cells(code, scope, indices):
    for index in indices:
        print(f"Running native-verification cell {index}", flush=True)
        exec(code[index], scope)


def run_worker(cells, args):
    plan = json.loads((args.output.parent / "worker_plan.json").read_bytes())
    task_ids = plan["assignments"][args.output.name]

    def attach_shared_server(server):
        if server.base_url != plan["server_url"]:
            raise ValueError("Worker is configured for a different model server")

    from IPython.display import display

    scope = {
        "__name__": "__main__",
        "display": display,
        "worker_output": args.output,
        "worker_task_ids": set(task_ids),
        "attach_shared_server": attach_shared_server,
        "pilot_root": Path(plan["pilot_root"]),
        "fixture_versions": plan["fixture_versions"],
        "portable_test_fixture_versions": plan["portable_test_fixture_versions"],
        "portable_test_fixture_site": Path(plan["portable_test_fixture_site"]),
    }
    run_cells(tuple(evaluation_code(cells, worker=True)), scope, (0, 1, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13))


def merge_worker_reports(root, receipt, assignments):
    task_ids = list(receipt["quick20_snapshots"])
    cases = {}
    reports = {}
    for name, assigned in assignments.items():
        path = root / name / WORKER_REPORT
        report = json.loads(path.read_bytes())
        if any(report.get(key) != receipt[key] for key in (
            "stage", "run_name", "adapter_sha256", "frozen_eval_cell_sha256", "frozen_export_cell_sha256",
        )) or report.get("pilot_snapshots") != receipt["quick20_snapshots"]:
            raise ValueError(f"{name} grading report does not match the staged run")
        arm = report["arms"]["issue_check"]
        rows = arm["cases"]
        resolved = [row["issue"] for row in rows if row["resolved"] is True]
        if (
            report["task_ids"] != assigned
            or [row["issue"] for row in rows] != assigned
            or any(type(row["resolved"]) is not bool for row in rows)
            or set(assigned) & cases.keys()
            or arm["attempted"] != len(rows)
            or arm["solved"] != len(resolved)
            or set(arm["resolved_ids"]) != set(resolved)
            or arm["instruction_sha256"] != receipt["candidate_instruction_sha256"]
        ):
            raise ValueError(f"{name} does not contain the expected independent grades")
        cases.update((row["issue"], row) for row in rows)
        reports[name] = str(path.relative_to(root))
    if cases.keys() != set(task_ids):
        raise ValueError("Workers did not grade the full frozen QUICK_20 cohort")
    ordered = [cases[issue] for issue in task_ids]
    return {
        "stage": "quick20", "run_name": receipt["run_name"], "task_ids": task_ids,
        "notebook_sha256": receipt["notebook_sha256"], "adapter_sha256": receipt["adapter_sha256"],
        "worker_reports": reports, "solved": sum(row["resolved"] for row in ordered),
        "attempted": len(ordered), "cases": ordered,
    }


def run_parallel(args, receipt, scope, root):
    ids = list(receipt["quick20_snapshots"])
    assignments = {f"worker-{i + 1}": ids[i::args.workers] for i in range(args.workers)}
    plan = {
        "assignments": assignments,
        "server_url": scope["server_instance"].base_url,
        "pilot_root": str(scope["pilot_root"]),
        "fixture_versions": scope["fixture_versions"],
        "portable_test_fixture_versions": scope["portable_test_fixture_versions"],
        "portable_test_fixture_site": str(scope["portable_test_fixture_site"]),
    }
    (root / "worker_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    processes = {}
    with ExitStack() as logs:
        try:
            for name in assignments:
                output = root / name
                output.mkdir()
                log = logs.enter_context((output / "worker.log").open("xb"))
                processes[name] = subprocess.Popen(
                    [sys.executable, "-u", str(Path(__file__).resolve()), str(args.notebook.resolve()),
                     str(args.staging.resolve()), "--output", str(output), "--worker"],
                    cwd=output, stdout=log, stderr=subprocess.STDOUT,
                )
            failures = [name for name, process in processes.items() if process.wait()]
        finally:
            for process in processes.values():
                if process.poll() is None:
                    process.terminate()
                    process.wait()
    if failures:
        raise RuntimeError(f"Evaluator workers failed. See worker logs for {', '.join(failures)}")
    result = merge_worker_reports(root, receipt, assignments)
    (root / "quick20_parallel_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"QUICK_20 result: {result['solved']}/{result['attempted']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("staging", type=Path)
    parser.add_argument("--payload", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--preflight", action="store_true", help="Verify notebook identity and compile its cells")
    args = parser.parse_args()
    cells, receipt = load_cells(args.notebook, args.staging)
    if args.worker:
        run_worker(cells, args)
        return
    if args.workers > 1 and receipt["stage"] != "quick20":
        parser.error("Parallel evaluation currently supports QUICK_20")
    inputs = ROOT / "input"
    working = args.output.resolve() if args.output else ROOT / "experiments" / receipt["run_name"]
    code = tuple(evaluation_code(cells))
    if args.preflight:
        if args.workers > 1:
            tuple(evaluation_code(cells, worker=True))
        print(json.dumps({"notebook_sha256": receipt["notebook_sha256"], "compiled_cells": len(code),
                          "colab_setup_cells": SETUP_ONLY_CELLS, "workers": args.workers, "output": str(working)}))
        return
    if args.payload is None:
        parser.error("--payload is required for evaluation")
    if hashlib.sha256(args.payload.read_bytes()).hexdigest() != receipt["payload_sha256"]:
        raise ValueError("Verification payload does not match the staging receipt")
    assets = json.loads((ROOT / "assets.json").read_bytes())
    mount(Path(assets["wheels"]), inputs / "datasets/metric/gemma-4-developer-agent-wheelhouse")
    mount(Path(assets["model"]), inputs / "models/google/gemma-4/other/gemma-4-e4b-it-qat-w4a16-ct/2")
    mount(args.payload.resolve(), inputs / "datasets/prince22466/g6-formal-verification-inputs/verification-inputs.bin")
    if not (inputs / "competitions/gemma-4-developer-agent/tasks.jsonl").is_file():
        raise FileNotFoundError("The pinned competition data has not been staged")
    if receipt["stage"] == "quick20":
        check_quick20_snapshots(inputs / "competitions/gemma-4-developer-agent", receipt["quick20_snapshots"])

    working.mkdir(parents=True, exist_ok=False)
    mount(inputs, Path("/kaggle/input"))
    if args.workers == 1:
        mount(working, Path("/kaggle/working"))
    from IPython.display import display

    scope = {"__name__": "__main__", "display": display}
    try:
        if args.workers == 1:
            run_cells(code, scope, range(len(code)))
        else:
            parent_code = list(code)
            working_source = replace_once(cells[8], "WORKING_DIR = Path('/kaggle/working')", "WORKING_DIR = output_root")
            parent_code[8] = compile(working_source, "<native-verification-parent-setup>", "exec")
            scope["output_root"] = working
            run_cells(parent_code, scope, range(11))
            run_parallel(args, receipt, scope, working)
    finally:
        if scope.get("server_instance") is not None:
            scope["server_instance"].stop()


if __name__ == "__main__":
    main()
