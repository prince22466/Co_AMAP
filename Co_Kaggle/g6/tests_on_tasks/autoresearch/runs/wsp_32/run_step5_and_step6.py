"""Step 5 & Step 6: Holdout screen, QUICK_15 benchmark, clean archive packaging, and QUICK_30 confirmation."""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import provision_and_step2 as colab
from provision_and_step2 import HERE, RESEARCH, SESSION
from run_evaluator_v2 import HOLDOUT
from run_step3_and_step4 import run_remote_stage

# Tasks solved in both pinned Colab champion repeats.
CHAMPION_SOLVES = {"requests_7315", "rich_4077", "rich_3882", "rich_3905", "rich_3454"}
ALLOWED_ARCHIVE_FILES = frozenset({
    "agent.yaml",
    "eval_config.yaml",
    "instruction.md",
    "adapters/wsp_r1/adapter_config.json",
    "adapters/wsp_r1/adapter_model.safetensors",
})

QUICK_15_IDX = [24, 14, 17, 19, 21, 22, 66, 67, 72, 75, 107, 113, 71, 106, 117]
QUICK_30_EXTRA_IDX = [16, 13, 95, 68, 69, 74, 100, 108, 109, 114, 115, 118, 119, 98, 127]


def get_task_ids(indices: list[int]) -> list[str]:
    tasks_path = RESEARCH.parents[1] / "competition_material/competition_data/tasks.jsonl"
    tasks = [json.loads(l) for l in tasks_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [tasks[i]["instance_id"] for i in indices]


def package_verified_submission(adapter_dir: Path, output_zip: Path, *, expected_sha: str | None = None) -> dict:
    """Package and verify the frozen agent and evaluated adapter without overwriting an archive."""
    champ_zip = RESEARCH.parents[1] / "submission_nb/artifacts/submission_40.zip"
    with zipfile.ZipFile(champ_zip) as champion:
        payload = {name: champion.read(name) for name in ("agent.yaml", "eval_config.yaml", "instruction.md")}
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        payload[f"adapters/wsp_r1/{name}"] = (adapter_dir / name).read_bytes()
    ad_sha = hashlib.sha256(payload["adapters/wsp_r1/adapter_model.safetensors"]).hexdigest()
    if expected_sha is not None and ad_sha != expected_sha:
        raise ValueError(f"Downloaded adapter SHA {ad_sha} differs from evaluated SHA {expected_sha}")

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_zip.parent) as tmp:
        pending = Path(tmp) / output_zip.name
        with zipfile.ZipFile(pending, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
            for name, data in payload.items():
                zipped.writestr(name, data)
        try:
            os.link(pending, output_zip)
        except FileExistsError:
            pass

    with zipfile.ZipFile(output_zip) as zipped:
        names = zipped.namelist()
        if len(names) != len(ALLOWED_ARCHIVE_FILES) or set(names) != ALLOWED_ARCHIVE_FILES:
            raise ValueError(f"Unexpected archive contents in {output_zip}")
        if any(zipped.read(name) != data for name, data in payload.items()):
            raise ValueError(f"Archive contents differ from the evaluated submission in {output_zip}")
    return {
        "zip_path": str(output_zip),
        "zip_bytes": output_zip.stat().st_size,
        "zip_sha256": hashlib.sha256(output_zip.read_bytes()).hexdigest(),
        "adapter_sha256": ad_sha,
    }


def verify_evaluation(out_local: Path, run_name: str, expected_sha: str, expected_ids: list[str]) -> dict:
    metrics = json.loads((out_local / "neon_metrics.json").read_text(encoding="utf-8"))
    if metrics["adapter_sha256"] != expected_sha or metrics["enable_lora"] is not True:
        raise ValueError(f"Evaluation {run_name} did not use adapter {expected_sha}")
    resolved = metrics["resolved_ids"]
    failures = [
        json.loads(line)
        for line in (out_local / "neon_failures.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    attempted = resolved + [row["instance_id"] for row in failures]
    if (
        metrics["iter_id"] != run_name
        or metrics["split"] != len(expected_ids)
        or metrics["attempted"] != len(expected_ids)
        or metrics["solved"] != len(resolved)
        or len(attempted) != len(expected_ids)
        or set(attempted) != set(expected_ids)
        or any(row["resolved"] for row in failures)
    ):
        raise ValueError(f"Inconsistent evaluation cohort or result counts for {run_name}")
    return metrics


def verify_target(evaluations: Path, kept: Path, first: str, repeat: str, quick30: str, adapter_sha: str) -> dict:
    """Confirm the frozen evaluations and the original archived winning submission."""
    names = (first, repeat, quick30)
    if len(set(names)) != len(names) or any(not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]*", n) for n in names):
        raise ValueError("Expected three distinct evaluation run names")
    if not re.fullmatch(r"[0-9a-f]{64}", adapter_sha):
        raise ValueError("Expected the full adapter SHA-256")
    ids15 = get_task_ids(QUICK_15_IDX)
    extra_ids = get_task_ids(QUICK_30_EXTRA_IDX)
    initial = verify_evaluation(evaluations / first, first, adapter_sha, ids15)
    repeated = verify_evaluation(evaluations / repeat, repeat, adapter_sha, ids15)
    common = set(initial["resolved_ids"]) & set(repeated["resolved_ids"])
    if len(common) < 7:
        raise ValueError(f"Only {len(common)} QUICK_15 passes were reproduced by both runs")
    confirmation = verify_evaluation(evaluations / quick30, quick30, adapter_sha, ids15 + extra_ids)
    archive_path = kept / f"submission_wsp_{first}_{initial['solved']}of15_{adapter_sha[:12]}.zip"
    champion_path = RESEARCH.parents[1] / "submission_nb/artifacts/submission_40.zip"
    with zipfile.ZipFile(archive_path) as archive, zipfile.ZipFile(champion_path) as champion:
        members = archive.namelist()
        if len(members) != len(ALLOWED_ARCHIVE_FILES) or set(members) != ALLOWED_ARCHIVE_FILES:
            raise ValueError("Kept submission contains unexpected entries")
        if any(archive.read(n) != champion.read(n) for n in ("agent.yaml", "eval_config.yaml", "instruction.md")):
            raise ValueError("Kept submission differs from the frozen agent")
        weights = archive.read("adapters/wsp_r1/adapter_model.safetensors")
        if hashlib.sha256(weights).hexdigest() != adapter_sha:
            raise ValueError("Kept submission contains different adapter weights")
        rank = json.loads(archive.read("adapters/wsp_r1/adapter_config.json"))["r"]
        if any(run["rank"] != rank for run in (initial, repeated, confirmation)):
            raise ValueError("Evaluation rank differs from the kept submission")
    confirmation_ids = set(confirmation["resolved_ids"])
    return {"adapter_sha256": adapter_sha, "original_quick15": initial["solved"],
            "repeat_quick15": repeated["solved"], "reproduced_quick15_ids": sorted(common),
            "quick30": confirmation["solved"], "quick30_original_ids": sorted(confirmation_ids & set(ids15)),
            "quick30_additional_ids": sorted(confirmation_ids & set(extra_ids)),
            "kept_zip": str(archive_path), "kept_zip_sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest()}


def eval_on_split(split: str, run_name: str, remote_adapter_dir: str | None, expected_sha: str, timeout_sec: int) -> dict:
    py_eval = "/content/wsp/eval_env/bin/python"
    ad_arg = f"--adapter {remote_adapter_dir}" if remote_adapter_dir else ""
    run_remote_stage(
        f"eval_{run_name}",
        f"{py_eval} -u /content/wsp/run_evaluator_v2.py --split {split} {ad_arg} --sha {expected_sha} --name {run_name}",
        timeout_sec=timeout_sec,
        reuse_completed=True,
    )
    out_local = HERE / "evals" / run_name
    out_local.mkdir(parents=True, exist_ok=True)
    for fn in ("neon_metrics.json", "neon_failures.jsonl"):
        subprocess.run(colab.cli_command("download", "-s", colab.SESSION,
                                         f"/content/wsp/experiments/{run_name}/{fn}", str(out_local / fn)), check=True)
    if split == "holdout":
        expected_ids = HOLDOUT
    else:
        indices = QUICK_15_IDX if split == "15" else QUICK_15_IDX + QUICK_30_EXTRA_IDX
        expected_ids = get_task_ids(indices)
    return verify_evaluation(out_local, run_name, expected_sha, expected_ids)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("holdout", "quick15", "quick30", "verify-target"), required=True)
    p.add_argument("--run-name", required=True)
    p.add_argument("--remote-adapter", default=None, help="Remote adapter directory on /content/wsp, or omit for champion")
    p.add_argument("--repeat-run", help="Second QUICK_15 run for target verification")
    p.add_argument("--quick30-run", help="QUICK_30 run for target verification")
    p.add_argument("--session", default=SESSION, help="Existing Colab session for the frozen evaluator")
    p.add_argument("--colab-python", type=Path, help="Use the installed Colab CLI Python entry point")
    p.add_argument("--sha", required=True)
    args = p.parse_args()
    colab.SESSION = args.session
    staging_transport = []
    if args.colab_python:
        colab.CLI_PREFIX = (str(args.colab_python), "-B", "-c", "from colab_cli.cli import main; main()")
        staging_transport = ["--colab-python", str(args.colab_python)]

    if args.mode == "verify-target":
        if not args.repeat_run or not args.quick30_run:
            p.error("--mode verify-target requires --repeat-run and --quick30-run")
        result = verify_target(HERE / "evals", RESEARCH / "kept_submissions",
                               args.run_name, args.repeat_run, args.quick30_run, args.sha)
        print(json.dumps(result, indent=2), flush=True)
    elif args.mode == "holdout":
        m = eval_on_split("holdout", args.run_name, args.remote_adapter, args.sha, timeout_sec=1800)
        print("HOLDOUT METRICS:", json.dumps(m, indent=2), flush=True)
    elif args.mode == "quick15":
        q15_ids = get_task_ids(QUICK_15_IDX)
        subprocess.run([sys.executable, str(HERE / "stage_public_data_v2.py"), args.session, *q15_ids, *staging_transport],
                       check=True)
        m = eval_on_split("15", args.run_name, args.remote_adapter, args.sha, timeout_sec=4500)
        resolved = set(m["resolved_ids"])
        retained = sorted(CHAMPION_SOLVES & resolved)
        lost = sorted(CHAMPION_SOLVES - resolved)
        gained = sorted(resolved - CHAMPION_SOLVES)
        m["retained_champion_solves"] = retained
        m["lost_champion_solves"] = lost
        m["newly_solved"] = gained
        print("QUICK_15 METRICS:", json.dumps(m, indent=2), flush=True)
        if m["solved"] >= 7:
            remote_adapter = f"/content/wsp/experiments/{args.run_name}/input/adapters/wsp_r1"
            local_ad = HERE / "evals" / args.run_name / "adapter"
            local_ad.mkdir(parents=True, exist_ok=True)
            for fn in ("adapter_config.json", "adapter_model.safetensors"):
                subprocess.run(colab.cli_command("download", "-s", colab.SESSION, f"{remote_adapter}/{fn}",
                                                 str(local_ad / fn)), check=True)
            kept_zip = RESEARCH / "kept_submissions" / f"submission_wsp_{args.run_name}_{m['solved']}of15_{args.sha[:12]}.zip"
            pkg = package_verified_submission(local_ad, kept_zip, expected_sha=args.sha)
            print("ARCHIVED WINNING SUBMISSION:", json.dumps(pkg, indent=2), flush=True)
    elif args.mode == "quick30":
        q30_ids = get_task_ids(QUICK_15_IDX + QUICK_30_EXTRA_IDX)
        subprocess.run([sys.executable, str(HERE / "stage_public_data_v2.py"), args.session, *q30_ids, *staging_transport],
                       check=True)
        m = eval_on_split("30", args.run_name, args.remote_adapter, args.sha, timeout_sec=9000)
        q15_set = set(get_task_ids(QUICK_15_IDX))
        extra_set = set(get_task_ids(QUICK_30_EXTRA_IDX))
        res_set = set(m["resolved_ids"])
        m["original_15_solved"] = len(res_set & q15_set)
        m["original_15_ids"] = sorted(res_set & q15_set)
        m["additional_15_solved"] = len(res_set & extra_set)
        m["additional_15_ids"] = sorted(res_set & extra_set)
        (HERE / "evals" / args.run_name / "neon_metrics_split_report.json").write_text(json.dumps(m, indent=2))
        print("QUICK_30 SPLIT REPORT:", json.dumps(m, indent=2), flush=True)


if __name__ == "__main__":
    main()
