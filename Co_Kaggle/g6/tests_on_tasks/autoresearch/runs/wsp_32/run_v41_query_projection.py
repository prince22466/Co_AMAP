"""Run the pinned V41 query-adapter screen on one Colab L4 and collect its artifacts."""

import hashlib
import json
import os
import subprocess
import tempfile
import zipfile
from pathlib import Path

import provision_and_step2 as colab
from run_step3_and_step4 import run_remote_stage


SESSION = "wsp41"
DEST = colab.HERE / "evals/v41_query_projection"
FIXTURE_SHA = "fb9f29efb219a2f28b3e3eb7a3a4d6fc5ebbbe887609e868a52ef8f8e9ade469"
CHAMPION_SHA = "8a018d2df7d8bc367925533ce0488ee1bbadeecd7ac813fdd3a97d5b9d3c9815"
WEIGHTS_NAME = "adapter_model.safetensors"
ARMS = ("candidate", "random")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def bundle(path):
    champion = colab.RESEARCH.parents[1] / "submission_nb/artifacts/submission_40.zip"
    with zipfile.ZipFile(champion) as archive:
        if sha(archive.read(f"adapters/wsp_r1/{WEIGHTS_NAME}")) != CHAMPION_SHA:
            raise ValueError("Expected the archived champion adapter")
    fixture = DEST / "fixtures.json.gz"
    if sha(fixture.read_bytes()) != FIXTURE_SHA:
        raise ValueError("Expected the pinned development fixture")
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(champion, "champion.zip")
        archive.write(fixture, "v41_fixtures.json.gz")
        archive.write(colab.RESEARCH / "recipe.py", "recipe.py")
        archive.write(colab.WSP31 / "prepare_colab.py", "prepare_colab.py")
        for name in ("decision_cases_v2.py", "harvest_and_rank_v2.py", "build_v21_disjoint_corpus.py",
                     "event_funnel_analyzer.py", "remote_v31_dispatch_replays.py", "remote_v31_measured_repair.py",
                     "remote_v40_source_attention.py", "remote_v41_query_projection.py"):
            archive.write(colab.HERE / name, name)


def download(remote, local):
    local.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([colab.CLI, "download", "-s", SESSION, remote, str(local)], check=True, timeout=130)


def collect(remote):
    download(remote, DEST / "summary.json")
    report = json.loads((DEST / "summary.json").read_bytes())
    if (report["fixture_sha256"] != FIXTURE_SHA or report["champion_sha256"] != CHAMPION_SHA
            or report["rank"] != 1 or len(report["results"]) != 6):
        raise ValueError("Unexpected V41 summary")
    for arm in ARMS:
        directory = DEST / "adapters" / arm
        for name in ("adapter_config.json", WEIGHTS_NAME):
            download(f"/content/wsp/v41_adapters/{arm}/{name}", directory / name)
        if sha((directory / WEIGHTS_NAME).read_bytes()) != report["adapter_sha256"][arm]:
            raise ValueError(f"Programmed adapter hash did not match the {arm} report")
    print(json.dumps(report["heldout_gate"]), flush=True)


def run(path):
    colab.SESSION = SESSION
    os.environ["PYTHONIOENCODING"] = "utf-8"
    active = subprocess.check_output([colab.CLI, "sessions"], text=True, timeout=65)
    if "No active sessions found" not in active:
        raise RuntimeError("Colab already has an active assignment")
    started = False
    try:
        # A later scheduler attempt can resume after a capacity error without allocating around a live job.
        assignment_env = dict(os.environ, COLAB_CLI_ASSIGN_RETRIES="1", COLAB_CLI_RETRY_BACKOFF="4",
                              COLAB_CLI_REQUEST_TIMEOUT="32")
        subprocess.run([colab.CLI, "new", "-s", SESSION, "--gpu", "L4"],
                       check=True, env=assignment_env, timeout=110)
        started = True
        subprocess.run([colab.CLI, "upload", "-s", SESSION, str(path), "/content/v41_query.zip"],
                       check=True, timeout=150)
        print(colab.remote_exec(f"""
import hashlib
import zipfile
from pathlib import Path
p = Path('/content/v41_query.zip')
assert hashlib.sha256(p.read_bytes()).hexdigest() == {sha(path.read_bytes())!r}
root = Path('/content/wsp')
root.mkdir(exist_ok=True)
with zipfile.ZipFile(p) as archive:
    archive.extractall(root)
""", timeout=32, attempts=3), flush=True)
        run_remote_stage("v41_query_bootstrap", "python3 -u prepare_colab.py", timeout_sec=800,
                         reuse_completed=True)
        report = "/content/wsp/v41_query_projection.json"
        run_remote_stage("v41_query_projection", "python3 -u remote_v41_query_projection.py "
                         f"--fixtures v41_fixtures.json.gz --sha {FIXTURE_SHA} --output {report}",
                         timeout_sec=1100, reuse_completed=True)
        collect(report)
    finally:
        if started:
            subprocess.run([colab.CLI, "stop", "-s", SESSION], check=True, timeout=150)
            subprocess.run([colab.CLI, "usage"], check=True, timeout=65)


def main():
    with tempfile.TemporaryDirectory(prefix="wsp32-v41-query-") as scratch:
        path = Path(scratch) / "query.zip"
        bundle(path)
        run(path)


if __name__ == "__main__":
    main()
