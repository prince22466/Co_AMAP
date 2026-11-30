"""Run the V48 weight edit and, if it improves the held-out probe, its native comparison."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import zipfile
from pathlib import Path

import provision_and_step2 as colab
from remote_v31_dispatch_replays import CHAMPION_SHA
from run_step3_and_step4 import run_remote_stage


HERE = colab.HERE
OUT = HERE / "evals/v48_repair"
NATIVE_OUT = HERE / "evals/v49_native_validation"
SESSION = "wsp48"
CORPUS_SHA = "ba11721fb0dcc46236cd03dbf712e8046e59597c0113b52531d9ecb042e4f9c7"
SEMANTIC_SHA = "a7c450491aef4d0b89aaa0fb8da7ce2eb351b433b669c52cc9bfbae6a4977072"
ROLLOUT_SHA = "d0c30e4de95b8ec83781a46943590aaea87614a2de718deecfe8ed7a1cf4cf24"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def pack(destination, rollout, reuse_fit=False, native_only=False):
    corpus = OUT / ("semantic_rescreen.json.gz" if reuse_fit else "edit_contrasts.json.gz")
    expected = SEMANTIC_SHA if reuse_fit else CORPUS_SHA
    champion = colab.RESEARCH.parents[1] / "submission_nb/artifacts/submission_40.zip"
    if digest(rollout.read_bytes()) != ROLLOUT_SHA or (not native_only and digest(corpus.read_bytes()) != expected):
        raise ValueError("V48 inputs differ from the verified development data")
    with zipfile.ZipFile(champion) as source:
        weights = source.read("adapters/wsp_r1/adapter_model.safetensors")
        if digest(weights) != CHAMPION_SHA:
            raise ValueError("V48 requires the unchanged champion weights")
    modules = ("remote_v48_edit_adapter.py", "remote_v44_repair_adapter.py", "remote_v45_repair_rollouts.py",
               "remote_v31_measured_repair.py", "remote_v31_dispatch_replays.py", "harvest_and_rank_v2.py",
               "decision_cases_v2.py", "build_v21_disjoint_corpus.py", "build_v38_feedback_replays.py",
               "build_v39_reread_replays.py", "audit_replay_failure_evidence.py", "event_funnel_analyzer.py")
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name in modules:
            bundle.write(HERE / name, name)
        for name in ("prepare_colab.py", "prepare_evaluator.py"):
            bundle.write(colab.WSP31 / name, name)
        if not native_only:
            bundle.write(corpus, "edit_contrasts.json.gz")
        for file, name in ((rollout, "rollout_inputs.zip"),
                           (champion, "champion.zip"), (colab.RESEARCH / "recipe.py", "recipe.py")):
            bundle.write(file, name)
        if reuse_fit or native_only:
            saved = NATIVE_OUT if native_only else OUT
            report = saved / ("preflight.json" if native_only else "fitting_summary.json")
            prior = json.loads(report.read_bytes())
            if (prior["adapter_sha256"]["champion"] != CHAMPION_SHA
                    or (not native_only and prior["corpus_sha256"] != CORPUS_SHA)):
                raise ValueError("Expected pinned champion and comparison inputs")
            if native_only and prior["adapter_sha256"] != json.loads((saved / "adapter_manifest.json").read_bytes()):
                raise ValueError("The V49 manifest differs from the validated adapters")
            bundle.write(report, "v48_fit/summary.json" if native_only else "v48_fit/initial_summary.json")
            for arm in ("candidate", "random"):
                folder = saved / "adapters" / arm
                weights = folder / "adapter_model.safetensors"
                if digest(weights.read_bytes()) != prior["adapter_sha256"][arm]:
                    raise ValueError(f"Saved {arm} weights differ from the original fit")
                for name in ("adapter_model.safetensors", "adapter_config.json"):
                    bundle.write(folder / name, f"v48_fit/adapters/{arm}/{name}")
    with zipfile.ZipFile(destination) as bundle:
        if bundle.testzip() is not None:
            raise ValueError("V48 bundle contains a damaged member")


def transfer(verb, source, destination):
    subprocess.run(colab.cli_command(verb, "-s", colab.SESSION, str(source), str(destination)),
                   check=True, timeout=150)


def execute(bundle, reuse_fit=False, native_only=False):
    colab.SESSION = "wsp49" if native_only else SESSION
    os.environ["PYTHONIOENCODING"] = "utf-8"
    active = subprocess.check_output(colab.cli_command("sessions"), text=True, timeout=65)
    if "No active sessions found" not in active:
        raise RuntimeError("Colab already has an active assignment")
    env = dict(os.environ, COLAB_CLI_ASSIGN_RETRIES="1", COLAB_CLI_RETRY_BACKOFF="4",
               COLAB_CLI_REQUEST_TIMEOUT="32")
    subprocess.run(colab.cli_command("new", "-s", colab.SESSION, "--gpu", "L4"), check=True, env=env, timeout=115)
    try:
        transfer("upload", bundle, "/content/v48_bundle.zip")
        colab.remote_exec(f"""
from pathlib import Path
import hashlib,zipfile
file=Path('/content/v48_bundle.zip')
assert hashlib.sha256(file.read_bytes()).hexdigest()=={digest(bundle.read_bytes())!r}
root=Path('/content/wsp')
root.mkdir(exist_ok=True)
with zipfile.ZipFile(file) as z:
    z.extractall(root)
""", timeout=35, attempts=4)
        run_remote_stage("v48_model", "python3 -u prepare_colab.py", timeout_sec=1400, reuse_completed=True)
        if native_only:
            native_replay(json.loads((NATIVE_OUT / "preflight.json").read_bytes()), NATIVE_OUT)
            return
        fit = "/content/wsp/v48_fit"
        expected = SEMANTIC_SHA if reuse_fit else CORPUS_SHA
        saved = f" --saved-fit {fit}" if reuse_fit else ""
        name = "rescreening_summary.json" if reuse_fit else "fitting_summary.json"
        try:
            run_remote_stage("v48_fit", f"python3 -u remote_v48_edit_adapter.py --corpus edit_contrasts.json.gz "
                             f"--sha {expected} --output {fit}/summary.json{saved}", timeout_sec=1100, reuse_completed=True)
        except (RuntimeError, TimeoutError):
            log = "rescreening_stage.log" if reuse_fit else "fitting_stage.log"
            transfer("download", "/content/wsp/v48_fit.log", OUT / log)
            raise
        transfer("download", f"{fit}/summary.json", OUT / name)
        report = json.loads((OUT / name).read_bytes())
        if report["corpus_sha256"] != expected or report["adapter_sha256"]["champion"] != CHAMPION_SHA:
            raise ValueError("The fitting result does not match the pinned inputs")
        for arm in ("candidate", "random"):
            folder = OUT / "adapters" / arm
            if not reuse_fit:
                folder.mkdir(parents=True, exist_ok=True)
                for name in ("adapter_model.safetensors", "adapter_config.json"):
                    transfer("download", f"{fit}/adapters/{arm}/{name}", folder / name)
            if digest((folder / "adapter_model.safetensors").read_bytes()) != report["adapter_sha256"][arm]:
                raise ValueError(f"The saved {arm} adapter differs from the fit report")
        if not report["promotion"]["continue_to_native_replay"]:
            return
        native_replay(report)
    finally:
        subprocess.run(colab.cli_command("stop", "-s", colab.SESSION), check=True, timeout=155)
        subprocess.run(colab.cli_command("usage"), check=True, timeout=65)


def native_replay(fitting_report, output=OUT):
    colab.remote_exec(f"""
from pathlib import Path
import hashlib,json,zipfile
root=Path('/content/wsp')
rollout=root/'rollout_inputs.zip'
assert hashlib.sha256(rollout.read_bytes()).hexdigest()=={ROLLOUT_SHA!r}
with zipfile.ZipFile(rollout) as z:
    z.extractall(root/'rollout_input')
fit=root/'v48_fit'
(fit/'adapter_manifest.json').write_text(json.dumps(json.loads((fit/'summary.json').read_bytes())['adapter_sha256']))
champion=fit/'adapters/champion'
champion.mkdir(exist_ok=True)
with zipfile.ZipFile(root/'champion.zip') as z:
    for name in ('adapter_model.safetensors', 'adapter_config.json'):
        (champion/name).write_bytes(z.read('adapters/wsp_r1/'+name))
""", timeout=35, attempts=4)
    setup = ('python3 -u -c "import runpy; raise SystemExit(runpy.run_path(\'prepare_evaluator.py\')[\'proc\'].wait())"')
    setup += (" && /content/wsp/eval_env/bin/python -m pip install --disable-pip-version-check --target "
              "/content/wsp/repair_deps pytest==8.3.5 markdown-it-py==3.0.0 pygments==2.20.0")
    run_remote_stage("v48_native_setup", setup, timeout_sec=1500, reuse_completed=True)
    result = "/content/wsp/v48_fit/rollouts.json"
    try:
        run_remote_stage("v48_native", "/content/wsp/eval_env/bin/python -u remote_v45_repair_rollouts.py "
                         "--inputs rollout_input --adapters v48_fit/adapters --adapter-manifest v48_fit/adapter_manifest.json "
                         f"--deps /content/wsp/repair_deps --output {result}", timeout_sec=2250, reuse_completed=True)
    except (RuntimeError, TimeoutError):
        for source, name in ((result.replace(".json", ".partial.json"), "native_partial.json"),
                             ("/content/wsp/v48_native.log", "native_stage.log")):
            subprocess.run(colab.cli_command("download", "-s", colab.SESSION, source, str(output / name)), timeout=150)
        raise
    destination = output / "native_summary.json"
    transfer("download", result, destination)
    report = json.loads(destination.read_bytes())
    fixture = json.loads((OUT / "fixture_validation.json").read_bytes())
    if (report["adapter_sha256"] != fitting_report["adapter_sha256"]
            or report["source_fixture_sha256"] != fixture["style_proof_sha256"]
            or report["driver_sha256"] != digest((HERE / "remote_v45_repair_rollouts.py").read_bytes())
            or report["results"].keys() != fitting_report["adapter_sha256"].keys()
            or any(len(row["episodes"]) != 2 or len(row["controls"]) != 7 for row in report["results"].values())):
        raise ValueError("The native result does not cover the pinned adapters and held-out fixtures")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout", type=Path, default=Path(tempfile.gettempdir()) / "wsp32-v48-repair-inputs.zip")
    parser.add_argument("--colab-python", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reuse-fit", action="store_true", help="Check the original weights using the verified repair alternatives")
    mode.add_argument("--native-only", action="store_true", help="Run the pinned V49 adapters on both held-out Rich cases")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.colab_python:
        colab.CLI_PREFIX = (str(args.colab_python), "-B", "-c", "from colab_cli.cli import main; main()")
    with tempfile.TemporaryDirectory(prefix="wsp32-v48-run-") as directory:
        bundle = Path(directory) / "v48_bundle.zip"
        pack(bundle, args.rollout, args.reuse_fit, args.native_only)
        if args.preflight:
            print(json.dumps({"bundle_bytes": bundle.stat().st_size,
                              "corpus_sha256": None if args.native_only else SEMANTIC_SHA if args.reuse_fit else CORPUS_SHA,
                              "rollout_sha256": ROLLOUT_SHA}))
        else:
            execute(bundle, args.reuse_fit, args.native_only)


if __name__ == "__main__":
    main()
