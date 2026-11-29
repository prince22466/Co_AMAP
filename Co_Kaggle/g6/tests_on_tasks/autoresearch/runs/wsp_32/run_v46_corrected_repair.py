"""Run or preflight the corrected one-L4 replay of the three pinned adapters."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import zipfile
from pathlib import Path

import provision_and_step2 as colab
from run_step3_and_step4 import run_remote_stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path,
                        default=Path(tempfile.gettempdir()) / "wsp32-v45-rollout-inputs.zip")
    parser.add_argument("--colab-python", type=Path, help="Use the installed Colab CLI Python entry point")
    parser.add_argument("--preflight", action="store_true")
    options = parser.parse_args()
    SESSION='wsp46'
    colab.SESSION=SESSION
    if options.colab_python:
        colab.CLI_PREFIX = (str(options.colab_python), "-B", "-c", "from colab_cli.cli import main; main()")
    os.environ['PYTHONIOENCODING']='utf-8'
    HERE=colab.HERE
    OUT=HERE/'evals/v46_corrected_repair'
    OUT.mkdir(exist_ok=True)
    pinned=HERE/'evals/v44_verified_repair'
    fit=json.loads((pinned/'summary.json').read_bytes())
    seed = options.inputs
    seed_sha='bf8c02634ed730c8662ee7a52ac3a975f0a40e3779a7f4ccc9363ac8f94f7347'
    sha=lambda b:hashlib.sha256(b).hexdigest()
    assert sha(seed.read_bytes())==seed_sha
    driver_sha=sha((HERE/'remote_v45_repair_rollouts.py').read_bytes())
    champion=colab.RESEARCH.parents[1]/'submission_nb/artifacts/submission_40.zip'
    with tempfile.TemporaryDirectory(prefix='wsp32-v46-run-') as directory:
        bundle=Path(directory)/'rollout.zip'
        with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED) as z, zipfile.ZipFile(champion) as base:
            z.write(seed,'rollout_inputs.zip')
            for name in ('adapter_model.safetensors','adapter_config.json'):
                raw=base.read(f'adapters/wsp_r1/{name}')
                if name.endswith('.safetensors'):
                    assert sha(raw)==fit['champion_sha256']
                z.writestr(f'arm_adapters/champion/{name}',raw)
                for arm in ('candidate','random'):
                    file=pinned/'adapters'/arm/name
                    if name.endswith('.safetensors'):
                        assert sha(file.read_bytes())==fit['adapter_sha256'][arm]
                    z.write(file,f'arm_adapters/{arm}/{name}')
            for name in ('prepare_colab.py','prepare_evaluator.py'):
                z.write(colab.WSP31/name,name)
            for name in ('remote_v45_repair_rollouts.py','remote_v31_dispatch_replays.py','build_v38_feedback_replays.py',
                         'build_v39_reread_replays.py','audit_replay_failure_evidence.py','event_funnel_analyzer.py',
                         'build_v21_disjoint_corpus.py','decision_cases_v2.py'):
                z.write(HERE/name,name)
        if options.preflight:
            with zipfile.ZipFile(bundle) as packed:
                if packed.testzip() is not None:
                    raise ValueError('Invalid outer rollout archive')
            print(json.dumps({'input_bundle_sha256': seed_sha, 'driver_sha256': driver_sha, 'bytes': bundle.stat().st_size}))
            return
        active=subprocess.check_output(colab.cli_command("sessions"),text=True,timeout=65)
        if 'No active sessions found' not in active:
            raise RuntimeError('Colab already has an active assignment')
        assigned=False
        try:
            start_env=dict(os.environ,COLAB_CLI_ASSIGN_RETRIES='1',COLAB_CLI_RETRY_BACKOFF='4',COLAB_CLI_REQUEST_TIMEOUT='32')
            subprocess.run(colab.cli_command("new", "-s", SESSION, "--gpu", "L4"), check=True,
                           env=start_env, timeout=110)
            assigned=True
            subprocess.run(colab.cli_command("upload", "-s", SESSION, str(bundle), "/content/v46_rollout.zip"),
                           check=True, timeout=160)
            bundle_sha=sha(bundle.read_bytes())
            print(colab.remote_exec(f"""
import hashlib,zipfile
from pathlib import Path
p=Path('/content/v46_rollout.zip')
assert hashlib.sha256(p.read_bytes()).hexdigest()=={bundle_sha!r}
root=Path('/content/wsp')
root.mkdir(exist_ok=True)
with zipfile.ZipFile(p) as z:
    z.extractall(root)
fixture=root/'rollout_inputs.zip'
assert hashlib.sha256(fixture.read_bytes()).hexdigest()=={seed_sha!r}
with zipfile.ZipFile(fixture) as z:
    z.extractall(root/'rollout_input')
""",timeout=32,attempts=4),flush=True)
            packages=('pytest==8.3.5','pytest-httpbin==2.1.0','httpbin==0.10.2','Flask==2.2.5','Werkzeug==2.3.8',
                      'flasgger==0.9.7.1','urllib3==2.3.0','requests==2.32.5','markdown-it-py==3.0.0','pygments==2.20.0')
            pip_args=['/content/wsp/eval_env/bin/python','-m','pip','install','--disable-pip-version-check',
                      '--target','/content/wsp/repair_deps',*packages]
            begin=("import runpy,subprocess; runpy.run_path('prepare_colab.py'); "
                   "env=runpy.run_path('prepare_evaluator.py')['proc']; "
                   f"pip=subprocess.run({pip_args!r},check=False); rc=env.wait(); raise SystemExit(pip.returncode or rc)")
            run_remote_stage('v46_bootstrap',f'python3 -u -c {subprocess.list2cmdline([begin])}',timeout_sec=1500,reuse_completed=True)
            report='/content/wsp/v46_corrected_repair.json'
            try:
                run_remote_stage('v46_corrected_repair','/content/wsp/eval_env/bin/python -u remote_v45_repair_rollouts.py '
                                 '--inputs /content/wsp/rollout_input --adapters /content/wsp/arm_adapters '
                                 f'--deps /content/wsp/repair_deps --output {report}',timeout_sec=2250,reuse_completed=True)
            finally:
                def download(remote, filename):
                    return subprocess.run(colab.cli_command("download", "-s", SESSION, remote, str(OUT / filename)),
                                          timeout=120,check=False).returncode
                if download(report,'summary.json'):
                    download(report.replace('.json','.partial.json'),'partial.json')
                    download('/content/wsp/v46_corrected_repair.log','stage.log')
        finally:
            if assigned:
                subprocess.run(colab.cli_command("stop", "-s", SESSION), check=True, timeout=155)
                subprocess.run(colab.cli_command("usage"), check=True, timeout=65)
    saved=json.loads((OUT/'summary.json').read_bytes())
    assert saved['source_fixture_sha256']==fit['fixture_sha256'] and saved['driver_sha256']==driver_sha
    assert saved['adapter_sha256']==({'champion':fit['champion_sha256']}|fit['adapter_sha256'])
    assert set(saved['results'])=={'champion','candidate','random'}
    assert all(len(a['controls'])==7 and len(a['episodes'])==2 for a in saved['results'].values())
    print('Verified all six V46 repair attempts and 21 native controls.',flush=True)


if __name__ == "__main__":
    main()
