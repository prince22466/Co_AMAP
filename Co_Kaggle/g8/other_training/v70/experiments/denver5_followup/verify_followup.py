"""Reproduce the exact historical correction notebooks and diagnostic reports offline."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
V70 = HERE.parents[1]
DENVER = V70 / "benchmark/locked_panel_v1/case1"
HOLD = V70 / "experiments/tank_hold/tank_hold.py"
PINS = {
    "service_equivalence": "d2dad1764bbc6a51b06e0da5f0d8b41591180698fccd805c3f79e2fb309c2008",
    "strict_precharge": "8acf2b769652a2182de2dcb80fb74941d70a494bd943514b649614754142972e",
    "rejoin": "69eee3aa33b3dd4d8e6f08dd969985b120d6deae8614c63235abf5442d9ac7d1",
}


def digest(b):
    return hashlib.sha256(b).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def relative(name):
    p = PurePosixPath(name)
    require(not p.is_absolute() and ".." not in p.parts, f"invalid relative path {name}")
    return p


def check_data(data, meta, name):
    require(len(data) == meta["bytes"] and digest(data) == meta["sha256"],
            f"content hash/length differs: {name}")


def join_parts(base, parts, expected_sha, expected_bytes):
    chunks = []
    for part in parts:
        data = (base / str(relative(part["path"]))).read_bytes()
        check_data(data, part, part["path"])
        chunks.append(data)
    blob = b"".join(chunks)
    require(digest(blob) == expected_sha and len(blob) == expected_bytes,
            "reassembled archive digest/length differs")
    return blob


def extract_packages(w):
    packages = read(HERE / "manifest.json")["packages"]
    for lane, pkg in packages.items():
        dest = w / str(relative(lane))
        data = join_parts(HERE, pkg["parts"], pkg["archive_sha256"], pkg["archive_bytes"])
        seen = set()
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
            for m in tar:
                p = relative(m.name)
                if pkg["strip_first_path_component"]:
                    require(p.parts[0] == "handoff", "unexpected archived package prefix")
                    p = PurePosixPath(*p.parts[1:])
                if m.isdir():
                    continue
                name = str(p)
                require(m.isfile() and name in pkg["files"] and name not in seen,
                        f"unlisted, duplicate or unsafe archived file: {lane}/{name}")
                raw = tar.extractfile(m).read()
                check_data(raw, pkg["files"][name], name)
                target = dest / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(raw)
                if name in pkg["visible_files"]:
                    require((HERE / lane / name).read_bytes() == raw, f"visible file differs: {lane}/{name}")
                seen.add(name)
        require(seen == set(pkg["files"]), f"incomplete archive: {lane}")
    return packages


def extract_prior(base, manifest_name, subset, target, fmt, member_key):
    """Retrieve only pre-existing immutable comparator records into a disposable directory."""
    m = read(base / manifest_name)
    blob = join_parts(base, m["archive_parts"], m["archive_sha256"], m["archive_bytes"])
    targets = set(subset)
    seen = set()
    with tarfile.open(fileobj=io.BytesIO(blob), mode=fmt) as tar:
        for member in tar:
            if member.name not in targets:
                continue
            require(member.isfile() and member.name not in seen, "invalid comparator archive member")
            relative(member.name)
            data = tar.extractfile(member).read()
            check_data(data, m[member_key][member.name], member.name)
            out = target / member.name
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
            seen.add(member.name)
    require(seen == targets, "comparator archive incomplete")


def call(cwd, env, script, *args):
    return subprocess.run([sys.executable, str(script), *map(str, args)], cwd=cwd,
                          env=env, check=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT).stdout


def test(cwd, env, n, *modules):
    out = subprocess.run([sys.executable, "-m", "unittest", "-v", *modules], cwd=cwd,
                         env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT).stdout
    require(re.search(rb"Ran " + str(n).encode() + rb" tests?", out) is not None, "test count differs")


def verify(repo):
    with tempfile.TemporaryDirectory() as temp:
        w = Path(temp)
        packages = extract_packages(w)
        prior = w / "prior"
        anchor = "experiments/warm_inverse/runs/a1audit-v68-1152"
        extract_prior(V70, "development_evidence_manifest.json",
                      [f"{anchor}/{n}" for n in ("receipt.json", "actions.json", "config.gin")],
                      prior, "r:gz", "files")
        phys = prior / "diagnosis"
        extract_prior(V70 / "experiments/denver5_diagnosis", "manifest.json",
                      ["physical68/rows.jsonl", "physical70/rows.jsonl"], phys, "r:xz", "raw_members")
        env = dict(os.environ, CO_AMAP_ROOT=str(repo), V70_OLD_DENVER=str(DENVER / "v68"),
                   V70_OLD_ATLANTA=str(prior / anchor), V70_STRICT_GUARD=str(w / "strict_precharge"),
                   V70_NATIVE_PHYSICAL_TRACE=str(phys / "physical68/rows.jsonl"),
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", NUMBA_NUM_THREADS="1",
                   PYTHONDONTWRITEBYTECODE="1")
        s = w / "service_equivalence"
        p = w / "strict_precharge"
        j = w / "rejoin"
        # Exact byte identities are checked before any claim about historical results.
        native = repo / "Co_Kaggle/g8/submissions/submission-nb - Version 68.ipynb"
        call(s, env, s / "build.py", native, s / "rebuilt.ipynb", "--hold-source", HOLD)
        require((s / "rebuilt.ipynb").read_bytes() == (s / "service-precommand-slew.ipynb").read_bytes(),
                "rebuild of service-equivalence notebook differs")
        require(digest((s / "rebuilt.ipynb").read_bytes()) == PINS["service_equivalence"], "wrong service hash")
        test(s, env, 12, "test_service", "test_history")
        # Populate previously published physical receipt/mapping beside its extracted rows:
        prior_diag = V70 / "experiments/denver5_diagnosis"
        for arm in ("physical68", "physical70"):
            for name in ("receipt.json", "mapping.json"):
                shutil.copyfile(prior_diag / arm / name, phys / arm / name)
        out = call(s, env, s / "compare_prefix.py", "--repo", repo,
                   "--archive68", DENVER / "v68", "--archive70", DENVER / "v70",
                   "--phys68", phys / "physical68", "--phys70", phys / "physical70",
                   "--candidate", s / "slew-prefix1180")
        require(out == (HERE / "service_equivalence/prefix-comparison.json").read_bytes(),
                "service-equivalence prefix report differs")
        out = call(s, env, s / "compare_full.py", "--v68", DENVER / "v68",
                   "--v70", DENVER / "v70", "--revised", s / "denver8640")
        require(out == (HERE / "service_equivalence/full-comparison.json").read_bytes(),
                "service-equivalence full report differs")
        audited = call(s, env, V70 / "benchmark/audit.py", s / "denver8640/receipt.json")
        require(json.loads(audited) == read(HERE / "service-audit.json"), "service full trace audit differs")
        call(p, env, p / "make.py")
        require(digest((p / "guarded_hold.ipynb").read_bytes()) == PINS["strict_precharge"], "wrong strict hash")
        test(p, env, 7, "test_gate")
        require((j / "parent-frozen.ipynb").read_bytes() == (s / "rebuilt.ipynb").read_bytes(),
                "rejoin parent not exact service-equivalence rebuild")
        call(j, env, j / "make.py")
        require(digest((j / "rejoin.ipynb").read_bytes()) == PINS["rejoin"], "wrong rejoin hash")
        test(j, env, 6, "test_rejoin")
        out = call(w, env, HERE / "verify_prefix_rows.py", w, DENVER / "v68", prior / anchor)
        require(out == (HERE / "prefix-row-verification.json").read_bytes(), "prefix independent audit differs")
        for lane in (p, j):
            for case in ("atlanta-1152", "denver-4370"):
                with gzip.open(lane / case / "trace.jsonl.gz", "rb") as f:
                    (lane / case / "trace.jsonl").write_bytes(f.read())
        call(j, env, j / "compare.py")
        call(j, env, j / "physical_verify.py")
        for name in ("atlanta-comparison.json", "denver-comparison.json", "physical-verification.json"):
            require((j / name).read_bytes() == (HERE / "rejoin" / name).read_bytes(),
                    f"historical rejoin report differs: {name}")
        # Final exposed 8,640-step diagnostic and selected experimental notebook.
        jfull = w / "rejoin_full"
        require((jfull / "rejoin.py").read_bytes() == (j / "rejoin.py").read_bytes()
                and (jfull / "parent-frozen.ipynb").read_bytes() == (j / "parent-frozen.ipynb").read_bytes(),
                "full-result handoff changed candidate source/parent")
        with gzip.open(jfull / "denver-8640/trace.jsonl.gz", "rb") as f:
            (jfull / "denver-8640/trace.jsonl").write_bytes(f.read())
        call(jfull, env, jfull / "compare_full.py")
        require((jfull / "denver-full-comparison.json").read_bytes() ==
                (HERE / "rejoin_full/denver-full-comparison.json").read_bytes(),
                "complete exposed Denver result differs")
        out = call(jfull, env, HERE / "verify_full_rejoin.py", jfull / "denver-8640", DENVER / "v68")
        require(out == (HERE / "rejoin_full/full-row-verification.json").read_bytes(),
                "complete exposed Denver raw-row audit differs")
        freeze = read(HERE / "correction_freeze.json")
        candidate = HERE / freeze["candidate_path"]
        require(candidate.read_bytes() == (j / "rejoin.ipynb").read_bytes() and
                digest(candidate.read_bytes()) == freeze["candidate_sha256"] == PINS["rejoin"],
                "selected experimental notebook differs from tested/rebuilt bytes")
        original = V70.parents[1] / "submissions" / freeze["original_submission_filename"]
        require(digest(original.read_bytes()) == freeze["original_sha256"], "original V70 notebook changed")
        fresh = HERE / "fresh_validation"
        execution = read(fresh / "execution_freeze.json")
        queue = read(fresh / "queue_plan.json")
        require(execution["v70_sha256"] == PINS["rejoin"] and queue["freeze"] == execution and
                digest((fresh / "execution_freeze.json").read_bytes()) == freeze["fresh_execution_freeze_sha256"] ==
                queue["lock_sha256"] and digest((fresh / "queue_plan.json").read_bytes()) == freeze["fresh_queue_plan_sha256"],
                "independent execution lock differs")
        for name, pin in execution["frozen_sources"].items():
            require(digest((fresh / name).read_bytes()) == pin, "fresh runner source differs: "+name)
        return {"original_package_hashes_match": {k: v["archive_sha256"] for k, v in packages.items()},
                "exact_rebuilt_notebook_sha256": PINS, "unit_tests_passed": 25,
                "original_service_prefix_and_full_reports_match_bytes": True,
                "full_service_trace_independently_reconciled": True,
                "strict_and_rejoin_prefix_actions_scores_and_tails_reconciled": True,
                "original_rejoin_atlanta_denver_and_physical_witness_reports_match_bytes": True,
                "strict_noop_steps": {"atlanta": 1152, "denver": 4370},
                "complete_exposed_denver_rejoin_report_and_independent_raw_audit_match_bytes": True,
                "selected_rejoin_and_original_notebook_hashes_verified": True,
                "fresh_execution_lock_and_runner_hashes_verified": True,
                "scope": "Exposed diagnostic arms; no new model training, independent acceptance pending."}


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--repo", type=Path, default=HERE.parents[5],
                     help="Pinned Co_AMAP checkout containing V68 and full public competition Data")
    a = arg.parse_args()
    print(json.dumps(verify(a.repo.resolve()), indent=2, sort_keys=True))
