"""Verify archived learned occupancy research without fitting or reopening the sealed test."""
from __future__ import annotations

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
import argparse

HERE = Path(__file__).resolve().parent
V70 = HERE.parents[1]
PIN_MANIFEST = "06ec2c519b5ee11ea7a9c139be65ce200d2656757b120aa78f44d5ff2aad23bd"
PIN_ORIGINAL = "1a63ce295a4a9a41f2880a28674c20954d375a831700ab4d4e6b9f0d060313ce"
PIN_CORRECTION = "69eee3aa33b3dd4d8e6f08dd969985b120d6deae8614c63235abf5442d9ac7d1"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(p):
    return digest(p.read_bytes())


def read(p):
    return json.loads(p.read_bytes())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rel(name):
    p = PurePosixPath(name)
    require(not p.is_absolute() and ".." not in p.parts, f"invalid relative path {name}")
    return p


def check_data(data, meta, name):
    require(len(data) == meta["bytes"] and digest(data) == meta["sha256"],
            f"content hash/length differs: {name}")


def join_parts(base, parts, expected_sha, expected_bytes):
    chunks = []
    for part in parts:
        data = (base / str(rel(part["path"]))).read_bytes()
        check_data(data, part, part["path"])
        chunks.append(data)
    blob = b"".join(chunks)
    require(digest(blob) == expected_sha and len(blob) == expected_bytes,
            "reassembled archive digest/length differs")
    return blob


def write_unless_exists(dst, data):
    if dst.exists():
        require(dst.read_bytes() == data, f"refusing to overwrite {dst.name}")
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("xb") as f:
            f.write(data)


def reconstruct(target, unpack):
    require(sha(HERE / "package-manifest.json") == PIN_MANIFEST, "original package manifest changed")
    m = read(HERE / "package-manifest.json")
    t = read(HERE / "transport-manifest.json")
    require(t["original_package_manifest_sha256"] == PIN_MANIFEST, "transport manifest has wrong parent")
    restored = {}
    for key, archive in t["archives"].items():
        data = join_parts(HERE, archive["parts"], archive["archive_sha256"], archive["archive_bytes"])
        if archive["format"] == "exact-original-archive":
            require(len(archive["restores"]) == 1, "invalid original archive")
            name, metadata = next(iter(archive["restores"].items()))
            check_data(data, metadata, name)
            restored[name] = data
        elif archive["format"] == "deterministic-tar-xz":
            seen = set()
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:xz") as tar:
                for member in tar:
                    name = str(rel(member.name))
                    require(member.isfile() and name in archive["restores"] and name not in seen,
                            f"unexpected weight archive member {name}")
                    raw = tar.extractfile(member).read()
                    check_data(raw, archive["restores"][name], name)
                    restored[name] = raw
                    seen.add(name)
            require(seen == set(archive["restores"]), "weight archive incomplete")
        else:
            raise ValueError("unknown archive format")
    require(set(restored).issubset(m), "unexpected reconstructed artifact")
    for name, metadata in m.items():
        name = str(rel(name))
        data = restored[name] if name in restored else (HERE / name).read_bytes()
        check_data(data, metadata, name)
        if name.endswith((".md", ".py", ".json", ".txt")):
            require(not re.search(r"/tmp/|/workspace/|/home/agent|BEGIN [A-Z ]*PRIVATE KEY|github_pat_[A-Za-z0-9_]{20,}|ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}", data.decode("utf-8")),
                    f"unexpected private path or credential text: {name}")
        out = target / name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
    if unpack:
        # Refuse a conflicting existing archive or weight file before restoring any.
        for name, data in restored.items():
            dest = HERE / name
            require(dest.resolve().is_relative_to(HERE), f"unsafe local output {name}")
            require(not dest.exists() or dest.read_bytes() == data, f"conflicting local artifact {name}")
        for name, data in restored.items():
            write_unless_exists(HERE / name, data)
    return m, t


def extract(archive, target, permit):
    with tarfile.open(archive, "r:gz") as f:
        seen = set()
        for m in f:
            path = Path(str(rel(m.name)))
            if m.isdir():
                continue
            require(m.isfile() and permit(path) and str(path) not in seen,
                    f"unsafe, duplicate or unlisted archived artifact: {m.name}")
            dest = target / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(f.extractfile(m).read())
            seen.add(str(path))


def verify_metadata(p, fit):
    idx = read(fit / "data_index.json")
    require(len(idx) == len({x["id"] for x in idx}) == len(list(fit.rglob("*.npz"))) == 14,
            "fit/cal archive episode count differs")
    require(all(x["split"] in ("train", "validation") for x in idx) and
            sum(x["roomticks"] for x in idx) == 593280, "unexpected labels or room-tick count")
    for x in idx:
        data = fit / x["relative_data"]
        r = read(data.parent / "receipt.json")
        require(data.is_file() and sha(data) == x["sha256"] == r["data_sha256"] and
                r["plan"]["id"] == x["id"] and r["plan"]["scenario"] == x["scenario"],
                "data/receipt hash or scenario mismatch")
    plan = read(fit / "manifest.json")
    forbidden = set(plan["forbidden_pairs"]) | {"building_train_5/denver_3"}
    fresh = read(V70 / "experiments/denver5_followup/fresh_validation/panel.json")
    forbidden |= set(fresh["holdout"]) | set(fresh["stress"])
    require(not any(x["scenario"] in forbidden for x in idx), "protected case in training/calibration")
    require({x["scenario"].split("/")[0] for x in idx if x["split"] == "train"} ==
            {"building_train_1", "building_train_2"} and
            {x["scenario"].split("/")[0] for x in idx if x["split"] == "validation"} ==
            {"building_train_4"}, "fit/cal layout split differs")
    frozen = read(p / "all-models-freeze-reviewed.json")
    original = read(p / "all-models-freeze.json")
    test = read(p / "frozen-test.json")
    provenance = read(p / "provenance.json")
    release = read(p / "data-provenance/test-release-receipt.json")
    require(test["model_freeze_receipt_sha256"] == provenance["reviewed_freeze_sha256"] ==
            sha(p / "all-models-freeze-reviewed.json") == release["model_freeze_receipt_sha256"],
            "reviewed freeze differs from released test")
    require(sha(p / "frozen-test.json") == provenance["frozen_test_sha256"] and
            test["one_evaluation_no_refit"] and sha(p / "data-provenance/test-release-receipt.json") ==
            provenance["release_receipt_sha256"], "frozen test receipt differs")
    require(release["data_sha256"] == provenance["heldout_npz_sha256"] ==
            test["test_hashes"]["holdout-building_train_7_atlanta_8"]["npz"], "test identity differs")
    require(test["test_scenarios"] == ["building_train_7/atlanta_8"] and
            all(x["scenario"] not in test["test_scenarios"] for x in idx),
            "sealed test scenario in fit/cal")
    for file, pin in frozen["source_hashes"].items():
        require(sha(p / file) == pin, "reviewed frozen source differs")
    for variant in ("stock", "augmented", "expanded", "pilot-stock"):
        is_pilot = variant == "pilot-stock"
        model_path = p / (variant if is_pilot else f"final-{variant}") / "model.json"
        m = read(model_path)
        require(m["pilot"] == is_pilot, "pilot identity differs")
        if not is_pilot:
            require(frozen[variant] == original[variant] and frozen[variant]["model_sha256"] ==
                    test["models"][variant]["artifact_sha256"] == provenance["model_sha256"][variant] ==
                    sha(model_path), "model weight/threshold freeze differs")
            require(m["train_plan"] == frozen[variant]["train_plan"] and
                    m["calibration_plan"] == frozen[variant]["calibration_plan"], "model plan differs")
        for file, pin in m["source_hashes"].items():
            require(sha((p / "pilot-source" if is_pilot else p) / file) == pin, "learner source differs")
        for ident, pins in m["data_hashes"].items():
            base = fit / "episodes" / ident
            require(sha(base / "data.npz") == pins["npz"] and
                    sha(base / "receipt.json") == pins["receipt"], "model's exact fit/cal data differs")
    require(frozen["diagnostic_chosen_model"] == original["diagnostic_chosen_model"] == "augmented"
            and frozen["diagnostic_family"] == original["diagnostic_family"] == "x",
            "selection differs between model freeze and reviewed freeze")
    for name in ("manifest.json", "manifest_augmentation.json", "manifest_seasonal.json",
                 "data_index.json", "dataset_summary.json"):
        require((fit / name).read_bytes() == (p / "data-provenance" / name).read_bytes(),
                f"data provenance copy differs: {name}")
    # Metrics only. Do not recover or repeat the sealed test labels.
    x = test["models"]["augmented"]["metrics"]["x"][0]
    native = x["native_action"]
    veto = x["native_intersection_action"]
    equal = x["equal_native_coverage_ranking"]
    require(native["called_vacant"] == equal["called_vacant"] == 2650 and
            native["false_vacant_occupied"] == 112 and equal["false_vacant_occupied"] == 488 and
            veto["called_vacant"] == 1777 and veto["false_vacant_occupied"] == 67,
            "frozen aggregate result differs")
    return {"fit_cal_episodes": len(idx), "fit_cal_roomticks": sum(x["roomticks"] for x in idx),
            "original_false_vacancy_calls": 112,"learned_equal_coverage_false_calls": 488,
            "native_intersection_false_calls": 67, "native_intersection_total_calls": 1777}


def call(cwd, env, script, *args):
    return subprocess.run([sys.executable, str(script), *map(str, args)], cwd=cwd,
                          env=env, check=True, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE).stdout


def test(cwd, env, n, *modules):
    out = subprocess.run([sys.executable, "-m", "unittest", "-v", *modules], cwd=cwd,
                         env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT).stdout
    require(re.search(rb"Ran " + str(n).encode() + rb" tests?", out) is not None, "unit test count differs")


def get_rejoin_trace(w):
    base = V70 / "experiments/denver5_followup"
    pkg = read(base / "manifest.json")["packages"]["rejoin_full"]
    blob = join_parts(base, pkg["parts"], pkg["archive_sha256"], pkg["archive_bytes"])
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        f = "denver-8640/trace.jsonl.gz"
        data = tar.extractfile("handoff/" + f).read()
        check_data(data, pkg["files"][f], f)
    p = w / "rejoin-full-trace.jsonl"
    p.write_bytes(gzip.decompress(data))
    return p


def verify(unpack=False):
    with tempfile.TemporaryDirectory() as temp:
        w = Path(temp)
        p = w / "package"
        m, transport = reconstruct(p, unpack)
        fit = w / "fitcal"
        denver = w / "denver"
        extract(p / "archives/fit-cal-simulator-data.tar.gz", fit,
                lambda path: "holdout" not in str(path).lower() and "test" not in str(path).lower())
        extract(p / "archives/denver-diagnostic-simulator-traces.tar.gz", denver,
                lambda path: path.parts[0] in ("native68", "native70", "guard", "learned"))
        metadata = verify_metadata(p, fit)
        previous = read(V70 / "experiments/denver5_diagnosis/manifest.json")["raw_members"]
        for arm in ("native68", "native70"):
            require(sha(denver / arm / "rows.jsonl") == previous[f"occupancy/{arm}/rows.jsonl"]["sha256"],
                    "exposed native diagnostic trace differs from previously verified evidence")
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", NUMBA_NUM_THREADS="1",
                   NUMEXPR_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", OCCUPANCY_DATA_ROOT=str(fit))
        rep = p / "data-provenance/reproduction"
        test(rep, env, 2, "test_features")
        out = call(rep, env, rep / "validate_data.py")
        require(out == (rep / "validation_progress.json").read_bytes(),
                "original fit/cal validation report differs")
        (fit / "validation_progress.json").write_bytes(out)
        orig_summary = (fit / "dataset_summary.json").read_bytes()
        call(rep, env, rep / "summarize_dataset.py")
        require((fit / "dataset_summary.json").read_bytes() == orig_summary, "fit/cal summary differs")
        test(p, env, 10, "test_model", "test_event", "test_veto_projection")
        original = V70.parents[1] / "submissions/submission-nb - Version 70.ipynb"
        corrected = V70 / "experiments/denver5_followup/rejoin/candidate.ipynb"
        require(sha(original) == PIN_ORIGINAL and sha(corrected) == PIN_CORRECTION,
                "original or corrected submission changed")
        built = w / "learned-veto.ipynb"
        out = call(p, env, p / "build_notebook.py", original, p / "final-augmented/model.json",
                   built, "--mode", "veto", "--family", "x")
        require(out == (p / "denver-build-receipt.json").read_bytes() and
                sha(built) == "a5cba00fb213f72d089382d5d6ebdd5d0564da1881d037bdd30a78e47bdc687c",
                "original learned-veto diagnostic notebook differs")
        audited = w / "audited.json"
        call(p, env, p / "analyze_denver.py", denver / "native68", denver / "native70",
             "--candidate", denver / "learned", "--out", audited)
        require(audited.read_bytes() == (p / "denver-learned-audited.json").read_bytes(),
                "original learned Denver audit differs")
        summary = w / "summary.json"
        call(p, env, p / "summarize_denver.py", "--v68", denver / "native68", "--v70", denver / "native70",
             "--guard", denver / "guard", "--learned", denver / "learned", "--out", summary,
             "--provenance-dir", p)
        require(summary.read_bytes() == (p / "denver-learned-summary.json").read_bytes(),
                "original learned Denver summary differs")
        opening = HERE / "opening_forensics"
        for name, meta in read(opening / "manifest.json")["files"].items():
            check_data((opening / name).read_bytes(), meta, name)
        opened = w / "opening-diagnostic.json"
        call(opening, env, opening / "opening.py", "--v68", denver / "native68/rows.jsonl",
             "--v70", denver / "native70/rows.jsonl", "--guard", denver / "guard/rows.jsonl",
             "--learned", denver / "learned/rows.jsonl", "--mapping", denver / "learned/mapping.json",
             "--rejoin", get_rejoin_trace(w), "--out", opened)
        require(opened.read_bytes() == (opening / "diagnostic.json").read_bytes(),
                "room47 opening forensics differs")
        results = read(summary)
        native = results["metrics"]["v68"]
        learned = results["metrics"]["learned"]
        require(results["next_opening_nine_ticks"]["learned"]["hot"] ==
                results["next_opening_nine_ticks"]["v68"]["hot"] + 1, "opening count regression differs")
        return {"source_package_manifest_sha256": PIN_MANIFEST,"all_original_manifest_files_match": len(m),
                "all_4_model_weights_and_source_hashes_verified": True,
                "reviewed_freeze_test_only_receipts_verified_no_raw_sealed_test": True,
                "fit_cal_validation_and_summary_match_bytes": True, **metadata,
                "unit_tests_passed": 12,"exact_learned_diagnostic_notebook_sha256":sha(built),
                "learned_denver_summary_and_audit_match_bytes": True,
                "room47_forensics_match_bytes": True, "original_and_corrected_notebooks_verified": True,
                "denver_exposed_loss_reduction_vs_v68":1-learned["loss"]/native["loss"],
                "strict_hot_opening_count_gate_passed":False,
                "scope":"Fit/cal and exposed diagnostics only. Sealed test aggregate receipt checked; not reopened or independently re-scored."}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--unpack", action="store_true", help="Restore exact original archive and model files only")
    args = p.parse_args()
    print(json.dumps(verify(args.unpack), indent=2, sort_keys=True))
