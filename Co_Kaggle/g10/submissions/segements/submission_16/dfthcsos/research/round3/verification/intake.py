#!/usr/bin/env python3
"""FeMoCo-only independent handoff and original-verifier replay gate."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

PIN = "ba3eb4a14e0df3d164ae21316f5e8a9113a75551"
SOURCE_BLOBS = {
    "__init__.py": "a580d0fb7821f0731ce5a9c72fec3866aca28335",
    "scoreinfra/__init__.py": "bec05749c5579923b16f7cc2b4bab013fbaa6c3f",
    "scoreinfra/costs_prepare.py": "f24593c2f43a798e0475800d7c2afbc394b2c345",
    "scoreinfra/dfthc_math.py": "a8b000915f6678423cd1a0dbb7c44ea3f7f5a35b",
    "verify.py": "89fa1c4918e7564aab0b8fba440d059afb9a2605",
    "scoreinfra/reference.py": "2c0f4d8b8ea7968d295dfbc90ec7b20ea5354fc6",
    "scoreinfra/circuits.py": "0fd6eced3e493e80cbeff05c5beda0f59703df1a"
}
REFERENCE = {
    "FeMoCo76o113e.fcidump":
        "e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd",
    "FeMoCo76o113e.fixed_shifts.npz":
        "7b7facf63fe35a9d9d3d00787ffdb700c863fa845fe4724d7f7c54778151cd87",
}
S14 = 3355599588.3155375
PREVIOUS = 2011393939.342689
BASELINES = {
    "ref": PIN,
    "s14_score": S14,
    "s14_default_receipt_git_blob": "0bde55dd39e57fc6c27b9b670e8fafc489da03cb",
    "s14_submission_sha256": "276d464ff14da828b6b33e8487d99975494cbdf0c3cb2bd37dd3c3ddc4002695",
    "previous_best_score": PREVIOUS,
    "previous_best_default_receipt_git_blob": "b13eb6d9acb3c508ff8b5c053758e511ae8d34cd",
    "previous_best_submission_sha256": "d8dfd96fb598c08c22ee56c317517d09ba0581d27405e1b8cce5dda009265f94",
    "target_score": S14 / 30,
}
SCHEMA = "fe-moco-candidate-v1"
N, SHOTS, ANGLE_CAP = 76, 64, 128


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def bytes_identity(path):
    require(path.is_file() and not path.is_symlink(),
            f"Missing or nonregular artifact: {path.name}")
    with path.open("rb") as f:
        return {"sha256": hashlib.file_digest(f, "sha256").hexdigest(),
                "bytes": os.fstat(f.fileno()).st_size}


def git_blob(path):
    b = path.read_bytes()
    return hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest()


def read_json(path):
    with path.open() as f:
        return json.load(f)


def write_json(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def shape(npz):
    import numpy as np
    with np.load(npz, allow_pickle=False) as a:
        r, b, c = map(int, a["W"].shape)
        expected = {"U": (r, b, N), "H2_I": (r, c),
                    "Hsym_lower": (N * (N + 1) // 2,), "tree_edges": (N-1, 2)}
        require(min(r, b, c) > 0, "R/B/C must be positive")
        for key, want in expected.items():
            require(a[key].shape == want, f"{key} must have shape {want}")
        require(a["H1_I"].size == 1, "H1_I must be scalar")
    return [r, b, c]


def contents(folder, batch):
    require(type(batch) is int and batch > 0, "Invalid J/batch size")
    names = {p.name for p in folder.iterdir()
             if p.name.startswith("angle_k_") and p.suffix in (".kmb", ".kmx")}
    ext = {Path(p).suffix for p in names}
    require(len(ext) == 1, "Missing or mixed ANGLE file formats")
    n = (N - 2) // batch + 1
    expected = [f"angle_k_{i}{next(iter(ext))}" for i in range(n)]
    require(names == set(expected), "Wrong ANGLE names/count or non-contiguous family")
    return {f: bytes_identity(folder / f) for f in ["submission.npz", *expected]}


def seal(args):
    bits, j = args.brot, args.batch_size
    require(bits > 0 and j > 0, "brot and J must be positive")
    inp = contents(args.candidate, j)
    dims = shape(args.candidate / "submission.npz")
    require(dims == args.shape, "Declared R,B,C disagree with the factorization")
    source = {}
    for p in args.source:
        require(p.name not in source, f"Ambiguous source filenames: {p.name}")
        source[p.name] = bytes_identity(p)
    record = {"schema": SCHEMA, "label": args.label, "system": "FeMoCo76o113e",
              "shape": dims, "brot": bits, "batch_size": j, "artifacts": inp,
              "provenance": {"recipe": args.recipe, "source_files": source}}
    write_json(args.out, record)
    print(f"Sealed {args.label}: R,B,C={dims}, brot={bits}, J={j}")


def pinned_verifier(verifier):
    code = {}
    for rel, expected in SOURCE_BLOBS.items():
        p = verifier / rel
        identity = bytes_identity(p)
        require(git_blob(p) == expected, f"Verifier source differs from {PIN}: {rel}")
        code[rel] = {**identity, "git_blob": expected}
    data = {}
    for rel, expected in REFERENCE.items():
        identity = bytes_identity(verifier / rel)
        require(identity["sha256"] == expected, f"Wrong or LFS-pointer reference: {rel}")
        data[rel] = identity
    return {"ref": PIN, "source_files": code, "reference_files": data}


def positive(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


def validate(summary, manifest):
    require(summary["status"] == "PASS", "Official verifier did not report PASS")
    r, b, _ = manifest["shape"]
    j = manifest["batch_size"]
    for field, want in {"brot": manifest["brot"], "batch_size": j,
                        "num_circuits": (N - 2) // j + 1,
                        "verified_shots": (N + r * b) * SHOTS}.items():
        require(type(summary[field]) is int and summary[field] == want,
                f"{field}: expected {want!r}, got {summary[field]!r}")
    require(re.fullmatch(r"[a-f0-9]{64}", summary["submission_sha256"]) is not None,
            "Missing verifier canonical submission digest")
    s, l = summary["score"], summary["lambda_eff"]
    t, q = summary["toffoli_count"], summary["num_qubits"]
    require(all(map(positive, (s,l,t,q))) and type(q) is int,
            "Invalid score/normalization/resources")
    require(math.isclose(s, l*t*q, rel_tol=2e-12), "Score/product mismatch")
    res, m = summary["resources"], summary["metrics"]
    require(res["angles_within_cap"] is True and type(res["angles_qubits"]) is int
            and 0 < res["angles_qubits"] <= ANGLE_CAP, "ANGLE width cap")
    require(res["qubits"] == q and res["toffoli"] == t and res["brot"] == summary["brot"]
            and m["lambda_eff"] == l, "Inconsistent metric/resource breakout")
    require(all(type(m[k]) in (float,int) and math.isfinite(m[k]) and
                0 <= m[k] <= 0.020 for k in ("error_1","error_2")), "Chemistry gate")
    require(positive(m["Lambda"]) and m["Lambda"] > 49
            and positive(m["E_gap"]) and m["E_gap"] > 3.914898
            and m["gap_in_domain"] is True, "Normalization/SOS gap gate")
    return {"s14_improvement_ratio": S14/s, "previous_best_improvement_ratio": PREVIOUS/s,
            "beats_previous_best": s < PREVIOUS, "passes_30x": s <= S14/30}


def replay(args):
    require(not args.out.exists(), "Use a fresh --out path")
    src = args.candidate.resolve()
    verifier = args.verifier.resolve()
    manifest = read_json(args.manifest)
    require(manifest["schema"] == SCHEMA and manifest["system"] == "FeMoCo76o113e",
            "Wrong schema or system")
    pre = pinned_verifier(verifier)
    require(contents(src, manifest["batch_size"]) == manifest["artifacts"], "Candidate changed after seal")
    with tempfile.TemporaryDirectory(prefix="femoco-verified-") as work:
        isolated = Path(work)
        staged = isolated / "candidate"
        staged.mkdir()
        for filename in manifest["artifacts"]:
            shutil.copyfile(src / filename, staged / filename)
        require(contents(staged, manifest["batch_size"]) == manifest["artifacts"], "Staged bytes differ")
        require(shape(staged / "submission.npz") == manifest["shape"], "Staged R/B/C mismatch")
        env = {
            "PATH": os.environ.get("PATH", os.defpath),
            "LANG": "C.UTF-8",
            "PYTHONNOUSERSITE": "1",
            "PYTHONPATH": os.pathsep.join(map(str, [verifier.parent, *(s.resolve() for s in args.site)])),
            "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
        }
        py = [sys.executable, "-P", "-B", "-X", f"pycache_prefix={isolated/'pycache'}"]
        probe = ('import hashlib, importlib.metadata as m, json, pathlib, platform, kickmix; '
                 'v=lambda n:m.version(n); '
                 'd={"python":platform.python_version(),"numpy":v("numpy"),"scipy":v("scipy"),'
                 '"kickmix":v("kickmix"),"platform":platform.platform(),'
                 '"kickmix_init_sha256":hashlib.sha256(pathlib.Path(kickmix.__file__).read_bytes()).hexdigest()}; '
                 'print(json.dumps(d))')
        versions = json.loads(subprocess.check_output([*py,"-c",probe],cwd=isolated,env=env,text=True))
        started = time.monotonic()
        result = subprocess.run([*py, str(verifier/"verify.py"), str(staged)],
                                cwd=isolated, env=env, capture_output=True, text=True)
        elapsed = time.monotonic()-started
        require(contents(staged, manifest["batch_size"]) == manifest["artifacts"], "Candidate mutated on replay")
        require(pinned_verifier(verifier) == pre, "Verifier/reference mutated during replay")
    try:
        official = json.loads(result.stdout)
    except ValueError:
        official = {"status": "UNREADABLE", "stdout": result.stdout[-8000:]}
    record = {
        "status": "FAIL", "scope": "Full local official verifier; not a Kaggle result",
        "verifier_cli": ["python", "dfthcsos/verify.py", "<frozen-submission-dir>"],
        "default_shots_per_address": SHOTS, "manifest": manifest,
        "baseline_receipts": BASELINES, "verifier_provenance": pre,
        "environment": versions, "threads": 1, "elapsed_s": round(elapsed, 6),
        "returncode": result.returncode, "stderr": result.stderr[-4000:],
        "official": official,
    }
    try:
        require(result.returncode == 0, f"Verifier exited {result.returncode}")
        record["comparison"] = validate(official, manifest)
        record["status"] = "PASS"
    except (ValueError, KeyError, TypeError) as ex:
        record["gate_error"] = str(ex)
    write_json(args.out, record)
    print(json.dumps({k: record[k] for k in ("status", "comparison", "gate_error")
                      if k in record}, indent=2))
    return 0 if record["status"] == "PASS" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    s = subs.add_parser("seal")
    s.add_argument("candidate", type=Path)
    s.add_argument("--label", required=True)
    s.add_argument("--shape", nargs=3, type=int, required=True, metavar=("R","B","C"))
    s.add_argument("--brot", type=int, required=True)
    s.add_argument("--batch-size", type=int, required=True)
    s.add_argument("--recipe", required=True)
    s.add_argument("--source", type=Path, action="append", required=True,
                   help="Repeat for each owned build/training source")
    s.add_argument("--out", type=Path, required=True)
    rr = subs.add_parser("replay")
    rr.add_argument("candidate", type=Path)
    rr.add_argument("--manifest", type=Path, required=True)
    rr.add_argument("--verifier", type=Path, required=True,
                    help="Pinned official dfthcsos directory with hydrated FCIDUMP")
    rr.add_argument("--site", type=Path, action="append", default=[],
                    help="Optional trusted site-packages directory; repeatable")
    rr.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    try:
        return replay(a) if a.action == "replay" else seal(a)
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as ex:
        print(json.dumps({"status":"INTAKE_ERROR", "error":str(ex)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

