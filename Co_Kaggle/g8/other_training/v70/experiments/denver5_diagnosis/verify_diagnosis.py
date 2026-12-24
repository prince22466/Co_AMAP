"""Reconcile the exact original Denver5 diagnosis to the published frozen trace."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import gzip
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
LOCKED = HERE.parents[1] / "benchmark/locked_panel_v1/case1"
KEYS = ("energy", "carbon", "comfort")


def read(p):
    return json.loads(p.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(p):
    return digest(p.read_bytes())


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def valid_relative(name):
    rel = PurePosixPath(name)
    return not rel.is_absolute() and ".." not in rel.parts


def load_raw(work):
    manifest = read(HERE / "manifest.json")
    for name, metadata in manifest["text_files"].items():
        require(valid_relative(name), f"invalid text path: {name}")
        src = HERE / name
        require({"sha256": sha(src), "bytes": src.stat().st_size} == metadata,
                f"pinned file differs: {name}")
        dst = work / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    chunks = []
    for part in manifest["archive_parts"]:
        require(valid_relative(part["path"]), "invalid archive chunk path")
        b = (HERE / part["path"]).read_bytes()
        require(len(b) == part["bytes"] and digest(b) == part["sha256"], "archive chunk differs")
        chunks.append(b)
    data = b"".join(chunks)
    require(len(data) == manifest["archive_bytes"] and digest(data) == manifest["archive_sha256"],
            "reassembled archive differs")
    expected = manifest["raw_members"]
    seen = set()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:xz") as tar:
        for m in tar:
            require(m.isfile() and valid_relative(m.name) and m.name in expected and m.name not in seen,
                    f"unsafe, duplicate or unlisted archive path: {m.name}")
            b = tar.extractfile(m).read()
            require({"sha256": digest(b), "bytes": len(b)} == expected[m.name],
                    f"archive row content differs: {m.name}")
            path = work / m.name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b)
            seen.add(m.name)
    require(seen == set(expected), "archive rows incomplete")
    return manifest


def original(v):
    path = LOCKED / f"v{v}"
    with gzip.open(path / "trace.csv.gz", "rt") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 8640, "locked original is incomplete")
    return path, rows


def loss_match(r, locked):
    return r["loss"] == -float(locked["reward"]) and all(
        r["parts"][k] == float(locked[k]) for k in KEYS)


def lag_ok(r, locked):
    return r["end"] == locked["utc_end"] and (
        datetime.fromisoformat(r["end"].removesuffix("Z")) -
        datetime.fromisoformat(r["native_clock"])
    ).total_seconds() == 300


def rows_for(work, name, version, original_path, frozen_rows, script, n, exact=True, occ=False):
    base = work / name
    receipt = read(base / "receipt.json")
    require(receipt["steps"] == n and receipt["version"] == version
            and receipt["scenario"] == "building_train_5/denver_3", f"receipt identity: {name}")
    require(receipt["archive_receipt_sha256"] == sha(original_path / "receipt.json")
            and receipt["archive_trace_sha256"] == sha(original_path / "trace.csv.gz")
            and receipt["notebook_sha256"] == read(original_path / "receipt.json")["source_sha256"]
            and receipt["source_sha256"] == sha(work / script), f"receipt source mismatch: {name}")
    rs = [json.loads(line) for line in (base / "rows.jsonl").open()]
    require(len(rs) == n, f"wrong number of rows: {name}")
    for t, (r, locked) in enumerate(zip(rs, frozen_rows[:n], strict=True)):
        require(r["step"] == t == int(locked["step"]) and lag_ok(r, locked), f"clock: {name}/{t}")
        if exact:
            require(receipt["exact_actions_and_native_weighted_rewards"] and
                    r["action_digest"] == locked["action_sha256"] and loss_match(r, locked),
                    f"native divergence: {name}/{t}")
        if occ:
            require((r["occupied"], r["cold"], r["hot"], *r["extreme_K"]) ==
                    (int(locked["occupied_rooms"]), int(locked["cold"]), int(locked["hot"]),
                     float(locked["worst_cold_K"]), float(locked["worst_hot_K"])),
                    f"occupied scorer row mismatch: {name}/{t}")
    return receipt, rs


def run_check(work, script, output, archived, *args, stdout=False):
    command = [sys.executable, str(work / script), *map(str, args)]
    if not stdout:
        command += ["--out", str(output)]
    env = dict(__import__("os").environ, PYTHONDONTWRITEBYTECODE="1")
    out = subprocess.run(command, cwd=work, check=True, stdout=subprocess.PIPE, env=env).stdout
    obtained = out if stdout else output.read_bytes()
    require(obtained == (HERE / archived).read_bytes(), f"recomputed {archived} differs")


def verify(unpack=False):
    with tempfile.TemporaryDirectory() as temp:
        w = Path(temp)
        m = load_raw(w)
        p68, o68 = original(68)
        p70, o70 = original(70)
        _, a = rows_for(w, "physical68", 68, p68, o68, "replay.py", 4370)
        _, b = rows_for(w, "physical70", 70, p70, o70, "replay.py", 4370)
        s, c = rows_for(w, "suppress658_851", 70, p70, o70, "suppress_first.py", 1150, exact=False)
        _, u = rows_for(w, "occupancy/native68", 68, p68, o68, "occupancy/replay_vac.py", 1160, occ=True)
        _, v = rows_for(w, "occupancy/native70", 70, p70, o70, "occupancy/replay_vac.py", 1160, occ=True)
        for t, x in enumerate(c):
            for ver, ref in [(68, o68[t]), (70, o70[t])]:
                require(x[f"matches_action{ver}"] == (x["action_digest"] == ref["action_sha256"])
                        and x[f"matches_reward{ver}"] == loss_match(x, ref),
                        f"intervention matching flag differs at {t}")
            require(all(x["actual_room"][r]["n"] == a[t]["actual_room"][r]["n"] ==
                        b[t]["actual_room"][r]["n"] for r in ("room_58", "room_70")),
                    f"target occupancy differs at {t}")
        require(all(c[t]["matches_action68"] and c[t]["matches_reward68"] for t in range(979))
                and not c[979]["matches_action68"] and s["first_post_suppression_action_diff_vs68"] == 979,
                "matched first-spell suppression did not restore native prefix")
        require(all(c[t]["actual_room"]["room_70"]["K"] == a[t]["actual_room"]["room_70"]["K"]
                    for t in range(979, 1012)), "suppression did not restore native hot trajectory")
        require(all(x["occ_hash"] == y["occ_hash"] for x, y in zip(u, v, strict=True)),
                "native replay occupancy changed")
        for t in range(981, 1012):
            x, y = u[t], v[t]
            require(x["actual_room"]["room_70"]["n"] == y["actual_room"]["room_70"]["n"] == 1
                    and not x["targets"]["room_70"]["is_inferred_vacant"]
                    and y["targets"]["room_70"]["is_inferred_vacant"],
                    f"false-vacancy interval differs at {t}")
        require(u[953]["targets"]["room_70"]["departure_counts"] == 0
                and v[953]["targets"]["room_70"]["departure_counts"] == 1,
                "first departure-count divergence differs")
        run_check(w, "analyze.py", w / "verify-diagnostic.json", "diagnostic_final.json")
        run_check(w, "analyze_suppression.py", None, "suppression_summary.json", stdout=True)
        run_check(w, "occupancy/analyze.py", w / "verify-occupancy.json", "occupancy/native-proof.json",
                  w / "occupancy/native68", w / "occupancy/native70")
        if unpack:
            for name in m["raw_members"]:
                dst = HERE / name
                if dst.exists():
                    require(sha(dst) == m["raw_members"][name]["sha256"], f"refusing to overwrite {name}")
                else:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with dst.open("xb") as f:
                        f.write((w / name).read_bytes())
        return {"all_raw_and_text_hashes_match": True, "raw_members": len(m["raw_members"]),
                "original_physical_rows_exact_per_arm": 4370,
                "original_occupancy_hook_rows_exact_per_arm": 1160,
                "suppression_rows_verified": 1150, "matching_stock_prefix_rows": 979,
                "false_vacant_occupied_steps": 31,
                "first_departure_count_divergence": 953,
                "reward_stamp_minus_native_clock_seconds": 300,
                "diagnostic_final_bytes_match": True, "suppression_summary_bytes_match": True,
                "native_occupancy_proof_bytes_match": True,
                "scope": "Previously evaluated Denver5 diagnostic only; not a new controller, no fresh validation."}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--unpack", action="store_true", help="Restore exact archived rows without overwriting different files")
    args = p.parse_args()
    print(json.dumps(verify(args.unpack), indent=2, sort_keys=True))
