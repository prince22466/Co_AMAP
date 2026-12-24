"""Audit the immutable hazard package including exact predecessor fit/cal lineage.

Read the tracked archive chunks only; no test NPZ files, new fit or simulation.
"""
from pathlib import Path, PurePosixPath
import ast, hashlib, io, json, math, sys, tarfile

ROOT = Path(__file__).resolve().parent
PREDECESSOR = ROOT.parent / "learned_occupancy"
PIN = "258be661bcd564afd07e362f8d1dd25d83de30147bd1cff431c6ea7900348a90"
def sha(blob):
    return hashlib.sha256(blob).hexdigest()

def read(path):
    return json.loads(path.read_text())

def archive_bytes(entry):
    output = io.BytesIO()
    for part in entry["parts"]:
        payload = (PREDECESSOR / part["path"]).read_bytes()
        assert len(payload) == part["bytes"] and sha(payload) == part["sha256"]
        output.write(payload)
    assert output.tell() == entry["archive_bytes"]
    assert sha(output.getvalue()) == entry["archive_sha256"]
    output.seek(0)
    return output

def members(archive):
    result = {}
    for member in archive:
        path = PurePosixPath(member.name)
        assert not path.is_absolute() and ".." not in path.parts
        if member.isdir():
            continue
        assert member.isfile() and str(path) not in result
        result[str(path)] = sha(archive.extractfile(member).read())
    return result

def safe_text(name, data):
    if Path(name).suffix in (".py", ".md", ".json", ".jsonl", ".log", ".ipynb", ".gin"):
        for banned in (b"/workspace/", b"/tmp/", b"github_pat_", b"ghp_"):
            assert banned not in data, name
        if name.endswith(".py"):
            ast.parse(data.decode("utf-8"))

def main():
    import subprocess
    subprocess.run([sys.executable, "-B", str(ROOT / "verify_public_archive.py")], check=True)
    manifest_path = ROOT / "package-manifest.json"
    assert sha(manifest_path.read_bytes()) == PIN
    manifest = read(manifest_path)["files"]
    assert len(manifest) == 39
    for name, digest in manifest.items():
        data = (ROOT / name).read_bytes()
        assert sha(data) == digest
        assert not name.endswith(".npz")
        safe_text(name, data)
    assert not list(ROOT.rglob("*.npz"))

    h1 = read(ROOT / "H1/model.json")
    h2 = read(ROOT / "H2/model.json")
    f = read(ROOT / "final-hazard-freeze.json")
    t = read(ROOT / "final-hazard-test.json")
    prov = read(ROOT / "provenance.json")
    audit = read(ROOT / "receipts/h2-fit-verification.json")
    assert len(h1["features"]) == 43 and len(h1["model"]["coef"]) == 86
    assert h2["features"] == h1["features"] and h2["model"] == h1["model"]
    assert h2["calibration"] == h1["calibration"] and h2["alias_of_H1_model_sha256"] == prov["H1_model_sha256"]
    assert h1["model"]["C"] == 0.01 and h1["model"]["training_candidates"] == 25705 and h1["model"]["training_false_candidates"] == 315
    platt = h1["calibration"]["hazard"]["platt"]
    cutoff = h1["calibration"]["hazard"]["score_thresholds"]["0.9"]
    risk = 1/(1+math.exp(-(platt["a"]*(cutoff-platt["mean"])/platt["scale"]+platt["b"])))
    assert math.isclose(risk,h1["calibration"]["hazard"]["risk_probability_thresholds"]["0.9"],rel_tol=1e-12)
    assert len(h1["fit_plan"]) == 12 and len(h1["calibration_plan"]) == 2
    fit = {p["id"] for p in h1["fit_plan"]}; cal = {p["id"] for p in h1["calibration_plan"]}
    assert fit.isdisjoint(cal) and fit|cal == set(h1["data_hashes"])
    assert set(t["test_cases"]).isdisjoint(fit|cal)
    assert f["selected_variant"] == "H1" and f["fit_group_count"] == {"H1": 12, "H2": 12}
    transport = read(PREDECESSOR / "transport-manifest.json")["archives"]
    entry = transport["fit-cal-simulator-data"]
    assert entry["archive_sha256"] == prov["published_predecessor_fit_cal_archive_sha256"]
    with tarfile.open(fileobj=archive_bytes(entry), mode="r:gz") as a:
        files = members(a)
    for group, pins in h1["data_hashes"].items():
        for suffix, key in [("data.npz", "npz"), ("receipt.json", "receipt")]:
            matches = [digest for path,digest in files.items() if path.endswith(f"episodes/{group}/{suffix}")]
            assert matches == [pins[key]], (group,suffix)
    assert sum(p.endswith("/data.npz") for p in files) == 14
    w = transport["model-weights"]
    with tarfile.open(fileobj=archive_bytes(w), mode="r:xz") as a:
        weights = members(a)
    assert weights["final-augmented/model.json"] == h1["original_frozen_occupancy_prior_sha256"]
    with tarfile.open(ROOT/"h2-fit-text-portable.tar.gz") as a:
        h2members = members(a)
        assert not any(n.endswith(".npz") for n in h2members)
        for member in a.getmembers():
            if member.isfile():
                safe_text(member.name, a.extractfile(member).read())
    assert len(audit["all_case_receipts"]) == 4 and audit["total_changed_actions"] == audit["total_activated_events"] == 0
    assert audit["total_matched_roomticks"] == 142848 and audit["total_matching_count_events"] == 1787
    assert set(h2["data_hashes"]) - set(h1["data_hashes"]) == {q["id"] for q in audit["all_case_receipts"]}
    for q in audit["all_case_receipts"]:
        z=h2["data_hashes"][q["id"]]
        assert q["changed_gateway_actions"] == q["activated_events"] == 0 and not any(q["changed_feature_elements"].values())
        assert q["original_matched_group_id"] in fit and z["group"] == q["original_matched_group_id"]
        assert z["npz"]==q["data_sha256"] and z["receipt"]==q["receipt_sha256"] and z["exact_duplicate_matched_view"]
        assert h2members[f"h2_train_only/episodes/{q['id']}/receipt.json"]==q["receipt_sha256"]
    for variant in ("H1","H2"):
        result = t["models"][variant]
        assert result["false_reduction_vs_strongest_test_baseline90"] is None and not result["primary_gate_30pct_and_run_safety"]
        cases = result["per_trajectory"]["hazard"]
        native=sum(x["native_full"]["native_candidates"] for x in cases)
        false=sum(x["native_full"]["native_false"] for x in cases)
        calls=sum(x["operational"]["0.9"]["admitted"] for x in cases)
        assert (native,false,calls)==(3980,0,3680)
        assert all(x["operational"]["0.9"]["false"]==0 for x in cases)
        assert all(x["proper_metrics"]["conditional_false_AP"] is None for x in cases)
        assert all(v["0.9"]["admitted"]==3581 and v["0.9"]["false"]==0 for v in result["matched_totals"].values())
    print(json.dumps({"original_payloads_verified":39,"feature_count":43,"validity_count":43,"coefficient_count":86,"cutoff_90_raw":cutoff,"cutoff_90_probability":risk,
          "fit_cal_data_episodes_verified":14,"fit_cal_member_hashes_verified":28,"predecessor_fit_cal_archive_sha256":entry["archive_sha256"],
          "predecessor_weights_sha256":weights["final-augmented/model.json"],"h2_receipts_verified":4,"h2_views_exact_duplicates":True,"h2_changed_actions":0,
          "test_native_proposals":3980,"test_native_false":0,"operational_true_retained":3680,"unnecessary_vetoes":300,
          "matched_90_true_all_methods":3581,"matched_90_false_all_methods":0,"relative_false_reduction":None,"primary_gate":False,"no_raw_test_data":True},sort_keys=True,indent=2))

if __name__=="__main__":
    main()
