"""Reproduce the complete receipt-level fresh acceptance and verify exact published artifacts."""
import argparse, copy, gzip, hashlib, json, pathlib, shutil, sys, tempfile
ROOT=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from compare import summarize
from fresh_readout import read
def sha(data):
    return hashlib.sha256(data).hexdigest()
def load(p):
    return json.loads(p.read_bytes())
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root",type=pathlib.Path)
    args=parser.parse_args()
    verdict=load(ROOT/"release-verification.json")
    plan=load(ROOT/"queue_plan.json")
    freeze=plan["freeze"]
    assert sha((ROOT.parent/"execution_freeze.json").read_bytes())==verdict["freeze_sha256"]==plan["lock_sha256"]
    assert load(ROOT.parent/"execution_freeze.json")==freeze
    for name,pin in freeze["frozen_sources"].items():
        assert sha((ROOT.parent/name).read_bytes())==pin
    for name,key in [("panel.json","panel_sha256"),("manifest.json","manifest_sha256"),("environment.json","environment_sha256"),("lock.json","registered_lock_sha256")]:
        assert sha((ROOT.parent/name).read_bytes())==freeze[key]
    with tempfile.TemporaryDirectory() as name:
        rebuilt=pathlib.Path(name)
        for p in ROOT.iterdir():
            if p.is_dir() and (p.name.startswith("holdout-") or p.name.startswith("stress-")):
                shutil.copytree(p,rebuilt/p.name)
            elif p.name in ("complete.json","queue_plan.json","stress-comparison.json"):
                shutil.copyfile(p,rebuilt/p.name)
        compressed=(ROOT/"holdout-comparison.json.gz").read_bytes()
        assert sha(compressed)==verdict["holdout_comparison_gzip_sha256"]
        (rebuilt/"holdout-comparison.json").write_bytes(gzip.decompress(compressed))
        assert all(sha((rebuilt/k).read_bytes())==h for k,h in verdict["original_hashes"].items() if k!="final_readout.json")
        for phase in ("holdout","stress"):
            q=load(rebuilt/f"{phase}-comparison.json"); rows=[load(rebuilt/f"{phase}-{i}"/f"v{v}"/"receipt.json") for i in range(1,len(q["cases"])+1) for v in (68,70)]
            result=summarize(rows,phase,load(ROOT.parent/"panel.json"))
            exact=copy.deepcopy(q);del exact["independent_trace_audits"];del exact["candidate_rejoin_counters"]
            for c in exact["cases"]:
                for v in ("vs67","vs68"):
                    del exact["case_deltas"][c][v]["actions"];del exact["case_deltas"][c][v]["service"]
            assert result==exact
        output=(json.dumps(read(rebuilt),indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
        assert output==(ROOT/"final_readout.json").read_bytes()
        assert sha(output)==verdict["original_hashes"]["final_readout.json"]
    assert not verdict["completion"]["passes_all_fresh_local_evidence"]
    if args.raw_root:
        for record in load(ROOT/"raw-trace-inventory.json")["files"]:
            p=args.raw_root/record["path"]; compressed=p.read_bytes()
            assert len(compressed)==record["compressed_size"] and sha(compressed)==record["compressed_sha256"]
            plain=gzip.decompress(compressed)
            assert len(plain)==record["uncompressed_size"] and sha(plain)==record["uncompressed_sha256"]
        print("All separately supplied raw traces match both exact hash layers.")
    print("Exact frozen source/registration, full receipt summary and final readout verified; independent acceptance failed.")
if __name__=="__main__":
    main()
